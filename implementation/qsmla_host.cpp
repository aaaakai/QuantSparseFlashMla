// Host adapter for the Catlass CSA kernels. Handles are loaded per NPU/context.
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <acl/acl.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>

namespace {
using at::Tensor;
using I = int64_t;
using Pair = std::tuple<Tensor, Tensor>;
using Prepared = std::tuple<I,I>;
constexpr I kPageWidth = 512 + 2 * 64 + 512 / 64;  // NoPE, BF16 RoPE, E8M0
struct Kernel { aclrtFuncHandle handle; I cores; };

Kernel kernel_for(const Tensor& q, const Tensor& metadata, const Tensor& pool, I kind) {
    // Handles belong to the context that loaded the binary. The Python compiler
    // keeps the corresponding Catlass modules alive for the process lifetime.
    static std::mutex mutex;
    static std::map<std::tuple<int,uintptr_t,I>, Kernel> registry;
    aclrtContext ctx = nullptr;
    TORCH_CHECK(aclrtGetCurrentContext(&ctx) == ACL_SUCCESS, "QSMLA: no ACL context");
    const auto key = std::make_tuple(q.get_device(), reinterpret_cast<uintptr_t>(ctx), kind);
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = registry.find(key);
        if (it != registry.end()) return it->second;
    }
    static auto prepare = c10::Dispatcher::singleton()
        .findSchemaOrThrow("qsmla_csa_model::_compile_kernel", "")
        .typed<Prepared(const Tensor&, const Tensor&, const Tensor&, I)>();
    auto [handle, cores] = prepare.call(q, metadata, pool, kind);
    TORCH_CHECK(handle && cores > 0, "QSMLA: invalid compiled kernel");
    std::lock_guard<std::mutex> lock(mutex);
    return registry.emplace(key, Kernel{reinterpret_cast<aclrtFuncHandle>(handle), cores}).first->second;
}

struct Flat { std::array<uint64_t,13> fields; };
Flat flat(const Tensor& x, I offset=0, I count=-1) {
    const auto ptr = reinterpret_cast<uintptr_t>(x.data_ptr()) + offset*x.element_size();
    const auto n = static_cast<uint64_t>(count < 0 ? x.numel() : count);
    return {{ptr, ptr, 0, n, 1, 1, 1, 1, 1, 1, 1, n, 1}};
}
uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, sizeof(u)); return u; }
uint32_t i32(I x) { return static_cast<uint32_t>(x); }
template<size_t N,size_t S> struct alignas(8) Payload {
    std::array<Flat,N> tensors;
    std::array<uint32_t,S> scalars;
};
template<size_t N,size_t S>
void launch(Kernel kernel, I blocks, aclrtStream stream, Payload<N,S>& payload) {
    // The cold path compares this ABI byte-for-byte with Catlass for each binary.
    static_assert(sizeof(Payload<N,S>) == ((104*N+4*S+7)/8)*8);
    auto result = aclrtLaunchKernelWithHostArgs(kernel.handle, blocks, stream, nullptr,
                                               &payload, sizeof(payload), nullptr, 0);
    TORCH_CHECK(result == ACL_SUCCESS, "QSMLA kernel launch failed with ACL status ", result);
}

struct Schedule {
    I batch, span, total, ow, cw, slots, prefix, active, chunk;
    bool compact, pack, fixed, address_bands;
    Schedule(const Tensor& q, const Tensor& cmp, const Tensor& ot, const Tensor& ct) {
        batch=ot.size(0); total=q.size(0); span=total/batch; ow=ot.size(1); cw=ct.size(1);
        slots=std::min<I>(2048,cw*128);
        const bool large_pool=cw==8192 && batch>=13 && cmp.size(0)>=batch*cw;
        const bool band_decode=span==6 && cmp.size(0)>=batch*cw &&
            ((cw==8192 && batch>=11) || (cw==4096 && batch>=17));
        address_bands=band_decode || (large_pool && span==1024);
        compact=large_pool && (span==4096 || span==8192);
        prefix=std::max<I>(0,span-128*std::max(ow,cw)); active=span-prefix;
        pack=!compact && prefix>0 && ((slots==1024 && active==1024 && batch>=2) ||
             (batch>=4 && batch*active>=8192));
        chunk=pack && slots<=1024 ? 32768 : 8192;
        fixed=slots==2048 || (slots==1024 && (span>=1024 || span==6));
    }
};

Tensor base_layout(const Tensor& t) {
    auto format=at_npu::native::get_npu_format(t);
    return format==0 || format==2 ? t : at_npu::native::npu_format_cast(t,2);
}
void validate(const Tensor& q,const Tensor& ori,const Tensor& cmp,const Tensor& ot,
              const Tensor& ct,const Tensor& idx,const Tensor& ol,const Tensor& cl) {
    TORCH_CHECK(q.dim()==3 && q.size(1)==64 && q.size(2)==576 && q.size(0)>0 &&
                q.size(0)<=std::numeric_limits<int32_t>::max() && q.scalar_type()==at::kBFloat16 &&
                q.device().is_privateuseone() && !q.requires_grad(), "Expected BF16 NPU inference Q [T,64,576]");
    TORCH_CHECK(ot.dim()==2 && ct.dim()==2 && ot.size(0)>=1 && ot.size(0)<=20 &&
                ct.size(0)==ot.size(0) && q.size(0)%ot.size(0)==0 && ot.size(1)>=1 && ot.size(1)<=8192 &&
                ct.size(1)>=1 && ct.size(1)<=8192, "Invalid page-table capacity or batch");
    for (auto t : {&ori,&cmp}) {
        TORCH_CHECK(t->dim()==4 && t->size(0)>0 && t->size(0)<(1<<25) && t->size(1)==128 &&
                    t->size(2)==1 && t->size(3)==kPageWidth && (t->scalar_type()==at::kByte ||
                    t->scalar_type()==at::ScalarType::Float8_e4m3fn), "Expected ORI/CMP KV [P,128,1,648] with page-planar E8M0 scales");
    }
    TORCH_CHECK((idx.dim()==2 || (idx.dim()==3 && idx.size(1)==1)) && idx.size(0)==q.size(0) &&
                idx.size(-1)==2048 && ol.dim()==1 && cl.dim()==1 && ol.size(0)==ot.size(0) &&
                cl.size(0)==ot.size(0), "Invalid sparse indices or effective lengths");
    for (auto t : {&ot,&ct,&idx,&ol,&cl}) TORCH_CHECK(t->scalar_type()==at::kInt, "Expected int32 metadata");
    for (auto t : {&q,&ori,&cmp,&ot,&ct,&idx,&ol,&cl}) {
        TORCH_CHECK(t->device()==q.device() && t->is_contiguous(), "Expected same-device contiguous tensors");
    }
}

Pair attention(const Tensor& raw_q,const Tensor& raw_o,const Tensor& raw_c,const Tensor& raw_ot,
               const Tensor& raw_ct,const Tensor& raw_idx,const Tensor& raw_ol,const Tensor& raw_cl,
               bool lse,std::optional<double> scale_opt) {
    validate(raw_q,raw_o,raw_c,raw_ot,raw_ct,raw_idx,raw_ol,raw_cl);
    c10_npu::NPUGuard guard(raw_q.device());
    auto q=base_layout(raw_q), ori=base_layout(raw_o), cmp=base_layout(raw_c), ot=base_layout(raw_ot),
         ct=base_layout(raw_ct), idx=base_layout(raw_idx), ol=base_layout(raw_ol), cl=base_layout(raw_cl);
    Schedule s(q,cmp,ot,ct);
    // At most the first visible CMP positions can contribute. Split a causal
    // suffix into 512-row submissions only on shapes that do not benefit from
    // packing multiple sequences together. All bounds still come from the resolver.
    const bool causalBands = !s.pack && s.ow == s.cw && (s.cw == 8 || s.cw == 16) &&
        s.span >= s.cw*128 && (s.batch == 1 || s.prefix == 0);
    const bool shortLong = s.span == 1024 && s.cw > 2*s.span && s.ow >= 16 &&
        cmp.size(0) >= s.batch*s.cw;
    const bool narrow_window=shortLong || (s.address_bands && s.span==6 && s.ow>=16);

    // Amortize page preparation across many queries while bounding temporary HBM.
    constexpr I preparedWidth = 672;
    const I poolPages = ori.size(0) + cmp.size(0);
    const I kept = std::min(s.ow, (s.span+127)/128 + 2);
    const bool narrowOri = !s.prefix && s.cw >= 64 && s.ow >= 4*kept;
    const bool preparePages = !narrowOri && s.fixed && !s.compact && s.span >= 1024 &&
        poolPages * 128 <= s.total * 256 && poolPages * 128 * preparedWidth <= (I{512} << 20);
    const bool mapped = !shortLong && !preparePages && s.fixed && !s.prefix && s.span>=1024 && s.cw>=64;
    // Decode uses the resolver's physical token IDs to read the two E8M0 words
    // during the same launch. Both front ends use this stream-local scratch.
    // At two or three waves, making a complete short prefix contiguous amortizes the set check.
    const bool dense = s.span == 6 && s.batch >= 6 && s.batch <= 16 && (s.cw == 8 || s.cw == 16);
    const bool scaleStream = !dense && ((s.span == 6 && s.slots == 2048 && s.batch >= 6) || shortLong) && cmp.size(0) <= 200000;
    const auto resolver=kernel_for(q,ot,ori,dense ? 40 : scaleStream && shortLong ? 32 : scaleStream ? (narrow_window ? 24 : s.address_bands ? 22 : 20) : shortLong ? 26 : mapped ? 16 : narrow_window ? 10 : s.address_bands ? 6 : int(s.compact));
    const bool decodeInterleaved=s.span==6 && !dense && s.fixed;
    I mainKind;
    if (dense) mainKind=42;
    else if (decodeInterleaved) mainKind=scaleStream ? 48 : 46;
    else if (scaleStream) mainKind=30;
    else if (preparePages || mapped) mainKind=14;
    else if (s.compact || narrow_window) mainKind=8;
    else mainKind=s.fixed ? 4 : 2;
    const auto main=kernel_for(q,ot,ori,mainKind+int(lse));
    const auto floatopts=q.options().dtype(at::kFloat);
    const auto scale=bits(static_cast<float>(scale_opt.value_or(1.0/24.0)));
    auto out=at::empty({s.total,64,512},q.options());
    auto logsum=lse ? at::empty({1,s.total,64},floatopts) : at::empty({0},floatopts);
    Tensor qwork=q, iwork=idx, ywork=out, lwork=lse ? logsum : at::empty({1},floatopts);
    auto suffix=[&](const Tensor& v,I width) { return v.view({s.batch,s.span,width}).slice(1,s.prefix); };
    if (s.pack) {
        qwork=suffix(q,64*576).reshape({s.batch*s.active,64,576}).contiguous();
        iwork=suffix(idx,2048).reshape({s.batch*s.active,2048}).contiguous();
        ywork=at::empty({s.batch*s.active,64,512},q.options());
        out.zero_();
        if (lse) { lwork=at::empty({1,s.batch*s.active,64},floatopts); logsum.zero_(); }
    } else if (s.prefix) {
        out.view({s.batch,s.span,64,512}).slice(1,0,s.prefix).zero_();
        if (lse) logsum.view({s.batch,s.span,64}).slice(1,0,s.prefix).zero_();
    }
    if (preparePages) {
        const auto prep=kernel_for(q,ot,ori,12);
        auto pack_o=at::empty({ori.size(0),128,1,preparedWidth},ori.options().dtype(at::kByte));
        auto pack_c=at::empty({cmp.size(0),128,1,preparedWidth},cmp.options().dtype(at::kByte));
        Payload<4,2> packargs{{flat(ori),flat(cmp),flat(pack_o),flat(pack_c)}, {i32(ori.size(0)),i32(cmp.size(0))}};
        launch(prep,std::min(ori.size(0)+cmp.size(0),prep.cores*2),c10_npu::getCurrentNPUStream(q.get_device()).stream(),packargs);
        ori=pack_o; cmp=pack_c;
    }
    Tensor compact_pool, copy_indices, ori_window;
    if (mapped) {
        ori_window=at::empty({kept,128,1,preparedWidth},ori.options().dtype(at::kByte));
        compact_pool=at::empty({s.cw,128,1,preparedWidth},cmp.options().dtype(at::kByte));
    }
    if (s.compact && !mapped) {
        compact_pool=at::empty({s.cw,128,1,kPageWidth},cmp.options().dtype(at::kByte));
        copy_indices=ct.clamp(0,cmp.size(0)-1).to(at::kLong);
    }
    const bool per_sequence=!s.pack && (s.prefix || s.compact || mapped || causalBands);
    const I groups=per_sequence ? s.batch : 1;
    const I group_rows=per_sequence ? s.span : qwork.size(0);
    const I packed_span=s.pack ? s.active : s.span, query_base=s.pack ? s.prefix : 0;
    const auto current=c10_npu::getCurrentNPUStream(q.get_device());
    // Allocate scratch on the caller's stream. Every chunk consumes its descriptor
    // and guard before the next chunk can overwrite them on the same stream.
    const I max_rows=std::min(s.chunk,group_rows-(per_sequence ? s.prefix : 0));
    const I descriptorWidth = (128+s.slots) * (scaleStream ? 3 : 1) + (dense ? 8 : 0);
    auto desc=at::empty({max_rows,descriptorWidth},ot.options());
    Tensor workspace;
    if (s.fixed) workspace=at::empty({std::min(max_rows,main.cores),16},floatopts);
    for (I seq=0;seq<groups;++seq) {
        // A compact logical sequence shares its page copy across its chunks.
        if (mapped) {
            const auto prep=kernel_for(q,ot,ori,18);
            Payload<7,5> args{{flat(ori),flat(cmp),flat(ori_window),flat(compact_pool),flat(ot,seq*s.ow,s.ow),
                               flat(ct,seq*s.cw,s.cw),flat(ol,seq,1)},
                              {i32(s.ow),i32(s.cw),i32(kept),i32(ori.size(0)),i32(cmp.size(0))}};
            launch(prep,std::min(kept+s.cw,prep.cores*2),current.stream(),args);
        } else if (s.compact) at::index_select_out(compact_pool,cmp.view(at::kByte),0,copy_indices.select(0,seq));
        const Tensor& opool=mapped ? ori_window : ori;
        const Tensor& cpool=(s.compact || mapped) ? compact_pool : cmp;
        for (I j=(per_sequence ? s.prefix : 0);j<group_rows;j+=(causalBands ? 512 : s.chunk)) {
            const I start=seq*group_rows+j, n=std::min(causalBands?I{512}:s.chunk,group_rows-j);
            const I visibleCap=s.cw*128+j+n-s.span;
            const I slots=causalBands ? std::clamp<I>((visibleCap+127)/128*128,128,s.slots) : s.slots;
            const I batch=(s.compact || mapped) ? 1 : s.batch, first=(s.compact || mapped) ? j : start;
            const I ts=(s.compact || mapped) ? seq : 0;
            const auto d=flat(desc,0,n*((128+slots)*(scaleStream ? 3 : 1)+(dense ? 8 : 0)));
            Payload<7,11> r{{flat(ot,ts*s.ow,batch*s.ow),flat(ct,ts*s.cw,batch*s.cw),
                             flat(iwork,start*2048,n*2048),d,flat(ol,ts,batch),flat(cl,ts,batch),flat(cpool)},
                            {i32(n),i32(batch),i32(first),i32(s.span),i32(packed_span),i32(query_base),
                             i32(s.ow),i32(s.cw),i32(ori.size(0)),i32(cmp.size(0)),i32(slots)}};
            // stream() orders prior queued torch_npu work before these raw launches.
            const auto stream=current.stream();
            launch(resolver,std::min(n,2*resolver.cores),stream,r);
            const auto qarg=flat(qwork,start*64*576,n*64*576), yarg=flat(ywork,start*64*512,n*64*512);
            const auto larg=lse ? flat(lwork,start*64,n*64) : flat(lwork);
            if (s.fixed) {
                Payload<7,3> a{{qarg,flat(opool),flat(cpool),d,yarg,larg,flat(workspace,0,std::min(n,main.cores)*16)},
                               {scale,i32(n),i32(1+slots/128)}};
                launch(main,std::min(n,main.cores),stream,a);
            } else {
                Payload<6,6> a{{qarg,flat(opool),flat(cpool),d,yarg,larg},
                               {scale,i32(n),i32(1+slots/128),i32(first),i32(packed_span),
                                i32(s.cw*128+query_base-s.span+1)}};
                launch(main,std::min(n,main.cores),stream,a);
            }
            if (lse) {
                auto active=lwork.view({-1,64}).narrow(0,start,n);
                active.masked_fill_(desc.flatten().narrow(0,0,n*(128+slots)).view({n,128+slots}).eq(-1).all(-1,true),0.0);
            }
        }
    }
    if (s.pack) {
        suffix(out,64*512).copy_(ywork.view({s.batch,s.active,64*512}));
        if (lse) suffix(logsum,64).copy_(lwork.view({s.batch,s.active,64}));
    }
    return {out,logsum};
}
} // namespace

TORCH_LIBRARY_IMPL(qsmla_csa_model, PrivateUse1, m) { m.impl("attention", TORCH_FN(attention)); }
