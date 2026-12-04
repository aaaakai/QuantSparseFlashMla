#include <acl/acl.h>
#include <aclnnop/aclnn_mixed_quant_sparse_flash_mla.h>
#include <aclnnop/aclnn_mixed_quant_sparse_flash_mla_metadata.h>
#include <cstdio>
#include <initializer_list>
#include <vector>

// Torch owns all device buffers, including the stream workspace. Descriptors
// use element strides and the public CANN 9.3 aclnn ABI.
struct Descriptors {
    std::vector<aclTensor*> items;
    aclTensor* make(void* ptr, std::initializer_list<int64_t> dims, aclDataType type) {
        std::vector<int64_t> shape(dims), stride(shape.size(), 1);
        for (int i = static_cast<int>(shape.size())-2; i >= 0; --i) stride[i] = stride[i+1]*shape[i+1];
        auto* t = aclCreateTensor(shape.data(), shape.size(), type, stride.data(), 0, ACL_FORMAT_ND,
                                  shape.data(), shape.size(), ptr);
        items.push_back(t);
        return t;
    }
    ~Descriptors() { for (auto* t : items) if (t) aclDestroyTensor(t); }
};
static int device_metadata(aclTensor* cu, aclTensor* lens, aclTensor* meta, void* workspace,
                           void* stream, int b, int n, int k, uint64_t capacity) {
    uint64_t size = 0;
    aclOpExecutor* exec = nullptr;
    int rc = aclnnMixedQuantSparseFlashMlaMetadataGetWorkspaceSize(cu,nullptr,nullptr,nullptr,lens,lens,nullptr,nullptr,nullptr,
        64,1,512,2,b,n,k,k,0,2048,64,1,4,3,127,0,"TND","PA_BBND",true,true,meta,&size,&exec);
    if (rc == 0 && size <= capacity)
        rc = aclnnMixedQuantSparseFlashMlaMetadata(workspace,size,exec,stream);
    else if (rc == 0) rc = -1;
    if (rc) std::fprintf(stderr,"CANN metadata: rc=%d workspace=%lu %s\n",rc,size,aclGetRecentErrMsg());
    return rc;
}

// Prepare once for fixed-length benchmarks, on the same stream as subsequent attention calls.
extern "C" int prepare_csa_metadata(void* cu_ptr, void* lens_ptr, void* out_ptr, void* ws, void* stream,
                                    int b, int n, int k, uint64_t capacity) {
    Descriptors ds;
    auto cu = ds.make(cu_ptr,{b+1},ACL_INT32);
    auto lens = ds.make(lens_ptr,{b},ACL_INT32);
    auto meta = ds.make(out_ptr,{2048},ACL_INT32);
    return device_metadata(cu,lens,meta,ws,stream,b,n,k,capacity);
}

extern "C" int run_csa(void** p, void* stream, int b, int n, int k, uint64_t capacity, int on_device_meta) {
    Descriptors ds;
    const int t = b*n, width = (k + 127)/128, pages = b*width;
    auto q = ds.make(p[0],{t,64,512},ACL_BF16);
    auto ori = ds.make(p[1],{pages,128,1,584},ACL_FLOAT8_E4M3FN);
    auto cmp = ds.make(p[2],{pages,128,1,584},ACL_FLOAT8_E4M3FN);
    auto ids = ds.make(p[3],{t,1,2048},ACL_INT32);
    auto ot = ds.make(p[4],{b,width},ACL_INT32);
    auto ct = ds.make(p[5],{b,width},ACL_INT32);
    auto cu = ds.make(p[6],{b+1},ACL_INT32);
    auto lens = ds.make(p[7],{b},ACL_INT32);
    auto meta = ds.make(p[8],{2048},ACL_INT32);
    auto out = ds.make(p[9],{t,64,512},ACL_BF16);
    auto sinks = ds.make(p[12],{64},ACL_FLOAT);
    auto lse = ds.make(p[10],{0},ACL_FLOAT);
    aclOpExecutor* exec = nullptr;
    uint64_t size = 0;
    auto check = [](int rc, const char* step) { if(rc) std::fprintf(stderr,"%s: %d %s\n",step,rc,aclGetRecentErrMsg()); return rc; };
    int rc = 0;
    if (on_device_meta) {
        rc = device_metadata(cu,lens,meta,p[11],stream,b,n,k,capacity);
        if (rc) return rc;
    }
    rc = aclnnMixedQuantSparseFlashMlaGetWorkspaceSize(q,ori,cmp,nullptr,ids,ot,ct,cu,nullptr,nullptr,nullptr,lens,lens,
        nullptr,nullptr,nullptr,sinks,meta,2,64,0.0416666666666666667,1,4,3,127,0,"TND","PA_BBND",1,false,out,lse,&size,&exec);
    if(check(rc,"attention workspace")) return rc;
    if(size>capacity) {std::fprintf(stderr,"attention needs %lu bytes\n",size); return -1;}
    return check(aclnnMixedQuantSparseFlashMla(p[11],size,exec,stream),"attention");
}
