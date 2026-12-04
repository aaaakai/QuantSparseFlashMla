#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
attention=${OPS_ATTENTION:?Set OPS_ATTENTION to the matching ops-transformer attention directory}
src="$attention/mixed_quant_sparse_flash_mla_metadata/op_kernel_aicpu"
build=$(mktemp -d "${TMPDIR:-/tmp}/qsmla-host-metadata-XXXXXX")
trap 'rm -f -- "$build/mixed_quant_sparse_flash_mla_metadata_aicpu.h" "$build/metadata.cpp" "$build/host_metadata.so"; rmdir -- "$build"' EXIT
# Adapt framework tensor/attribute access only. Compile the original Compute(),
# Prepare(), cost model and output serialization without changing their bodies.
sed -e '/^#include "cpu_context.h"/c\#include "host_abi.h"' -e '/^#include "cpu_kernel.h"/d' -e '/^#include "cpu_tensor.h"/d' -e '/^#include "..\/..\/common\/op_kernel\/aicpu_common.h"/d' "$src/mixed_quant_sparse_flash_mla_metadata_aicpu.h" > "$build/mixed_quant_sparse_flash_mla_metadata_aicpu.h"
sed -e '/^#include "log.h"/d' -e '/^#include "status.h"/d' "$src/mixed_quant_sparse_flash_mla_metadata_aicpu.cpp" > "$build/metadata.cpp"
cat >> "$build/metadata.cpp" <<'CPP'
extern "C" int metadata(int b,int n,int k,int aic,int aiv,int32_t* output){
    using namespace aicpu;
    std::vector<int32_t> ends(b+1), lengths(b,k);
    for(int i=0;i<=b;++i) ends[i]=i*n;
    Tensor q{ends.data(),{b+1}}, lens{lengths.data(),{b}}, out{output,{2048}};
    CpuKernelContext ctx;
    ctx.inputs[0]=&q; ctx.inputs[4]=ctx.inputs[5]=&lens; ctx.output=&out;
    ctx.strings={{"soc_version","Ascend950DT"},{"layout_q","TND"},{"layout_kv","PA_BBND"}};
    ctx.attrs={{"num_heads_q",64},{"num_heads_kv",1},{"head_dim",512},{"aic_core_num",aic},{"aiv_core_num",aiv},
      {"batch_size",b},{"max_seqlen_q",n},{"max_seqlen_ori_kv",k},{"max_seqlen_cmp_kv",k},{"quant_mode",2},
      {"ori_topk",0},{"cmp_topk",2048},{"cmp_ratio",1},{"ori_mask_mode",4},{"cmp_mask_mode",3},{"ori_win_left",127},
      {"ori_win_right",0},{"has_ori_kv",1},{"has_cmp_kv",1},{"is_batch_consistency",0}};
    return mqsmla_metadata::MixedQuantSparseFlashMlaMetadataCpuKernel{}.Compute(ctx);
}
CPP
"${CXX:-g++}" -O2 -std=c++17 -fPIC -shared -I"$PWD" -I"$src" "$build/metadata.cpp" -o "$build/host_metadata.so"
cp -- "$build/host_metadata.so" host_metadata.so
