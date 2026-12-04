#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mapfile -t cfg < <(python - <<'PY'
import os, torch, torch_npu
print(os.path.dirname(torch.__file__))
print(os.path.dirname(torch_npu.__file__))
print(int(torch.compiled_with_cxx11_abi()))
PY
)
torch_dir=${cfg[0]}
npu_dir=${cfg[1]}
so=$(mktemp "$PWD/.qsmla_host.XXXXXX.so")
trap 'rm -f "$so"' EXIT
"${CXX:-g++}" -O3 -std=c++20 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI="${cfg[2]}" \
  -I"$torch_dir/include" -I"$torch_dir/include/torch/csrc/api/include" -I"$npu_dir/include" \
  -I"$ASCEND_HOME_PATH/include" qsmla_host.cpp -L"$npu_dir/lib" -L"$torch_dir/lib" \
  -L"$ASCEND_HOME_PATH/lib64" -ltorch_npu -ltorch_cpu -lc10 -lascendcl -o "$so"
chmod 755 "$so"
mv "$so" qsmla_host.so
