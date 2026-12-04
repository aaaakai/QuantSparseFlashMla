#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
: "${ASCEND_HOME_PATH:?Source the CANN 9.3.0 set_env.sh first}"
: "${OPS_ATTENTION:?Set OPS_ATTENTION to the attention directory of the matching ops-transformer sources}"
out=$(mktemp "$PWD/.bridge.XXXXXX.so")
trap 'rm -f -- "$out"' EXIT
"${CXX:-g++}" -O2 -std=c++17 -shared -fPIC bridge.cpp \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" \
    -lopapi -lnnopbase -lascendcl -o "$out"
bash build_metadata.sh
chmod 755 "$out"
mv -- "$out" bridge.so
