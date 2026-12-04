#!/usr/bin/env bash
# Run from the package root after sourcing env.sh.
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
card=${1:?provide an idle NPU index}
out=${2:?provide a fresh result directory}
mkdir -p "$out"
python -u tests/shared_api_regression.py "$card" >"$out/api.jsonl"
python -u tests/model_graph_smoke.py "$card" --compiled >"$out/compiled.jsonl"
python -u tests/model_graph_random.py "$card" >"$out/dual_oracle.jsonl"
python -u tests/short_guard.py "$card" >"$out/guard.jsonl"
for case in '3 4096 1024' '7 8192 1024' '9 8192 1024' '20 8192 1024'; do
    python -u tests/model_graph_matrix.py "$card" "$out/matrix.jsonl" --case $case
done
python -u tests/model_graph_matrix.py "$card" "$out/matrix.jsonl" --case 9 1024 1024 --backend npugraph_ex
printf 'PASS\n'
