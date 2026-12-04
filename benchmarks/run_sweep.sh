#!/usr/bin/env bash
# Collect all three grids. All four modes of a shape use the same device.
set -eo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
if (( $# < 2 || $# > 7 )); then
    echo 'Usage: bash benchmarks/run_sweep.sh NEW_OUTPUT_DIR CARD [CARD ...] (1 to 6 cards)' >&2
    exit 2
fi
out=$1
shift
cards=("$@")
declare -A seen=()
for card in "${cards[@]}"; do
    if [[ ! $card =~ ^(0|[1-9][0-9]*)$ || -n ${seen[$card]:-} ]]; then
        echo "Expected distinct NPU indices, got '$card'" >&2
        exit 2
    fi
    seen[$card]=1
done
: "${QSMLA_IMPL:?Run source env.sh in the repository root first}"
for lib in "$repo/implementation/qsmla_host.so" "$repo/benchmarks/cann_comparison/bridge.so" "$repo/benchmarks/cann_comparison/host_metadata.so"; do
    [[ -r "$lib" ]] || { echo "Missing $lib. Follow the README build steps." >&2; exit 2; }
done
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"  # Fresh output prevents accidentally mixing runs or versions.
cd -- "$out"
mkdir -p raw logs/claims
export COMPARISON_DIR="$repo/benchmarks/cann_comparison"
shards=(fine_prefill decode prefill_part0 prefill_part1 prefill_part2 prefill_part3)
monitor_pid=''
if [[ ${QSMLA_MONITOR:-0} == 1 ]]; then
    command -v npu-smi >/dev/null
    python -u "$repo/benchmarks/monitor.py" >logs/monitor.log 2>&1 & monitor_pid=$!
fi
stop_monitor() { if [[ -n $monitor_pid ]]; then touch stop_monitor; wait "$monitor_pid" || true; fi; }
trap stop_monitor EXIT
worker() {
    local slot=$1 i shard card=${cards[$1]}
    local versions=(--reps 7 --versions eager graph cann_eager cann_graph)
    for ((i=slot; i<${#shards[@]}; i+=${#cards[@]})); do
        shard=${shards[i]}
        mkdir -p "logs/claims/$shard"
        echo "$card" > "logs/claims/$shard/card"
        if [[ $shard == prefill_part* ]]; then
            python -u "$repo/benchmarks/bench_batch.py" "$card" "raw/$shard.jsonl" --shards 4 --shard "${shard##*part}" "${versions[@]}" >"logs/$shard.log" 2>&1 || return 1
        else
            python -u "$repo/benchmarks/bench_supplement.py" "$card" "raw/$shard.jsonl" --grid "$shard" "${versions[@]}" >"logs/$shard.log" 2>&1 || return 1
        fi
    done
}
pids=()
for slot in "${!cards[@]}"; do worker "$slot" & pids+=("$!"); done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
(( rc == 0 )) || { echo "A sampler failed. See $PWD/logs" >&2; exit 1; }
python "$repo/benchmarks/report.py" .
