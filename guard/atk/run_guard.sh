#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
rootdir=$(pwd)
export QSMLA_IMPL="${QSMLA_IMPL:-$rootdir/../../implementation}"
: "${DEVICE:=0}"
mode=${1:-all}
run=$(mktemp -d "${RUN_PARENT:-/dev/shm}/qsmla-csa-l2.XXXXXX")
export TMPDIR="$run/tmp" CSA_AUDIT_DIR="$run/audit"
mkdir -p "$TMPDIR" "$run/native"
if ! python -c 'import atk_private_precision' >/dev/null 2>&1; then
    pkg=${ATK_PRIVATE_PKG:-}
    test -d "$pkg" || { echo 'Set ATK_PRIVATE_PKG to the installed ATK precision provider'; exit 2; }
    mkdir -p "$run/deps"
    ln -s "$pkg" "$run/deps/atk_private_precision"
fi
export PYTHONPATH="$rootdir:$run/deps:$QSMLA_IMPL:$rootdir/../../reference:${PYTHONPATH:-}"
cd "$run"
python -c "from atk.tasks.post_process import private_loader as p; assert p.is_private_accuracy_loaded() and p.get_accuracy_provider('cv_fused_double_benchmark') == 'private'"
mkdir -p "$run/dry"
(cd "$run/dry" && timeout 60 atk case -f "$rootdir/test_qsmla_csa.yaml" -p "$rootdir/qsmla_csa_constraint.py" -dt 1 -en 0 >dry.log 2>&1)
timeout 60 atk case -f "$rootdir/test_qsmla_csa.yaml" -p "$rootdir/qsmla_csa_constraint.py" >generation.log 2>&1
cases="$run/result/test_qsmla_csa/json/all_test_qsmla_csa.json"
python "$rootdir/check_report.py" "$cases"
start=${START:-0}
end=${END:-$(python -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$cases")}
unset CSA_NEGATIVE_CONTROL
subset_args=()
job_cases="$cases"
case "$mode" in
  smoke) job_cases="$run/smoke_cases.json"
         python "$rootdir/select_smoke.py" "$cases" "$job_cases"
         subset_args=(--subset "$job_cases")
         start=0; end=$(python -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$job_cases") ;;
  control) start=0; end=1; export CSA_NEGATIVE_CONTROL=1 ;;
  all) ;;
  *) echo 'Usage: bash run_guard.sh [all|smoke|control]'; exit 2 ;;
esac
printf 'ATK run: %s\n' "$run"
atk_status=0
atk node -b npu --devices "$DEVICE" -o "$run/native" node -b cpu task -c "$job_cases" -p "$rootdir/execute_qsmla_csa.py" -tk accuracy -sp -s "$start" -e "$end" >"$run/atk.log" 2>&1 || atk_status=$?
mapfile -t reports < <(find "$run/native" -path '*/report/*.xlsx')
[[ ${#reports[@]} == 1 ]] || { echo 'Expected one native report. See atk.log'; exit 2; }
python "$rootdir/check_report.py" "$cases" --xlsx "${reports[0]}" --audit "$CSA_AUDIT_DIR" --output "$run/results.json" --start "$start" --end "$end" "${subset_args[@]}"
exit "$atk_status"
