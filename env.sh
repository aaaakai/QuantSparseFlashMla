#!/usr/bin/env bash
# Source this file in the Python environment that contains torch_npu and Catlass DSL.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Use: source env.sh' >&2
    exit 2
fi
if [[ -n "${QSMLA_CANN_ENV:-}" ]]; then
    source "$QSMLA_CANN_ENV" || return 1
fi
if [[ ! -d "${ASCEND_HOME_PATH:-}/include/acl" ]]; then
    echo 'Source the CANN 9.3.0 set_env.sh, or set QSMLA_CANN_ENV to its path.' >&2
    return 1
fi
export QSMLA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export QSMLA_IMPL="$QSMLA_ROOT/implementation"
export PYTHONPATH="$QSMLA_IMPL:$QSMLA_ROOT/reference:$QSMLA_ROOT/tests${PYTHONPATH:+:$PYTHONPATH}"
