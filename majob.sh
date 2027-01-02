#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/scripts/node_pycache.sh"
cd "$(dirname "$0")"
if [[ ${1:-} == configs/infini_cpt_v2.yaml ]]; then
    shift
    set +u
    source scripts/hattention_env.sh
    exec "${PYTHON_BIN}" -m infini_attention.pipeline --train-only "$@"
fi
if [[ ${1:-} == configs/infini_[34].yaml || ${1:-} == configs/infini_64k_512k.yaml ]]; then
    config=$1
    shift
    exec bash eval.sh "$@" "$config"
fi
if [[ ${1:-} == eval ]]; then
    if [[ ${2:-} != --ulysses || ( ${3:-} != long && ${3:-} != main ) || $# -gt 4 ||
          ( $# == 4 && $4 != --print-config && $4 != --preflight ) ]]; then
        echo "Usage: bash majob.sh eval --ulysses {long|main} [--print-config|--preflight]" >&2
        exit 2
    fi
    export INFINI_ULYSSES=$3
    shift 3
    unset LIMIT LONG_EVAL_LIMIT EVAL_LENGTHS RULER_LONG_SAMPLES
    export EVAL_MAIN=0 NIAH_ONLY=0 YARN_MODE=per_length RULER_SSL_NO_VERIFY=0
    export EVAL_SUITES=ruler,babilong,ppl,books,turns,longbench2,infinitebench
    export LONG_PPL_DOCS=100 INFINI_LONG_PPL_DOCS_1M=100 DISABLE_MULTIPROC=1
    if [[ $INFINI_ULYSSES == main ]]; then
        export EVAL_MAIN=1 EVAL_LENGTHS=none
    fi
    exec bash eval.sh "$@" configs/infini_eval.yaml
fi
if [[ ${1:-} == --pipeline || ${1:-} == --check ]]; then
    set +u  # ModelArts conda activation can read unset variables.
    source scripts/hattention_env.sh
    exec "${PYTHON_BIN}" -m infini_attention.pipeline "$@"
fi
if [[ ${1:-} == --train ]]; then
    shift
    exec bash scripts/train_infini.sh "$@"
fi
exec bash eval.sh "$@"
