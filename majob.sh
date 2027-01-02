#!/usr/bin/env bash
set -e
if [[ ${1:-} == configs/lla_8b_v2_train.yaml || ${1:-} == configs/lla_8b_v2_[34].yaml ||
      ${1:-} == configs/lla_8b_v2_64k_512k.yaml ]]; then
    source "$(dirname "$0")/scripts/node_pycache.sh"
fi
cd "$(dirname "$0")" || exit 1
if [[ ${1:-} -ef configs/lla_8b_v2_train.yaml ]]; then
    exec bash scripts/train_hattention.sh v2 --config "$@"
fi
if [[ ${1:-} -ef configs/lla_825m_3.yaml || ${1:-} -ef configs/lla_825m_calibration.yaml ||
      ${1:-} -ef configs/lla_8b_v2_3.yaml || ${1:-} -ef configs/lla_8b_v2_4.yaml ||
      ${1:-} -ef configs/lla_8b_v2_64k_512k.yaml ]]; then
    config=$1
    shift
    if [[ $# -gt 1 || ( $# == 1 && $1 != --print-config && $1 != --preflight ) ]]; then
        echo "Usage: bash majob.sh $config [--print-config|--preflight]" >&2
        exit 2
    fi
    exec bash eval.sh "$@" "$config"
fi
config=configs/qwen8b_hattention_eval.yaml
if [[ ${1:-} -ef configs/lla_3.yaml ]]; then
    config=$1
    shift
    set -- eval --ulysses long "$@"
fi
case ${1:-} in
    eval)
        if [[ ${2:-} != --ulysses || ( ${3:-} != long && ${3:-} != main ) || $# -gt 4 ||
              ( $# == 4 && $4 != --print-config && $4 != --preflight ) ]]; then
            echo "Usage: bash majob.sh eval --ulysses {long|main} [--print-config|--preflight]" >&2
            exit 2
        fi
        export LLA_ULYSSES=$3
        shift 3
        root=${LLA_STUDENT_ROOT:-/home/ma-user/work/bucket-pangu-green/lihourun/baselineForLogKV/checkpoints/qwen8b-hattention}
        export LLA_CHECKPOINT_DIR=${LLA_CHECKPOINT_DIR:-$root/cpt}
        # Fixed comparison presets must not inherit a partial run or paired-tokenizer experiment.
        unset LIMIT LONG_EVAL_LIMIT EVAL_LENGTHS LLA_NIAH_DATA_TOKENIZER_DIR LONG_PPL_DOCS RULER_LONG_SAMPLES
        export NIAH_ONLY=0 RULER_SSL_NO_VERIFY=0 EVAL_MAIN=0
        export EVAL_SUITES=ruler,babilong,ppl,books,turns,longbench2,infinitebench
        if [[ $LLA_ULYSSES == main ]]; then
            export EVAL_MAIN=1 EVAL_LENGTHS=none
        fi
        exec bash eval.sh "$@" "$config" ;;
    --eval-student)
        [[ $# == 1 ]] || exit 2
        export LLA_PIPELINE_EVAL_ONLY=1
        exec bash scripts/train_hattention.sh pipeline ;;
    --pipeline)
        if [[ $# == 3 && $2 == --cpt-steps && $3 =~ ^[1-9][0-9]*$ ]]; then
            export LLA_PIPELINE_CPT_STEPS=$3
        elif [[ $# != 1 ]]; then
            echo "Usage: bash majob.sh --pipeline [--cpt-steps N]" >&2
            exit 2
        fi
        exec bash scripts/train_hattention.sh pipeline ;;
    --train)
        shift
        exec bash scripts/train_hattention.sh "$@" ;;
esac
exec bash eval.sh "$@"
