# Source before changing directory or starting Python. One owner per node launch,
# including all pipeline stages and torchrun workers. -B alone still reads stale pyc.
if [[ ${INFINI_NODE_PYCACHE:-} == /tmp/infini-pyc.* && -d ${INFINI_NODE_PYCACHE:-} ]]; then
    export PYTHONPYCACHEPREFIX="$INFINI_NODE_PYCACHE"
    return
fi

infini_cache=$(mktemp -d /tmp/infini-pyc.XXXXXXXXXX) || exit 1
trap 'rm -rf -- "$infini_cache"' EXIT
export INFINI_NODE_PYCACHE="$infini_cache" PYTHONPYCACHEPREFIX="$infini_cache"
echo "[Infini] Python cache: $infini_cache" >&2

# The existing launchers exec their final command. Keep cleanup in the parent.
"$BASH" "$0" "$@" <&0 &
infini_pid=$!
trap 'kill -TERM "$infini_pid" 2>/dev/null || :; wait "$infini_pid" || :; exit 143' TERM HUP INT
wait "$infini_pid"
exit $?
