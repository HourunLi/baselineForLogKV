# Source before changing directory or starting Python. One owner per node launch,
# including all pipeline stages and torchrun workers. -B alone still reads stale pyc.
if [[ ${LLA_NODE_PYCACHE:-} == /tmp/lla-pyc.* && -d ${LLA_NODE_PYCACHE:-} ]]; then
    export PYTHONPYCACHEPREFIX="$LLA_NODE_PYCACHE"
    return
fi

lla_cache=$(mktemp -d /tmp/lla-pyc.XXXXXXXXXX) || exit 1
trap 'rm -rf -- "$lla_cache"' EXIT
export LLA_NODE_PYCACHE="$lla_cache" PYTHONPYCACHEPREFIX="$lla_cache"
echo "[HAttention] Python cache: $lla_cache" >&2

# The existing launchers exec their final command. Keep cleanup in the parent.
"$BASH" "$0" "$@" <&0 &
lla_pid=$!
trap 'kill -TERM "$lla_pid" 2>/dev/null || :; wait "$lla_pid" || :; exit 143' TERM HUP INT
wait "$lla_pid"
exit $?
