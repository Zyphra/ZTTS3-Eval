# scripts/gen/serve_csm_turns.sh -- ZONOS3 Mini CSM-turns (Mini-SGLang) server lifecycle.
#
# SOURCE this file from the repo root (`. scripts/gen/serve_csm_turns.sh`); do not
# execute it, so the caller owns CSMT_PID and its `trap` can clean up. The
# launch/retry/stop mechanics are utils/lib_serve.sh's.
#
#   start_csmt_server   launch a fresh server for $CSMT_MODEL, block until ready
#   stop_csmt_server    terminate the server we started (whole process group)
#
# The server is the conversation fine-tunes' own Mini-SGLang tree ($CSMT_HOME),
# launched in its release environment ($CSMT_HOME/scripts/zonos3mini_env.sh, sourced
# inside the server shell, never copied) with the flags of the tree's
# scripts/serve_d5_zonos3mini.slurm:
#   $PYTHON -m zonos2.server.launch --model-path <ckpt> --host <h> --port <p> <args>
#
# Configure via environment:
#   CSMT_MODEL     checkpoint directory to serve (required, absolute)
#   CSMT_HOME      the tree root (required; set in .env)
#   CSMT_HOST CSMT_PORT  bind address / preferred port (default 127.0.0.1:1919)
#   CSMT_GPU       GPU index (CUDA_VISIBLE_DEVICES)    (default 0)
#   CSMT_SERVE_ARGS  extra launch flags                (default: the slurm script's)
#   CSMT_STARTUP_TIMEOUT  seconds to wait per attempt  (default 1800)
#   SERVE_LOG_DIR  server log dir (utils/lib_serve.sh; default /tmp/tts_<port>.log)
#
# Ports: the server binds CSMT_PORT, its scheduler IPC socket CSMT_PORT+1, and the
# engine's distributed rendezvous CSMT_PORT+2 (ZONOS2_DISTRIBUTED_ADDR; the default
# tcp://127.0.0.1:23333 would collide between two servers on one node), so a start
# needs a free window of three. After a successful start CSMT_PORT / CSMT_BASE_URL
# name the port actually bound.

. utils/lib_serve.sh

CSMT_HOME=${CSMT_HOME:?"set CSMT_HOME to your csm-turns checkout root"}
CSMT_HOST=${CSMT_HOST:-127.0.0.1}
CSMT_PORT=${CSMT_PORT:-1919}
CSMT_GPU=${CSMT_GPU:-0}
CSMT_SERVE_ARGS=${CSMT_SERVE_ARGS:---attention-backend fa --cache-type naive --max-running-requests 16 --cuda-graph-max-bs 16 --memory-ratio 0.5 --num-tokenizer 4}
CSMT_STARTUP_TIMEOUT=${CSMT_STARTUP_TIMEOUT:-1800}
CSMT_BASE_URL="http://${CSMT_HOST}:${CSMT_PORT}"
CSMT_PID=""
export CSMT_BASE_URL

_csmt_health() {  # <port>
    serve_healthy "http://${CSMT_HOST}:$1/tts/capabilities"
}

_csmt_launch() {  # <port> <logf>
    echo "[csmturns] zonos2.server.launch --model-path ${CSMT_MODEL} ${CSMT_SERVE_ARGS}" \
         "on ${CSMT_HOST}:$1 (GPU ${CSMT_GPU})"
    # setsid: the server leads its own process group, so serve_stop kills the
    # scheduler/worker children that hold the GPU and the port+1 IPC socket.
    setsid bash -c '
        . "'"${CSMT_HOME}"'/scripts/zonos3mini_env.sh" || exit 127
        export CUDA_VISIBLE_DEVICES="'"${CSMT_GPU}"'"
        export ZONOS2_DISTRIBUTED_ADDR="tcp://127.0.0.1:'"$(( $1 + 2 ))"'"
        export TMPDIR="/dev/shm/csmturns-${USER}-'"$1"'"
        mkdir -p "${TMPDIR}"
        cd "'"${CSMT_HOME}"'" || exit 127
        exec "${PYTHON}" -m zonos2.server.launch \
            --model-path "'"${CSMT_MODEL}"'" \
            --host "'"${CSMT_HOST}"'" --port "'"$1"'" \
            '"${CSMT_SERVE_ARGS}"'
    ' > "$2" 2>&1 &
    SERVE_PID=$!
}

start_csmt_server() {
    [ -z "${CSMT_MODEL}" ] && { echo "[csmturns] ERROR: CSMT_MODEL is not set" 1>&2; return 1; }
    serve_start csmt "${CSMT_PORT}" 3 "${CSMT_STARTUP_TIMEOUT}" \
        _csmt_launch _csmt_health tts || return 1
    CSMT_PORT=${SERVE_PORT}
    CSMT_PID=${SERVE_PID}
    CSMT_BASE_URL="http://${CSMT_HOST}:${CSMT_PORT}"
    export CSMT_PORT CSMT_BASE_URL
}

stop_csmt_server() {
    [ -n "${CSMT_PID}" ] && echo "[csmturns] stopping server (pid ${CSMT_PID})"
    serve_stop "${CSMT_PID}"
    CSMT_PID=
}
