# slurm/slot_hooks/generate.sh -- PACK_SLOT_HOOK for a generation work queue
# (slurm/node_pack_job.sh PACK_QUEUE=1): one TTS server per GPU, started once
# for every unit that worker runs. Sourced in the worker; reads CROSS_SYS,
# PACK_SLOT and the slot's tts port (slurm/lib_slurm.sh, the same port
# slurm/set_generate_job.sh computes). Each slot's server logs land in
# ${PACK_LOG_DIR}/servers-slot<N>/ (SERVE_LOG_DIR), as slurm/slot_hooks/score.sh's.

. slurm/lib_slurm.sh

_slot_tts_port() { slurm_role_port "$(slurm_port_base "${PACK_SLOT}")" tts; }

slot_start() {
    export SERVE_LOG_DIR="${PACK_REPO}/${PACK_LOG_DIR}/servers-slot${PACK_SLOT}"
    case "${CROSS_SYS}" in
        zonos2_accurate)
            # One server per GPU; scripts/gen/run_system.sh sends every unit to it
            # when ZONOS2_SERVER_READY=1 (and serves itself otherwise).
            export ZONOS2_PORT="$(_slot_tts_port)" ZONOS2_GPU="${PACK_SLOT}"
            . scripts/gen/serve_zonos2.sh
            start_zonos2_server && export ZONOS2_SERVER_READY=1
            ;;
        zonos3-mini_*|zonos3-mini-notn_*)
            # ZONOS3 Mini (the round-2 GRPO checkpoint): one pinned minisgl server per GPU;
            # scripts/gen/run_system.sh reuses it when R2_SERVER_READY=1 (and serves
            # itself otherwise, e.g. when this start failed).
            [ -n "${ZONOS3_ENV:-}" ] && . "${ZONOS3_ENV}"
            export ZONOS3_GPU="${PACK_SLOT}" ZONOS3_PORT="$(_slot_tts_port)" ZONOS3_MAX_RUNNING=64
            . scripts/gen/serve_zonos3.sh
            start_zonos3_server && export R2_SERVER_READY=1
            ;;
        omni_*)
            # vLLM-Omni: the worker's first unit starts the server and leaves it
            # running (scripts/gen/run_omni.sh, OMNI_KEEP_SERVER), the rest reuse
            # it; "<pid> <port> <model>" lands in OMNI_PID_FILE for slot_stop.
            export OMNI_KEEP_SERVER=1 \
                OMNI_PID_FILE="${PACK_REPO}/${PACK_LOG_DIR}/omni-slot${PACK_SLOT}.pid"
            rm -f "${OMNI_PID_FILE}"
            ;;
    esac
    return 0
}

slot_stop() {
    case "${CROSS_SYS}" in
        zonos2_accurate)
            stop_zonos2_server
            unset ZONOS2_SERVER_READY
            ;;
        zonos3-mini_*|zonos3-mini-notn_*)
            stop_zonos3_server
            unset R2_SERVER_READY
            ;;
        omni_*)
            if [ -s "${OMNI_PID_FILE}" ]; then
                . scripts/gen/serve_omni.sh
                read -r OMNI_PID _ < "${OMNI_PID_FILE}"
                stop_omni_server
                rm -f "${OMNI_PID_FILE}"
            fi
            ;;
    esac
    return 0
}
