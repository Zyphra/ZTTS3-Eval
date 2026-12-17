# slurm/slot_hooks/score.sh -- PACK_SLOT_HOOK for a scoring work queue
# (slurm/node_pack_job.sh PACK_QUEUE=1): one set of ASR servers per GPU, started once.
# The servers bind the slot's slurm/lib_slurm.sh ports and their *_BASE_URL is exported,
# so every unit's scripts/score/run_score.sh / score_*.py treats them as external
# servers (scripts/score/serve_asr.sh) instead of starting and stopping its own.
# omniASR / fluid-speech-pro join only when the unit list holds a language scored with them.

slot_start() {
    . slurm/lib_slurm.sh
    local port_base langs
    port_base=$(slurm_port_base "${PACK_SLOT}")
    export ASR_GPU="${PACK_SLOT}" WHISPER_GPU="${PACK_SLOT}" OMNIASR_GPU="${PACK_SLOT}" FLUID_GPU="${PACK_SLOT}"
    export ASR_PORT=$(slurm_role_port "${port_base}" asr) \
        WHISPER_PORT=$(slurm_role_port "${port_base}" whisper) \
        OMNIASR_PORT=$(slurm_role_port "${port_base}" omniasr) \
        FLUID_PORT=$(slurm_role_port "${port_base}" fluid)
    export SERVE_LOG_DIR="${PACK_REPO}/${PACK_LOG_DIR}/servers-slot${PACK_SLOT}"
    langs=$(awk -F '\t' 'NF >= 3 {print $3}' "${PACK_UNITS}" | sort -u | tr '\n' ' ')
    . scripts/score/serve_asr.sh
    make_room_for_omniasr ${langs}
    start_asr_server || return 1
    maybe_start_whisper || return 1
    maybe_start_omniasr ${langs} || return 1
    maybe_start_fluid ${langs} || return 1
}

slot_stop() {
    stop_asr_server
    stop_whisper_server
    stop_omniasr_server
    stop_fluid_server
    return 0
}
