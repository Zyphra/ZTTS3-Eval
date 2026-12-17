#!/usr/bin/env bash
# scripts/gen/run_system.sh -- generate one (system, set, language) with that
# system's own generator. The one place a system name maps onto an invocation:
# slurm/set_generate_job.sh (the condition cross) and
# scripts/gen/generate_longform_harness.py (its unit sets) both call it.
#
#   bash scripts/gen/run_system.sh --sys zonos2_accurate --task nsw_clean --test-set de \
#       --out-root results/zonos2_accurate --gpu 0 --port 1919 --seed 0
#
# Writes <out-root>/<task>/<test-set>/wavs/. Options (utils/parse_options.sh):
#   --sys         system name (assets/roster.json, any omni_<key>, csmturns*_, sesame*)  (required)
#   --task        set name, data/<task>/<test-set>                                       (required)
#   --test-set    language                                                               (required)
#   --out-root    results root of this system and draw                                   (required)
#   --gpu         GPU index                                                  (default 0)
#   --port        TTS server port; the server also binds port+1              (default 1919)
#   --seed        sampling seed; draw k uses seed k-1                        (default 0)
#   --max-tokens  per-request frame cap for zonos3* systems; '' = generator default
#   --overwrite   regenerate existing wavs                                   (default false)
#
# Seeds: zonos2*, zonos3* and omnivoice take it; omni_* ignore it (an unseeded server
# call is an independent draw); kokoro is deterministic and refuses seed != 0 (exit 5).
set -o pipefail  # no -u: the sourced server helpers read unset variables

. utils/lib_common.sh || { echo "error: run this from the repo root" 1>&2; exit 1; }

sys=
task=
test_set=
out_root=
gpu=0
port=1919
seed=0
max_tokens=
overwrite=false

help_message="usage: bash scripts/gen/run_system.sh --sys S --task SET --test-set LANG --out-root DIR [--gpu N] [--port P] [--seed K] [--max-tokens N] [--overwrite true]"
. utils/parse_options.sh || exit 1
[ -n "${sys}" ] && [ -n "${task}" ] && [ -n "${test_set}" ] && [ -n "${out_root}" ] \
    || { echo "${help_message}" >&2; exit 1; }

ow=()
[ "${overwrite}" = true ] && ow=(--overwrite true)

case "${sys}" in
    zonos2_accurate|zonos2_notn)
        # Self-managed Mini-SGLang server: one per slot, own GPU and port (the
        # scheduler also binds an IPC socket on port+1, the slot's tts_aux port).
        # zonos2_accurate: the request leaves accurate_mode to the server default, which is
        # on (scripts/gen/generate_zonos2.py); the family sets filed under `zonos2` until
        # 2026-12-07 and the main rows that send accurate_mode=true are this one system.
        # zonos2_notn: the server's text normalization off (on by default):
        # the model reads the raw written text, like a system without a TN
        # front end.
        # A caller that already serves zonos2 on this GPU (slurm/slot_hooks/generate.sh,
        # slurm/cross_dev_job.sh) sets ZONOS2_SERVER_READY=1 and ZONOS2_BASE_URL.
        tn=() srv=()
        [ "${sys}" = zonos2_notn ] && tn=(--text-norm false)
        [ "${ZONOS2_SERVER_READY:-0}" = 1 ] && srv=(--server "${ZONOS2_BASE_URL}")
        bash scripts/gen/run_zonos2.sh --task "${task}" --test-set "${test_set}" \
            --gpu "${gpu}" --port "${port}" --out-root "${out_root}" "${srv[@]}" \
            --workers "${ZONOS2_WORKERS:-4}" --gen-args "--seed ${seed}" "${tn[@]}" "${ow[@]}"
        rc=$?
        ;;
    kokoro)
        # Preset-voice baseline: in-process, no server. It ignores the prompt
        # wav, so it is not graded on the clone families (utils/roster.py
        # supports) -- an intelligibility/naturalness reference.
        if [ "${seed}" != 0 ]; then
            echo "kokoro is deterministic; only draw 1 exists" >&2; exit 5
        fi
        CUDA_VISIBLE_DEVICES="${gpu}" bash scripts/gen/run_kokoro.sh \
            --task "${task}" --test-set "${test_set}" --device cuda \
            --out-root "${out_root}" "${ow[@]}"
        rc=$?
        ;;
    omnivoice)
        # Native upstream OmniVoice (the `omnivoice` package in its own venv,
        # scripts/gen/run_omnivoice.sh), in-process, no server: prompt wav + transcript,
        # upstream defaults. Not the vLLM-Omni port, which is `omni_omnivoice-reftext`.
        # The main sets (clean, in-the-wild) were generated unseeded; a family draw is
        # seeded like every other seedable system (draw k = seed k-1).
        CUDA_VISIBLE_DEVICES="${gpu}" bash scripts/gen/run_omnivoice.sh \
            --task "${task}" --test-set "${test_set}" --seed "${seed}" \
            --out-root "${out_root}" "${ow[@]}"
        rc=$?
        ;;
    zonos3|zonos3_notn)
        # ZONOS3 Mini release LM, in-process (scripts/gen/generate_zonos3_inproc.py, its
        # own interpreter via $ZONOS3_ENV), one request per item with
        # the release eval policy; no server, so nothing to stride.
        # zonos3_notn: the runtime's text normalization off.
        extra=(--seed "${seed}")
        [ -n "${max_tokens}" ] && extra+=(--max-tokens "${max_tokens}")
        [ "${sys}" = zonos3_notn ] && extra+=(--text-norm false)
        bash scripts/gen/run_zonos3_inproc.sh --task "${task}" --test-set "${test_set}" \
            --gpu "${gpu}" --out-root "${out_root}" "${extra[@]}" "${ow[@]}"
        rc=$?
        ;;
    zonos3-mini_*|zonos3-mini-notn_*)
        # ZONOS3 Mini = the round-2 GRPO checkpoint (ZONOS3 Mini release checkpoint) on its pinned minisgl server
        # (scripts/gen/serve_zonos3.sh) and client (scripts/gen/generate_zonos3.py),
        # as ZTTS2-Eval-release evaluates it. The suffix is the speaker mode;
        # `-notn_` sends the text raw with the server's normalizer off. A packed
        # worker's slot hook (slurm/slot_hooks/generate.sh) starts one server per
        # GPU and sets R2_SERVER_READY=1; otherwise this unit serves itself.
        mode="${sys##*_}"
        tn=()
        case "${sys}" in *-notn_*) tn=(--no-text-norm) ;; esac
        # lengthsweep_* grows the text up to ~2,700 characters: the generator default of
        # 1350 frames (90 s) would cut the long passages, so they get 3000, and the 2-8 min
        # windows of lengthsweep_hard_* 12000 (800 s), the caps scripts/gen/zonos3_ctl.py
        # max_tokens_for() gives the same sets.
        case "${task}" in
            lengthsweep_hard_*) [ -n "${max_tokens}" ] || max_tokens=12000 ;;
            lengthsweep_*) [ -n "${max_tokens}" ] || max_tokens=3000 ;;
        esac
        [ -n "${ZONOS3_ENV:-}" ] && . "${ZONOS3_ENV}"
        if [ "${R2_SERVER_READY:-0}" != 1 ]; then
            export ZONOS3_GPU="${gpu}" ZONOS3_PORT="${port}" ZONOS3_MAX_RUNNING=64 \
                SERVE_LOG_DIR="${SERVE_LOG_DIR:-${PWD}/logs/slurm/servers/zonos3-${sys}-${task//\//_}-${test_set}-$$}"
            . scripts/gen/serve_zonos3.sh
            start_zonos3_server || exit 4
            trap stop_zonos3_server EXIT
        fi
        extra=(--seed "${seed}")
        [ -n "${max_tokens}" ] && extra+=(--max-tokens "${max_tokens}")
        [ "${overwrite}" = true ] && extra+=(--overwrite)
        .venv/bin/python scripts/gen/generate_zonos3.py --server "${ZONOS3_BASE_URL}" \
            --data-dir "data/${task}/${test_set}" --out-dir "${out_root}/${task}/${test_set}" \
            --speaker-mode "${mode}" --workers 64 "${tn[@]}" "${extra[@]}"
        rc=$?
        ;;
    omni_*)
        # A vLLM-Omni system (scripts/gen/omni_models.sh key after `omni_`), with
        # the registry's published clone policy (qwen3: x-vector only, voxcpm2:
        # no reference transcript). A server already serving the model on the
        # port is reused (OMNI_KEEP_SERVER). Unseeded: every call is a draw.
        bash scripts/gen/run_omni.sh --model "${sys#omni_}" --task "${task}" \
            --test-set "${test_set}" --gpu "${gpu}" --port "${port}" \
            --out-root "${out_root}" --workers "${OMNI_WORKERS:-4}" "${ow[@]}"
        rc=$?
        ;;
    csmturns_*|csmturnsnoctx_*|csmturnsmismatch_*)
        # ZONOS3 Mini conversation fine-tune (CSM turns) on its own Mini-SGLang
        # tree (scripts/gen/serve_csm_turns.sh); checkpoint dir csm-turns-<suffix>.
        # csmturnsnoctx_ = the same checkpoint with the dialogue context dropped;
        # csmturnsmismatch_ = with the control context (same speakers, another
        # conversation).
        case "${sys}" in
            csmturnsnoctx_*)    key="${sys#csmturnsnoctx_}";    ctx=none ;;
            csmturnsmismatch_*) key="${sys#csmturnsmismatch_}"; ctx=mismatched ;;
            *)                  key="${sys#csmturns_}";         ctx=real ;;
        esac
        bash scripts/gen/run_csm_turns.sh --checkpoint "${key}" --task "${task}" \
            --test-set "${test_set}" --gpu "${gpu}" --port "${port}" \
            --out-root "${out_root}" --context "${ctx}" \
            --workers "${CSMT_WORKERS:-4}"
        rc=$?
        ;;
    sesame_csm1b|sesamenoctx_csm1b|sesamemismatch_csm1b)
        # Sesame CSM-1B, in-process (transformers), no server. The target
        # speaker's prompt clip is an earlier turn of that speaker;
        # sesamenoctx_csm1b drops the dialogue context, sesamemismatch_csm1b
        # replaces it with the control context.
        case "${sys}" in
            sesamenoctx_csm1b)    ctx=none ;;
            sesamemismatch_csm1b) ctx=mismatched ;;
            *)                    ctx=real ;;
        esac
        bash scripts/gen/run_sesame.sh --task "${task}" --test-set "${test_set}" \
            --gpu "${gpu}" --out-root "${out_root}" --context "${ctx}"
        rc=$?
        ;;
    *)
        echo "unknown system '${sys}'" >&2; exit 4 ;;
esac
exit "${rc}"
