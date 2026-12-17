#!/usr/bin/env bash
# slurm/set_score_job.sh -- score one decode directory of the condition cross.
# One unit per GPU; pack whole nodes with slurm/node_pack_job.sh.
#
#   PACK_REPO   repo root                                        (default $PWD)
#   PACK_UNITS  unit TSV: decode_dir, set, lang, metrics         (required)
#   PACK_SLOT   GPU index / slot when packed                     (default 0)
#
# `decode_dir` is the results root holding <lang>/wavs, `results/<sys>/<set>`.
# `set` names the *data* set that supplies the reference text and prompts.
#
# `metrics` is a `+`-joined list of what to run (`both` = `core+entity`):
#   core    WER + speaker similarity + SOTA-MOS (scripts/score/run_score.sh)
#   wer     the ASR pass alone (run_score.sh with SCORE_KINDS=wer): the transcript a
#           reading family is graded from, or its WER grade
#   long    the same three for multi-minute items, but WER from the chunked
#           long-audio scorer (scripts/score/score_longform_wer.py). The core path's
#           resume gate re-runs whole-file WER whenever similarity is missing,
#           which would overwrite the chunked result, so long mode calls the
#           similarity and MOS scorers directly behind the same gates.
#   longwer `long`'s chunked WER alone
#   entity  entity match rate (scripts/score/score_entity_match.py)
#   xrec    speaker similarity against another recording of the prompt speaker
#           (spk_ref_wav.scp, vbsent) -> spk_simi_scores.xrec.txt
#           (scripts/score/score_cleanref_sim.sh)
#   norm    span accuracy of the non-standard words (scripts/score/score_norm.py), from
#           the transcripts `core` just wrote; for en also the spoken-form channel
#           (norm_eval.spoken.json) from a Parakeet-CTC server (scripts/score/serve_parakeet.py)
#           this unit starts on the slot's parakeet port (slurm/lib_slurm.sh; SPOKEN_PORT
#           overrides; a free port when that one is held) on SCORE_GPU, polled up to
#           600 s, stopped on exit
#   nsw     value accuracy of the numbers/written-forms family (scripts/score/score_nsw.py);
#           en first runs both norm channels, whose norm_eval.json it grades
#   emotion emotion2vec+ match, CV3-Eval's rule (scripts/score/score_emotion.py,
#           run in EMO_PY, default ~/.venvs/emotion2vec/bin/python)
#   nvmos   NVMOS quality of the tagged NV (scripts/score/score_nvmos.py, run in NVMOS_PY,
#           default ~/.venvs/nvmos/bin/python)
#   gop     pronunciation grade for homograph_* (scripts/score/score_gop.py: exemplar-centroid
#           sense decision with a CTC forced-choice fallback, docs/pronunciation_gop.md)
#   joyo    the Joyo Kanji Yomi Benchmark's toolkit on joyo_* (scripts/score/score_joyo.py: kana-whisper
#           Kana-CER of the target kanji's reading, Sent-Kana-CER, whisper CER; venv JOYO_PY,
#           default ~/.venvs/joyo/bin/python)
#   irregular    forced choice between the canonical and a rule-regularized reading of English
#                exception words (scripts/score/score_irregular.py, PhoneticXeus CTC + GOP-SF-PC)
#   namepron     the same forced choice on one token of each name of names_* that has an authored, Kokoro-checked
#                reading (the item's `pron` contract; --out-name namepron --contract pron)
#   pseudoword   span-PER (pass), pn_maxlogit / logit_margin (reported) of regular controls vs unseen nonce words
#                (scripts/score/score_pseudoword.py, PhoneticXeus CTC)
#   phoneseq     span-PER (pass), pn_maxlogit / logit_margin (reported) of common / mid / rare consonant clusters
#                (scripts/score/score_phoneseq.py, PhoneticXeus CTC)
#   repetition   heard vs target count of a repeated unit, from the transcript `wer` just
#                wrote (scripts/score/score_repetition.py; CPU)
#   lengthsweep  WER_CLIP, failure rate, onset/tail error and MECT-B2 drift per duration
#                bucket, from the transcript `wer` just wrote (scripts/score/score_lengthsweep.py)
#   punctprosody paired Praat contrasts of punctuation minimal pairs: terminal F0 slope,
#                boundary pause, pitch range (scripts/score/score_punctprosody.py; CPU)
#   stylechan    whisper / shout acoustic markers, or voicing stability under room / tel,
#                against the same system's stylechan_clean output (scripts/score/score_stylechan.py; CPU)
#   stream       intact reading, join silences, pauses per minute and duration against the unstreamed twin of
#                passages fed in chunks (scripts/score/score_stream.py)
#   duet         per-turn speaker attribution against the two references, plus intact reading, of two-speaker
#                dialogues (scripts/score/score_duet.py)
#   instruct     the instructed delivery (rate, whisper / loud, pitch, emotion) against the same voice's neutral
#                take (scripts/score/score_instruct.py)
#   pauses       requested pause lengths at the marked words, no unrequested pauses (scripts/score/score_pauses.py)
# Degraded-reference sets also get similarity against the clean original when
# the set carries ref_wav.scp.
# -u is deliberately omitted, exactly as scripts/score/run_score.sh omits it: the
# sourced helpers (serve_asr.sh, parse_options.sh) probe optionally-unset
# environment variables, and under `set -u` sourcing them aborts the unit after
# the core metrics have already been written.
set -o pipefail
repo="${PACK_REPO:-$PWD}"
units="${PACK_UNITS:?PACK_UNITS is required}"
task="${SLURM_ARRAY_TASK_ID:-0}"
slot="${PACK_SLOT:-0}"
cd "${repo}" || exit 1
. slurm/lib_slurm.sh

line="$(sed -n "$((task + 1))p" "${units}")"
[ -n "${line}" ] || { echo "no unit at index ${task} in ${units}" >&2; exit 2; }
IFS=$'\t' read -r decode_dir set lang metrics <<<"${line}"
metrics="${metrics:-core}"
[ "${metrics}" = "both" ] && metrics="core+entity"
want() { case "+${metrics}+" in *"+$1+"*) return 0 ;; esac; return 1; }
[ -d "${decode_dir}/${lang}/wavs" ] || {
    echo "no generated audio at ${decode_dir}/${lang}/wavs" >&2; exit 3; }

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# One set of ASR servers and one scorer per slot: own GPU, own ports (the slot's
# slurm/lib_slurm.sh window), own logs. Under the work queue the slot hook
# (slurm/slot_hooks/score.sh) has already started them and exported their
# *_BASE_URL, which serve_asr.sh treats as external servers: started once per slot.
port_base=$(slurm_port_base "${slot}")
export ASR_GPU="${slot}" WHISPER_GPU="${slot}" OMNIASR_GPU="${slot}" FLUID_GPU="${slot}" SCORE_GPU="${slot}"
export ASR_PORT=$(slurm_role_port "${port_base}" asr) WHISPER_PORT=$(slurm_role_port "${port_base}" whisper)
export OMNIASR_PORT=$(slurm_role_port "${port_base}" omniasr) FLUID_PORT=$(slurm_role_port "${port_base}" fluid)
export SERVE_LOG_DIR="${SERVE_LOG_DIR:-$(slurm_server_log_dir "set-score-${SLURM_JOB_ID:-local}-s${slot}")}"
export CUDA_MPS_PIPE_DIRECTORY="$(slurm_mps_dir "${SLURM_JOB_ID:-local}-${slot}")"

echo "=== score decode=${decode_dir} set=${set} lang=${lang} metrics=${metrics} slot=${slot} node=$(hostname) ==="
rc=0

dd="data/${set}/${lang}" sd="${decode_dir}/${lang}"

cleanref() {
    # Similarity against the clean original, not the degraded prompt the
    # model heard: separates "cloned the voice" from "cloned the channel".
    [ -f "${dd}/ref_wav.scp" ] || return 0
    bash scripts/score/score_cleanref_sim.sh --data "${dd}" --decode "${sd}" \
        --ref-scp "${dd}/ref_wav.scp" --out spk_simi_scores.cleanref.txt || rc=$?
}

# Servers this unit started, stopped on exit. The ASR helper is sourced on first
# need; the Parakeet server runs only when this unit started it.
cleanup() {
    if declare -F stop_asr_server >/dev/null; then
        stop_asr_server; stop_whisper_server; stop_omniasr_server; stop_fluid_server
    fi
    stop_spoken
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

asr_up=0
asr() {   # the unit's ASR servers (routed per language), started on first need
    [ "${asr_up}" = 1 ] && return 0
    . scripts/score/serve_asr.sh
    make_room_for_omniasr "${lang}"
    start_asr_server || exit 5
    maybe_start_whisper || exit 5
    maybe_start_omniasr "${lang}" || exit 5
    maybe_start_fluid "${lang}" || exit 5
    asr_up=1
}

# The spoken-form scorer of the norm grade (scripts/score/serve_parakeet.py, Parakeet-CTC),
# on the slot's parakeet port (slurm/lib_slurm.sh) and the scoring GPU. A healthy
# Parakeet already there is reused and left running; when the port is held by anything
# else the OS picks a free port instead, so the scorer can never send its audio to a
# server of another kind. Under parallel runners of one slot (slurm/node_pack_job.sh
# PACK_WORKERS > 1 sets PACK_RUNNER) two units would race for the slot's port, so each
# starts its own on a free port and stops it on exit.
spoken_up=0 spoken_pid="" spoken_url=""
_is_parakeet() { curl -sf -m 5 "$1/health" 2>/dev/null | grep -qi parakeet; }
_port_free() {
    .venv/bin/python -c 'import socket, sys
s = socket.socket()
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)' "$1"
}
_free_port() {
    .venv/bin/python -c 'import socket
s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
}
spoken() {
    [ "${spoken_up}" = 1 ] && return 0
    local port="${SPOKEN_PORT:-$(slurm_role_port "${port_base}" parakeet)}" waited=0
    local log="${SERVE_LOG_DIR}/parakeet${PACK_RUNNER:+-r${PACK_RUNNER}}.log"
    if [ -n "${PACK_RUNNER:-}" ] && [ -z "${SPOKEN_PORT:-}" ]; then
        port="$(_free_port)"
    elif _is_parakeet "http://127.0.0.1:${port}"; then
        echo "[spoken] reusing healthy Parakeet at 127.0.0.1:${port}"
        spoken_url="http://127.0.0.1:${port}" spoken_up=1
        return 0
    elif ! _port_free "${port}"; then
        port="$(_free_port)"
    fi
    echo "[spoken] starting Parakeet on 127.0.0.1:${port} (GPU ${SCORE_GPU}, log ${log})"
    CUDA_VISIBLE_DEVICES="${SCORE_GPU}" .venv/bin/python scripts/score/serve_parakeet.py \
        --port "${port}" > "${log}" 2>&1 &
    spoken_pid=$!
    until _is_parakeet "http://127.0.0.1:${port}"; do
        if ! kill -0 "${spoken_pid}" 2>/dev/null || [ "${waited}" -ge 600 ]; then
            echo "[spoken] Parakeet did not come up in ${waited}s; see ${log}" >&2
            stop_spoken
            return 1
        fi
        sleep 5; waited=$(( waited + 5 ))
    done
    echo "[spoken] Parakeet ready after ~${waited}s (pid ${spoken_pid})"
    spoken_url="http://127.0.0.1:${port}" spoken_up=1
}
stop_spoken() {
    [ -n "${spoken_pid}" ] || return 0
    kill "${spoken_pid}" 2>/dev/null && wait "${spoken_pid}" 2>/dev/null
    spoken_pid="" spoken_up=0
}

if want core; then
    bash scripts/score/run_score.sh --decode-dir "${decode_dir}" --task "${set}" \
        --test-set "${lang}" || rc=$?
    cleanref
elif want wer; then
    SCORE_KINDS=wer bash scripts/score/run_score.sh --decode-dir "${decode_dir}" --task "${set}" \
        --test-set "${lang}" || rc=$?
fi

if want xrec; then
    # Similarity against another recording of the prompt speaker (vbsent): the
    # identity score that neither the prompt's channel nor its words can carry.
    if [ -f "${dd}/spk_ref_wav.scp" ]; then
        bash scripts/score/score_cleanref_sim.sh --data "${dd}" --decode "${sd}" \
            --ref-scp "${dd}/spk_ref_wav.scp" --out spk_simi_scores.xrec.txt || rc=$?
    else
        echo "[xrec] ${dd} has no spk_ref_wav.scp; nothing to score" >&2
    fi
fi

long_ok() {  # <what> <file>: 0 iff the long-form leaf's file of <what> is usable
    .venv/bin/python - "$1" "$2" "${lang}" <<'PYEOF'
import sys
from utils.benchmark import file_problems, wer_footer
what, path, lang = sys.argv[1:]
if what == "wer":   # chunked WER: a real footer; the ASR stamps are run_wer.py's
    w = wer_footer(path)
    sys.exit(0 if w is not None and w[0] == w[0] else 1)
sys.exit(1 if file_problems(what, path, lang) else 0)
PYEOF
}

if want long || want longwer; then
    PY=.venv/bin/python
    . scripts/score/lib_infer_scoring.sh
    # The segments file marks a chunked result; a plain .wer without it came
    # from whole-file ASR and is not trusted for multi-minute audio.
    if long_ok wer "${sd}/wav_res_ref_text.wer" && [ -s "${sd}/wav_res_ref_text.segments.jsonl" ]; then
        echo "[skip] ${sd} chunked WER present"
    else
        asr
        "${PY}" scripts/score/score_longform_wer.py --data "${dd}" --decode "${sd}" || rc=$?
    fi
    _build_wav_scp "${sd}" "${dd}" || rc=1
fi

if want long; then
    # Similarity (as-heard and clean-ref) and SOTA-MOS per segment -- the WER
    # scorer's silence cuts -- averaged per item. Whole multi-minute files are
    # beyond the utterance-level scorers (the previous speaker embedder asked for 16-22 GB per file,
    # the MOS model is trained on sentence-length clips), and a sentence-scale score is what they mean.
    need=0
    long_ok spk "${sd}/spk_simi_scores.txt" || need=1
    long_ok mos "${sd}/sota_mos_ci.txt" || need=1
    if [ -f "${dd}/ref_wav.scp" ] && ! long_ok spk "${sd}/spk_simi_scores.cleanref.txt"; then need=1; fi
    if [ "${need}" = 1 ]; then
        CUDA_VISIBLE_DEVICES="${SCORE_GPU}" "${PY}" scripts/score/score_longform_segments.py \
            --data "${dd}" --decode "${sd}" || rc=$?
    else
        echo "[skip] ${sd} segment similarity and MOS present"
    fi
fi

if want entity; then
    # Graded from the WER pass's transcripts when they serve (score_entity_match.py
    # --no-asr exits 75 when they do not): no second ASR server, whose start right
    # after the core step's has failed on the port the stopped one still held.
    erc=0
    .venv/bin/python scripts/score/score_entity_match.py --data "${dd}" --decode "${sd}" --no-asr || erc=$?
    if [ "${erc}" = 75 ]; then
        asr
        .venv/bin/python scripts/score/score_entity_match.py --data "${dd}" --decode "${sd}" || rc=$?
    elif [ "${erc}" != 0 ]; then
        rc="${erc}"
    fi
fi

norm_written() {   # span accuracy from the WER pass's transcript (norm_eval.json)
    .venv/bin/python scripts/score/score_norm.py --data "${dd}" --decode "${sd}" || rc=$?
}

norm_spoken() {    # the same grade on Parakeet's spoken-form transcript (en only)
    [ "${lang}" = en ] || return 0
    spoken || { rc=5; return 0; }
    SPOKEN_ASR_BASE_URL="${spoken_url}/v1" .venv/bin/python scripts/score/score_norm.py \
        --asr spoken --transcribe --data "${dd}" --decode "${sd}" || rc=$?
}

if want norm; then
    norm_written
    norm_spoken
fi

if want nsw; then
    # en: score_nsw.py grades the spoken-form transcript (norm_spoken) with
    # utils/nsw_value.py's strict number grammar, `characters` and items without
    # one the written-form norm_eval.json; the other languages the WER pass's
    # transcript with utils/nsw_value.py.
    if [ "${lang}" = en ]; then
        norm_written
        norm_spoken
    fi
    .venv/bin/python scripts/score/score_nsw.py --data "${dd}" --decode "${sd}" || rc=$?
fi

if want emotion; then
    EMO_PY="${EMO_PY:-${HOME}/.venvs/emotion2vec/bin/python}"
    CUDA_VISIBLE_DEVICES="${slot}" "${EMO_PY}" scripts/score/score_emotion.py \
        --data "${dd}" --decode "${sd}" || rc=$?
fi

if want nvmos; then
    NVMOS_PY="${NVMOS_PY:-${HOME}/.venvs/nvmos/bin/python}"
    CUDA_VISIBLE_DEVICES="${slot}" "${NVMOS_PY}" scripts/score/score_nvmos.py \
        --data "${dd}" --decode "${sd}" || rc=$?
fi

if want gop; then
    CUDA_VISIBLE_DEVICES="${slot}" .venv/bin/python scripts/score/score_gop.py --data "${dd}" --decode "${sd}" || rc=$?
fi

if want joyo; then
    CUDA_VISIBLE_DEVICES="${slot}" .venv/bin/python scripts/score/score_joyo.py --data "${dd}" --decode "${sd}" || rc=$?
fi

if want irregular; then
    CUDA_VISIBLE_DEVICES="${slot}" .venv/bin/python scripts/score/score_irregular.py --data "${dd}" --decode "${sd}" || rc=$?
fi

if want namepron; then
    CUDA_VISIBLE_DEVICES="${slot}" .venv/bin/python scripts/score/score_irregular.py --data "${dd}" --decode "${sd}" \
        --out-name namepron --contract pron || rc=$?
fi

if want pseudoword; then
    CUDA_VISIBLE_DEVICES="${slot}" .venv/bin/python scripts/score/score_pseudoword.py --data "${dd}" --decode "${sd}" || rc=$?
fi

if want phoneseq; then
    CUDA_VISIBLE_DEVICES="${slot}" .venv/bin/python scripts/score/score_phoneseq.py --data "${dd}" --decode "${sd}" || rc=$?
fi

if want repetition; then
    .venv/bin/python scripts/score/score_repetition.py --data "${dd}" --decode "${sd}" || rc=$?
fi

if want lengthsweep; then
    CUDA_VISIBLE_DEVICES="${slot}" .venv/bin/python scripts/score/score_lengthsweep.py --data "${dd}" --decode "${sd}" || rc=$?
fi

if want punctprosody; then
    .venv/bin/python scripts/score/score_punctprosody.py --data "${dd}" --decode "${sd}" || rc=$?
fi

if want stylechan; then
    .venv/bin/python scripts/score/score_stylechan.py --data "${dd}" --decode "${sd}" || rc=$?
fi

for m in stream duet instruct pauses; do
    if want "${m}"; then
        CUDA_VISIBLE_DEVICES="${slot}" .venv/bin/python "scripts/score/score_${m}.py" --data "${dd}" --decode "${sd}" \
            --device cuda || rc=$?
    fi
done

echo "=== score decode=${decode_dir} set=${set} lang=${lang} rc=${rc} ==="
exit "${rc}"
