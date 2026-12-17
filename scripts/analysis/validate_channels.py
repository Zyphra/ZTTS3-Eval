"""S6 channel validation (retired protocol v2.0 §B "S6", §D.4 row
"SNuC transcription vs. prompt through S6 at each loss level").

The §B bar: *human speech through each chain at 0% loss retains >= 95% word
accuracy under the routed ASR*. That is a validation of the CHAIN, not of a
system: if human recordings lose intelligibility crossing a chain that drops no
packets, the chain is broken (a resampling bug, a channel-count mistake, an
encoder misconfiguration) and every post-chain SUT number measured through it --
4.1's whole audio side -- is measuring the harness. It runs on human audio for
exactly that reason: human speech is the one input whose intelligibility we know
is not the finding.

Usage:
    python scripts/analysis/validate_channels.py --test-set clean_mini --lang en --n 40
    python scripts/analysis/validate_channels.py --wav-scp data/x/wav.scp --text data/x/text
    python scripts/analysis/validate_channels.py --asr openai/whisper-large-v3 --sweep

ASR. The core routes Whisper large-v3 / Qwen3-ASR per language (§A.4,
scripts/score/run_wer.py), served by vLLM. This driver defaults to a local transformers
`openai/whisper-small` so the validation runs without standing a server up, and
records the model it used in the report. `--asr` swaps the checkpoint; language
is forced, decoding is greedy, so a re-run is reproducible.

The run's own readability precondition is the un-chained `none` row: the 95% bar
asks what the CHAIN costs, so an ASR that cannot read the un-chained human
recordings at 95% cannot answer it, and every chain row comes back `unreadable`
rather than `fail` (§A.5: a gate whose precondition failed is never rendered as
pass or fail). That is a "re-run this on the routed ASR" finding, not an S6
defect -- and it is exactly why the bar is not simply asserted under whatever
transcriber is cheapest. A PASS under a weaker ASR is strictly conservative
evidence about the chain; an `unreadable` is no evidence at all.

Word accuracy = 100 - WER_CLIP, per-utterance, through utils/text_norm.py -- the
identical normalization S1 applies, so this number is on the same scale as every
WER in the repo. The gate is read by utils/gates.read_gate at theta=95,
direction=">=": the mean's bootstrap CI must sit entirely above 95, so a chain
that merely averages 95.2 with a wide interval is `unresolved`, not a pass. Each
row also prints its paired delta against the un-chained row, which is the chain's
own cost with the ASR's ceiling differenced out -- diagnostic, never gated.

`--sweep` adds the 4.1 loss grid x both PLC variants as INFORMATIONAL rows. Those
are not gated -- packet loss is supposed to cost accuracy, and the 95% bar is a
0%-loss statement -- but the curve is what 4.1's loss levels are read against, and
its seeds are the ones the floor items must reproduce.

Exit code is non-zero unless every gated chain passes, so a caller can treat this
as the §D.4 precondition it is.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import soundfile as sf
from tqdm import tqdm

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.channels import (CHAINS, LOSS_LEVELS, PLC_VARIANTS, ffmpeg_version,  # noqa: E402
                            seeds_manifest)
from utils.gates import (NOT_GATING, PASS, PASSING, UNRESOLVED,  # noqa: E402
                         leaf_status, read_gate)
from utils.scp import load_scp_items, load_text  # noqa: E402
from utils.text_norm import base_lang, process_one  # noqa: E402

#: The §B S6 bar, in word-accuracy points.
THETA = 95.0
#: S1's long-audio rule (§B S1): chunks <= 28 s, transcribed separately and
#: concatenated before scoring. Whisper's encoder is a hard 30 s window, so
#: without this a long item would be silently truncated to its first 30 s and the
#: missing words would be charged to the channel.
CHUNK_S = 28.0
SR_ASR = 16000


class WhisperASR:
    """Local transformers Whisper, language forced, greedy (§B S1 loop guard aside).

    Kept deliberately thin: the point of the flag is that the checkpoint is
    swappable, and every Whisper checkpoint shares this interface.
    """

    def __init__(self, model_id, device=None, lang="en"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = model_id
        self.lang = lang
        self.processor = WhisperProcessor.from_pretrained(model_id)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype).to(self.device).eval()

    def transcribe(self, wav_path):
        import torch
        x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        assert sr == SR_ASR, f"{wav_path}: expected {SR_ASR} Hz, got {sr}"
        step = int(CHUNK_S * sr)
        parts = []
        for i in range(0, max(len(x), 1), step):
            chunk = x[i:i + step]
            if chunk.size < int(0.1 * sr):      # sub-100 ms remainder: no words in it
                continue
            feats = self.processor(chunk, sampling_rate=sr,
                                   return_tensors="pt").input_features
            feats = feats.to(self.device, dtype=self.model.dtype)
            with torch.no_grad():
                ids = self.model.generate(feats, language=self.lang, task="transcribe",
                                          num_beams=1, do_sample=False)
            parts.append(self.processor.batch_decode(ids, skip_special_tokens=True)[0])
        return " ".join(p.strip() for p in parts).strip()


def render(chain, wav_in, wav_out, item_id, loss, plc):
    """One item through one chain; returns the chain's realization dict.

    `chain=None` is the un-chained reference leg. It still resamples to 16 kHz:
    the ASR's own input rate is not a channel, and scoring a 16 kHz chain output
    against an original at its native rate would fold resampling into every
    chain's delta.
    """
    if chain is None:
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error",
                        "-i", wav_in, "-ar", str(SR_ASR), "-ac", "1",
                        "-c:a", "pcm_s16le", wav_out], check=True)
        return {"chain": "none", "item_id": item_id, "sr_out": SR_ASR}
    kw = {"item_id": item_id}
    if chain == "telephony":
        kw |= {"loss": loss, "plc": plc}
    return CHAINS[chain](wav_in, wav_out, **kw)


def run_condition(asr, items, texts, base, chain, loss, plc, workdir, label):
    """Push every item through one (chain, loss, plc), transcribe, score.

    Returns (`{uttid: word accuracy}`, realization dicts). Uttid-keyed so a chain
    row can be paired item-by-item against the un-chained reference row.

    An item whose chain leg or transcription raises is dropped and reported as
    missing coverage rather than imputed: this is a harness validation, so a
    failure here is the harness's, and imputing it as maximum error would let a
    broken chain look merely inaccurate.
    """
    accs, reals = {}, []
    for uid, wav in tqdm(items, desc=label, leave=False):
        out = os.path.join(workdir, f"{uid}.{label}.wav")
        try:
            reals.append(render(chain, wav, out, uid, loss, plc))
            hyp = asr.transcribe(out)
        except Exception as e:                          # noqa: BLE001 - reported, not hidden
            print(f"[s6] {label} {uid}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        finally:
            if os.path.exists(out):
                os.remove(out)
        _, _, wer, *_ = process_one(hyp, texts[uid], base)
        accs[uid] = 100.0 * (1.0 - min(wer, 1.0))       # WER_CLIP, as word accuracy
    return accs, reals


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-set", default="clean_mini")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--wav-scp", default=None,
                    help="default data/<set>/<lang>/prompt_wav.scp (human recordings)")
    ap.add_argument("--text", default=None,
                    help="default data/<set>/<lang>/prompt_text (their transcripts)")
    ap.add_argument("--n", type=int, default=40,
                    help="first N scp rows; scp order, no sampling, so it is reproducible")
    ap.add_argument("--asr", default="openai/whisper-small",
                    help="validation ASR checkpoint; the core routes large-v3 / Qwen3-ASR")
    ap.add_argument("--device", default=None)
    ap.add_argument("--sweep", action="store_true",
                    help="add informational rows over the 4.1 loss grid x both PLC variants")
    ap.add_argument("--out", default=None,
                    help="report JSON; default results/s6_channel_validation_<set>_<lang>.json")
    args = ap.parse_args()

    base = base_lang(args.lang)
    d = os.path.join(REPO, "data", args.test_set, args.lang)
    scp = args.wav_scp or os.path.join(d, "prompt_wav.scp")
    txt = args.text or os.path.join(d, "prompt_text")
    items = load_scp_items(scp)[:args.n] if args.n else load_scp_items(scp)
    texts = load_text(txt)
    items = [(u, w) for u, w in items if u in texts]
    if not items:
        sys.exit(f"error: no items with transcripts in {scp} / {txt}")

    print(f"[s6] {len(items)} human items from {scp}")
    print(f"[s6] asr={args.asr} lang_force={base}  {ffmpeg_version()}")
    asr = WhisperASR(args.asr, args.device, lang=base)

    # `none` is the un-chained reference, and it runs FIRST because it is this
    # validation's own §D.4 precondition, not a decoration. The 95% bar asks what
    # the CHAIN costs; an ASR that cannot read the un-chained human recordings at
    # 95% cannot answer that question, and rendering the chain rows as `fail`
    # under it would blame the chain for the transcriber. So: the reference row
    # below theta makes every chain row `unreadable` (§A.5 -- a gate whose
    # precondition failed is never rendered as pass or fail), which is a "run this
    # on the routed ASR" finding, not an S6 defect. The reference row itself is
    # never gated: the §B bar is about the chains.
    conditions = [("none", None, 0.0, "zero_fill")]
    conditions += [(c, c, 0.0, "zero_fill") for c in ("telephony", "gsm")]
    if args.sweep:
        conditions += [(f"telephony_loss{int(l * 100):02d}_{p}", "telephony", l, p)
                       for l in LOSS_LEVELS if l > 0 for p in PLC_VARIANTS]

    rows, all_reals, ref_acc, readable, why = [], [], {}, True, ""
    for label, chain, loss, plc in conditions:
        with tempfile.TemporaryDirectory() as td:
            accs, reals = run_condition(asr, items, texts, base, chain, loss,
                                        plc, td, label)
        # The un-chained leg is a plain resample, not a channel: it carries no
        # realization and must not appear in `channel_seeds`.
        all_reals += [r for r in reals if r["chain"] != "none"]
        vals = [accs[u] for u, _ in items if u in accs]
        if chain is None:
            ref_acc = accs
            reading = read_gate(vals, theta=THETA, direction=">=",
                                note=f"un-chained reference, asr={args.asr}; "
                                     "precondition for the chain rows, not gated")
            readable = reading.outcome in PASSING
            if not readable:
                why = (f"un-chained human speech reads {reading.value:.2f} "
                       f"{list(reading.ci)} under {args.asr}, not >= {THETA:g}: "
                       "the chain bar is unreadable on this ASR")
                print(f"[s6] READABILITY: {why}", file=sys.stderr)
        else:
            reading = read_gate(vals, theta=THETA, direction=">=", readable=readable,
                                note=why or f"word accuracy through {label}, "
                                            f"asr={args.asr}")
        # Paired against the same item's un-chained accuracy: this is the chain's
        # own cost with the ASR's ceiling differenced out, which is what a failing
        # row has to be diagnosed with. Printed, never gated -- the protocol's bar
        # is absolute word accuracy.
        d = [accs[u] - ref_acc[u] for u in accs if u in ref_acc]
        rows.append({"row": label, "chain": chain or "none", "loss": loss,
                     "plc": plc if chain == "telephony" else None,
                     "gated": chain is not None,
                     "informational": chain is not None and loss > 0,
                     "n_scored": len(vals), "n_expected": len(items),
                     "reading": reading,
                     "gate": reading.as_dict(), "outcome": reading.outcome,
                     "word_acc": reading.value, "ci": list(reading.ci),
                     "d_vs_unchained": round(float(sum(d) / len(d)), 4) if d else 0.0})

    hdr = (f"\n{'row':<40}{'n':>5}{'word acc':>10}{'95% CI':>20}{'vs none':>9}"
           f"{'outcome':>12}   read")
    print(hdr + "\n" + "-" * (len(hdr) - 1))
    for r in rows:
        lo, hi = r["ci"]
        read = ("reference, not gated" if not r["gated"] else
                "informational (loss)" if r["informational"] else f"gate >= {THETA:g}")
        print(f"{r['row']:<40}{r['n_scored']:>5}{r['word_acc']:>10.2f}"
              f"{f'[{lo:.2f}, {hi:.2f}]':>20}{r['d_vs_unchained']:>+9.2f}"
              f"{r['outcome']:>12}   {read}")

    # Roll up with utils.gates.leaf_status, not a local rule: this probe is read
    # exactly like any other §A.5 leaf, so `unresolved` stays distinct from `fail`
    # (a chain straddling 95 needs more items, not a rebuilt chain) and an
    # all-unreadable set is `not_gating`.
    gated = [r for r in rows if r["gated"] and not r["informational"]]
    status = leaf_status([r["reading"] for r in gated])
    blocking = [r["row"] for r in gated if r["outcome"] not in PASSING]
    print(f"\nS6 validation: {status.upper()}"
          f"{'' if not blocking else ' -- ' + ', '.join(blocking)}"
          f"  (human speech, 0% loss, >= {THETA:g} word accuracy per chain)")
    if why:
        print(f"  readability: {why}")

    out = args.out or os.path.join(
        REPO, "results", f"s6_channel_validation_{args.test_set}_{args.lang}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"probe": "s6_channel_validation",
                   "protocol_row": "B/S6 validation; D.4 S6 row",
                   "test_set": args.test_set, "lang": args.lang, "base_lang": base,
                   "wav_scp": scp, "text": txt, "n_items": len(items),
                   "asr": args.asr, "asr_note": "core routes whisper-large-v3 / "
                                                "Qwen3-ASR per §A.4; this row states its own",
                   "theta": THETA,
                   "rows": [{k: v for k, v in r.items() if k != "reading"}
                            for r in rows],
                   "channel_seeds": seeds_manifest(all_reals),
                   "status": status,
                   "readability": {"precondition": "un-chained human word accuracy "
                                                   f">= {THETA:g} under this ASR",
                                   "held": readable, "note": why},
                   "blocking_rows": blocking},
                  fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"-> {out}")
    if status != PASS:
        sys.exit(f"error: S6 validation is {status} on {', '.join(blocking)} -- "
                 + ("re-run on the routed ASR; the 95% bar cannot be read under "
                    "this one" if status == NOT_GATING else
                    "widen the item set; the bar is straddled, not missed"
                    if status == UNRESOLVED else
                    "every post-chain 4.1 number through this build is invalid"))


if __name__ == "__main__":
    main()
