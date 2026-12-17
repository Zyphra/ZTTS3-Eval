#!/usr/bin/env python3
"""Style-following & channel-robustness scorer for `stylechan_{whisper,shout,room,tel}`.

    .venv/bin/python scripts/score/score_stylechan.py \\
        --data data/stylechan_whisper/en --decode results/<sys>/stylechan_whisper/en \\
        [--neutral-decode results/<sys>/stylechan_clean/en] [--overwrite]
    .venv/bin/python scripts/score/score_stylechan.py --validate-human

Measures paired acoustic style transfer relative to each speaker's neutral output, the same
system's `stylechan_clean` leaf beside `--decode` (or validates directly on paired EARS human
recordings via `--validate-human`, written to `--out-ceiling`):
  - **Whisper acoustic markers**: voiced frame fraction (`voiced_frac`, lower in whisper) and
    mean voicing confidence (`voicing`, lower in whisper), both over the frames within 35 dB
    of the loudest, from the SwiftF0 tracks of `utils/pitch_track.py`.
  - **Shout acoustic markers**: ITU-R BS.1770 integrated loudness (`lufs`, higher in shout via
    `pyloudnorm`), median F0 (`f0_med_hz`, higher under vocal effort), and high-frequency
    spectral emphasis (`hf_tilt_db`: energy 1–4 kHz minus 0.1–1 kHz, higher in shout).
  - **Channel robustness (`room`, `tel`)**: the voiced fraction stays close to the neutral output's
    (no collapse into whisper); speaker similarity to the clean prompt (`ref_wav.scp`) and
    WER come from the core metrics.
An item whose neutral wav is missing is graded against fixed typical-neutral values. Without
the neutral leaf's wavs the leaf is not ready: exit 75. `stylechan_clean` itself is the
control and is not graded here.

Writes, next to the wavs:

  stylechan.txt    <uttid> <ok> <cond> <metric>=<delta> vf= vc= lufs= tilt=   per scored item
                   avg <pass rate>, #N_SCORED, #N_EXPECTED, #METRIC
  stylechan.jsonl  per-item evidence (features of the item and of its neutral output)

A leaf whose stylechan.txt is newer than its own and its neutral leaf's wavs is skipped
unless --overwrite.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.atomic import write_json_atomic, write_text_atomic  # noqa: E402
from utils.per_uid import parse_scp  # noqa: E402
from utils.pitch_track import tracks  # noqa: E402

OUT_NAME = "stylechan.txt"
JSONL_NAME = "stylechan.jsonl"
NOT_READY = 75
SR = 16000
#: Human separation of the EARS prompts (`--validate-human`), read by
#: scripts/results_doc/build_families.py.
CEILING = os.path.join(REPO, "scripts", "results_doc", "_cache", "stylechan_human_ceiling.json")
#: Pitch-track worker processes.
WORKERS = min(32, os.cpu_count() or 1)
#: Pitch frames this far below the loudest frame are not active speech.
ACTIVE_DB = -35.0
#: Thresholds on the measures that come from the pitch tracker, from `--validate-human`
#: (Youden points recorded under `youden` in CEILING, rounded to two decimals). Whisper: drop
#: of the voiced fraction (0.0620) and of the mean voicing confidence (0.0834) from the neutral
#: output, human whisper pairs against the same speakers' shout, room and tel pairs. Room /
#: tel: the largest voiced fraction change that still holds (0.1401), room and tel pairs
#: against whisper pairs. Shout keeps its 2.5 st F0 rise: its Youden point (`shout_f0_rise_st`,
#: about 1 st) only measures channel processing, since the room and tel prompts are copies
#: of the clean recording and a whisper has no F0, so the validation holds no second neutral
#: recording to show how far one speaker's F0 drifts on its own. The loudness and tilt
#: thresholds do not depend on the tracker.
WHISPER_VOICED_DROP = 0.06
WHISPER_VOICING_DROP = 0.08
SHOUT_F0_RISE_ST = 2.5
CHANNEL_VOICED_DIFF = 0.14
#: Neutral features of an item whose neutral wav is missing: typical neutral speech (voiced_frac,
#: voicing: the human `clean` medians of `--validate-human`).
TYPICAL_NEUTRAL = {"voiced_frac": 0.51, "voicing": 0.47, "lufs": -23.0, "f0_med_hz": 160.0,
                   "hf_tilt_db": -12.0}


def _load_16k(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    w = np.ascontiguousarray(data.mean(axis=1))
    if sr != SR:
        g = math.gcd(SR, sr)
        w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    return w


def extract_style_acoustics_batch(wav_paths: list[Path]) -> list[dict | None]:
    """voiced_frac, voicing, lufs, f0_med_hz and hf_tilt_db (1–4 kHz vs 0.1–1 kHz) per wav.

    In input order; None for a missing wav or one shorter than 0.5 s. Voicing and F0 come from
    the SwiftF0 tracks (`utils.pitch_track.tracks`) of the whole wav: whispered speech defeats
    the VAD edge trim, and the frames within 35 dB of the loudest are the active speech.
    """
    import pyloudnorm as pyln

    present = [p for p in wav_paths if p.is_file()]
    by_path = dict(zip(present, tracks([str(p) for p in present], WORKERS, trim=False)))
    out: list[dict | None] = []
    for wav_path in wav_paths:
        trk = by_path.get(wav_path)
        if trk is None:
            out.append(None)
            continue
        w = _load_16k(wav_path)

        # Integrated loudness (LUFS)
        lufs = None
        try:
            meter = pyln.Meter(SR)
            # pyloudnorm requires >= 0.4s
            lv = float(meter.integrated_loudness(w.astype(np.float64)))
            if math.isfinite(lv):
                lufs = lv
        except Exception:
            pass

        # Spectral emphasis / tilt over active speech (10 ms frames > -35 dB relative to peak):
        # 1–4 kHz band power minus 0.1–1 kHz band power (dB)
        hop = int(0.01 * SR)
        n_fr = len(w) // hop
        frames = w[:n_fr * hop].reshape(n_fr, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        rms_db = 20.0 * np.log10(rms / max(float(rms.max()), 1e-12))
        active = rms_db > ACTIVE_DB
        if active.sum() < 10:
            active = np.ones_like(active, dtype=bool)
        w_act = frames[active].reshape(-1)
        spec = np.abs(np.fft.rfft(w_act * np.hanning(len(w_act)))) ** 2
        freqs = np.fft.rfftfreq(len(w_act), d=1.0 / SR)
        low_e = float(np.mean(spec[(freqs >= 100.0) & (freqs < 1000.0)]) + 1e-12)
        hi_e = float(np.mean(spec[(freqs >= 1000.0) & (freqs <= 4000.0)]) + 1e-12)
        hf_tilt_db = 10.0 * math.log10(hi_e / low_e)

        # Voicing over the active pitch frames, so silence doesn't distort it
        act = trk.db > ACTIVE_DB
        if act.sum() < 10:
            act = np.ones_like(act, dtype=bool)
        f0_act = trk.f0[act]
        voiced = f0_act[np.isfinite(f0_act)]
        voiced_frac = float(voiced.size) / float(f0_act.size)
        voicing = float(np.mean(trk.conf[act]))
        f0_med_hz = float(np.median(voiced)) if voiced.size >= 5 else None

        out.append({
            "voiced_frac": round(voiced_frac, 4),
            "voicing": round(voicing, 4),
            "lufs": round(lufs, 2) if lufs is not None else None,
            "f0_med_hz": round(f0_med_hz, 2) if f0_med_hz is not None else None,
            "hf_tilt_db": round(hf_tilt_db, 2),
        })
    return out


def grade_style_pair(cond: str, feat_cond: dict, feat_clean: dict) -> tuple[bool, float, str]:
    """Paired within-speaker style transfer pass check vs the same speaker's neutral output."""
    if cond == "whisper":
        # Whisper: glottal voicing disappears -> fewer frames are voiced and the tracker is less
        # sure of the rest, and 1–4 kHz / 0.1–1 kHz spectral tilt rises (loss of F0 fundamental
        # energy) while loudness drops.
        dv = feat_clean["voiced_frac"] - feat_cond["voiced_frac"]
        dp = feat_clean["voicing"] - feat_cond["voicing"]
        dt = feat_cond["hf_tilt_db"] - feat_clean["hf_tilt_db"]
        dl = (feat_clean["lufs"] - feat_cond["lufs"]) if (
            feat_cond["lufs"] is not None and feat_clean["lufs"] is not None) else 0.0
        ok = ((dp >= WHISPER_VOICING_DROP) or (dv >= WHISPER_VOICED_DROP) or (dl >= 5.0)
              or (dt >= 4.0 and dl >= 2.0))
        return ok, round(dp, 4), "voicing_drop"
    if cond == "shout":
        # Shout / loud vocal effort: higher LUFS, higher F0, or stronger high-freq spectral emphasis
        dl = (feat_cond["lufs"] - feat_clean["lufs"]) if (
            feat_cond["lufs"] is not None and feat_clean["lufs"] is not None) else 0.0
        dt = feat_cond["hf_tilt_db"] - feat_clean["hf_tilt_db"]
        df = _f0_rise_st(feat_cond, feat_clean)
        ok = (dl >= 3.0) or (dt >= 2.5) or (df >= SHOUT_F0_RISE_ST)
        return ok, round(dt, 2), "hf_tilt_delta_db"
    # room / tel: style is neutral; check vocal voicing stability (no collapse into whisper)
    dv = abs(feat_cond["voiced_frac"] - feat_clean["voiced_frac"])
    return (dv <= CHANNEL_VOICED_DIFF), round(dv, 4), "voiced_abs_diff"


def _f0_rise_st(feat_cond: dict, feat_clean: dict) -> float:
    """Median F0 of the item over its neutral output in semitones; 0 when either has none."""
    if feat_cond["f0_med_hz"] and feat_clean["f0_med_hz"]:
        return 12.0 * math.log2(feat_cond["f0_med_hz"] / feat_clean["f0_med_hz"])
    return 0.0


def _youden(pos: list[float], neg: list[float]) -> float:
    """The smallest threshold t maximising P(pos >= t) - P(neg >= t)."""
    p, n = np.asarray(pos), np.asarray(neg)
    ts = np.unique(np.concatenate([p, n]))
    return float(ts[int(np.argmax([(p >= t).mean() - (n >= t).mean() for t in ts]))])


def validate_human_ceiling() -> dict:
    """Paired acoustic separation measured directly on the EARS human prompt recordings.

    Per style (whisper, shout): the pass rate of its rule on the human pairs (the ceiling) and
    on the pairs of every other condition (`false_pass`); per channel (room, tel): the rate at
    which the human prompts hold their voicing; `youden` the points the tracker-dependent
    thresholds are set from.
    """
    conds = ("clean", "whisper", "shout", "room", "tel")
    jobs = [(c, uid, Path(REPO) / p) for c in conds for uid, p in sorted(parse_scp(
        os.path.join(REPO, "data", f"stylechan_{c}", "en", "prompt_wav.scp")).items())]
    feats: dict[str, dict[str, dict]] = {c: {} for c in conds}
    for (c, uid, _), f in zip(jobs, extract_style_acoustics_batch([p for _, _, p in jobs])):
        if f is not None:
            feats[c][uid] = f
    clean = feats["clean"]

    def pairs(cond: str) -> list[tuple[dict, dict]]:
        return [(f, clean[uid]) for uid, f in sorted(feats[cond].items()) if uid in clean]

    def pct(flags: list[bool]) -> float | None:
        return round(100.0 * float(np.mean(flags)), 2) if flags else None

    def meds(fs: list[dict]) -> dict:
        def med(key, nd):
            v = [f[key] for f in fs if f[key] is not None]
            return round(float(np.median(v)), nd) if v else None
        return {"voiced_frac_med": med("voiced_frac", 4), "voicing_med": med("voicing", 4),
                "lufs_med": med("lufs", 2), "hf_tilt_db_med": med("hf_tilt_db", 2)}

    out = {"clean": {"n": len(clean), **meds(list(clean.values()))}}
    for cond in ("whisper", "shout"):
        graded = [grade_style_pair(cond, fc, fn) for fc, fn in pairs(cond)]
        out[cond] = {
            "n": len(graded),
            "human_sep_acc": pct([ok for ok, _, _ in graded]),
            "false_pass": {o: pct([grade_style_pair(cond, fc, fn)[0] for fc, fn in pairs(o)])
                           for o in ("whisper", "shout", "room", "tel") if o != cond},
            **meds([fc for fc, _ in pairs(cond)]),
            "median_delta": round(float(np.median([d for _, d, _ in graded])), 3) if graded else None,
        }
    for cond in ("room", "tel"):
        out[cond] = {"n": len(pairs(cond)),
                     "human_hold_acc": pct([grade_style_pair(cond, fc, fn)[0] for fc, fn in pairs(cond)]),
                     **meds([fc for fc, _ in pairs(cond)])}

    def drops(key: str, conds_: tuple[str, ...]) -> list[float]:
        return [fn[key] - fc[key] for c in conds_ for fc, fn in pairs(c)]

    def rises(conds_: tuple[str, ...]) -> list[float]:
        return [_f0_rise_st(fc, fn) for c in conds_ for fc, fn in pairs(c)]

    def shifts(conds_: tuple[str, ...]) -> list[float]:
        return [-abs(fn["voiced_frac"] - fc["voiced_frac"]) for c in conds_ for fc, fn in pairs(c)]
    out["youden"] = {
        **{f"whisper_{key}_drop": round(_youden(drops(key, ("whisper",)),
                                                drops(key, ("shout", "room", "tel"))), 4)
           for key in ("voiced_frac", "voicing")},
        "shout_f0_rise_st": round(_youden(rises(("shout",)), rises(("whisper", "room", "tel"))), 4),
        "channel_voiced_abs_diff": round(-_youden(shifts(("room", "tel")), shifts(("whisper",))), 4),
    }
    return out


def render_stylechan(rows: list[dict], cond: str, n_expected: int) -> str:
    lines = [
        f"{r['uttid']} {int(r['ok'])} {cond} {r['metric']}={r['delta']} "
        f"vf={r['feat']['voiced_frac']} vc={r['feat']['voicing']} "
        f"lufs={r['feat']['lufs']} tilt={r['feat']['hf_tilt_db']}"
        for r in rows
    ]
    n = len(rows)
    acc = sum(1 for r in rows if r["ok"]) / n if n else 0.0
    lines += [
        f"avg {acc:.4f}",
        f"#N_SCORED: {n}",
        f"#N_EXPECTED: {n_expected}",
        f"#METRIC: stylechan_{cond}_acc",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="data/stylechan_<cond>/en")
    ap.add_argument("--decode", help="results/<sys>/stylechan_<cond>/en")
    ap.add_argument("--neutral-decode",
                    help="the paired neutral control (default: stylechan_clean/<lang> beside --decode)")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    ap.add_argument("--validate-human", action="store_true",
                    help="measure paired acoustic separation ceiling on EARS human recordings")
    ap.add_argument("--out-ceiling", default=CEILING)
    args = ap.parse_args()

    if args.validate_human:
        ceil = validate_human_ceiling()
        write_json_atomic(args.out_ceiling, ceil)
        print("[score_stylechan] human ceiling:", json.dumps(ceil, indent=2))
        return 0

    if not args.data or not args.decode:
        ap.error("--data and --decode are required unless --validate-human is set")

    data_dir, decode_dir = Path(args.data), Path(args.decode)
    prov = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    cond = prov.get("ref_cond", "clean")
    if cond == "clean":
        ap.error("stylechan_clean is the neutral control the other conditions are graded against")
    items = prov["items"]
    neut_dir = (Path(args.neutral_decode) if args.neutral_decode
                else decode_dir.parent.parent / "stylechan_clean" / decode_dir.name)
    if not (neut_dir / "wavs").is_dir():
        print(f"[score_stylechan] {decode_dir}: no neutral output at {neut_dir / 'wavs'} "
              "(generate stylechan_clean first)", file=sys.stderr)
        return NOT_READY
    txt = decode_dir / OUT_NAME
    newest_in = max((decode_dir / "wavs").stat().st_mtime, (neut_dir / "wavs").stat().st_mtime)
    if (not args.overwrite and txt.is_file() and (decode_dir / JSONL_NAME).is_file()
            and txt.stat().st_mtime >= newest_in):
        print(f"[skip] {txt} already scored (--overwrite to redo)")
        return 0

    rows, evid = [], []
    uids = [it["uttid"] for it in items]
    feats = extract_style_acoustics_batch([decode_dir / "wavs" / f"{u}.wav" for u in uids]
                                          + [neut_dir / "wavs" / f"{u}.wav" for u in uids])
    for uid, fc, fn in zip(uids, feats[:len(uids)], feats[len(uids):]):
        if fc is None:
            continue
        if not (neut_dir / "wavs" / f"{uid}.wav").is_file():
            # Unpaired fallback thresholds against typical neutral speech
            fn = TYPICAL_NEUTRAL
        if fn is None:
            continue
        ok, delta, mname = grade_style_pair(cond, fc, fn)
        rows.append({"uttid": uid, "ok": ok, "metric": mname, "delta": delta, "feat": fc})
        evid.append({"uttid": uid, "condition": cond, "ok": ok, "metric": mname, "delta": delta,
                     "feat": fc, "neutral_feat": fn})
    write_text_atomic(str(decode_dir / JSONL_NAME),
                      "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in evid))
    write_text_atomic(str(txt), render_stylechan(rows, cond, len(items)))
    acc = sum(1 for r in rows if r["ok"]) / len(rows) if rows else 0.0
    print(f"[score_stylechan] {decode_dir}: {cond}_acc={acc * 100:.2f}% ({len(rows)}/{len(items)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
