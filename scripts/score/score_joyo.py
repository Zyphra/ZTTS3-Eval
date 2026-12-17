#!/usr/bin/env python3
"""Score a `joyo_*` decode leaf with the Joyo Kanji Yomi Benchmark's own toolkit, unchanged.

    .venv/bin/python scripts/score/score_joyo.py --data data/joyo_clean/ja --decode results/<sys>/joyo_clean/ja

What is measured is sbintuitions' `eval_dataset.py` (vendor/joyo_kanji_yomi/toolkit, MIT, arXiv 2606.25369): the
synthesized audio is transcribed into katakana by `sbintuitions/kana-whisper` and into text by
`openai/whisper-large-v3-turbo` (transformers pipeline, language ja, batch 16, fp16), then

  Kana-CER       CER of the target kanji's reading: the `<...>` span of the gold katakana, aligned into the kana
                 transcription with diff-match-patch (utils/tagged_pron.map_marked_span); punctuation, symbols
                 and spaces removed
  Sent-Kana-CER  CER of the whole sentence's katakana
  CER            CER of whisper-large-v3-turbo's text against the sentence (ASCII to full width)

each the mean over items. The toolkit drops an item whose wav or transcription is missing or empty from that mean;
this wrapper keeps the toolkit's numbers and adds what it does not report: coverage, a strict Kana-CER that counts
such an item as 1.0, the share of items whose reading span is exact (Kana-CER 0), 95% bootstrap intervals over
items, and the same on the kanji with more than one reading and by reading type (on / kun).

Runtime: the toolkit pins transformers<5 and torch<=2.9, so it runs in its own venv (JOYO_PY, default
~/.venvs/joyo/bin/python; `uv venv --python 3.12 ~/.venvs/joyo && uv pip install -p ~/.venvs/joyo -e
vendor/joyo_kanji_yomi/toolkit`). Models come from the HF cache (kana-whisper 88ecb3d, whisper-large-v3-turbo
41f01f3), so it runs offline. The toolkit reads `synthesized_audio/<key>.wav`; the wrapper builds that directory
from symlinks to the leaf's `wavs/<uttid>.wav`.

ASR backend (--asr-backend, default vllm): `vllm` serves each Whisper model with the repo's vLLM (`vllm serve`,
/v1/audio/transcriptions, language ja, temperature 0 -- the same decoder prompt and greedy decoding as the toolkit's
transformers pipeline; clips over 30 s are split at low-energy points instead of the pipeline's 30 s chunks) and
writes the toolkit's transcription files; `transformers` runs the toolkit's own `run_transcription`. Either way the
toolkit computes every metric from those files. A leaf records its backend in `joyo_eval/results/asr_backend.json`;
transcriptions from the other backend are moved to `joyo_eval/results_<other>/`, never mixed.

Outputs beside `wavs/` (resume-gated: `joyo.txt` present => skipped unless --overwrite):
  joyo_eval/            the toolkit's working tree: synthesized_audio/ symlinks, source.jsonl (the set's benchmark
                        rows), results/ (transcription.{kana,text}.jsonl, samples.*.jsonl, stats.*.json, summary.txt)
  joyo_scores.jsonl     per item: uttid, key, kanji, reading, reading_type, gold and heard reading span, the three CERs
  joyo.txt              `<metric> <value>` lines, see `summarize`
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
TOOLKIT = REPO / "vendor" / "joyo_kanji_yomi" / "toolkit"
SOURCE = REPO / "vendor" / "joyo_kanji_yomi" / "common_kanji_source.jsonl"
KANA_MODEL = "sbintuitions/kana-whisper"
TEXT_MODEL = "openai/whisper-large-v3-turbo"


def bootstrap(vals, n=2000, seed=20261030):
    """95% percentile interval of the mean over items."""
    import numpy as np
    if not vals:
        return float("nan"), float("nan")
    v = np.asarray(vals, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# The toolkit's own transcription function, unchanged (model, batch 16, 30 s chunks, 500-file fsync'd chunks).
TRANSCRIBE = ("import sys; from pathlib import Path; from eval.transcribe import run_transcription; "
              "run_transcription(model_id=sys.argv[1], audio_dir=Path(sys.argv[2]), output_file=Path(sys.argv[3]))")


def _rows(path):
    """{key: line} of a transcription file; a line torn by a kill is dropped."""
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                out[json.loads(line)["key"]] = line.rstrip("\n") + "\n"
            except (ValueError, KeyError):
                pass
    return out


def transcribe(work, kind, model, joyo_py, env, overwrite):
    """One transcription pass that survives preemption: the toolkit truncates its output and rewrites everything,
    so it runs here only on the clips not transcribed yet, into `_todo_<kind>/out.jsonl`, which is merged into
    `results/transcription.<kind>.jsonl` afterwards -- or at the start of the next run, if this one was killed."""
    out = work / "results" / f"transcription.{kind}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = work / f"_todo_{kind}"
    rows = {} if overwrite else _rows(out)
    rows.update(_rows(tmp / "out.jsonl"))
    out.write_text("".join(rows.values()), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    missing = [p for p in sorted((work / "synthesized_audio").glob("*.wav")) if p.stem not in rows]
    print(f"[joyo] {kind}: {len(rows)} transcribed, {len(missing)} to go", flush=True)
    if not missing:
        return 0
    (tmp / "audio").mkdir(parents=True)
    for p in missing:
        (tmp / "audio" / p.name).symlink_to(p.resolve())
    rc = subprocess.run([joyo_py, "-c", TRANSCRIBE, model, str(tmp / "audio"), str(tmp / "out.jsonl")],
                        cwd=TOOLKIT, env=env).returncode
    rows.update(_rows(tmp / "out.jsonl"))
    out.write_text("".join(rows.values()), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    return rc


VLLM = REPO / ".venv" / "bin" / "vllm"


def _free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gpu_util(want=0.6):
    """`want`, or less when another server already holds this GPU (the condition cross keeps its ASR server up while
    a homograph_*/ja leaf is graded): vLLM refuses a utilization above the free share."""
    dev = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    try:
        free, total = map(float, subprocess.run(
            ["nvidia-smi", "-i", dev, "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True).stdout.split(","))
    except (OSError, subprocess.CalledProcessError, ValueError):
        return want
    return round(min(want, free / total - 0.05), 2)


def _vllm_up(model, log):
    """`vllm serve <model>` on this process's GPU; returns (process, base url) once /health answers."""
    port = _free_port()
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    proc = subprocess.Popen([str(VLLM), "serve", model, "--host", "127.0.0.1", "--port", str(port),
                             "--gpu-memory-utilization", str(_gpu_util())], stdout=open(log, "w"),
                            stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            print(f"[joyo] vllm {model} ready after {time.time() - t0:.0f}s (log {log})", flush=True)
            return proc, f"http://127.0.0.1:{port}/v1"
        except OSError:
            if proc.poll() is not None or time.time() - t0 > 900:
                proc.kill()
                raise RuntimeError(f"vllm serve {model} did not come up; see {log}")
            time.sleep(5)


def transcribe_vllm(work, kind, model, overwrite, workers=64):
    """The vLLM counterpart of `transcribe`: same output file, same side file, same resume."""
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI
    out = work / "results" / f"transcription.{kind}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = work / f"_todo_{kind}"
    rows = {} if overwrite else _rows(out)
    rows.update(_rows(tmp / "out.jsonl"))
    out.write_text("".join(rows.values()), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    missing = [p for p in sorted((work / "synthesized_audio").glob("*.wav")) if p.stem not in rows]
    print(f"[joyo] {kind} (vllm): {len(rows)} transcribed, {len(missing)} to go", flush=True)
    if not missing:
        return 0
    tmp.mkdir(parents=True)
    proc, url = _vllm_up(model, tmp / "vllm.log")
    client = OpenAI(base_url=url, api_key="EMPTY", timeout=600, max_retries=3)
    lock, failed = threading.Lock(), []
    side = open(tmp / "out.jsonl", "a", encoding="utf-8")

    def one(p):
        try:
            with open(p, "rb") as f:
                text = client.audio.transcriptions.create(model=model, file=f, language="ja", temperature=0.0,
                                                          response_format="json").text
        except Exception as exc:  # noqa: BLE001
            failed.append((p.stem, repr(exc)[:200]))
            return
        line = json.dumps({"key": p.stem, "transcription": text.strip()}, ensure_ascii=False) + "\n"
        with lock:
            side.write(line)
            side.flush()
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(one, missing))
    finally:
        side.close()
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
    rows.update(_rows(tmp / "out.jsonl"))
    out.write_text("".join(rows.values()), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    for k, err in failed[:5]:
        print(f"[joyo] {kind}: {k} failed: {err}", flush=True)
    print(f"[joyo] {kind} (vllm): {len(rows)} transcribed, {len(failed)} failed", flush=True)
    return 0


def backend_tag(backend):
    if backend == "vllm":
        import importlib.metadata
        return f"vllm-{importlib.metadata.version('vllm')}"
    return "transformers-toolkit"


def set_backend(work, backend):
    """Keep one backend's transcriptions in `results/`: another backend's are moved to `results_<that>/` first.
    Returns True when the leaf's transcriptions changed hands (so a finished joyo.txt is stale)."""
    res, tag = work / "results", backend_tag(backend)
    marker = res / "asr_backend.json"
    had = json.loads(marker.read_text())["backend"] if marker.exists() else (
        "transformers-toolkit" if any(res.glob("transcription.*.jsonl")) else None)
    if had is not None and had.split("-")[0] != tag.split("-")[0]:
        dst = work / f"results_{had.split('-')[0]}"
        shutil.rmtree(dst, ignore_errors=True)
        res.rename(dst)
        print(f"[joyo] {had} transcriptions moved to {dst}", flush=True)
    res.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"backend": tag, "kana_model": KANA_MODEL, "text_model": TEXT_MODEL}))
    return had is not None and had.split("-")[0] != tag.split("-")[0]


def run_toolkit(work, joyo_py, overwrite, backend="vllm"):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    set_backend(work, backend)
    for kind, model in (("kana", KANA_MODEL), ("text", TEXT_MODEL)):
        rc = (transcribe_vllm(work, kind, model, overwrite) if backend == "vllm"
              else transcribe(work, kind, model, joyo_py, env, overwrite))
        if rc:
            return rc
    # Both transcriptions exist now, so --skip-asr leaves only the toolkit's metrics, aggregation and summary.
    cmd = [joyo_py, "eval_dataset.py", "--dataset-dir", str(work), "--source-jsonl", str(work / "source.jsonl"),
           "--result-dir", str(work / "results"), "--kana-model", KANA_MODEL, "--text-model", TEXT_MODEL,
           "--skip-asr"]
    print("[joyo] " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=TOOLKIT, env=env).returncode


def summarize(items, res):
    by_key = {}
    for name, field in (("kana_cer", "kana_cer"), ("sent_kana_cer", "sent_kana_cer"), ("cer", "cer")):
        for line in open(res / f"samples.{name}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            d = by_key.setdefault(r["key"], {})
            d[field] = r.get(field)
            if name == "kana_cer":
                d["gold_span"], d["heard_span"] = r.get("kanji_pron"), r.get("kanji_pron_tts")
                d["kana_transcription"] = r.get("tts_transcription")
            elif name == "cer":
                d["text_transcription"] = r.get("tts_transcription")
    rows = []
    for it in items:
        d = by_key.get(it["joyo_key"], {})
        rows.append({"uttid": it["uttid"], "key": it["joyo_key"], "kanji": it["kanji"], "reading": it["reading"],
                     "reading_type": it["reading_type"], "n_kanji_readings": it["n_kanji_readings"],
                     "gold_span": d.get("gold_span"), "heard_span": d.get("heard_span"),
                     "kana_cer": d.get("kana_cer"), "sent_kana_cer": d.get("sent_kana_cer"), "cer": d.get("cer"),
                     "kana_transcription": d.get("kana_transcription"),
                     "text_transcription": d.get("text_transcription")})
    stats = {"n_items": len(rows)}

    def block(prefix, sub):
        scored = [r["kana_cer"] for r in sub if r["kana_cer"] is not None]
        strict = [min(r["kana_cer"], 1.0) if r["kana_cer"] is not None else 1.0 for r in sub]
        exact = [int(r["kana_cer"] == 0) if r["kana_cer"] is not None else 0 for r in sub]
        out = {f"{prefix}n": len(sub), f"{prefix}n_scored": len(scored),
               f"{prefix}kana_cer": sum(scored) / len(scored) if scored else float("nan"),
               f"{prefix}kana_cer_ci": bootstrap(scored),
               f"{prefix}kana_cer_strict": sum(strict) / len(strict) if strict else float("nan"),
               f"{prefix}reading_exact": sum(exact) / len(exact) if exact else float("nan"),
               f"{prefix}reading_exact_ci": bootstrap(exact)}
        return out
    stats.update(block("", rows))
    stats["coverage"] = stats["n_scored"] / stats["n_items"]
    for f in ("sent_kana_cer", "cer"):
        v = [r[f] for r in rows if r[f] is not None]
        stats[f] = sum(v) / len(v) if v else float("nan")
        stats[f"{f}_n_scored"] = len(v)
    stats.update(block("multi_", [r for r in rows if r["n_kanji_readings"] >= 2]))
    stats.update(block("on_", [r for r in rows if r["reading_type"] == "on"]))
    stats.update(block("kun_", [r for r in rows if r["reading_type"] == "kun"]))
    for name in ("kana_cer", "sent_kana_cer", "cer"):       # the toolkit's own aggregate, for cross-checking
        stats[f"toolkit_{name}"] = json.load(open(res / f"stats.{name}.json"))["metrics"]["mean_macro"]
    return rows, stats


def render(stats):
    lines = []
    for k, v in stats.items():
        if isinstance(v, tuple):
            lines.append(f"{k} {v[0]:.6f} {v[1]:.6f}")
        elif isinstance(v, float):
            lines.append(f"{k} {v:.6f}")
        else:
            lines.append(f"{k} {v}")
    return "\n".join(lines) + "\n"


def homograph_grade(items, res):
    """`gop.txt` (scripts/score/score_gop.py's shape) for a homograph_<ref>/ja leaf, by the rule in
    assets/gop/instrument_ja.json (scripts/analysis/homograph_kana_check.py): an item is read in its gold reading iff the
    target span's Kana-CER is 0; `pred` is the gold then, else the reading whose kana the heard span equals, else
    `neither`. With `homograph_winner: na`, or without a transcription, an item is NA."""
    from scripts.score.score_gop import render_homograph
    inst = json.loads((REPO / "assets" / "gop" / "instrument_ja.json").read_text())
    by_key = {}
    for line in open(res / "samples.kana_cer.jsonl", encoding="utf-8"):
        r = json.loads(line)
        by_key[r["key"]] = r
    rows = []
    for it in items:
        r = by_key.get(it["uttid"], {})
        c, heard = r.get("kana_cer"), r.get("kanji_pron_tts")
        if c is None:
            pred = "-"
        elif c == 0:
            pred = it["wordid"]
        else:
            pred = next((s["wordid"] for s in it["senses"] if s["pron_kana"] == heard), "neither")
        graded = inst["homograph_winner"] == "kana" and c is not None
        rows.append({"uttid": it["uttid"], "ok": (c == 0) if graded else None, "instrument": "kana" if graded else "na",
                     "pred": pred, "gold": it["wordid"], "pos": "",
                     "detail": f"kana_cer={c:.3f} heard={heard}" if c is not None else "no_transcription",
                     "kana_cer": c, "gold_span": r.get("kanji_pron"), "heard_span": heard})
    config = (f"kana-whisper span Kana-CER == 0 via the Joyo toolkit; gold katakana {inst['gold_pron']}; "
              "rule assets/gop/instrument_ja.json")
    return rows, render_homograph(rows, len(items), inst["homograph_winner"], config)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="data/joyo_<ref>/ja (not with --transcribe-only)")
    ap.add_argument("--decode", required=True, help="results/<sys>/joyo_<ref>/ja (holds wavs/)")
    ap.add_argument("--joyo-py", default=os.environ.get("JOYO_PY", os.path.expanduser("~/.venvs/joyo/bin/python")))
    ap.add_argument("--min-coverage", type=float, default=0.99,
                    help="exit 1 when fewer items than this share have a Kana-CER")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--asr-backend", choices=["vllm", "transformers"],
                    default=os.environ.get("JOYO_ASR_BACKEND", "vllm"))
    ap.add_argument("--transcribe-only", action="store_true",
                    help="--decode is a toolkit dataset dir (synthesized_audio/, results/): transcribe it with the "
                         "chosen backend and stop (instrument checks)")
    a = ap.parse_args()
    data = Path(a.data) if a.data else None
    dec = Path(os.path.abspath(a.decode))                          # the toolkit runs with its own cwd
    if a.transcribe_only:
        set_backend(dec, a.asr_backend)
        for kind, model in (("kana", KANA_MODEL), ("text", TEXT_MODEL)):
            rc = (transcribe_vllm(dec, kind, model, a.overwrite) if a.asr_backend == "vllm" else
                  transcribe(dec, kind, model, a.joyo_py, {**os.environ, "HF_HUB_OFFLINE": "1"}, a.overwrite))
            if rc:
                return rc
        return 0
    if not a.data:
        ap.error("--data is required unless --transcribe-only")
    items = json.load(open(data / "provenance.json", encoding="utf-8"))["items"]
    homograph = "joyo_key" not in items[0]           # a homograph_<ref>/ja leaf: its own gold katakana, uttid keys
    out = dec / ("gop.txt" if homograph else "joyo.txt")
    marker = dec / "joyo_eval" / "results" / "asr_backend.json"
    scored_with = json.loads(marker.read_text())["backend"].split("-")[0] if marker.exists() else "transformers"
    if out.exists() and not a.overwrite and scored_with == a.asr_backend:
        print(f"[skip] {out} already scored with {scored_with} (--overwrite to redo)")
        return 0
    src = {}
    if not homograph:
        for line in open(SOURCE, encoding="utf-8"):
            r = json.loads(line)
            src[r["key"]] = r
    work = dec / "joyo_eval"
    audio = work / "synthesized_audio"
    audio.mkdir(parents=True, exist_ok=True)
    for p in audio.glob("*.wav"):
        p.unlink()
    n_wavs = 0
    with open(work / "source.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            key = it["uttid"] if homograph else it["joyo_key"]
            row = ({"key": key, "normalized_text": it["text"], "normalized_pron": it["gold_pron"]} if homograph
                   else src[key])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            wav = dec / "wavs" / f"{it['uttid']}.wav"
            if wav.exists():
                (audio / f"{key}.wav").symlink_to(os.path.relpath(wav, audio))
                n_wavs += 1
    print(f"[joyo] {dec}: {n_wavs}/{len(items)} wavs", flush=True)
    if not n_wavs:
        print("[joyo] no audio", file=sys.stderr)
        return 3
    rc = run_toolkit(work, a.joyo_py, a.overwrite, a.asr_backend)
    if rc:
        print(f"[joyo] toolkit failed rc={rc}", file=sys.stderr)
        return rc
    if homograph:
        rows, body = homograph_grade(items, work / "results")
        with open(dec / "gop.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out.write_text(body)
        print("\n".join(line for line in body.splitlines() if line.startswith(("avg", "#"))), flush=True)
        coverage = sum(r["kana_cer"] is not None for r in rows) / len(rows)
    else:
        rows, stats = summarize(items, work / "results")
        with open(dec / "joyo_scores.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out.write_text(render(stats))
        print(render(stats), end="")
        coverage = stats["coverage"]
    if coverage < a.min_coverage:
        print(f"[joyo] coverage {coverage:.4f} < {a.min_coverage}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
