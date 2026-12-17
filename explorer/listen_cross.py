#!/usr/bin/env python3
"""Listening dashboard for the condition cross (text family x reference condition).

One page per item: the same speaker saying the same text under every reference
condition (what the model heard), with the per-item scores the table was built
from. Because uttids are stable across the five reference conditions of a
family, a column difference is the condition and nothing else -- this page lets
you hear it.

Reads, never writes:
    data/<family>_<ref>/<lang>/{text,prompt_text,prompt_wav.scp,provenance.json}
    results/<sys>/<family>_<ref>/<lang>/{wavs/,wav_res_ref_text.wer,
        entity_match.txt,norm_eval.json,emotion_match.txt,gop.txt (homograph),
        spk_simi_scores.txt,spk_simi_scores.cleanref.txt,sota_mos_scores.txt}

Serves only `/`, `/api/data` and the audio enumerated from the tree
(explorer/allowlist_http.py). The tree is re-read every `--refresh` seconds
(default 600), so generations that land while the server runs appear on the
next page load; `--refresh 0` loads once.

    python explorer/listen_cross.py --port 18768
"""

import argparse
import gzip
import json
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from allowlist_http import Handler  # noqa: E402

FAMILIES = ("vbsent", "emotionx", "nsw", "entityx", "norm", "normcase", "homograph",
            "names", "longform", "emotion")
REFS = ("clean", "tel", "gsm", "short", "room", "xling")
# Headline metric per family, the same one RESULTS_CONDITIONS.md reports.
METRIC = {"vbsent": "wer", "emotionx": "emotion", "nsw": "match", "entityx": "match",
          "norm": "match", "normcase": "match", "homograph": "pron",
          "names": "wer", "longform": "wer", "emotion": "emotion"}
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def read_kv(path):
    """`<uttid> <value...>` lines -> dict (first space splits)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            key, _, value = line.rstrip("\n").partition(" ")
            if key:
                out[key] = value
    return out


def score_lines(path):
    """Yield the per-item lines of a scorer file, skipping summary/footer lines."""
    if not path.is_file():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line and not line.startswith(("#", "avg")):
                yield line


def load_wer(path):
    """wav_res_ref_text.wer rows: <wav>\\t<wer>\\t<ref>\\t<hyp>\\t... -> {uttid: (wer, hyp)}."""
    out = {}
    for line in score_lines(path):
        parts = line.split("\t")
        if len(parts) < 4 or not parts[0].endswith(".wav"):
            continue
        try:
            out[Path(parts[0]).stem] = (round(float(parts[1]) * 100, 1), parts[3])
        except ValueError:
            continue
    return out


def load_entity(path):
    """entity_match.txt rows: <uttid> <0|1> <hyp> -> {uttid: (ok, hyp)}."""
    out = {}
    for line in score_lines(path):
        uttid, ok, *hyp = line.split(" ", 2)
        if ok in ("0", "1"):
            out[uttid] = (ok == "1", hyp[0] if hyp else "")
    return out


def load_nsw(path):
    """nsw_eval.items.jsonl (scripts/score/score_nsw.py) -> {uttid: (ok, heard)}."""
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["uttid"]: (bool(r["ok"]), r.get("heard") or "") for r in rows}


def load_norm(path):
    """norm_eval.json (scripts/score/score_norm.py) -> {uttid: (every region read
    correctly, hyp)}. Items with no region to read, and gold-excluded items
    (absent from the file), are ungraded."""
    if not path.is_file():
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    return {it["uttid"]: (all(s["verdict"] == "correct" for s in it["spans"]), it["hyp"])
            for it in d.get("items", []) if it["spans"]}


def load_gop(path):
    """homograph gop.txt rows `<uttid> <1|0|NA> <exc|ctc|na> <pred> <gold> <detail>` -> {uttid: [ok|None, label]}
    (ok None = not scoreable)."""
    out = {}
    for line in score_lines(path):
        parts = line.split(" ")
        if len(parts) >= 5 and parts[1] in ("0", "1", "NA"):
            uttid, ok, inst, pred = parts[0], parts[1], parts[2], parts[3]
            out[uttid] = [None, "not scoreable"] if ok == "NA" else [ok == "1", f"heard {pred} ({inst})"]
    return out


def load_emotion(path):
    """emotion_match.txt rows: <uttid> <0|1> <ref_emo> <hyp_emo> <level> <score>
    -> {uttid: [ok, hyp_emo]}."""
    out = {}
    for line in score_lines(path):
        parts = line.split()
        if len(parts) >= 4 and parts[1] in ("0", "1"):
            out[parts[0]] = [parts[1] == "1", parts[3]]
    return out


def load_runaway(leaf):
    """{uttid: [duration_s, expected_s]} for the runaway generations behind a
    decode leaf, from the generation report utils/runaway.py writes into it."""
    rep = leaf / "generation_report.json"
    if not rep.is_file():
        return {}
    items = json.loads(rep.read_text(encoding="utf-8")).get("items", {})
    return {u: [round(r["duration_s"], 1), round(r["expected_s"], 1)]
            for u, r in items.items() if r.get("runaway")}


def item_info(family, m):
    """[label, value] pairs shown under the target: the gold a later scorer
    (or a listener) needs, from the item's provenance record `m`."""
    def pairs(*kv):
        return [[k, str(v)] for k, v in kv if v not in (None, "")]
    if family == "names":
        return pairs(("name", m.get("name")), ("type", m.get("name_type")),
                     ("origin", m.get("origin")), ("native script", m.get("name_native")),
                     ("IPA", m.get("ipa") and f"/{str(m['ipa']).strip('/')}/"),
                     ("source", m.get("source_id")))
    if family == "homograph":
        sense = " · ".join(str(v) for v in (m.get("pos"), m.get("wordid")) if v)
        return pairs(("homograph", m.get("homograph")), ("sense", sense),
                     ("IPA", m.get("pron_ipa") and f"/{str(m['pron_ipa']).strip('/')}/"),
                     ("ARPAbet", m.get("pron_arpabet")),
                     ("WHD", m.get("whd_split") and m.get("whd_sentence_id") is not None
                      and f"{m['whd_split']} #{m['whd_sentence_id']}"))
    if family in ("emotion", "emotionx"):
        return pairs(("target emotion", m.get("emotion")), ("intensity", m.get("level")),
                     ("CV3 item", m.get("cv3_uttid")))
    if family == "oration":
        src = m.get("source")
        if isinstance(src, dict):
            src = " ".join(str(v) for v in src.values())
        length = (f"{m['n_chars']:,} characters · {m.get('n_sentences', '?')} sentences"
                  if isinstance(m.get("n_chars"), int) else None)
        return pairs(("length", length), ("source", src))
    if family in ("norm", "normcase"):
        return pairs(("accepted readings", " | ".join(m.get("accepted_spoken") or [])),
                     ("listed wrong", " | ".join(m.get("rejected_spoken") or [])),
                     ("not graded", m.get("gold_excluded")))
    if family == "nsw":
        return pairs(("written", m.get("written")), ("class", m.get("class")))
    return []


def load_spk(path):
    """spk_simi_scores*.txt rows: <uttid> <x> <sim> -> {uttid: sim}."""
    out = {}
    for line in score_lines(path):
        parts = line.split()
        if len(parts) >= 3:
            try:
                out[parts[0]] = round(float(parts[2]), 1)
            except ValueError:
                continue
    return out


def load_mos(path):
    """sota_mos_scores.txt rows: <uttid>\\t<wav>\\t<score> -> {uttid: score}."""
    out = {}
    for line in score_lines(path):
        parts = line.split("\t")
        if len(parts) >= 3:
            try:
                out[parts[0]] = round(float(parts[2]), 2)
            except ValueError:
                continue
    return out


def set_name(family, ref):
    return f"{family}_{ref}"


def discover_systems():
    """Every results/<sys> holding at least one condition-cross leaf with audio."""
    names = [set_name(f, r) for f in FAMILIES for r in REFS]
    systems = []
    with os.scandir(RESULTS) as it:
        for entry in sorted(it, key=lambda e: e.name):
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            refs = [r for r in REFS
                    if any((Path(entry.path) / set_name(f, r)).is_dir() for f in FAMILIES)]
            if refs:
                systems.append({"id": entry.name, "refs": refs})
    return systems


def build_data():
    data_root = DATA.resolve()
    results_root = RESULTS.resolve()
    audio_files = {}
    items = []
    systems = discover_systems()
    leaves = 0
    langs_by_family = {}

    for family in FAMILIES:
        clean_dir = DATA / set_name(family, "clean")
        if not clean_dir.is_dir():
            continue
        langs = sorted(p.name for p in clean_dir.iterdir() if (p / "text").is_file())
        langs_by_family[family] = langs
        for lang in langs:
            prov = json.loads((clean_dir / lang / "provenance.json").read_text(encoding="utf-8"))
            meta = {it["uttid"]: it for it in prov["items"]}
            texts = read_kv(clean_dir / lang / "text")
            prompt_texts = read_kv(clean_dir / lang / "prompt_text")
            by_id = {}
            for uttid, text in texts.items():
                m = meta.get(uttid, {})
                by_id[uttid] = {
                    "id": uttid, "family": family, "lang": lang, "text": text,
                    "prompt_text": prompt_texts.get(uttid, ""),
                    # `norm` predates `category` and tags by semiotic class.
                    "tag": m.get("category") or m.get("semiotic_class"),
                    "entity": m.get("entity"), "gold": m.get("gold_spoken"),
                    "emotion": m.get("emotion"), "info": item_info(family, m),
                    "prompts": {}, "gens": {},
                }

            # What the model heard: the prompt under each reference condition.
            for ref in REFS:
                d = DATA / set_name(family, ref) / lang
                if not (d / "prompt_wav.scp").is_file():
                    continue
                for uttid, rel in read_kv(d / "prompt_wav.scp").items():
                    if uttid not in by_id:
                        continue
                    route = f"/p/{set_name(family, ref)}/{lang}/{uttid}.wav"
                    audio_files[route] = (data_root, (ROOT / rel))
                    by_id[uttid]["prompts"][ref] = route

            # What each system produced, under each reference condition.
            for system in systems:
                sys_id = system["id"]
                for ref in system["refs"]:
                    leaf_set = set_name(family, ref)
                    leaf = RESULTS / sys_id / leaf_set / lang
                    wavs = leaf / "wavs"
                    if not wavs.is_dir():
                        continue
                    leaves += 1
                    wer = load_wer(leaf / "wav_res_ref_text.wer")
                    ent = load_entity(leaf / "entity_match.txt")
                    ent.update(load_norm(leaf / "norm_eval.json"))
                    if family == "nsw":
                        ent = load_nsw(leaf / "nsw_eval.items.jsonl")
                    emo = load_emotion(leaf / "emotion_match.txt")
                    gop = load_gop(leaf / "gop.txt") if family == "homograph" else {}
                    spk = load_spk(leaf / "spk_simi_scores.txt")
                    spkc = load_spk(leaf / "spk_simi_scores.cleanref.txt")
                    mos = load_mos(leaf / "sota_mos_scores.txt")
                    runaway = load_runaway(leaf)
                    key = f"{sys_id}|{ref}"
                    for uttid, item in by_id.items():
                        wav = wavs / f"{uttid}.wav"
                        if not wav.is_file():
                            continue
                        route = f"/g/{sys_id}/{leaf_set}/{lang}/{uttid}.wav"
                        audio_files[route] = (results_root, wav)
                        w = wer.get(uttid)
                        e = ent.get(uttid)
                        # The graded hypothesis: the entity scorer's own ASR
                        # pass for `entity`, the WER pass otherwise (norm_eval
                        # grades that same WER-pass transcript).
                        hyp = e[1] if e else (w[1] if w else None)
                        item["gens"][key] = [
                            route,
                            w[0] if w else None,
                            e[0] if e else None,
                            spk.get(uttid), spkc.get(uttid), mos.get(uttid),
                            hyp,
                            emo.get(uttid),
                            runaway.get(uttid),
                            gop.get(uttid),
                        ]
            items.extend(by_id.values())

    payload = {
        "families": [f for f in FAMILIES if f in langs_by_family],
        "langs": langs_by_family, "refs": REFS,
        "systems": systems, "metric": METRIC,
        "gen_fields": ["url", "wer", "match", "sim", "sim_clean", "mos", "hyp", "emo", "runaway", "pron"],
        "items": items,
        "summary": {"items": len(items), "leaves": leaves, "audio": len(audio_files)},
    }
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return body, audio_files, payload["summary"]


class CrossHandler(Handler):
    server_version = "ListenCross/1.0"

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        # The paired-effects page reads the same /api/data and audio routes.
        if route == "/effects":
            self.body(self.server.effects_body, "text/html; charset=utf-8")
            return
        # The metadata is a few MB of transcripts; send it compressed when the
        # client accepts gzip (every browser does), everything else unchanged.
        if route == "/api/data" and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = self.server.data_gzip
            self.send_headers(200, "application/json; charset=utf-8", len(body),
                              [("Content-Encoding", "gzip"), ("Vary", "Accept-Encoding")])
            if self.command != "HEAD":
                self.wfile.write(body)
            return
        super().do_GET()


def publish(server, data_body, audio_files):
    """Swap in a freshly built snapshot. The audio allowlist goes first, so a
    page that has just received new metadata never asks for a route the server
    does not allow yet; each attribute swap is a single reference assignment."""
    server.audio_files = audio_files
    server.data_gzip = gzip.compress(data_body, compresslevel=6, mtime=0)
    server.data_body = data_body


def refresh_loop(server, every):
    """Rebuild from the tree every `every` seconds; keep serving the last good
    snapshot if a rebuild fails (e.g. a leaf read mid-write)."""
    last = server.data_body
    while True:
        time.sleep(every)
        try:
            data_body, audio_files, summary = build_data()
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            print(f"[refresh] rebuild failed, keeping the previous snapshot: {exc}", flush=True)
            continue
        if data_body != last:
            publish(server, data_body, audio_files)
            last = data_body
            print(f"[refresh] {time.strftime('%H:%M:%S')} {summary['items']:,} items · "
                  f"{summary['leaves']} scored leaves · {summary['audio']:,} audio files", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Condition-cross listening dashboard (allowlisted audio only)")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18768, help="listen port (default: 18768)")
    parser.add_argument("--refresh", type=int, default=600,
                        help="re-read the tree every N seconds; 0 = load once (default: 600)")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        data_body, audio_files, summary = build_data()
        page_body = (HERE / "listen_cross.html").read_bytes()
        effects_body = (HERE / "listen_cross_effects.html").read_bytes()
        server = ThreadingHTTPServer((args.host, args.port), CrossHandler)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Cannot start condition-cross dashboard: {exc}\n")
    publish(server, data_body, audio_files)
    server.page_body = page_body
    server.effects_body = effects_body
    host, port = server.server_address[:2]
    print(f"condition-cross listening dashboard → http://{host}:{port}/  "
          f"(paired condition effects → http://{host}:{port}/effects)", flush=True)
    print(f"{summary['items']:,} items · {summary['leaves']} scored leaves · "
          f"{summary['audio']:,} audio files · metadata {len(data_body) / 1e6:.1f} MB "
          f"({len(server.data_gzip) / 1e6:.1f} MB gzip)", flush=True)
    print("Only /, /effects, /api/data, and enumerated audio are served. Ctrl-C to stop.", flush=True)
    if args.refresh > 0:
        threading.Thread(target=refresh_loop, args=(server, args.refresh), daemon=True).start()
        print(f"Re-reading the tree every {args.refresh} s.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping listening dashboard.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
