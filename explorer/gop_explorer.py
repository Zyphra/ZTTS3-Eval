#!/usr/bin/env python3
"""Results explorer for the `homograph` pronunciation grades (and the Kokoro phone-edit benchmark).

Browse every heteronym item across the four systems and five reference conditions, play the generated audio next to human
recordings of both senses, see what each instrument (EXC, CTC forced choice) decided and why, and record what *you* hear.
Also browses the Kokoro single-phone edits with a per-phone GOP-SF-PC percentile strip.
Listener labels are ground truth on TTS audio, which the instruments are otherwise only compared against on human speech.

    .venv/bin/python scripts/results_doc/build_gop_explorer_assets.py     # once: human clips, phone-edit scores
    .venv/bin/python explorer/gop_explorer.py --port 18770               # read-only
    .venv/bin/python explorer/gop_explorer.py --port 18770 --judge       # + recording labels (prints a token)

Reads, never writes -- except, with `--judge`, `assets/gop/listening_labels.json`, through one endpoint that requires the
printed token, accepts only keys the server enumerated at startup and only values legal for that item, and writes
atomically. Serves only `/`, `/api/data`, `/api/labels`, `POST /api/label`, and the audio it enumerated at startup (no
directory listings, no path translation), so a public tunnel exposes the selected audio and nothing else.
"""
import argparse
import csv
import hmac
import json
import os
import secrets
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from allowlist_http import Handler  # noqa: E402
from scripts.results_doc.build_gop_dashboard import read_leaf  # noqa: E402
from scripts.results_doc.rd_common import label as sys_label  # noqa: E402
from utils.per_uid import parse_wer  # noqa: E402
from utils.pron import normalize_ipa  # noqa: E402

SYSTEMS = ["kokoro", "omni_qwen3-tts-1.7b", "omni_voxcpm2", "zonos2_accurate"]
REFS = ("clean",)
LABELS = ROOT / "assets" / "gop" / "listening_labels.json"
ASSETS = ROOT / "results" / "_gop_bench" / "explorer"
PHONE_VALUES = ("natural", "mispronounced", "unclear")
MAX_BODY = 2048


def jload(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def rnd(x):
    return round(x, 3) if isinstance(x, float) else x


def compact(ev):
    """The evidence worth drawing, rounded."""
    if not ev:
        return None
    out = {}
    for k in ("instrument", "pred", "typ", "ctc_winner", "seq_scores", "span_pmr", "margin"):
        v = ev.get(k)
        if v is None:
            continue
        out[k] = ({a: rnd(b) for a, b in v.items()} if isinstance(v, dict) else
                  [rnd(a) for a in v] if isinstance(v, list) else rnd(v))
    return out


def whd_inventory():
    inv = {}
    with open(ROOT / "vendor" / "whd" / "data" / "wordids.tsv", encoding="utf-8") as f:
        for x in csv.DictReader(f, delimiter="\t", quotechar='"'):
            inv.setdefault(x["homograph"], []).append({"wordid": x["wordid"], "label": x["label"],
                                                       "ipa": x["pronunciation"]})
    return inv


def build_data(judge):
    """(data dict, audio_files route -> (root, path), label_keys key -> tuple of legal values)."""
    audio, label_keys = {}, {}
    inv = whd_inventory()
    stress_only = {h for h, ss in inv.items() if len({normalize_ipa(s["ipa"]) for s in ss}) < len(ss)}
    human_idx = jload(ASSETS / "human_index.json", {})
    human_root = (ASSETS / "human").resolve()
    for rel in {c["file"] for v in human_idx.values() for c in v}:
        audio[f"/a/h/{rel}"] = (human_root, human_root / rel)

    def hum(cls_list):
        out = []
        for cls in cls_list:
            for c in human_idx.get(cls, []):
                out.append({"url": f"/a/h/{c['file']}", "corpus": c["corpus"], "cls": cls, "text": c["text"]})
        return out

    data = {"judge": judge, "systems": [sys_label(s) for s in SYSTEMS], "refs": list(REFS)}
    # the typicality bars mark the `neither` threshold only while the instrument applies it
    from utils.exc import TYP_FLAG
    inst = jload(ROOT / "assets" / "gop" / "instrument_en.json", {})
    data["neither_flag"] = TYP_FLAG if inst.get("neither_gate", True) else None
    prov = jload(ROOT / "data" / "homograph_clean" / "en" / "provenance.json", {})
    leaves = {}
    for sysid in SYSTEMS:
        for ref in REFS:
            leaf = ROOT / "results" / sysid / f"homograph_{ref}" / "en"
            r = read_leaf(str(leaf / "gop.txt"))
            if r is None:
                continue
            ev = {}
            try:
                for l in open(leaf / "gop.jsonl", encoding="utf-8"):
                    e = json.loads(l)
                    ev[e["uttid"]] = e
            except OSError:
                pass
            leaves[(sys_label(sysid), ref)] = (sysid, leaf, {x["id"]: x for x in r["rows"]}, ev,
                                               parse_wer(str(leaf / "wav_res_ref_text.wer")))
    items = []
    for it in prov.get("items", []):
        uid = it["uttid"]
        s, e = it["span"]
        senses = inv[it["homograph"]]
        rec = {"id": uid, "text": [it["text"][:s], it["text"][s:e], it["text"][e:]], "gens": {},
               "homograph": it["homograph"], "gold": it["wordid"], "pos": it.get("pos"), "senses": senses,
               "stress_only": it["homograph"] in stress_only,
               "human": {x["wordid"]: hum([f"hom:{x['wordid']}"]) for x in senses}}
        for (slabel, ref), (sysid, leaf, rows, evs, wers) in leaves.items():
            row = rows.get(uid)
            wav = leaf / "wavs" / f"{uid}.wav"
            if row is None or not wav.exists():
                continue
            real = wav.resolve()
            route = f"/a/g/{sysid}/homograph_{ref}/{uid}.wav"
            audio[route] = (real.parent, real)
            g = {"ok": row["ok"], "inst": row["inst"], "detail": row["detail"], "url": route,
                 "ev": compact(evs.get(uid)), "pred": row["pred"], "gold": row["gold"]}
            w = wers.get(uid)
            if w:
                g["wer"], g["hyp"] = rnd(w["wer"]), w["hyp_text"]
            rec["gens"][f"{slabel}|{ref}"] = g
            label_keys[f"homograph|{slabel}|{ref}|{uid}"] = tuple(x["wordid"] for x in senses) + ("unclear",)
        items.append(rec)
    data["homograph"] = items
    # phone edits
    ph = jload(ASSETS / "phone.json")
    if ph:
        root = (ROOT / "results" / "_gop_bench" / "kokoro_inject" / "en" / "wavs").resolve()
        for s in ph["items"]:
            for rs in s["voices"].values():
                for r in rs:
                    p = root / f"{r['uttid']}.wav"
                    if p.exists():
                        audio[f"/a/p/{r['uttid']}.wav"] = (root, p)
                        r["url"] = f"/a/p/{r['uttid']}.wav"
                        label_keys[f"phone|{r['uttid']}"] = PHONE_VALUES
        data["phone"] = ph
    return data, audio, label_keys


class LabelStore:
    """listening_labels.json: {key: {said, by, at}}, written atomically under a lock."""

    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()

    def read(self):
        return {k: v for k, v in jload(self.path, {}).items() if not k.startswith("_")}

    def put(self, key, said):
        with self.lock:
            cur = jload(self.path, {})
            if said is None:
                cur.pop(key, None)
            else:
                cur[key] = {"said": said, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            cur.setdefault("_doc", "Listener labels from explorer/gop_explorer.py. Keys: <family>|<system>|<reference>|<uttid> "
                                   "(homograph: the sense heard, or unclear) and "
                                   "phone|<uttid> (natural|mispronounced|unclear).")
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".labels_", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cur, f, ensure_ascii=False, indent=1, sort_keys=True)
            os.replace(tmp, self.path)


class ExplorerHandler(Handler):
    server_version = "GopExplorer/1.0"

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        try:
            if route == "/api/labels":
                self.body(json.dumps(self.server.labels.read(), ensure_ascii=False).encode(),
                          "application/json; charset=utf-8")
                return
            if route == "/api/data" and "gzip" in self.headers.get("Accept-Encoding", ""):
                body = self.server.data_gzip
                self.send_headers(200, "application/json; charset=utf-8", len(body),
                                  [("Content-Encoding", "gzip"), ("Vary", "Accept-Encoding")])
                if self.command != "HEAD":
                    self.wfile.write(body)
                return
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return
        super().do_GET()

    def do_POST(self):
        route = self.path.split("?", 1)[0]
        if route != "/api/label" or not self.server.token:
            self.body(b"Not found\n", "text/plain; charset=utf-8", 404)
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= MAX_BODY:
                raise ValueError("body size")
            if not hmac.compare_digest(self.headers.get("X-Label-Token", ""), self.server.token):
                self.body(b'{"error":"bad token"}', "application/json", 403)
                return
            req = json.loads(self.rfile.read(n))
            key, said = req["key"], req.get("said")
            legal = self.server.label_keys.get(key)
            if legal is None or (said is not None and said not in legal):
                raise ValueError("unknown key or value")
            self.server.labels.put(key, said)
            self.body(json.dumps({"ok": True, "key": key, "said": said}).encode(), "application/json")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            self.body(b'{"error":"bad request"}', "application/json", 400)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True


def main():
    import gzip
    ap = argparse.ArgumentParser(description="Pronunciation results explorer (allowlisted audio only)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18770)
    ap.add_argument("--judge", action="store_true", help="enable recording listener labels (prints a token)")
    ap.add_argument("--token", default=None, help="label token (default: random)")
    args = ap.parse_args()
    if not (ASSETS / "phone.json").exists():
        ap.exit(1, "Missing assets: run scripts/results_doc/build_gop_explorer_assets.py first\n")
    data, audio, label_keys = build_data(args.judge)
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    server = ThreadingHTTPServer((args.host, args.port), ExplorerHandler)
    server.page_body = (HERE / "gop_explorer.html").read_bytes()
    server.data_body, server.data_gzip = body, gzip.compress(body, compresslevel=6, mtime=0)
    server.audio_files, server.label_keys = audio, label_keys
    server.labels = LabelStore(LABELS)
    server.token = (args.token or secrets.token_urlsafe(12)) if args.judge else None
    host, port = server.server_address[:2]
    print(f"pronunciation explorer → http://{host}:{port}/", flush=True)
    print(f"{len(data['homograph'])} homographs · {len(data.get('phone', {}).get('items', []))} "
          f"phone-edit sentences · {len(audio):,} audio files · {len(label_keys):,} labelable · "
          f"metadata {len(body) / 1e6:.1f} MB ({len(server.data_gzip) / 1e6:.1f} MB gzip)", flush=True)
    if server.token:
        print(f"label recording ON -> {LABELS}\nlabel token: {server.token}", flush=True)
    else:
        print("label recording off (read-only); pass --judge to enable", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping explorer.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
