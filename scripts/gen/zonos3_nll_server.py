#!/usr/bin/env python3
"""Teacher-forced NLL server over a zonos3 artifact on one GPU, with the ZONOS3-Small engine's own LM kernels.

Runs under ZONOS3-Small's venv with the pinned `zonos3` package on PYTHONPATH ($ZONOS3_ENV
`z3f_zonos3_env`); its client is the `zonos3_lm` likelihood backend (utils/likelihood_backend.py). The model is
`zonos3.lm.LM` as the engine loads it (dense bf16, experts int8 with one fp32 scale per row) plus the refcomp
weights; one request at a time, stdlib HTTP:

  GET  /meta       step, artifact, runtime, ptq
  POST /nll        {"text", "target": [[int]*10]*T, "ref": [[int]*10]*F | null}
                   -> {"frame_nll": [[float]*10]*T, "eos_nll", "prompt_len", "text_tokens"}
  POST /shutdown

Sequence = `zonos3.prompt.tts` (chat format v1: <system><tts> [<speaker:1><audio> ctx(x2)] <user> text
<assistant><audio>) followed by the target as a closed span (delay shear, then the EOA flush). It is prefilled
through `LM.prefill` in chunks of `max_prefill_rows` on one slot, the reference rows coming from `refcomp_rows` as in
the engine's `Replica._prepare`; after each chunk the final hidden of its scored rows is taken with `LM._final` (the
engine's own final AttnRes mix + out_norm, here on chosen rows) and projected through the audio head, softcapped
(`loss_softcap`). The logits of row audio_row+t+k score frame t / codebook k, row audio_row+T scores codebook 0's
EOA, with the pad id masked as in training (`LMTransformer.valid_audio_logits`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from torch.nn import functional as F

import zonos3
from zonos3 import prompt, safetensors
from zonos3.config import ModelConfig
from zonos3.lm import AUDIO, LM, PAGE, PrefillItem
from zonos3.refcomp import refcomp_rows
from zonos3.tokenizer import SuperBPE


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Scorer:
    def __init__(self, artifact: Path):
        self.artifact = artifact
        self.config = json.loads((artifact / "config.json").read_text())
        self.cfg = cfg = ModelConfig.from_params(self.config["model"])
        self.tok = SuperBPE.load(artifact / "tokenizer.json")
        self.device = torch.device("cuda", 0)
        t0 = time.time()
        # one slot with pages for a whole max_seqlen sequence; prefill chunks of the engine's default size
        self.lm = LM.load(artifact, (0,), "q8", max_streams=1, kv_pages=cfg.max_seqlen // PAGE)
        self.lm._ensure_final_buffers()
        with safetensors.open(artifact / "refcomp.safetensors") as f:
            self.refcomp = {k: f.read(k).to(self.device) for k in f.keys()}
        self.C = cfg.n_codebooks
        self.invalid = torch.ones(cfg.audio_vocab, dtype=torch.bool, device=self.device)
        self.invalid[:cfg.codebook_size] = False
        self.invalid[cfg.eoa_id] = False
        log(f"ready in {time.time() - t0:.0f}s: {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated")
        source = Path(zonos3.__file__).resolve().parents[1] / "SOURCE.txt"
        self.meta = {
            "step": self.config.get("step"), "artifact": str(artifact), "run": self.config.get("name"),
            "runtime": {"package": "zonos3", "commit": source.read_text().strip() if source.exists() else None,
                        "forward": "zonos3.lm.LM prefill (engine kernels)", "dtype": "bf16"},
            "params_b": 61.378, "active_params_b": 4.086,
            "ptq": {"format": "int8 symmetric RTN, one fp32 scale per row (zonos3.convert q8), experts only"},
        }

    def _hidden(self, rows: prompt.Rows, lo_row: int, hi_row: int) -> torch.Tensor:
        """Final hidden [hi_row - lo_row, D] (bf16) of rows [lo_row, hi_row) of ``rows``, prefilled on slot 0."""
        lm, dev = self.lm, self.device
        override = idx = None
        if rows.ctx:
            override = refcomp_rows(self.refcomp, [(s.codes, s.x) for s in rows.ctx], self.cfg, dev,
                                    rope=lm.first.rope)
            idx = torch.cat([torch.arange(s.row, s.row + s.rows) for s in rows.ctx])
        n, step, out = int(rows.tokens.shape[0]), lm.max_prefill_rows, []
        try:
            for lo in range(0, n, step):
                hi = min(n, lo + step)
                ov = ov_rows = None
                if idx is not None:
                    m = (idx >= lo) & (idx < hi)
                    if bool(m.any()):
                        ov, ov_rows = override[m.to(dev)], idx[m] - lo
                lm.prefill([PrefillItem(0, rows.tokens[lo:hi], ov, ov_rows)])
                s0, s1 = max(lo, lo_row), min(hi, hi_row)
                if s0 < s1:
                    sel = torch.arange(s0 - lo, s1 - lo, dtype=torch.int32, device=dev)
                    lm._final(lm.prefill_ws[-1], sel, s1 - s0)
                    out.append(lm.hidden[:s1 - s0].clone())
        finally:
            lm.release(0)
        return torch.cat(out)

    @torch.inference_mode()
    def nll(self, text: str, target: list, ref: list | None) -> dict:
        tgt = torch.tensor(target, dtype=torch.long)
        voices = (prompt.Reference(torch.tensor(ref, dtype=torch.long)),) if ref else ()
        p = prompt.tts(self.tok, text, voices=voices)
        audio_row = prompt.count_rows(p.ops) - 1
        rows = prompt.build_rows(p.ops + [prompt.Span(tgt, closed=True)])
        T, C, cap = int(tgt.shape[0]), self.C, self.cfg.loss_softcap
        h = self._hidden(rows, audio_row, audio_row + T + C)                     # [T+C, D]
        logits = F.linear(h, self.lm.head[AUDIO]).float().view(T + C, C, -1)
        logits = (cap * torch.tanh(logits / cap)).masked_fill(self.invalid, float("-inf"))
        logp = torch.log_softmax(logits, dim=-1)                                  # [T+C, C, V]
        t = torch.arange(T, device=self.device)[:, None]
        k = torch.arange(C, device=self.device)[None, :]
        frame_nll = -logp[t + k, k.expand(T, C), tgt.to(self.device)]             # [T, C]
        eos_nll = -logp[T, 0, self.cfg.eoa_id]
        return {"frame_nll": frame_nll.cpu().tolist(), "eos_nll": float(eos_nll), "prompt_len": audio_row + 1,
                "text_tokens": len(self.tok.chat_text_ids(text))}


def make_handler(scorer: Scorer):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/meta":
                self._reply(200, scorer.meta)
            else:
                self._reply(404, {"error": f"no route {self.path}"})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/nll":
                    self._reply(200, scorer.nll(req["text"], req["target"], req.get("ref")))
                elif self.path == "/shutdown":
                    self._reply(200, {"ok": True})
                    self.server.stopping = True
                else:
                    self._reply(404, {"error": f"no route {self.path}"})
            except Exception as e:  # noqa: BLE001 - reported to the client; the server keeps serving
                self._reply(500, {"error": repr(e)})

        def log_message(self, fmt, *args):
            pass

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", required=True, type=Path)
    ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args()
    torch.cuda.set_device(0)
    scorer = Scorer(a.artifact)
    server = HTTPServer(("127.0.0.1", a.port), make_handler(scorer))
    server.stopping = False
    log(f"serving {a.artifact} (step {scorer.meta['step']}) on 127.0.0.1:{a.port}")
    while not server.stopping:
        server.handle_request()
    server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
