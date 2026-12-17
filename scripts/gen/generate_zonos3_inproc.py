"""Generate ZONOS3 Mini audio in-process (zonos2.tts.llm.TTSLLM) for a ZTTS3-Eval test set, one request per item.

Runs in the ZONOS3 interpreter (configure ZONOS3_ENV / ZONOS3_RELEASE_LM; scripts/gen/run_zonos3_inproc.sh does that). Stdlib-only imports
from this repo (utils.genclient), the same pattern as scripts/gen/generate_zonos2.py.

Sampling is the release ZTTS2 eval policy of sgl_frozen_arch_20261012/scripts/generate_codes_sgl.py: T 0.75, top-k 80,
top-p 0.69, repetition 96 x 2.4 on 6 codebooks, speaker CFG 1, raw reference prefix, 3 frames (0.2 s) of codec silence
prefilled into the audio stream, text normalization on. Decode runs in CUDA graphs (token-identical to eager decode;
--eager turns them off).

Modes
  default   one request per item, no guardrail.
  --laci    LACI (arXiv 2609.16989; zonos2.tts.laci, the same code the server runs for laci=true): the scheduler watches
            the alignment heads in --heads, detects skips / hallucinations / truncation, rolls back, reseeds and
            regenerates under an ACI attention mask until the detection point is passed, and stops when the last text
            bin has been read. A rolled-back request re-joins the running batch at once.

Outputs under --out-dir: wavs/<uid>.wav (44.1 kHz), codes/<uid>.npy (aligned int16), gen_meta.json and, with --laci,
laci/<uid>.json (the scheduler's LACI record).
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.genclient import apply_limit, load_test_set, save_wav_atomic, write_gen_meta  # noqa: E402

SR = 44100
#: Test-set language (data dir basename) -> the runtime's language code (text normalization).
LANGS = {"en": "en_us", "zh": "cmn"}
POLICY = dict(temperature=0.75, topk=80, top_p=0.69, repetition_window=96, repetition_penalty=2.4,
              repetition_codebooks=6)
#: Text tokens per request the LACI decode graphs read (the longest oration span so far: 1965 zh tokens); a longer
#: text runs its batch's probed steps eager.
PROBE_MAX_TEXT = 2048


def heads_path(lang):
    """assets/laci alignment-head file of a language (the English file keeps its original name)."""
    return str(REPO / "assets/laci" / ("zonos3_mini_mect60k_heads.json" if lang == "en"
                                       else f"zonos3_mini_mect60k_heads_{lang}.json"))


class Zonos3:
    """The loaded engine plus the stream helpers shared by generation and head discovery."""

    def __init__(self, model_path, batch, silence_prefill=3, memory_ratio=0.6, graphs=True, laci_heads=None):
        import torch
        from zonos2.tts.llm import TTSLLM
        from zonos2.tts.prompt import TTSPromptConfig, silence_rows_from_codes

        self.torch = torch
        t0 = time.time()
        # Decode CUDA graphs reproduce eager decode token for token; with LACI heads they also carry the alignment
        # readout (zonos2.tts.laci runs inside the scheduler). graphs=False runs eager (invariance checks).
        self.tts = TTSLLM(model_path, decode_audio=True, max_running_req=batch, attention_backend="fa",
                          cache_type="naive", memory_ratio=memory_ratio, laci_heads=dict(laci_heads or {}),
                          align_probe_max_text=PROBE_MAX_TEXT if laci_heads else 0,
                          **({} if graphs else {"cuda_graph_max_bs": 0}))
        cfg = self.tts.engine.model_config
        self.C, self.size, self.eoa, self.pad = cfg.n_codebooks, cfg.codebook_size, cfg.eoa_id, cfg.audio_pad_id
        self.text_pad = int(cfg.text_vocab)
        frame = json.loads(Path(os.environ["ZONOS2_SILENCE_FRAME_JSON"]).read_text())
        assert frame["codec"] == cfg.audio_codec and len(frame["frame"]) == self.C, frame
        self.silence = silence_rows_from_codes(
            torch.tensor(frame["frame"], dtype=torch.int32), silence_prefill,
            TTSPromptConfig(n_codebooks=self.C, audio_pad_id=self.pad, text_vocab=self.text_pad,
                            prepend_silence=False))
        self.n_sil = int(self.silence.shape[0])
        print(f"engine ready in {time.time() - t0:.0f}s: {cfg.audio_codec}, {self.n_sil} silence prefill rows",
              flush=True)

    def reference(self, wav_path):
        import soundfile as sf

        wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        return self.tts.encode_reference(self.torch.from_numpy(wav.T.copy()), int(sr))

    def params(self, seed, max_tokens):
        from zonos2.message.tts import TTSSamplingParams

        return TTSSamplingParams(**POLICY, seed=seed, max_tokens=max_tokens, speaker_cfg_scale=1.0)

    def rows(self, audio_tokens):
        """Generated audio frames -> int32 [T, C + 1] stream rows (text column = the text pad)."""
        torch = self.torch
        a = torch.tensor(audio_tokens, dtype=torch.int32).reshape(-1, self.C)
        return torch.cat((a, torch.full((a.shape[0], 1), self.text_pad, dtype=torch.int32)), dim=1)

    def finalize(self, stream, eos):
        """Stream rows (silence + generated, [T, C + 1]) and the stream eos row (None = cap hit, keep all) ->
        (aligned int16 codes [T', C], float32 audio)."""
        from zonos2.tokenizer.vocoder import shear_up

        torch = self.torch
        aligned = shear_up(stream[:, :self.C].to(torch.int64), self.pad)
        if eos is not None:
            aligned = aligned[:max(0, int(eos))]
        valid = ((aligned >= 0) & (aligned < self.size)).all(dim=1)
        kept = int(valid.to(torch.int64).cumprod(0).sum()) if aligned.shape[0] else 0
        aligned = aligned[:kept]
        if kept == 0:
            raise RuntimeError("no valid audio frames")
        audio = self.tts._vocoder.decode_all(aligned.unsqueeze(0).cuda(), apply_shear_up=False)[0]
        return aligned.numpy().astype("int16"), audio.float().cpu().numpy().reshape(-1)


def save_item(out_dir, uid, codes, audio):
    import numpy as np

    os.makedirs(os.path.join(out_dir, "codes"), exist_ok=True)
    tmp = os.path.join(out_dir, "codes", uid + ".tmp.npy")
    np.save(tmp, codes)
    os.replace(tmp, os.path.join(out_dir, "codes", uid + ".npy"))
    return save_wav_atomic(audio, SR, os.path.join(out_dir, "wavs", uid + ".wav"))


def generate(z, args, items):
    """One request per item (under LACI with --laci); items = [(uid, text, ref_wav_path)]."""
    began = time.time()
    if args.laci:
        os.makedirs(os.path.join(args.out_dir, "laci"), exist_ok=True)
    for s in range(0, len(items), args.batch):
        chunk = items[s:s + args.batch]
        refs = [z.reference(p) for _, _, p in chunk]
        res = z.tts.generate([t for _, t, _ in chunk], z.params(args.seed, args.max_tokens), decode_audio=False,
                             language=args.server_lang, text_normalization=args.text_norm, speaker_reference_codes=refs,
                             audio_prefill_rows=[z.silence] * len(chunk), laci=bool(args.laci))
        for (uid, _, _), r in zip(chunk, res):
            stream = z.torch.cat((z.silence, z.rows(r["audio_tokens"])), dim=0)
            eos = None if r["eos_frame"] is None else int(r["eos_frame"]) + z.n_sil
            codes, audio = z.finalize(stream, eos)
            dur = save_item(args.out_dir, uid, codes, audio)
            line = f"{uid}: {len(r['audio_tokens'])} rows, eos={eos}, {dur:.1f}s"
            if args.laci:
                rec = dict(uid=uid, seed=args.seed, **r["laci"], duration_s=round(dur, 2))
                tmp = os.path.join(args.out_dir, "laci", uid + ".json.tmp")
                Path(tmp).write_text(json.dumps(rec, indent=1) + "\n")
                os.replace(tmp, os.path.join(args.out_dir, "laci", uid + ".json"))
                line += f", laci end={rec['end']} attempts={rec['attempts']} (generated {rec['generated_total']})"
            print(line, flush=True)
        print(f"{s + len(chunk)}/{len(items)} done, elapsed {time.time() - began:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Generate ZONOS3 Mini audio (in-process).")
    ap.add_argument("--data-dir", required=True, help="test-set dir with 'text' and 'prompt_wav.scp' (en, zh)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--laci", action="store_true", help="LACI guardrail")
    ap.add_argument("--heads", default=None, help="alignment-head JSON (default: the language's assets/laci file)")
    ap.add_argument("--max-tokens", type=int, default=9000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--model-path", default=os.environ.get("ZONOS3_RELEASE_LM"))
    ap.add_argument("--silence-prefill", type=int, default=3)
    ap.add_argument("--eager", action="store_true", help="decode without CUDA graphs (token-identical, slower)")
    ap.add_argument("--text-norm", action=argparse.BooleanOptionalAction, default=True,
                    help="the runtime's NeMo text normalization before synthesis (release default: on)")
    args = ap.parse_args()

    lang = os.path.basename(os.path.normpath(args.data_dir))
    if lang not in LANGS:
        sys.exit(f"error: supported languages are {', '.join(LANGS)} (data dir {args.data_dir!r})")
    args.server_lang = LANGS[lang]
    if args.heads is None:
        args.heads = heads_path(lang)
    if not args.model_path:
        sys.exit("error: no model path (set ZONOS3_RELEASE_LM or pass --model-path)")

    texts, prompts, _, uids = load_test_set(args.data_dir, need_prompt_text=False)
    uids = apply_limit(uids, args.limit)
    wav_dir = os.path.join(args.out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    todo = [u for u in uids if args.overwrite or not os.path.exists(os.path.join(wav_dir, u + ".wav"))]
    print(f"{len(uids)} items, {len(uids) - len(todo)} already generated, {len(todo)} to do", flush=True)

    laci_cfg = None
    if args.laci:
        from zonos2.tts.laci import LaciConfig
        laci_cfg = asdict(LaciConfig())
    if args.overwrite or not os.path.exists(os.path.join(args.out_dir, "gen_meta.json")):
        write_gen_meta(
            args.out_dir, model="zonos3", checkpoint=args.model_path, seed=args.seed, max_tokens=args.max_tokens,
            **POLICY, speaker_mode="reference", silence_prefill_frames=args.silence_prefill,
            text_normalization=args.text_norm,
            cuda_graphs=not args.eager, align_probe_max_text=PROBE_MAX_TEXT if args.laci else 0,
            laci=bool(args.laci), heads=args.heads if args.laci else None, laci_config=laci_cfg)
    if not todo:
        return

    z = Zonos3(args.model_path, args.batch, args.silence_prefill, graphs=not args.eager,
               laci_heads={args.server_lang: args.heads} if args.laci else None)
    generate(z, args, [(u, texts[u], prompts[u]) for u in todo])
    print(f"GENERATE_DONE {len(todo)}", flush=True)


if __name__ == "__main__":
    main()
