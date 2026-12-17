"""Unit tests for scripts/gen/generate_fish.py (the Fish Audio hosted-API client).

Run from the repo root with either:
    python -m tests.test_generate_fish
    python tests/test_generate_fish.py

Covers the request the client builds (MessagePack body with the reference clip as
raw bytes and its transcript, the `model` header, the normalization `language` tag
only where S3 Pro has a normalizer), the error path (HTTP status and body kept in
the message, permanent 4xx not retried, 429 retried), and an end-to-end run of
main() against a fake API: wavs, voices.txt and gen_meta.json written, an existing
wav skipped, and a payment error stopping the run without sending the rest.
No GPU, no network.
"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import msgpack
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.gen import generate_fish as fish  # noqa: E402


def wav_bytes(seconds=0.25, sr=44100):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * sr), dtype="float32"), sr, format="WAV",
             subtype="PCM_16")
    return buf.getvalue()


class FakeResponse:
    def __init__(self, status=200, content=b"", text=""):
        self.status_code = status
        self.content = content
        self.text = text
        self.headers = {}


class BuildPayloadTest(unittest.TestCase):
    def test_inline_reference_and_format(self):
        p = fish.build_payload("Hello there.", b"RIFFxxxx", "The prompt.", "en")
        self.assertEqual(p["text"], "Hello there.")
        self.assertEqual(p["references"], [{"audio": b"RIFFxxxx", "text": "The prompt."}])
        self.assertEqual(p["format"], "wav")
        self.assertEqual(p["language"], "en")
        # Nothing the benchmark does not set: sampling, sample rate and latency stay
        # at the provider default.
        self.assertEqual(set(p), {"text", "references", "format", "language"})

    def test_language_only_where_normalizer_exists(self):
        for lang in ("en", "zh", "ja", "ko", "es", "fr", "de", "pt", "ru", "ar", "hi"):
            self.assertEqual(fish.build_payload("t", b"a", "r", lang)["language"], lang)
        for lang in ("yue", "sw", "th", "fil", "nb", None):
            self.assertNotIn("language", fish.build_payload("t", b"a", "r", lang))

    def test_latency_only_when_asked(self):
        self.assertNotIn("latency", fish.build_payload("t", b"a", "r", "en"))
        self.assertEqual(fish.build_payload("t", b"a", "r", "en", "normal")["latency"], "normal")

    def test_text_bytes_counts_utf8(self):
        texts = {"a": "abc", "b": "สวัสดี", "c": "ignored"}
        self.assertEqual(fish.text_bytes(texts, ["a", "b"]), 3 + len("สวัสดี".encode("utf-8")))


class SynthTest(unittest.TestCase):
    HEADERS = {"Authorization": "Bearer k", "Content-Type": "application/msgpack",
               "model": "s3-pro"}

    def test_body_is_msgpack_with_raw_audio_bytes(self):
        audio = bytes(range(256)) * 4   # not valid UTF-8: must travel as bin
        payload = fish.build_payload("Target.", audio, "Prompt.", "ja")
        with mock.patch.object(fish.requests, "post",
                               return_value=FakeResponse(200, b"AUDIO")) as post:
            out = fish.synth(self.HEADERS, payload, 30, 3, 0.0)
        self.assertEqual(out, b"AUDIO")
        (url,), kw = post.call_args
        self.assertEqual(url, "https://api.fish.audio/v1/tts")
        self.assertEqual(kw["headers"]["model"], "s3-pro")
        self.assertEqual(kw["headers"]["Content-Type"], "application/msgpack")
        sent = msgpack.unpackb(kw["data"], raw=False)
        self.assertEqual(sent["text"], "Target.")
        self.assertEqual(sent["references"][0]["audio"], audio)
        self.assertIsInstance(sent["references"][0]["audio"], bytes)
        self.assertEqual(sent["references"][0]["text"], "Prompt.")
        self.assertEqual(sent["language"], "ja")

    def test_permanent_error_keeps_status_and_body_and_is_not_retried(self):
        resp = FakeResponse(402, text='{"message": "Insufficient balance"}')
        with mock.patch.object(fish.requests, "post", return_value=resp) as post:
            with self.assertRaises(fish.FishHTTPError) as cm:
                fish.synth(self.HEADERS, fish.build_payload("t", b"a", "r"), 30, 5, 0.0)
        self.assertEqual(post.call_count, 1)
        self.assertIn("HTTP 402", str(cm.exception))
        self.assertIn("Insufficient balance", str(cm.exception))
        self.assertEqual(fish.http_status_of(cm.exception), 402)

    def test_429_is_retried(self):
        seq = [FakeResponse(429, text="too many"), FakeResponse(503, text="busy"),
               FakeResponse(200, b"AUDIO")]
        with mock.patch.object(fish.requests, "post", side_effect=seq) as post, \
                mock.patch("utils.genclient.time.sleep"):
            out = fish.synth(self.HEADERS, fish.build_payload("t", b"a", "r"), 30, 5, 0.0)
        self.assertEqual(out, b"AUDIO")
        self.assertEqual(post.call_count, 3)

    def test_empty_body_is_an_error(self):
        with mock.patch.object(fish.requests, "post", return_value=FakeResponse(200, b"")), \
                mock.patch("utils.genclient.time.sleep"):
            with self.assertRaises(RuntimeError):
                fish.synth(self.HEADERS, fish.build_payload("t", b"a", "r"), 30, 2, 0.0)


class MainTest(unittest.TestCase):
    """main() against a fake API, on a three-utterance set under a benchmark language."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data = root / "data" / "fr"
        (self.data / "waveform").mkdir(parents=True)
        self.out = root / "out" / "fr"
        self.clips = {}
        with open(self.data / "text", "w", encoding="utf-8") as ft, \
                open(self.data / "prompt_text", "w", encoding="utf-8") as fp, \
                open(self.data / "prompt_wav.scp", "w", encoding="utf-8") as fs:
            for i in (1, 2, 3):
                uid = f"uttid_{i}"
                clip = self.data / "waveform" / f"prompt_audio_{i}.wav"
                clip.write_bytes(wav_bytes(0.1 * i, 16000))
                self.clips[uid] = clip.read_bytes()
                ft.write(f"{uid} Phrase cible numéro {i}.\n")
                fp.write(f"{uid} Texte du prompt {i}.\n")
                fs.write(f"{uid} {clip}\n")

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, post, *extra):
        argv = ["generate_fish.py", "--data-dir", str(self.data), "--out-dir", str(self.out),
                "--workers", "1", "--retries", "1", *extra]
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.dict(os.environ, {"FISH_API_KEY": "test-key"}), \
                mock.patch.object(fish.requests, "post", side_effect=post), \
                redirect_stdout(buf):
            try:
                fish.main()
                code = 0
            except SystemExit as e:
                code = e.code
        return code, buf.getvalue()

    def test_generates_and_resumes(self):
        seen = []

        def post(url, headers=None, data=None, timeout=None):
            seen.append((headers, msgpack.unpackb(data, raw=False)))
            return FakeResponse(200, wav_bytes())

        code, log = self.run_main(post)
        self.assertEqual(code, 0)
        self.assertEqual(len(seen), 3)
        for headers, body in seen:
            self.assertEqual(headers["Authorization"], "Bearer test-key")
            self.assertEqual(headers["model"], "s3-pro")
            self.assertEqual(body["language"], "fr")
        by_text = {b["text"]: b for _, b in seen}
        ref = by_text["Phrase cible numéro 2."]["references"][0]
        self.assertEqual(ref["audio"], self.clips["uttid_2"])
        self.assertEqual(ref["text"], "Texte du prompt 2.")
        for i in (1, 2, 3):
            info = sf.info(str(self.out / "wavs" / f"uttid_{i}.wav"))
            self.assertEqual((info.samplerate, info.channels), (44100, 1))
        voices = (self.out / "voices.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(voices[1], "uttid_2\tprompt_audio_2\tfr")
        meta = json.loads((self.out / "gen_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["model"], "s3-pro")
        self.assertEqual(meta["language_sent"], "fr")
        self.assertIsNone(meta["seed"])
        self.assertNotIn("test-key", json.dumps(meta))
        nbytes = sum(len(f"Phrase cible numéro {i}.".encode("utf-8")) for i in (1, 2, 3))
        self.assertIn(f"to generate: 3 utterances, {nbytes} UTF-8 bytes", log)

        # Re-run with one wav missing: only that utterance is sent, and only it is priced.
        os.unlink(self.out / "wavs" / "uttid_3.wav")
        seen.clear()
        code, log = self.run_main(post)
        self.assertEqual(code, 0)
        self.assertEqual([b["text"] for _, b in seen], ["Phrase cible numéro 3."])
        self.assertIn("to generate: 1 utterances", log)

    def test_free_model_header(self):
        seen = []

        def post(url, headers=None, data=None, timeout=None):
            seen.append(headers["model"])
            return FakeResponse(200, wav_bytes())

        code, log = self.run_main(post, "--model", "s3-pro-free", "--limit", "1")
        self.assertEqual(code, 0)
        self.assertEqual(seen, ["s3-pro-free"])
        self.assertIn("$0.00 at list price", log)

    def test_payment_error_stops_the_run(self):
        calls = []

        def post(url, headers=None, data=None, timeout=None):
            calls.append(1)
            return FakeResponse(402, text="Insufficient balance")

        code, log = self.run_main(post)
        self.assertEqual(len(calls), 1)            # the other two were never sent
        self.assertIn("HTTP 402", str(code))
        self.assertIn("not sent", log)
        self.assertEqual(list((self.out / "wavs").glob("*.wav")), [])

    def test_missing_key_exits(self):
        with mock.patch.object(sys, "argv", ["generate_fish.py", "--data-dir", str(self.data),
                                             "--out-dir", str(self.out)]), \
                mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as cm:
                fish.main()
        self.assertIn("FISH_API_KEY", str(cm.exception.code))


if __name__ == "__main__":
    unittest.main()
