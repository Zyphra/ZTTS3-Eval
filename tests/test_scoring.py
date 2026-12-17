"""Unit tests for the benchmark scoring changes.

No GPU, no network. Run from anywhere:
    .venv/bin/python -m unittest discover -s tests -t . -p 'test_*.py' -v

Pins: digit expansion on both sides of the WER text prep, near-duplicate matching, ASR
routing (omniASR -> Qwen3-ASR -> Whisper, and its hard failure without a Whisper
server), the benchmark contract (baskets, scorer pins), the footer stamps that
build_results refuses to aggregate without, the per-mode score kinds, and the
sentence-clustered bootstrap.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils import average_wer, benchmark  # noqa: E402
from utils.text_norm import (KNOWN_LANGS, NUM2WORDS_LANGS, near_duplicate,  # noqa: E402
                             prepare)

PY = sys.executable


def _env(**over):
    env = dict(os.environ)
    env.pop("WHISPER_BASE_URL", None)
    env.pop("FLUID_BASE_URL", None)
    env.update(over)
    return env


class NumberExpansionTest(unittest.TestCase):
    def test_digits_become_words_on_both_sides(self):
        a = prepare("It costs 20 dollars on the 12th, 1,000 in 1999", "en")
        b = prepare("it costs twenty dollars on the twelfth one thousand in "
                    "nineteen ninety-nine", "en")
        self.assertEqual(a, b)

    def test_unsupported_language_keeps_digits(self):
        rest = sorted(KNOWN_LANGS - NUM2WORDS_LANGS)
        if not rest:
            self.skipTest("num2words covers every benchmark language")
        self.assertIn("12", prepare("abc 12 def", rest[0]).split())


class NearDuplicateTest(unittest.TestCase):
    def test_case_and_punctuation_only(self):
        self.assertTrue(near_duplicate("Hello, world!", "hello world"))

    def test_unrelated_sentences(self):
        self.assertFalse(near_duplicate("The earthquake was centered north of Dillon.",
                                        "Sharks rarely attack humans."))


class RoutingTest(unittest.TestCase):
    def test_backend_per_language(self):
        self.assertEqual(benchmark.asr_backend("en"), "fluid")
        for lang in ("fil", "tl", "de"):
            self.assertEqual(benchmark.asr_backend(lang), "whisper", lang)
        for lang in ("zh", "hi", "yue"):
            self.assertEqual(benchmark.asr_backend(lang), "qwen", lang)

    def test_omniasr_routes_before_whisper(self):
        for lang in ("bn", "kn"):
            self.assertEqual(benchmark.asr_backend(lang), "omniasr", lang)
        self.assertEqual(benchmark.asr_backend("ko"), "qwen")
        # a Qwen override never takes an omniASR language off omniASR
        self.assertEqual(benchmark.asr_backend("bn", qwen_langs={"bn"}), "omniasr")

    def test_qwen_override_takes_english_off_fluid(self):
        # the scorer-swap and second-recogniser controls pin a language to Qwen3-ASR
        self.assertEqual(benchmark.asr_backend("en", qwen_langs={"en"}), "qwen")

    def test_every_route_has_a_pinned_model(self):
        for lang in ("en", "de", "zh", "bn"):
            self.assertIn(benchmark.asr_backend(lang), benchmark.ASR_MODELS, lang)

    def _manifest(self, d):
        m = Path(d) / "manifest"
        m.write_text(f"{d}/does_not_exist.wav|hello world\n", encoding="utf-8")
        return m

    def test_routed_lang_without_its_server_is_a_hard_failure(self):
        # de -> Whisper, en -> fluid-speech-pro: neither may fall back to another ASR
        for lang in ("de", "en"):
            with tempfile.TemporaryDirectory() as d:
                r = subprocess.run([PY, "scripts/score/run_wer.py", str(self._manifest(d)),
                                    f"{d}/out.raw", lang], cwd=REPO, env=_env(ASR_ROUTING="1"),
                                   capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0, lang)
                self.assertFalse(Path(f"{d}/out.raw").exists(), lang)

    def test_missing_wav_is_imputed_and_footer_is_stamped(self):
        with tempfile.TemporaryDirectory() as d:
            raw, wer = f"{d}/out.raw", f"{d}/out.wer"
            r = subprocess.run([PY, "scripts/score/run_wer.py", str(self._manifest(d)), raw, "zh"],
                               cwd=REPO, env=_env(ASR_ROUTING="0"),
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(Path(raw).read_text(encoding="utf-8").split("\t")[3]
                            .startswith("<UNSCOREABLE:missing_wav>"))
            subprocess.run([PY, "utils/average_wer.py", raw, wer], cwd=REPO, check=False,
                           capture_output=True, text=True)
            foot = Path(wer).read_text(encoding="utf-8")
        for line in ("WER_CLIP: 100.0", "N_IMPUTED: 1", "WER_TAIL50: 100.000",
                     "BENCHMARK_VERSION: 1",
                     "ASR: qwen Qwen/Qwen3-ASR-1.7B@7278e1e70fe206f11671096ffdd38061171dd6e5"):
            self.assertIn(line, foot)


class _OomASR(BaseHTTPRequestHandler):
    """An ASR server out of GPU memory: every transcription request is a 400."""
    hits = 0

    def do_POST(self):  # noqa: N802
        type(self).hits += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        out = json.dumps({"error": {"message": (
            "omniASR could not transcribe this audio: OutOfMemoryError: CUDA out of memory. "
            "Tried to allocate 2.00 MiB. GPU 0 has a total capacity of 79.19 GiB of which "
            "151.12 MiB is free.")}}).encode()
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


class ServerOutOfMemoryTest(unittest.TestCase):
    """A server-side CUDA OOM is the harness failing, never the clip: it is retried and
    then left unscored, so the leaf fails coverage instead of scoring maximum error."""

    def test_oom_400_is_retried_and_not_imputed(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _OomASR)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        _OomASR.hits = 0
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "wavs" / "a.wav"
            wav.parent.mkdir()
            sf.write(str(wav), np.zeros(8000, dtype="float32"), 16000)
            manifest = Path(d) / "manifest"
            manifest.write_text(f"{wav}|hello world\n", encoding="utf-8")
            raw, wer = f"{d}/out.raw", f"{d}/out.wer"
            r = subprocess.run(
                [PY, "scripts/score/run_wer.py", str(manifest), raw, "zh"], cwd=REPO,
                env=_env(ASR_ROUTING="0", ASR_RETRIES="1", ASR_RETRY_DELAY="0",
                         ASR_BASE_URL=f"http://127.0.0.1:{server.server_address[1]}/v1"),
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(_OomASR.hits, 2)                       # one retry, no third route
            self.assertEqual(Path(raw).read_text(encoding="utf-8"), "")
            with open(raw + ".meta", encoding="utf-8") as f:
                meta = json.load(f)
            self.assertEqual((meta["n_imputed"], meta["n_transcribed"]), (0, 0))
            self.assertFalse(meta["unscored"][0]["imputed"])
            self.assertIn("OutOfMemoryError", meta["unscored"][0]["reason"])
            self.assertIn("1 dropped (harness failure, not imputed)", r.stdout)
            # Nothing was scored, so aggregation refuses the leaf rather than report it.
            agg = subprocess.run([PY, "utils/average_wer.py", raw, wer], cwd=REPO,
                                 capture_output=True, text=True)
            self.assertNotEqual(agg.returncode, 0)


class ObviousRunawayPrefilterTest(unittest.TestCase):
    """run_wer.py scores an obvious runaway as maximum error without a request."""

    def _fixture(self, d):
        """A generation leaf with one 164 s clip for a one-word text, and a set
        directory of 4 s human reference recordings of the same text."""
        def wav(path, seconds):
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(path), np.zeros(int(seconds * 1000), dtype="float32"), 1000)
        leaf, ref = Path(d) / "results/sys/set_clean/en", Path(d) / "data/set_clean/en"
        wav(leaf / "wavs" / "ran.wav", 164.0)
        (leaf / "gen_meta.json").write_text("{}")
        ref.mkdir(parents=True)
        with open(ref / "prompt_text", "w") as pt, open(ref / "prompt_wav.scp", "w") as scp:
            for i in range(20):
                wav(ref / "waveform" / f"p{i}.wav", 4.0)
                pt.write(f"p{i} abcdefghij\n")
                scp.write(f"p{i} {ref / 'waveform' / f'p{i}.wav'}\n")
        manifest = leaf / "wav_res_ref_text"
        manifest.write_text(f"{leaf / 'wavs' / 'ran.wav'}|abcdefghij\n", encoding="utf-8")
        return manifest, ref

    def _run(self, d, **env):
        manifest, ref = self._fixture(d)
        raw = f"{d}/out.raw"
        # No ASR server exists here: port 9 refuses, so any request is a harness failure.
        r = subprocess.run([PY, "scripts/score/run_wer.py", str(manifest), raw, "zh"], cwd=REPO,
                           env=_env(ASR_ROUTING="0", ASR_BASE_URL="http://127.0.0.1:9/v1",
                                    ASR_RETRIES="0", WER_REF_DIR=str(ref), **env),
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(raw + ".meta", encoding="utf-8") as f:
            return raw, json.load(f)

    def test_obvious_runaway_is_maximum_error_without_a_request(self):
        with tempfile.TemporaryDirectory() as d:
            raw, meta = self._run(d)
            row = Path(raw).read_text(encoding="utf-8").rstrip("\n").split("\t")
            self.assertEqual((row[1], row[3]), ("1.0", "<UNSCOREABLE:RunawayGeneration>"))
            self.assertEqual((meta["n_prefiltered"], meta["n_imputed"], meta["n_transcribed"]),
                             (1, 1, 0))
            self.assertEqual(meta["prefilter"]["rule"], "obvious-runaway-v1")
            unscored = meta["unscored"][0]
            self.assertTrue(unscored["prefiltered"] and unscored["imputed"] and unscored["runaway"])
            wer = f"{d}/out.wer"
            subprocess.run([PY, "utils/average_wer.py", raw, wer], cwd=REPO, check=True,
                           capture_output=True, text=True)
            foot = Path(wer).read_text(encoding="utf-8")
            for line in ("WER_CLIP: 100.0", "N_IMPUTED: 1", "N_PREFILTERED: 1"):
                self.assertIn(line, foot)

    def test_switched_off_the_clip_goes_to_the_asr(self):
        for off in ({"WER_PREFILTER": "0"}, {"WER_IMPUTE": "0"}):
            with tempfile.TemporaryDirectory() as d:
                raw, meta = self._run(d, **off)
                # The request fails on the missing server -- a harness failure, never imputed.
                self.assertEqual(Path(raw).read_text(encoding="utf-8"), "", off)
                self.assertEqual((meta["n_prefiltered"], meta["n_imputed"]), (0, 0), off)
                self.assertIsNone(meta["prefilter"], off)
                self.assertFalse(meta["unscored"][0]["prefiltered"], off)


class ClusteredBootstrapTest(unittest.TestCase):
    def test_single_cluster_has_zero_width(self):
        lo, hi = average_wer.boot_ci95([0, .5, 1, .2], clusters=["a"] * 4)
        self.assertEqual(lo, hi)

    def test_unclustered_matches_the_original_algorithm(self):
        vals = [0.0, 0.1, 0.5, 1.0, 0.2, 0.0, 0.3]
        a = np.asarray(vals, dtype=float)
        rng = np.random.default_rng(7)
        means = a[rng.integers(0, a.size, size=(300, a.size))].mean(axis=1) * 100.0
        want = (round(float(np.percentile(means, 2.5)), 3),
                round(float(np.percentile(means, 97.5)), 3))
        self.assertEqual(average_wer.boot_ci95(vals, 100.0, B=300, seed=7), want)

    def test_clusters_widen_the_interval_when_rows_repeat(self):
        vals = [0.0] * 20 + [1.0] * 20
        keys = [str(i // 4) for i in range(40)]      # 10 sentences x 4 repeats
        plain = average_wer.boot_ci95(vals, B=2000, seed=1)
        clust = average_wer.boot_ci95(vals, B=2000, seed=1, clusters=keys)
        self.assertGreaterEqual(clust[1] - clust[0], plain[1] - plain[0])


class LeafProblemsTest(unittest.TestCase):
    def _leaf(self, d, wer_lines):
        (Path(d) / "wav_res_ref_text.wer").write_text("WER: 1.0\n" + "".join(wer_lines),
                                                       encoding="utf-8")

    def test_unstamped_wer_is_stale(self):
        with tempfile.TemporaryDirectory() as d:
            self._leaf(d, [])
            self.assertTrue(benchmark.leaf_problems(d, "en"))

    def test_current_en_leaf_is_clean_and_wrong_backend_is_not(self):
        v = benchmark.BENCHMARK_VERSION
        with tempfile.TemporaryDirectory() as d:
            self._leaf(d, [f"BENCHMARK_VERSION: {v}\n",
                           f"ASR: {benchmark.expected_asr_stamp('en')}\n"])
            self.assertEqual(benchmark.leaf_problems(d, "en"), [])
            self._leaf(d, [f"BENCHMARK_VERSION: {v}\n",
                           f"ASR: {benchmark.asr_stamp('qwen', *benchmark.ASR_MODELS['qwen'])}\n"])
            self.assertTrue(benchmark.leaf_problems(d, "en"))

    def test_speaker_and_mos_stamps_are_checked(self):
        v = benchmark.BENCHMARK_VERSION
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "spk_simi_scores.txt").write_text(
                f"avg 70.00 60.00\n#BENCHMARK_VERSION: {v}\n#EMBEDDER: other\n")
            self.assertTrue(benchmark.leaf_problems(d, "en"))
            (Path(d) / "spk_simi_scores.txt").write_text(
                f"avg 70.00 60.00\n#BENCHMARK_VERSION: {v}\n"
                f"#EMBEDDER: {benchmark.EXPECTED_EMBEDDER_ID}\n")
            self.assertEqual(benchmark.leaf_problems(d, "en"), [])
            (Path(d) / "sota_mos_mean.txt").write_text("3.0\n")
            self.assertTrue(benchmark.leaf_problems(d, "en"))
            (Path(d) / "sota_mos_ci.txt").write_text(
                f"CI95 1 2 n 3\nBENCHMARK_VERSION: {v}\n"
                f"SOTA_MOS: {benchmark.SOTA_MOS_STAMP}\n")
            self.assertEqual(benchmark.leaf_problems(d, "en"), [])


class FooterReadersTest(unittest.TestCase):
    WER = ("u1\t0.1\tref\thyp\t0\t0\t0.1\n"
           "WER: 9.000, WER_L50: 1.000, WER_CLIP: 8.000\n"         # an earlier run's footer
           "WER: 2.104, WER_L50: 1.950, WER_CLIP: 2.050\n"
           "WER_CI95: [1.799, 2.43], WER_CLIP_CI95: [1.7, 2.4], n: 1279, boot: 10000, seed: 1\n"
           "WER_TAIL50: 0.250\n")

    def test_last_footer_line_wins(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.wer"
            p.write_text(self.WER, encoding="utf-8")
            self.assertEqual(benchmark.wer_footer(p), (2.104, 1.95, 2.05))
            self.assertEqual(benchmark.wer_ci_footer(p), (1.799, 2.43, 1.7, 2.4))
            self.assertEqual(benchmark.tail50_footer(p), 0.25)
            self.assertIsNone(benchmark.wer_footer(Path(d) / "missing.wer"))

    def test_nan_wer_parses_as_nan_and_tail50_nan_is_none(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.wer"
            p.write_text("WER: nan, WER_L50: nan, WER_CLIP: nan\nWER_TAIL50: nan\n")
            wer = benchmark.wer_footer(p)
            self.assertTrue(all(v != v for v in wer))
            self.assertIsNone(benchmark.tail50_footer(p))


class StaleKindsTest(unittest.TestCase):
    """utils.benchmark.stale_kinds: the per-kind resume gate of every scoring loop."""

    def _write_current(self, leaf, kinds):
        v = benchmark.BENCHMARK_VERSION
        files = {
            "wer": ("wav_res_ref_text.wer",
                    "WER: 2.1, WER_L50: 2.1, WER_CLIP: 2.1\nN_SCORED: 100\nN_EXPECTED: 100\n"
                    f"BENCHMARK_VERSION: {v}\nASR: {benchmark.expected_asr_stamp('en')}\n"),
            "spk": ("spk_simi_scores.txt",
                    f"avg 0.00 61.00\n#N_SCORED: 100\n#N_EXPECTED: 100\n#BENCHMARK_VERSION: {v}\n"
                    f"#EMBEDDER: {benchmark.EXPECTED_EMBEDDER_ID}\n"),
            "xutt": ("spk_simi_scores.xutt.txt",
                     f"avg 0.00 55.00\n#BENCHMARK_VERSION: {v}\n"
                     f"#EMBEDDER: {benchmark.EXPECTED_EMBEDDER_ID}\n"),
            "mos": ("sota_mos_ci.txt",
                    f"CI95 3.8 3.9 n 100\nN_SCORED: 100\nN_EXPECTED: 100\n"
                    f"BENCHMARK_VERSION: {v}\nSOTA_MOS: {benchmark.SOTA_MOS_STAMP}\n"),
        }
        for k in kinds:
            name, text = files[k]
            (Path(leaf) / name).write_text(text, encoding="utf-8")
        if "mos" in kinds:
            (Path(leaf) / "sota_mos_mean.txt").write_text("3.85\n")

    def _replace(self, path, old, new):
        path.write_text(path.read_text().replace(old, new))

    def test_current_leaf_in_each_mode(self):
        for mode, kinds, target in (("system", ["wer", "spk", "xutt", "mos"], True),
                                    ("gt_clean", ["wer", "mos"], False),
                                    ("gt_itw", ["wer", "spk", "mos"], False)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as data, \
                    tempfile.TemporaryDirectory() as leaf:
                if target:
                    (Path(data) / "target_wav.scp").write_text("u1 /x.wav\n")
                self._write_current(leaf, kinds)
                self.assertEqual(benchmark.stale_kinds(mode, data, leaf, "en"), [])

    def test_each_broken_kind_is_reported_alone(self):
        with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as leaf:
            self._write_current(leaf, ["wer", "spk", "mos"])
            wer = Path(leaf) / "wav_res_ref_text.wer"
            self._replace(wer, "WER: 2.1,", "WER: nan,")
            self.assertEqual(benchmark.stale_kinds("system", data, leaf, "en"), ["wer"])
            self._write_current(leaf, ["wer"])
            self._replace(Path(leaf) / "spk_simi_scores.txt", "avg 0.00 61.00", "avg 0.00 0.00")
            self.assertEqual(benchmark.stale_kinds("system", data, leaf, "en"), ["spk"])
            self._write_current(leaf, ["spk"])
            self._replace(Path(leaf) / "sota_mos_ci.txt", "N_SCORED: 100", "N_SCORED: 97")
            self.assertEqual(benchmark.stale_kinds("system", data, leaf, "en"), ["mos"])

    def test_gt_clean_never_asks_for_speaker_scores(self):
        with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as leaf:
            (Path(data) / "target_wav.scp").write_text("u1 /x.wav\n")
            self.assertEqual(benchmark.stale_kinds("gt_clean", data, leaf, "en"), ["wer", "mos"])
            self.assertEqual(benchmark.stale_kinds("system", data, leaf, "en"),
                             ["wer", "spk", "xutt", "mos"])


class BenchmarkContractTest(unittest.TestCase):
    def test_version_and_baskets(self):
        self.assertEqual(benchmark.BENCHMARK_VERSION, "1")
        self.assertEqual(len(benchmark.langs_for("clean")), 48)
        self.assertEqual(len(benchmark.langs_for("in-the-wild")), 48)
        self.assertEqual(benchmark.langs_for("clean_mini"), benchmark.CLEAN_PANEL_LANGS)
        self.assertTrue(set(benchmark.CLEAN_PANEL_LANGS) < set(benchmark.CLEAN_LANGS))
        with self.assertRaises(KeyError):
            benchmark.langs_for("entity_clean")

    def test_embedder_pin_is_the_scorer_default(self):
        from utils import mect_embedder
        self.assertEqual(benchmark.EXPECTED_EMBEDDER_ID,
                         mect_embedder.embedder_id(mect_embedder.PRIMARY))

    def test_sota_mos_stamp_names_a_pinned_revision(self):
        repo, rev = benchmark.SOTA_MOS_STAMP.split("@")
        self.assertEqual(repo, benchmark.SOTA_MOS_REPO)
        self.assertRegex(rev, r"^[0-9a-f]{40}$")


class ExpectedKindsTest(unittest.TestCase):
    def test_xutt_only_with_a_target_recording(self):
        with tempfile.TemporaryDirectory() as data:
            self.assertEqual(benchmark.expected_kinds("system", data), ["wer", "spk", "mos"])
            (Path(data) / "target_wav.scp").write_text("u1 /x.wav\n")
            self.assertEqual(benchmark.expected_kinds("system", data),
                             ["wer", "spk", "xutt", "mos"])

    def test_ground_truth_modes(self):
        with tempfile.TemporaryDirectory() as data:
            self.assertEqual(benchmark.expected_kinds("gt_clean", data), ["wer", "mos"])
            self.assertEqual(benchmark.expected_kinds("gt_itw", data), ["wer", "spk", "mos"])


class SplitHalfGeometryTest(unittest.TestCase):
    def test_w2_fair_of_identical_samples_sits_at_the_ceiling(self):
        from scripts.prosody import common
        ref = np.random.default_rng(0).normal(15, 3, 1000)
        self.assertEqual(common.w2(ref, ref), 0.0)
        ratio = common.w2_fair(ref, ref) / common.ceiling(ref)
        self.assertTrue(0.5 < ratio < 2, ratio)


class CharSecContentFilterTest(unittest.TestCase):
    # char/s divides the TARGET text by the duration, so a truncated or runaway
    # utterance reads as a pace error: only the ones the ASR heard (WER <= MAX_WER) count.
    def _leaf(self, d, wers):
        wavs = Path(d) / "wavs"
        wavs.mkdir()
        lines = []
        for i, w in enumerate(wers, 1):
            sf.write(wavs / f"uttid_{i}.wav", np.zeros(1600, np.float32), 16000)
            if w is not None:
                lines.append(f"{wavs}/uttid_{i}.wav\t{w}\tref\thyp\n")
        if lines:
            (Path(d) / "wav_res_ref_text.wer.raw").write_text("".join(lines))
        return str(wavs)

    def test_only_utterances_the_asr_heard_are_scored(self):
        from scripts.prosody import common
        with tempfile.TemporaryDirectory() as d:
            files, share = common.heard_files(self._leaf(d, [0.0, common.MAX_WER, 0.75, None]))
        self.assertEqual([Path(f).stem for f in files], ["uttid_1", "uttid_2"])
        self.assertAlmostEqual(share, 0.5)

    def test_untranscribed_leaf_gets_no_char_s(self):
        from scripts.prosody import common
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(common.heard_files(self._leaf(d, [None, None])), ([], 0.0))

    def test_duration_cache_rereads_a_regenerated_wav(self):
        # The per-leaf cache must not serve a stale duration after a wav is regenerated
        # in place (same name, new audio): rebuilds would silently keep the old char/s.
        from scripts.prosody import speaking_rate_dist as sr
        full = lambda w, pad_s=None: (0, len(w))               # the VAD sees speech end to end
        tone = lambda s: (0.3 * np.sin(2 * np.pi * 200 * np.arange(int(s * 16000)) / 16000)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch("utils.vad.load"), mock.patch("utils.vad.speech_span", full):
            wavs = Path(d) / "leaf" / "wavs"
            wavs.mkdir(parents=True)
            p = str(wavs / "uttid_1.wav")
            sf.write(p, tone(1.0), 16000)
            first = sr.durations([p], 1)[p][0]
            self.assertTrue((Path(d) / "leaf" / "speaking_rate_durations.tsv").is_file())
            self.assertEqual(sr.durations([p], 1)[p][0], first)        # served from the cache
            sf.write(p, tone(2.0), 16000)
            second = sr.durations([p], 1)[p][0]
        self.assertAlmostEqual(first, 1.0, delta=0.05)
        self.assertAlmostEqual(second, 2.0, delta=0.05)


class MpmSpanTest(unittest.TestCase):
    def test_span_anchors(self):
        from scripts.prosody.score_mpm_shuffle_floor import mpm_span
        floor, noise = 2.0, 10.0
        self.assertEqual(mpm_span(floor, floor, noise), 0.0)
        self.assertEqual(mpm_span(noise, floor, noise), 1.0)
        self.assertAlmostEqual(mpm_span(6.0, floor, noise), 0.5)
        self.assertGreater(mpm_span(14.0, floor, noise), 1.0)

    def test_leading_and_trailing_silence_never_reach_the_features(self):
        # The FLEURS-R references carry ~2.45 s of edge silence and most systems almost
        # none; untrimmed, MPM span measured that padding instead of prosody. The VAD
        # span (fixed here) is what gets cut, so both files reduce to the same voice.
        from scripts.prosody.score_mpm_shuffle_floor import SR, _load_wav
        t = np.arange(int(1.5 * SR)) / SR
        voice = (0.3 * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
        padded = np.concatenate([np.zeros(SR, np.float32), voice, np.zeros(int(0.8 * SR), np.float32)])
        spans = {24000: (0, 24000), 52800: (16000, 40000)}     # 16 kHz lengths of plain / padded
        with tempfile.TemporaryDirectory() as d, \
                mock.patch("utils.vad.speech_span", lambda w, pad_s=None: spans[len(w)]):
            sf.write(f"{d}/plain.wav", voice, SR)
            sf.write(f"{d}/padded.wav", padded, SR)
            plain, pad = _load_wav(f"{d}/plain.wav"), _load_wav(f"{d}/padded.wav")
        self.assertEqual(len(pad), len(plain))
        np.testing.assert_allclose(pad, plain, atol=1e-3)

    def test_load_wav_maps_the_16k_span_onto_22k_samples(self):
        from scripts.prosody import score_mpm_shuffle_floor as mpm
        src = np.random.default_rng(0).uniform(-0.5, 0.5, 3 * mpm.SR).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = f"{d}/x.wav"
            sf.write(p, src, mpm.SR)
            with mock.patch("utils.vad.speech_span", return_value=(16000, 40000)):
                got = mpm._load_wav(p)
            with mock.patch("utils.vad.speech_span", return_value=None):
                dropped = mpm._load_wav(p)
            import librosa
            full, _ = librosa.load(p, sr=mpm.SR)
        want = full[22050:55125]                         # round(16000*22050/16000), round(40000*...)
        np.testing.assert_allclose(got, want / (np.max(np.abs(want)) + 1e-6), rtol=1e-6)
        self.assertIsNone(dropped)


class TrimSpeechTest(unittest.TestCase):
    def test_slices_to_the_span_or_none(self):
        from utils import vad
        w = np.arange(10, dtype=np.float32)
        with mock.patch("utils.vad.speech_span", return_value=(2, 5)):
            np.testing.assert_array_equal(vad.trim_speech(w), w[2:5])
        with mock.patch("utils.vad.speech_span", return_value=None):
            self.assertIsNone(vad.trim_speech(w))


_FULL_SPAN = mock.patch("utils.vad.speech_span", lambda w, pad_s=None: (0, len(w)))


@_FULL_SPAN


class PitchRangeTest(unittest.TestCase):
    def test_octave_glide_range(self):
        from utils.pitch_range import range_st
        sr_, dur = 16000, 2.0
        t = np.arange(int(sr_ * dur)) / sr_
        # log-linear glide 150 -> 300 Hz: 12 st total, so p90 - p10 = 0.8 * 12 = 9.6 st
        phase = 2 * np.pi * 150.0 * (dur / math.log(2)) * (2 ** (t / dur) - 1)
        wav = sum(np.sin(h * phase) / h for h in (1, 2, 3)) * 0.2
        with tempfile.TemporaryDirectory() as d:
            p = f"{d}/glide.wav"
            sf.write(p, wav.astype(np.float32), sr_)
            r = range_st(p)
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r, 9.6, delta=1.0)

    def test_background_hum_between_phrases_is_not_voice(self):
        # pYIN tracks a steady 70 Hz hum (background bass) as voiced; as a separate run
        # ~19 st below the voice it read as a 20 st range for a 4 st melody (controls C10).
        from utils.pitch_range import range_st
        sr_ = 16000

        def harm(f0_of_t, dur, amp):
            t = np.arange(int(sr_ * dur)) / sr_
            phase = 2 * np.pi * np.cumsum(f0_of_t(t)) / sr_
            return amp * sum(np.sin(h * phase) / h for h in range(1, 6))

        glide = harm(lambda t: 180 * 2 ** (5 / 12 * t / 1.5), 1.5, 0.5)
        gap = np.zeros(int(0.3 * sr_))
        hum = harm(lambda t: np.full_like(t, 70.0), 0.6, 0.1)
        with tempfile.TemporaryDirectory() as d:
            sf.write(f"{d}/voice.wav", np.concatenate([glide, gap, glide]).astype(np.float32), sr_)
            sf.write(f"{d}/hum.wav", np.concatenate([glide, gap, hum, gap, glide]).astype(np.float32), sr_)
            voice, with_hum = range_st(f"{d}/voice.wav"), range_st(f"{d}/hum.wav")
        self.assertAlmostEqual(with_hum, voice, delta=0.5)


class SotaMosRuntimeImportTest(unittest.TestCase):
    """scripts/score/score_sota_mos.py re-execs into the SOTA-MOS venv, which has none of
    the WER text-normalization dependencies: importing it must not need them."""

    def test_imports_without_text_norm_dependencies(self):
        code = ("import sys\n"
                f"sys.path.insert(0, {str(REPO)!r})\n"
                "for m in ('num2words', 'zhconv', 'jiwer'):\n"
                "    sys.modules[m] = None\n"
                "import scripts.score.score_sota_mos\n")
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
