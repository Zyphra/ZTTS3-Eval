"""Exact-math tests for utils/ctc_gop.py (CPU, fixed seed)."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from utils import ctc_gop as G  # noqa: E402


def _lse(xs):
    xs = [x for x in xs if x > -math.inf]
    if not xs:
        return -math.inf
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def brute(E: np.ndarray, labels, wild, track_state=None):
    """Enumerate every state path of the CTC graph; return (log P, expected frames in a label state).

    Independent of utils.ctc_gop: explicit state sequences, no DP.
    """
    n = len(labels)
    S = 2 * n + 1
    T = E.shape[0]
    w = wild if wild is not None else [False] * (n + 1)

    def em(t, s):
        if s % 2 == 1:
            return E[t, labels[(s + 1) // 2 - 1]]
        return 0.0 if w[s // 2] else E[t, 0]

    def allowed(a, b):
        step = b - a
        if step in (0, 1):
            return True
        if step == 2:
            return b % 2 == 1 and labels[(b + 1) // 2 - 1] != labels[(a + 1) // 2 - 1]
        return False

    logps, frames = [], []
    for s0 in (0, 1):
        stack = [([s0], em(0, s0))]
        while stack:
            path, lp = stack.pop()
            if len(path) == T:
                if path[-1] >= S - 2:
                    logps.append(lp)
                    frames.append(sum(1 for s in path if track_state is not None and s == track_state))
                continue
            for b in (path[-1], path[-1] + 1, path[-1] + 2):
                if b < S and allowed(path[-1], b):
                    stack.append((path + [b], lp + em(len(path), b)))
    total = _lse(logps)
    if track_state is None:
        return total, 0.0
    ef = sum(math.exp(lp - total) * f for lp, f in zip(logps, frames))
    return total, ef


def brute_mass(E, labels, wild, track_state=None):
    """Like brute() but returns (log P, sum_paths P*frames) un-normalised for occupancy pooling."""
    total, ef = brute(E, labels, wild, track_state)
    if total == -math.inf:
        return total, 0.0
    return total, ef * math.exp(total)


def rand_lp(T, K, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.log_softmax(torch.randn(T, K, generator=g, dtype=torch.float64) * 1.5, dim=-1)


class TestSequenceLogp(unittest.TestCase):
    def test_matches_torch_ctc_loss_including_repeats(self):
        for seed, labels in [(0, [4, 5, 6]), (1, [4, 4, 5]), (2, [5, 5, 5, 6, 4]), (3, [6])]:
            lp = rand_lp(30, 8, seed)
            ours = -G.sequence_logp(lp, labels)
            ref = torch.nn.functional.ctc_loss(
                lp[:, None, :], torch.tensor([labels]), torch.tensor([30]),
                torch.tensor([len(labels)]), blank=0, reduction="sum", zero_infinity=False)
            self.assertAlmostEqual(ours, float(ref), places=8)

    def test_forward_backward_agree(self):
        lp = rand_lp(25, 7, 5)
        labels = [4, 5, 5, 6]
        wild = [True, False, True, False, False]
        a = G.ctc_forward(lp, labels, wild)
        b = G.ctc_backward(lp, labels, wild)
        S = 2 * len(labels) + 1
        lz = float(torch.logsumexp(a[-1, S - 2:], 0))
        lz2 = float(torch.logsumexp(b[0, :2], 0))
        self.assertAlmostEqual(lz, lz2, places=9)
        for t in range(25):
            self.assertAlmostEqual(float(torch.logsumexp(a[t] + b[t] - _emit_col(lp, labels, wild, t), 0)), lz, places=8)

    def test_wildcard_matches_brute(self):
        lp = rand_lp(9, 6, 7).numpy()
        labels = [4, 5, 4]
        for wild in ([True, False, False, False], [False, True, False, True], [False, False, False, True]):
            ref, _ = brute(lp, labels, wild)
            self.assertAlmostEqual(G.sequence_logp(torch.from_numpy(lp), labels, wild), ref, places=9)

    def test_infeasible_returns_neg_inf(self):
        lp = rand_lp(3, 6, 1)
        self.assertEqual(G.sequence_logp(lp, [4, 5, 4, 5]), -math.inf)
        r = G.gop_sf_sd(lp, [4, 5, 4, 5])
        self.assertTrue(np.all(np.isneginf(r.gop_sd)))
        self.assertTrue(np.all(r.occ == 1))


def _emit_col(lp, labels, wild, t):
    e, _ = G._graph(lp, labels, wild)
    return e[t]


class TestGopSF(unittest.TestCase):
    T, K = 10, 8

    def _cases(self):
        yield [4, 5, 4, 6], [False] * 5, 11
        yield [5, 5, 6, 4], [True, False, True, False, True], 12
        yield [4, 6, 5, 4], [False, True, False, False, True], 13
        yield [4, 5, 6, 4], [True, False, False, False, False], 14

    def test_p_sd_and_occupancy_match_brute_force(self):
        for labels, wild, seed in self._cases():
            lp = rand_lp(self.T, self.K, seed)
            res = G.gop_sf_sd(lp, labels, wild)
            E = lp.numpy()
            n = len(labels)
            logz, _ = brute(E, labels, wild)
            self.assertAlmostEqual(res.logp, logz, places=8)
            comp = list(range(G.N_SPECIAL, self.K))
            for i in range(1, n + 1):
                seqs, masses = [], []
                for q in sorted(set(comp) | {labels[i - 1]}):
                    alt = list(labels)
                    alt[i - 1] = q
                    lpq, mass = brute_mass(E, alt, wild, 2 * i - 1)
                    seqs.append(lpq)
                    masses.append(mass)
                    if q == labels[i - 1]:
                        self.assertAlmostEqual(lpq, logz, places=8)
                alt = labels[:i - 1] + labels[i:]
                walt = wild[:i - 1] + wild[i:]
                lpd, _ = brute(E, alt, walt) if alt else (G.sequence_logp(torch.from_numpy(E), [], walt), 0)
                p_sd = _lse(seqs + [lpd])
                self.assertAlmostEqual(res.gop_sd[i - 1], logz - p_sd, places=8,
                                       msg=f"labels={labels} wild={wild} slot={i}")
                occ = max(1.0, sum(masses) / math.exp(p_sd))
                self.assertAlmostEqual(res.occ[i - 1], occ, places=7,
                                       msg=f"occ labels={labels} wild={wild} slot={i}")
                self.assertLessEqual(res.gop_sd[i - 1], 1e-12)

    def test_pp_af_matches_brute_force(self):
        for labels, wild, seed in self._cases():
            lp = rand_lp(self.T, self.K, seed + 100)
            E = lp.numpy()
            logz, _ = brute(E, labels, wild)
            res = G.gop_sf_sd(lp, labels, wild)
            nil = G.gop_sf_sd(lp, labels, wild, competitors=[])
            for i in range(1, len(labels) + 1):
                alts = []
                for q in range(G.N_SPECIAL, self.K):
                    if q == labels[i - 1]:
                        continue
                    alt = list(labels)
                    alt[i - 1] = q
                    alts.append(brute(E, alt, wild)[0])
                dele = labels[:i - 1] + labels[i:]
                lpd = brute(E, dele, wild[:i - 1] + wild[i:])[0]
                self.assertAlmostEqual(res.pp_af[i - 1], logz - max(alts + [lpd]), places=8)
                # no competitors: only the deletion alternative remains
                self.assertAlmostEqual(nil.pp_af[i - 1], logz - lpd, places=8)
                self.assertAlmostEqual(nil.gop_sd[i - 1], logz - _lse([logz, lpd]), places=8)

    def test_chunked_competitors_equal_unchunked(self):
        lp = rand_lp(12, 9, 3)
        labels = [4, 5, 6, 5]
        a = G.gop_sf_sd(lp, labels)
        b = G.gop_sf_sd(lp, labels, max_cells=100)
        np.testing.assert_allclose(a.gop_sd, b.gop_sd, atol=1e-10)
        np.testing.assert_allclose(a.occ, b.occ, atol=1e-10)
        np.testing.assert_allclose(a.pp_af, b.pp_af, atol=1e-10)


class TestViterbiAndBaselines(unittest.TestCase):
    def test_viterbi_spans_follow_a_clear_alignment(self):
        T, K = 12, 7
        lp = torch.full((T, K), math.log(1e-4), dtype=torch.float64)
        plan = [0, 4, 4, 0, 5, 5, 5, 0, 6, 6, 0, 0]
        for t, k in enumerate(plan):
            lp[t, k] = math.log(0.9)
        spans = G.ctc_viterbi_spans(lp, [4, 5, 6])
        self.assertEqual(spans, [(1, 2), (4, 6), (8, 9)])

    def test_align_matches_and_decode(self):
        self.assertEqual(G.align_matches([4, 5, 6], [4, 6]), [1, 0, 1])
        self.assertEqual(G.align_matches([4, 5, 6], [4, 7, 6]), [1, 0, 1])
        self.assertEqual(G.align_matches([4, 5], []), [0, 0])
        lp = torch.full((6, 7), -9.0, dtype=torch.float64)
        for t, k in enumerate([0, 4, 4, 0, 4, 5]):
            lp[t, k] = -0.1
        self.assertEqual(G.greedy_decode(lp), [4, 4, 5])

    def test_frame_baselines_order_good_above_bad(self):
        T, K = 12, 7
        z = torch.zeros(T, K, dtype=torch.float64)
        plan = [0, 4, 4, 0, 5, 5, 5, 0, 6, 6, 0, 0]
        for t, k in enumerate(plan):
            z[t, k] = 6.0
        z[8:10, 6] = 1.0
        z[8:10, 4] = 3.0                       # third phone is "mispronounced"
        lp = torch.log_softmax(z, dim=1)
        prior = np.full(K, 1.0 / K)
        spans = G.ctc_viterbi_spans(lp, [4, 5, 6])
        out = G.frame_baselines(lp, z, spans, [4, 5, 6], prior)
        for k, v in out.items():
            self.assertGreater(min(v[0], v[1]), v[2], msg=k)


class TestWordSpan(unittest.TestCase):
    # three words: labels 0-1, 2, 3-4; (first, last) label frame of each label; 100 frames of 20 ms
    SPANS = [(10, 11), (13, 14), (20, 22), (30, 31), (33, 35)]
    T, DUR = 100, 2.0

    def test_edge_words_stop_at_their_own_frames_plus_the_pad(self):
        from utils.pron import EDGE_PAD_FRAMES as P, word_span_seconds
        fp = self.DUR / self.T
        t0, t1 = word_span_seconds(self.SPANS, None, [0, 1], self.DUR, self.T)       # first word
        self.assertAlmostEqual(t0, (10 - P) * fp)                    # not the clip start
        self.assertAlmostEqual(t1, (15 + 20) / 2 * fp)               # inner side: midpoint of the gap
        t0, t1 = word_span_seconds(self.SPANS, None, [3, 4], self.DUR, self.T)       # last word
        self.assertAlmostEqual(t0, (23 + 30) / 2 * fp)
        self.assertAlmostEqual(t1, (35 + 1 + P) * fp)                # not the clip end
        self.assertLess(t1, self.DUR - 1.0)
        # the pad never runs past the clip
        self.assertEqual(word_span_seconds([(1, 3)], None, [0], 0.2, 10), (0.0, (3 + 1 + P) * 0.02))
        self.assertEqual(word_span_seconds([(5, 9)], None, [0], 0.2, 10), ((5 - P) * 0.02, 0.2))

    def test_medial_word_spans_midpoint_to_midpoint(self):
        from utils.pron import word_span_seconds
        fp = self.DUR / self.T
        t0, t1 = word_span_seconds(self.SPANS, None, [2], self.DUR, self.T)
        self.assertAlmostEqual(t0, (14 + 1 + 20) / 2 * fp)
        self.assertAlmostEqual(t1, (22 + 1 + 30) / 2 * fp)


class TestExemplarBank(unittest.TestCase):
    def test_loso_excludes_same_speaker(self):
        from utils import awe as A
        rng = np.random.default_rng(0)
        d = 32
        base = rng.normal(size=d)
        base /= np.linalg.norm(base)
        far = rng.normal(size=d)
        far -= far.dot(base) * base
        far /= np.linalg.norm(far)
        rows, spk = [], []
        for s in ("A", "B"):
            for _ in range(6):
                v = base + 0.05 * rng.normal(size=d)
                rows.append(v / np.linalg.norm(v))
                spk.append(s)
        for _ in range(6):                                # speaker C: a distant cluster
            v = far + 0.05 * rng.normal(size=d)
            rows.append(v / np.linalg.norm(v))
            spk.append("C")
        X = np.array(rows, dtype=np.float32)
        b = A.build_bank(X, ["w"] * len(X), spk)["w"]
        D = b["D"]
        self.assertEqual(len(D), 18)
        # exemplars are in input order, so C's are the last 6 of D
        self.assertGreater(D[12:].min(), D[:12].max())
        c_mean = X[12:].mean(0)
        c_mean /= np.linalg.norm(c_mean)
        self.assertLess(A.typicality(D, b["gm"], c_mean), 0.5)
        self.assertFalse(b["usable"])               # 3 speakers < 4

    def test_whitened_centroid_directions_decide_like_the_whitened_cosine(self):
        """`wccn_directions` keeps one vector per class; x . w_c must rank a word's readings as the cosine in the
        whitened space does, and the bank file must carry the vectors only when asked."""
        import tempfile
        from utils import awe as A
        rng = np.random.default_rng(1)
        d, alpha = 24, 0.5
        scale = np.linspace(0.2, 3.0, d)                    # anisotropic noise shared by every class
        cents = {c: rng.normal(size=d) for c in ("a", "b", "c")}
        X, cls, spk = [], [], []
        for c, m in cents.items():
            for k in range(40):
                v = m + scale * rng.normal(size=d)
                X.append(v / np.linalg.norm(v))
                cls.append(c)
                spk.append(f"s{k % 5}")
        X = np.array(X, np.float32)
        w = A.wccn_directions(X, cls, alpha)
        # brute force: whiten, unit length, mean direction per class, cosine
        Xc = X.astype(np.float64).copy()
        carr = np.array(cls)
        for c in cents:
            Xc[carr == c] -= Xc[carr == c].mean(0)
        lam, V = np.linalg.eigh(Xc.T @ Xc / (len(X) - 3))
        T = V / np.sqrt((1 - alpha) * lam + alpha * lam.mean())
        Z = X.astype(np.float64) @ T
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        mean = {c: Z[carr == c].sum(0) / np.linalg.norm(Z[carr == c].sum(0)) for c in cents}
        probes = rng.normal(size=(200, d))
        for x in probes:
            z = x @ T
            cos = {c: float(z @ mean[c] / np.linalg.norm(z)) for c in cents}
            lin = {c: float(x @ w[c]) for c in cents}
            self.assertEqual(max(cos, key=cos.get), max(lin, key=lin.get))
            lv, cv = np.array([lin[c] for c in cents]), np.array([cos[c] for c in cents])
            self.assertGreater(float(lv @ cv / np.linalg.norm(lv) / np.linalg.norm(cv)), 1 - 1e-8)   # a common factor per word
        bank = A.build_bank(X, cls, spk)
        with tempfile.TemporaryDirectory() as td:
            A.save_bank(Path(td) / "plain.npz", bank)
            A.save_bank(Path(td) / "w.npz", bank, None, w, alpha)
            plain, withw = A.ExemplarBank(Path(td) / "plain.npz"), A.ExemplarBank(Path(td) / "w.npz")
            self.assertIsNone(plain.w)
            self.assertEqual(withw.meta["wccn"], {"alpha": alpha})
            np.testing.assert_array_equal(plain.gm, withw.gm)          # the typicality tables are untouched
            np.testing.assert_array_equal(plain.D_flat, withw.D_flat)
            x = probes[0].astype(np.float32)
            self.assertAlmostEqual(withw.wscore("b", x), float(x @ w["b"]), places=5)


class TestSenseDecision(unittest.TestCase):
    """The homograph answer with and without the `neither` gate (instrument file: `neither_gate`)."""

    def test_typicality_gate_is_optional(self):
        from utils.exc import TYP_FLAG, decide_from_typ
        typ = {"a": TYP_FLAG - 0.01, "b": 0.01}
        self.assertEqual(decide_from_typ(typ), "neither")               # gate on by default
        self.assertEqual(decide_from_typ(typ, gate=False), "a")         # the more typical reading
        self.assertEqual(decide_from_typ({"a": 0.5, "b": 0.2}, gate=False), "a")
        self.assertEqual(decide_from_typ({"a": 0.02, "b": 0.02}, gate=False), "tie")   # a tie is not a gate

    def test_forced_choice_gate_is_optional(self):
        from utils.pron import sense_from_scores
        sc = {"a": -10.0, "b": -12.0}
        self.assertEqual(sense_from_scores(sc, pmr=0.6), "neither")
        self.assertEqual(sense_from_scores(sc, pmr=0.6, gate=False), "a")
        self.assertEqual(sense_from_scores(sc, pmr=0.4), "a")
        self.assertEqual(sense_from_scores({"a": -10.0, "b": -10.0}, pmr=0.0, gate=False), "tie")
        # a span that cannot be aligned is `neither` with or without the gate
        self.assertEqual(sense_from_scores({"a": -math.inf, "b": -math.inf}, gate=False), "neither")

    def test_regrade_matches_the_decisions_and_round_trips(self):
        import json
        import tempfile
        from scripts.score import score_gop as S
        from utils.exc import decide_from_typ
        ev = [{"uttid": "u1", "instrument": "exc", "pred": "neither", "typ": {"x_a": 0.04, "x_b": 0.01}, "ctc_winner": "x_a"},
              {"uttid": "u2", "instrument": "exc", "pred": "x_b", "typ": {"x_a": 0.2, "x_b": 0.6}, "ctc_winner": "x_b"},
              {"uttid": "u3", "instrument": "exc", "pred": "neither", "typ": {}, "why": "span_short", "ctc_winner": "x_a"},
              {"uttid": "u4", "instrument": "ctc", "pred": "neither", "seq_scores": {"y_a": -5.0, "y_b": -7.0},
               "span_pmr": 0.75, "margin": 2.0},
              {"uttid": "u5", "instrument": "na"}]
        gold = {"u1": "x_a", "u2": "x_a", "u3": "x_a", "u4": "y_a", "u5": "z_a"}
        rows = []
        for e in ev:
            g = gold[e["uttid"]]
            if e["instrument"] == "na":
                rows.append({"uttid": e["uttid"], "gold": g, "pos": None, "instrument": "na", "ok": None,
                             "pred": "-", "detail": "-"})
            else:
                rows.append({"uttid": e["uttid"], "gold": g, "pos": "bird / river", "instrument": e["instrument"],
                             "ok": e["pred"] == g, "pred": e["pred"], "detail": "typ=0.0400 typ_other=0.0100"})
        with tempfile.TemporaryDirectory() as td:
            data, leaf = Path(td) / "data", Path(td) / "leaf"
            data.mkdir()
            leaf.mkdir()
            (data / "provenance.json").write_text(json.dumps(
                {"items": [{"uttid": u, "pos": None if u == "u5" else "bird / river"} for u in gold]}))
            before = S.render_homograph(rows, 4, "exc", "lambda=0.0 recognizer=r")   # 4 gradable, u5 NA
            (leaf / "gop.txt").write_text(before)
            (leaf / "gop.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
            ev_before = (leaf / "gop.jsonl").read_text()
            self.assertEqual(S.regrade_leaf({"homograph_winner": "exc", "neither_gate": False}, data, leaf), 0)
            txt = (leaf / "gop.txt").read_text()
            got = {l.split()[0]: l.split()[3] for l in txt.splitlines() if l and not l.startswith(("#", "avg"))}
            self.assertEqual(got, {"u1": "x_a", "u2": "x_b", "u3": "neither", "u4": "y_a", "u5": "-"})
            self.assertEqual(got["u1"], decide_from_typ(ev[0]["typ"], gate=False))
            self.assertIn("avg 0.5000", txt)                    # u1 and u4 right, u2 and u3 wrong, u5 NA
            self.assertIn("#NEITHER: 1", txt)                   # only the word that could not be located
            self.assertIn(S.GATE_OFF_TAG, txt)
            # turning the gate back on restores the original files byte for byte
            self.assertEqual(S.regrade_leaf({"homograph_winner": "exc"}, data, leaf), 0)
            self.assertEqual((leaf / "gop.txt").read_text(), before)
            self.assertEqual((leaf / "gop.jsonl").read_text(), ev_before)

    def test_regrade_of_an_older_build_takes_the_category_from_the_reading(self):
        import json
        import tempfile
        from scripts.score import score_gop as S
        # the leaf was scored on an older build: the same ids hold other sentences (and readings) now
        ev = [{"uttid": "u1", "instrument": "exc", "pred": "neither", "typ": {"x_a": 0.04, "x_b": 0.01}},
              {"uttid": "u2", "instrument": "exc", "pred": "y_b", "typ": {"y_a": 0.2, "y_b": 0.6}}]
        rows = [{"uttid": "u1", "gold": "x_a", "pos": "noun", "instrument": "exc", "ok": False, "pred": "neither",
                 "detail": "typ=0.0400 typ_other=0.0100"},
                {"uttid": "u2", "gold": "y_b", "pos": "verb", "instrument": "exc", "ok": True, "pred": "y_b",
                 "detail": "typ=0.6000 typ_other=0.2000"}]
        now = [{"uttid": "u1", "wordid": "y_b", "pos": "verb"}, {"uttid": "u2", "wordid": "q_a", "pos": "noun"},
               {"uttid": "u3", "wordid": "x_a", "pos": "noun"}, {"uttid": "u4", "wordid": "y_b", "pos": "verb"}]
        with tempfile.TemporaryDirectory() as td:
            data, leaf = Path(td) / "data", Path(td) / "leaf"
            data.mkdir()
            leaf.mkdir()
            (data / "provenance.json").write_text(json.dumps({"items": now}))
            before = S.render_homograph(rows, 2, "exc", "lambda=0.0 recognizer=r")
            (leaf / "gop.txt").write_text(before)
            (leaf / "gop.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
            self.assertEqual(S.regrade_leaf({"homograph_winner": "exc", "neither_gate": False}, data, leaf), 0)
            txt = (leaf / "gop.txt").read_text()
            self.assertIn("#POS: noun 1.0000 1/1", txt)         # u1 is now read as x_a, still a noun item
            self.assertIn("#POS: verb 1.0000 1/1", txt)
            self.assertEqual(S.regrade_leaf({"homograph_winner": "exc"}, data, leaf), 0)
            self.assertEqual((leaf / "gop.txt").read_text(), before)
            # a reading the current list does not hold: the category counts cannot be reproduced, nothing is written
            (data / "provenance.json").write_text(json.dumps({"items": now[:2]}))
            self.assertEqual(S.regrade_leaf({"homograph_winner": "exc", "neither_gate": False}, data, leaf), 1)
            self.assertEqual((leaf / "gop.txt").read_text(), before)

    def test_regrade_without_the_ctc_fallback_keeps_its_evidence_and_grades_a_relabelled_item(self):
        import json
        import tempfile
        from scripts.score import score_gop as S
        ev = [{"uttid": "u1", "instrument": "exc", "pred": "x_b", "typ": {"x_a": 0.2, "x_b": 0.6}},
              {"uttid": "u2", "instrument": "ctc", "pred": "y_b", "seq_scores": {"y_a": -7.0, "y_b": -5.0},
               "span_pmr": 0.0, "margin": -2.0},
              {"uttid": "u3", "instrument": "ctc", "pred": "y_a", "seq_scores": {"y_a": -5.0, "y_b": -7.0},
               "span_pmr": None, "margin": 2.0}]
        rows = [{"uttid": "u1", "gold": "x_a", "pos": "music", "instrument": "exc", "ok": False, "pred": "x_b",
                 "detail": "typ=0.2000 typ_other=0.6000"},
                {"uttid": "u2", "gold": "y_a", "pos": "noun", "instrument": "ctc", "ok": False, "pred": "y_b",
                 "detail": "pmr=0.0000 margin=-2.000"},
                {"uttid": "u3", "gold": "y_a", "pos": "noun", "instrument": "ctc", "ok": True, "pred": "y_a",
                 "detail": "pmr=nan margin=2.000"}]
        # u1 was filed under the wrong reading: the set now asks it for x_b
        now = [{"uttid": "u1", "wordid": "x_b", "pos": "name", "relabel": {"from": "x_a", "why": "a surname"}},
               {"uttid": "u2", "wordid": "y_a", "pos": "noun"}, {"uttid": "u3", "wordid": "y_a", "pos": "noun"},
               {"uttid": "u4", "wordid": "x_a", "pos": "music"}]
        off = {"homograph_winner": "exc", "neither_gate": False, "ctc_fallback": False}
        with tempfile.TemporaryDirectory() as td:
            data, leaf = Path(td) / "data", Path(td) / "leaf"
            data.mkdir()
            leaf.mkdir()
            (data / "provenance.json").write_text(json.dumps({"items": now}))
            before = S.render_homograph(rows, 3, "exc", f"lambda=0.0 recognizer=r {S.GATE_OFF_TAG}")
            (leaf / "gop.txt").write_text(before)
            (leaf / "gop.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
            self.assertEqual(S.regrade_leaf(off, data, leaf), 0)
            txt = (leaf / "gop.txt").read_text()
            lines = {l.split()[0]: l for l in txt.splitlines() if l and not l.startswith(("#", "avg"))}
            self.assertEqual(lines["u1"], "u1 1 exc x_b x_b typ=0.6000 typ_other=0.2000")   # detail of the new gold
            self.assertEqual(lines["u2"], f"u2 NA na - y_a {S.FALLBACK_OFF_DETAIL}")
            for want in ("avg 1.0000", "#N_SCORED: 1", "#N_EXPECTED: 1", "#POS: name 1.0000 1/1",
                         f"recognizer=r {S.FALLBACK_OFF_TAG} {S.GATE_OFF_TAG}"):
                self.assertIn(want, txt)
            self.assertEqual(S.regrade_leaf(off, data, leaf), 0)          # nothing left to change
            self.assertEqual((leaf / "gop.txt").read_text(), txt)
            # the fallback back on: its items get their verdicts and details back from the kept evidence
            self.assertEqual(S.regrade_leaf({"homograph_winner": "exc", "neither_gate": False}, data, leaf), 0)
            again = (leaf / "gop.txt").read_text().splitlines()
            for u in ("u2", "u3"):
                self.assertIn(next(l for l in before.splitlines() if l.startswith(u + " ")), again)
            self.assertIn("#N_EXPECTED: 3", again)

    def test_regrade_of_an_excluded_item_round_trips(self):
        """An excluded item becomes NA with its evidence kept; putting it back restores the leaf byte for byte."""
        import json
        import tempfile
        from scripts.score import score_gop as S
        typ = {"u1": {"x_a": 0.7, "x_b": 0.2}, "u2": {"x_a": 0.3, "x_b": 0.6}, "u3": {"z_a": 0.9, "z_b": 0.1}}
        gold = {"u1": "x_a", "u2": "x_b", "u3": "z_a", "u4": "z_b"}
        ev = [{"uttid": u, "instrument": "exc", "pred": max(t, key=t.get), "typ": t} for u, t in typ.items()]
        rows = [{"uttid": u, "gold": gold[u], "pos": "noun" if gold[u].endswith("a") else "verb", "instrument": "exc",
                 "ok": True, "pred": gold[u], "detail": S.exc_detail(typ[u], gold[u])} for u in typ]
        items = [{"uttid": u, "homograph": g[0], "wordid": g, "pos": "noun" if g.endswith("a") else "verb"}
                 for u, g in gold.items()]
        inst = {"homograph_winner": "exc", "neither_gate": False}
        with tempfile.TemporaryDirectory() as td:
            data, leaf = Path(td) / "data", Path(td) / "leaf"
            data.mkdir()
            leaf.mkdir()
            (data / "text").write_text("".join(f"{u} t\n" for u in typ))     # u4 is not in this build
            before = S.render_homograph(rows, 3, "exc", f"lambda=0.0 recognizer=r {S.GATE_OFF_TAG}")
            (leaf / "gop.txt").write_text(before)
            (leaf / "gop.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
            ev_before = (leaf / "gop.jsonl").read_text()
            (data / "provenance.json").write_text(json.dumps({"items": [
                {**it, "excluded": "a typo"} if it["uttid"] == "u3" else it for it in items]}))
            self.assertEqual(S.regrade_leaf(inst, data, leaf), 0)
            txt = (leaf / "gop.txt").read_text()
            lines = {l.split()[0]: l for l in txt.splitlines() if l and not l.startswith(("#", "avg"))}
            self.assertEqual(lines["u3"], f"u3 NA na - z_a {S.EXCLUDED_DETAIL}")
            self.assertEqual(lines["u1"], before.splitlines()[0])
            # the excluded item is not expected: a full leaf is at full coverage
            for want in ("avg 1.0000", "#N_SCORED: 2", "#N_EXPECTED: 2", "#N_UNSCOREABLE: 1",
                         "#INSTRUMENT: exc 2 ctc 0 na 1"):
                self.assertIn(want, txt)
            self.assertEqual((leaf / "gop.jsonl").read_text(), ev_before)       # the evidence is kept as measured
            self.assertEqual(S.regrade_leaf(inst, data, leaf), 0)               # nothing left to change
            self.assertEqual((leaf / "gop.txt").read_text(), txt)
            # the item back in the set: its verdict and detail come back from the evidence
            (data / "provenance.json").write_text(json.dumps({"items": items}))
            self.assertEqual(S.regrade_leaf(inst, data, leaf), 0)
            self.assertEqual((leaf / "gop.txt").read_text(), before)
            self.assertEqual((leaf / "gop.jsonl").read_text(), ev_before)

    def test_footer_splits_chinese_by_kind_and_japanese_by_failure(self):
        """A Chinese row is `tone_only` when every reading of its word has the same segments, else
        `segmental`, and the footer reports the two apart; a kana-graded leaf reports a wrong item
        heard as another listed reading apart from `neither`; an English leaf gains no line."""
        from scripts.score import score_gop as S

        zh = lambda *prons: {"senses": [{"wordid": f"x:{p}", "pron": p, "pron_ipa": i, "tone": int(p[-1])}
                                        for p, i in prons]}
        self.assertEqual(S.hetero_kind(zh(("zhong1", "ʈʂʊŋ"), ("zhong4", "ʈʂʊŋ"))), "tone_only")
        self.assertEqual(S.hetero_kind(zh(("chang2", "ʈʂʰaŋ"), ("zhang3", "ʈʂaŋ"))), "segmental")
        self.assertIsNone(S.hetero_kind({"homograph": "bass"}))
        self.assertIsNone(S.hetero_kind({"senses": [{"wordid": "一人:ひとり", "pron": "ひとり"},
                                                    {"wordid": "一人:かずと", "pron": "かずと"}]}))
        row = lambda u, ok, kind=None, inst="exc", pred="p": {
            "uttid": u, "ok": ok, "instrument": inst, "pred": pred, "gold": "g", "detail": "-", "pos": "", "kind": kind}
        txt = S.render_homograph([row("u1", True, "tone_only"), row("u2", False, "tone_only"),
                                  row("u3", True, "segmental"), row("u4", None, "segmental", "na", "-")],
                                 3, "exc", "c")
        self.assertIn("#KIND: segmental 1.0000 1/1\n#KIND: tone_only 0.5000 1/2\n", txt)
        self.assertNotIn("#OTHER_READING", txt)
        en = S.render_homograph([row("u1", True), row("u2", False)], 2, "exc", "c")
        self.assertNotIn("#KIND", en)
        ja = S.render_homograph([row("u1", True, inst="kana"), row("u2", False, inst="kana", pred="一人:かずと"),
                                 row("u3", False, inst="kana", pred="neither")], 3, "kana", "c")
        self.assertIn("#NEITHER: 1\n#OTHER_READING: 1\n", ja)

    def test_tone_switch_decides_tone_only_items_and_regrades_from_the_evidence(self):
        """`tone_only_instrument`: `na` leaves a Chinese item whose readings differ in tone only ungraded;
        `tone` grades it by the pitch evidence against each reading's admissible surface tones (a third tone
        before a third tone may surface as a second), only for validated tone pairs. EXC's evidence stays in
        the leaf, so taking the switch off again restores the leaf from the evidence alone."""
        import hashlib
        import json
        import tempfile
        from unittest import mock

        from scripts.score import score_gop as S
        it = {"uttid": "u1", "text": "他好学", "homograph": "好", "wordid": "好:hao4", "span": [1, 2],
              "senses": [{"wordid": "好:hao3", "pron": "hao3", "pron_ipa": "xau", "tone": 3},
                         {"wordid": "好:hao4", "pron": "hao4", "pron_ipa": "xau", "tone": 4}]}
        tested = {"好:hao3", "好:hao4"}
        sha = hashlib.sha256(it["text"].encode()).hexdigest()[:12]
        ctx = {"u1": {"text_sha": sha, "surfaces": {"好:hao3": [3], "好:hao4": [4]}}}
        tone = {"mode": "tone", "ctx": ctx, "pairs": {"3-4"}, "model": None}
        falling = {"lp": [-3.0, -3.0, -2.0, -0.3, -4.0]}                    # tone 4 the most probable
        self.assertEqual(S.decide_tone_only(it, falling, tested, tone)[:3], ("tone", True, "好:hao4"))
        self.assertEqual(S.decide_tone_only({**it, "wordid": "好:hao3"}, falling, tested, tone)[:3],
                         ("tone", False, "好:hao4"))
        self.assertEqual(S.decide_tone_only(it, {"why": "unvoiced"}, tested, tone)[3], "tone_unvoiced")
        self.assertEqual(S.decide_tone_only(it, falling, tested, {**tone, "pairs": {"1-4"}})[3],
                         "tone_pair_not_validated")
        sandhi = {"u1": {"text_sha": sha, "surfaces": {"好:hao3": [2, 3], "好:hao4": [4]}}}
        rising = {"lp": [-3.0, -0.4, -2.0, -2.5, -4.0]}                     # heard as tone 2: the sandhi third tone
        self.assertEqual(S.decide_tone_only(it, rising, tested, {**tone, "ctx": sandhi})[2], "好:hao3")
        self.assertEqual(S.decide_tone_only(it, falling, tested, {**tone, "ctx": {}})[3], "tone_no_context")
        self.assertEqual(S.decide_tone_only(it, falling, tested, {"mode": "na"})[:2], ("na", None))
        self.assertTrue(S.tone_ungraded(it, tested, {"mode": "na"}))
        self.assertFalse(S.tone_ungraded(it, tested, tone))
        inst = {"homograph_winner": "exc", "neither_gate": False, "ctc_fallback": False}
        self.assertEqual(S.tone_tags(inst), "")
        self.assertEqual(S.tone_tags({**inst, "tone_only_instrument": "na"}), " tone_only=na")
        self.assertEqual(S.tone_tags({**inst, "tone_only_instrument": "tone", "tone_model_sha256": "ab" * 32}),
                         " tone=abababababab tone_only=tone")
        seg = {"uttid": "u2", "text": "很长", "homograph": "长", "wordid": "长:chang2", "span": [1, 2],
               "senses": [{"wordid": "长:chang2", "pron": "chang2", "pron_ipa": "a", "tone": 2},
                          {"wordid": "长:zhang3", "pron": "zhang3", "pron_ipa": "b", "tone": 3}]}
        with tempfile.TemporaryDirectory() as tmp:
            data, leaf = Path(tmp, "data"), Path(tmp, "leaf")
            data.mkdir(), leaf.mkdir()
            twin = {**it, "uttid": "u3", "text": "他很好", "wordid": "好:hao3", "span": [2, 3]}   # the pair's other item
            (data / "provenance.json").write_text(json.dumps({"items": [it, seg, twin]}, ensure_ascii=False))
            (data / "text").write_text("u1 他好学\nu2 很长\n")
            ev = [{"uttid": "u1", "instrument": "exc", "pred": "好:hao3", "typ": {"好:hao3": 0.9, "好:hao4": 0.2}},
                  {"uttid": "u2", "instrument": "exc", "pred": "长:chang2", "typ": {"长:chang2": 0.9, "长:zhang3": 0.1}}]
            (leaf / "gop.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in ev))
            rows = [{"uttid": "u1", "ok": False, "instrument": "exc", "pred": "好:hao3", "gold": "好:hao4",
                     "detail": S.exc_detail(ev[0]["typ"], "好:hao4"), "pos": "", "kind": "tone_only"},
                    {"uttid": "u2", "ok": True, "instrument": "exc", "pred": "长:chang2", "gold": "长:chang2",
                     "detail": S.exc_detail(ev[1]["typ"], "长:chang2"), "pos": "", "kind": "segmental"}]
            line = f"lambda=0.0 recognizer=r {S.FALLBACK_OFF_TAG} {S.GATE_OFF_TAG}"
            before = S.render_homograph(rows, 2, "exc", line)
            (leaf / "gop.txt").write_text(before)
            self.assertEqual(S.regrade_leaf({**inst, "tone_only_instrument": "na"}, data, leaf), 0)
            na = (leaf / "gop.txt").read_text()
            self.assertIn(f"u1 NA na - 好:hao4 {S.TONE_NA_DETAIL}", na)
            self.assertIn("#N_EXPECTED: 1\n#N_UNSCOREABLE: 1\n", na)
            self.assertTrue(na.rstrip("\n").endswith(f"{S.GATE_OFF_TAG} tone_only=na"))
            self.assertNotIn("#KIND: tone_only", na)
            self.assertEqual(S.regrade_leaf(inst, data, leaf), 0)             # switch off again: EXC's verdict is back
            self.assertEqual((leaf / "gop.txt").read_text(), before)
            # the tone instrument needs its own evidence: a leaf without it has to be scored again
            t = {**inst, "tone_only_instrument": "tone", "tone_model_sha256": "ab" * 32,
                 "tone_context": "x.json", "tone_pairs_graded": ["3-4"]}
            with mock.patch.object(S, "tone_router", return_value=tone):
                self.assertEqual(S.regrade_leaf(t, data, leaf), 1)
                ev[0]["tone"] = falling
                (leaf / "gop.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in ev))
                self.assertEqual(S.regrade_leaf(t, data, leaf), 0)
            got = (leaf / "gop.txt").read_text()
            self.assertIn("u1 1 tone 好:hao4 好:hao4 tone_margin=", got)
            self.assertIn("#INSTRUMENT: exc 1 ctc 0 tone 1 na 0", got)
            self.assertTrue(got.rstrip("\n").endswith(" tone=abababababab tone_only=tone"))

    def test_tested_readings_can_suffice_for_exc(self):
        from scripts.score import score_gop as S

        class Exc:
            def __init__(self, usable):
                self.bank = type("B", (), {"usable": staticmethod(lambda c: c in usable)})()
        inv = {"mobile": [{"wordid": "mobile"}, {"wordid": "mobile_geo"}, {"wordid": "mobile_art"}]}
        two, tested = Exc({"hom:mobile", "hom:mobile_geo"}), {"mobile", "mobile_geo"}
        inst = {"homograph_winner": "exc"}
        on = {**inst, "exc_tested_readings_suffice": True}
        # by default every reading of the inventory needs recordings
        self.assertEqual(S.pick_instrument("mobile", inv, set(), inst, two, tested), "ctc")
        self.assertEqual(S.pick_instrument("mobile", inv, set(), on, two, tested), "exc")
        self.assertEqual([c["wordid"] for c in S.exc_candidates("mobile", inv, on, two, tested)], ["mobile", "mobile_geo"])
        # a tested reading without recordings keeps the word off EXC; a stress-only word then stays ungraded
        self.assertEqual(S.pick_instrument("mobile", inv, set(), on, Exc({"hom:mobile"}), tested), "ctc")
        self.assertEqual(S.pick_instrument("mobile", inv, {"mobile"}, {**on, "stress_only_exc": True},
                                           Exc({"hom:mobile"}), tested), "na")
        # every reading usable: the whole inventory is the choice, with or without the switch
        full = Exc({"hom:mobile", "hom:mobile_geo", "hom:mobile_art"})
        self.assertEqual(len(S.exc_candidates("mobile", inv, on, full, tested)), 3)
        cfg = {"lambda": 0.0, "norm": 1, "flag_percentile": 0.01, "calibration": "c.json", "calibration_sha256": "a" * 64}
        line = S._config_line(cfg, "rec", {"encoder": "e", "layer": 1}, "b" * 64, gate=False, tested=True)
        self.assertTrue(line.endswith(f"{S.TESTED_TAG} {S.GATE_OFF_TAG}"))     # the gate tag stays last for --regrade

    def test_expected_config_line_names_the_exemplar_bank(self):
        """A scored leaf is current only if its `#CONFIG` equals this line, so a leaf graded with another
        exemplar bank is rescored instead of skipped."""
        import hashlib
        import json
        import types
        from scripts.score import score_gop as S
        args = types.SimpleNamespace(config=None, instrument_config=None, device="cpu", out="gop.txt", overwrite=False)
        ctx = S.Context(args, "en")
        line = ctx.expected_config_line()
        sha = hashlib.sha256((REPO / ctx.inst["exc_bank"]).read_bytes()).hexdigest()
        self.assertIn(f"bank_sha256={sha[:12]}", line)
        self.assertEqual(line.endswith(S.GATE_OFF_TAG), not json.loads(ctx.inst_p.read_text()).get("neither_gate", True))
        self.assertEqual(S.TESTED_TAG in line, bool(ctx.inst.get("exc_tested_readings_suffice")))
        from utils.pron import SPAN_TAG
        self.assertIn(SPAN_TAG, line)            # a leaf cut with the clip-edge span rule is stale

    def test_whitened_centroid_decision_is_a_switch_the_leaf_records(self):
        """`exc_decision: wccn` decides by the `w` scores, tags the `#CONFIG` line, and a leaf is re-graded only
        by the rule it was scored with."""
        import json
        import tempfile
        from scripts.score import score_gop as S
        from utils.exc import decide_from_w
        self.assertEqual(decide_from_w({"x_a": 1.2, "x_b": 1.5}), "x_b")
        self.assertEqual(decide_from_w({"x_a": 1.2, "x_b": 1.2}), "tie")
        self.assertEqual(S.exc_decision({}), "typicality")
        self.assertEqual(S.exc_decision({"exc_decision": "wccn", "neither_gate": False}), "wccn")
        with self.assertRaises(SystemExit):                       # the gate is a typicality rule
            S.exc_decision({"exc_decision": "wccn"})
        cfg = {"lambda": 0.0, "norm": 1, "flag_percentile": 0.01, "calibration": "c.json", "calibration_sha256": "a" * 64}
        xc = {"encoder": "e", "layer": 1}
        line = S._config_line(cfg, "rec", xc, "b" * 64, gate=False, tested=True, fallback=False, decision="wccn")
        self.assertTrue(line.endswith(f"{S.TESTED_TAG} {S.DECISION_TAG} {S.FALLBACK_OFF_TAG} {S.GATE_OFF_TAG}"))
        self.assertNotIn(S.DECISION_TAG, S._config_line(cfg, "rec", xc, "b" * 64, gate=False))
        self.assertEqual(S.exc_detail({"x_a": 0.2, "x_b": 0.6}, "x_a", {"x_a": 1.5, "x_b": 1.25}),
                         "wmargin=+0.2500 typ=0.2000 typ_other=0.6000")
        # u1: typicality says x_b, the whitened score says x_a
        ev = [{"uttid": "u1", "instrument": "exc", "pred": "x_a", "typ": {"x_a": 0.2, "x_b": 0.6},
               "w": {"x_a": 1.5, "x_b": 1.25}, "ctc_winner": "x_a"},
              {"uttid": "u2", "instrument": "exc", "pred": "neither", "typ": {}, "why": "span_short", "ctc_winner": "x_a"}]
        rows = [{"uttid": "u1", "gold": "x_b", "pos": "p", "instrument": "exc", "ok": False, "pred": "x_a",
                 "detail": S.exc_detail(ev[0]["typ"], "x_b", ev[0]["w"])},
                {"uttid": "u2", "gold": "x_a", "pos": "p", "instrument": "exc", "ok": False, "pred": "neither",
                 "detail": "typ=0.0000 typ_other=0.0000"}]
        inst = {"homograph_winner": "exc", "neither_gate": False, "ctc_fallback": False, "exc_decision": "wccn"}
        with tempfile.TemporaryDirectory() as td:
            data, leaf = Path(td) / "data", Path(td) / "leaf"
            data.mkdir()
            leaf.mkdir()
            # the set has since corrected u1: it asks for x_a
            (data / "provenance.json").write_text(json.dumps({"items": [
                {"uttid": "u1", "wordid": "x_a", "pos": "p", "relabel": {"from": "x_b"}},
                {"uttid": "u2", "wordid": "x_a", "pos": "p"}, {"uttid": "u3", "wordid": "x_b", "pos": "p"}]}))
            (leaf / "gop.txt").write_text(S.render_homograph(rows, 2, "exc", line))
            (leaf / "gop.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
            self.assertEqual(S.regrade_leaf(inst, data, leaf), 0)
            txt = (leaf / "gop.txt").read_text()
            self.assertIn("u1 1 exc x_a x_a wmargin=+0.2500 typ=0.2000 typ_other=0.6000", txt)   # by `w`, not by typicality
            self.assertIn("u2 0 exc neither x_a", txt)
            self.assertIn(f"#CONFIG: {line}", txt)                # the rule's tag stays on the line
            # under the typicality instrument this leaf is not re-decided from its evidence
            after = txt
            self.assertEqual(S.regrade_leaf({k: v for k, v in inst.items() if k != "exc_decision"}, data, leaf), 1)
            self.assertEqual((leaf / "gop.txt").read_text(), after)
            # nor a typicality leaf under the whitened rule: it holds no such scores
            (leaf / "gop.txt").write_text(S.render_homograph(rows, 2, "exc", line.replace(f" {S.DECISION_TAG}", "")))
            self.assertEqual(S.regrade_leaf(inst, data, leaf), 1)

    def test_heldout_block_without_the_gate_never_loses_a_right_answer(self):
        from scripts.prep import mine_pron_exemplars as M
        rows = [("w1", "a", {"a": 0.5, "b": 0.2}), ("w1", "a", {"a": 0.04, "b": 0.01}),
                ("w1", "b", {"a": 0.03, "b": 0.02}), ("w2", "c", {"c": 0.3, "d": 0.6})]
        tone = {"w1": True, "w2": False}
        by_on, on = M._test_block(rows, tone, True)
        by_off, off = M._test_block(rows, tone, False)
        self.assertEqual((on["test_acc"], off["test_acc"]), (0.25, 0.5))
        self.assertTrue(all(o >= g for w in by_on for g, o in zip(by_on[w], by_off[w])))
        self.assertEqual(off["tone_only"], {"n": 3, "n_words": 1, "acc": 0.6667})

    def test_shipped_validation_files_are_those_of_the_shipped_gate_setting(self):
        """The numbers RESULTS_CONDITIONS.md cites (bench_exc_whd_en.json, instrument_zh.json `evidence`) describe the
        instrument as it grades: its gate setting, its decision rule and its encoder layer. The runs the instrument
        rules were decided on (with the gate) and, after the 2026-12-11 change of encoder and rule, the validation
        of the setup shipped until then are kept beside them."""
        import json
        A = REPO / "assets" / "gop"
        load = lambda name: json.loads((A / name).read_text())  # noqa: E731
        en, zh = load("instrument_en.json"), load("instrument_zh.json")
        whd = load("bench_exc_whd_en.json")
        xc = load("exc_config_en.json")
        self.assertEqual(whd.get("neither_gate", True), en.get("neither_gate", True))
        self.assertEqual(whd.get("exc_decision", "typicality"), en.get("exc_decision", "typicality"))
        self.assertEqual((whd["encoder"], whd["layer"]), (xc["encoder"], xc["layer"]))
        self.assertEqual(load("bench_kokoro_homograph_en.json").get("neither_gate", True), en.get("neither_gate", True))
        self.assertEqual(en["evidence"]["exc_minus_ctc_delta"], whd["delta"])
        if not en.get("neither_gate", True):
            gated = load("bench_exc_whd_en_gated.json")
            self.assertEqual(en["evidence_with_gate"]["exc_minus_ctc_delta"], gated["delta"])
            # the typicality run without the gate that the gated one is "the same run, gate back on" of
            prev = whd if en.get("exc_decision", "typicality") == "typicality" else load("bench_exc_whd_en_hubert18_typicality.json")
            self.assertEqual(prev["with_gate"]["acc_exc"], gated["acc_exc"])
            self.assertGreaterEqual(prev["acc_exc"], gated["acc_exc"])
            if prev is not whd:
                self.assertEqual(en["evidence_hubert18_typicality"]["exc_minus_ctc_delta"], prev["delta"])
        self.assertEqual(en["homograph_winner"] == "exc", whd["delta_ci"][0] > 0)             # the instrument rule
        self.assertEqual(en["stress_only_exc"], whd["stress_only"]["ci"][0] > 0.5)
        loso = load("bench_exc_loso_zh.json")
        zc = load("exc_config_zh.json")
        self.assertEqual((loso["encoder"], loso["layer"]), (zc["encoder"], zc["layer"]))
        self.assertEqual(loso.get("exc_decision", "typicality"), zh.get("exc_decision", "typicality"))
        self.assertEqual(zh["evidence"]["test_acc"], loso["test_acc"])
        self.assertGreaterEqual(zh["evidence"]["test_ci"][0], zh["evidence"]["bar"])
        if not zh.get("neither_gate", True):
            prev = loso if zh.get("exc_decision", "typicality") == "typicality" else load("bench_exc_loso_zh_whisper32_typicality.json")
            self.assertTrue(prev["with_gate"]["reproduces_rule_evidence"])
            self.assertEqual(zh["evidence_with_gate"]["test_acc"], prev["with_gate"]["test_acc"])

if __name__ == "__main__":
    unittest.main()
