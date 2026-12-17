"""Statistics for the `entity` family: intervals, partial credit, agreement, reliability.

The entity grade is one bit per item, so everything here is about reading that
bit honestly:

* `wilson_interval` -- a 95 % interval for a match rate. With 20 items per
  category a rate of 0.80 is known to about +-17 points; a table cell without
  its interval invites ranking systems on noise.
* `substring_edit_distance` -- the partial-credit companion to the match bit.
  The bit says the entity was not recovered; the distance says whether it was
  one digit off or absent. It is a diagnostic: the headline stays the bit.
* `agreement` -- how often two ASRs grade the same item the same way. The grader
  is itself an instrument; where two recognisers disagree the item is
  measurement-limited, not a verdict on the TTS.
* `pass_metrics` -- reliability over k independent generations of the same item
  (EVA-Bench's pass@1 / pass@k / pass^k). A system that gets an item right
  3 draws out of 5 is not a system that gets it right.

Pure python, no numpy: the doc builder and the scorers import it.
"""
import math
import random

Z95 = 1.959963984540054


def wilson_interval(hits, n, z=Z95):
    """Wilson score interval `(lo, hi)` for `hits` of `n`, as fractions.

    Chosen over the normal approximation because the rates here sit near 0 and
    1 with small n, where the normal interval leaves [0, 1]. `n == 0` has no
    interval, so it is `(None, None)` rather than a fake `(0, 1)`.
    """
    if n <= 0:
        return None, None
    p = hits / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def substring_edit_distance(pattern, text, starts=None, ends=None):
    """Least edit distance between `pattern` and ANY substring of `text`.

    Sellers' algorithm: the first DP row is zero (the match may start anywhere)
    and the answer is the row minimum (it may end anywhere). Unit costs.
    `starts` / `ends` (one bool per position 0..len(text)) restrict where the
    substring may begin and end; text skipped to reach an allowed start is paid
    for as insertions.
    """
    m = len(pattern)
    if m == 0:
        return 0
    starts = starts or [True] * (len(text) + 1)
    ends = ends or [True] * (len(text) + 1)
    prev = list(range(m + 1))               # column j-1, indexed by pattern prefix
    best = prev[m] if ends[0] else float("inf")
    for j, ch in enumerate(text, 1):
        cur = [0 if starts[j] else prev[0] + 1] + [0] * m
        for i in range(1, m + 1):
            cost = 0 if pattern[i - 1] == ch else 1
            cur[i] = min(prev[i - 1] + cost, prev[i] + 1, cur[i - 1] + 1)
        if ends[j] and cur[m] < best:
            best = cur[m]
        prev = cur
    return best


def substring_alignment_errors(pattern, text, starts=None, ends=None):
    """`(distance, errors)`: the best substring alignment of `pattern` in `text`,
    with `errors[i]` True when `pattern[i]` was substituted or deleted in it.

    The same alignment `substring_edit_distance` scores (with the same `starts` /
    `ends`), with a backtrace, so a miss can be charged to the characters that
    caused it ("BQ7781" heard as "BQ7782" charges the final 1). Insertions in
    `text` charge no pattern character. Ties prefer a match or substitution over a
    deletion, then the earliest end, so the result is deterministic.
    """
    m, n = len(pattern), len(text)
    if m == 0:
        return 0, []
    starts = starts or [True] * (n + 1)
    ends = ends or [True] * (n + 1)
    d = [[0] * (n + 1) for _ in range(m + 1)]   # d[i][j]: pattern[:i] ending at text[:j]
    for j in range(1, n + 1):
        d[0][j] = 0 if starts[j] else d[0][j - 1] + 1
    for i in range(1, m + 1):
        d[i][0] = i
        for j in range(1, n + 1):
            cost = 0 if pattern[i - 1] == text[j - 1] else 1
            d[i][j] = min(d[i - 1][j - 1] + cost, d[i - 1][j] + 1, d[i][j - 1] + 1)
    j = min((k for k in range(n + 1) if ends[k]), key=lambda k: (d[m][k], k))
    dist, errors, i = d[m][j], [False] * m, m
    while i > 0:
        if j > 0 and d[i][j] == d[i - 1][j - 1] + (pattern[i - 1] != text[j - 1]):
            errors[i - 1] = pattern[i - 1] != text[j - 1]
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            errors[i - 1] = True
            i -= 1
        else:
            j -= 1
    return dist, errors


def agreement(a, b):
    """Agreement of two aligned 0/1 gradings.

    Returns `{n, both_pass, both_fail, only_a, only_b, agree, kappa}`. Cohen's
    kappa is `None` when chance agreement is 1 (both graders constant), where it
    is undefined; raw `agree` is always given. Kappa matters here because the
    rates are high: 90 % raw agreement between two graders that both pass 90 %
    of items is what independent graders would produce by chance.
    """
    if len(a) != len(b):
        raise ValueError(f"unaligned gradings: {len(a)} vs {len(b)}")
    n = len(a)
    both_pass = sum(1 for x, y in zip(a, b) if x and y)
    both_fail = sum(1 for x, y in zip(a, b) if not x and not y)
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    if n == 0:
        return {"n": 0, "both_pass": 0, "both_fail": 0, "only_a": 0, "only_b": 0,
                "agree": None, "kappa": None}
    po = (both_pass + both_fail) / n
    pa, pb = (both_pass + only_a) / n, (both_pass + only_b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = None if pe >= 1.0 else (po - pe) / (1.0 - pe)
    return {"n": n, "both_pass": both_pass, "both_fail": both_fail,
            "only_a": only_a, "only_b": only_b, "agree": po, "kappa": kappa}


def pass_metrics(trials):
    """Reliability of k draws per item.

    `trials` is one list of 0/1 grades per item, every list the same length k.
    Returns `{n_items, k, pass_at_1, pass_at_k, pass_all_k}`:

    * `pass_at_1`   mean per-draw pass rate (what a single-run table reports);
    * `pass_at_k`   share of items passed by at least one draw (the ceiling);
    * `pass_all_k`  share of items passed by EVERY draw (the reliability floor,
      EVA-Bench's pass^k read on the k observed draws, not the smoothed p^k).
    """
    if not trials:
        return {"n_items": 0, "k": 0, "pass_at_1": None, "pass_at_k": None,
                "pass_all_k": None}
    k = len(trials[0])
    if k == 0 or any(len(t) != k for t in trials):
        raise ValueError("every item needs the same, non-zero number of draws")
    n = len(trials)
    return {"n_items": n, "k": k,
            "pass_at_1": sum(sum(t) for t in trials) / (n * k),
            "pass_at_k": sum(1 for t in trials if any(t)) / n,
            "pass_all_k": sum(1 for t in trials if all(t)) / n}


def bootstrap_pass_metrics(trials, n_boot=2000, seed=0, alpha=0.05):
    """`pass_metrics` plus a percentile CI per metric from an ITEM bootstrap.

    Items are resampled, never draws: the k draws of one item are not
    independent (an item that is hard is hard every time), so resampling draws
    would claim n*k independent observations and an interval far too narrow.
    Seeded, so a re-run of the report prints the same interval.
    """
    point = pass_metrics(trials)
    if not trials:
        return point
    rng = random.Random(seed)
    n = len(trials)
    samples = {"pass_at_1": [], "pass_at_k": [], "pass_all_k": []}
    for _ in range(n_boot):
        m = pass_metrics([trials[rng.randrange(n)] for _ in range(n)])
        for key in samples:
            samples[key].append(m[key])
    lo_i, hi_i = int(n_boot * alpha / 2), int(n_boot * (1 - alpha / 2)) - 1
    for key, vals in samples.items():
        vals.sort()
        point[key + "_ci"] = (vals[lo_i], vals[hi_i])
    return point


def edit_distance(a, b):
    """Plain Levenshtein distance between two strings (unit costs)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j - 1] + (ca != cb), prev[j] + 1, cur[j - 1] + 1))
        prev = cur
    return prev[-1]
