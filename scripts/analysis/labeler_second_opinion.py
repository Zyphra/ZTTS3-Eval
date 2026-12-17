#!/usr/bin/env python3
"""A second, independent reading predictor per language, and the precision of keeping only labels it agrees with.

The LLM labeler alone misses the 0.975 bar outside English (Russian passes on all items but not on its held-out
homographs; assets/gop/labeler_gold_*_think.json). A second predictor that errs differently can filter its labels: an
exemplar is kept only when both agree.

  zh-cpp    g2pM 0.1.2.5 (Apache-2.0, a polyphone model trained on CPP train; the items are CPP test)
  ja-bench  pyopenjtalk-plus 0.4.1.post10 (OpenJTalk); its sentence reading picks the option whose kana it contains
  any set   MiMo-V2.5-Pro on Zyphra Cloud, same prompt (labeler_gold.py validate --provider zyphra
            --model XiaomiMiMo/MiMo-V2.5-Pro -> preds_<set>_mimo-v2.5-pro.jsonl), where that run exists
  Japanese prompt variants (labeler_gold.py validate --prompt ja-v2 / ja-v3, both models) are compared on dev words
  only, and the chosen one is recorded under "ja_prompt_selection".
  Japanese three-way filter (Qwen ∧ MiMo ∧ OpenJTalk, ja-v3), decided by JA_THREE_RULE on ja-bench + ja-modern
  -> "ja_three_way".

Neither tool is in the shared venv; install them into a scratch directory and put it on PYTHONPATH:
  uv pip install --target /tmp/g2pm_pkg g2pM==0.1.2.5
  uv pip install --target /tmp/ojt_pkg pyopenjtalk-plus==0.4.1.post10
  PYTHONPATH=/tmp/g2pm_pkg:/tmp/ojt_pkg .venv/bin/python scripts/analysis/labeler_second_opinion.py
-> assets/gop/labeler_second_opinion.json: {set: {second opinion: {all, dev, test}}}
"""
import collections
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = REPO / "results" / "_gop_bench" / "labeler_gold"


def kata(s):
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


ROW = {"a": "アカサタナハマヤラワガザダバパ", "i": "イキシチニヒミリギジヂビピ", "u": "ウクスツヌフムユルグズヅブプ",
       "e": "エケセテネヘメレゲゼデベペ", "o": "オコソトノホモヨロゴゾドボポ"}
VOWEL = {c: v for v, cs in ROW.items() for c in cs}
SMALL = {"ャ": "a", "ュ": "u", "ョ": "o", "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o"}


def norm_kana(s):
    """Katakana, punctuation dropped, long vowels spelled out (ー, ou, ei) as in the Beam-JA-Yomi scoring."""
    s = re.sub(r"[^ァ-ヴー]", "", kata(s)).replace("ヲ", "オ").replace("ヂ", "ジ").replace("ヅ", "ズ")
    out = []
    for c in s:
        pv = SMALL.get(out[-1]) or VOWEL.get(out[-1]) if out else None
        if c == "ー" and pv:
            c = {"a": "ア", "i": "イ", "u": "ウ", "e": "エ", "o": "オ"}[pv]
        elif c == "ウ" and pv == "o":
            c = "オ"
        elif c == "イ" and pv == "e":
            c = "エ"
        out.append(c)
    return "".join(out)


def second_zh(items):
    from g2pM import G2pM
    m = G2pM()
    out = []
    for it in items:
        p = m(it["sentence"], tone=True, char_split=True)
        pron = p[it["start"]] if len(p) == len(it["sentence"]) else None
        out.append(next((o["id"] for o in it["options"] if o["pron"] == pron), None))
    return out


def second_ja(items):
    import pyopenjtalk
    out = []
    for it in items:
        r = norm_kana(pyopenjtalk.g2p(it["sentence"], kana=True))
        hit = [o["id"] for o in it["options"] if norm_kana(o["pron"]) and norm_kana(o["pron"]) in r]
        out.append(hit[0] if len(hit) == 1 else None)
    return out


def main():
    from scripts.prep.prelabel_whd_senses import bootstrap_ci
    res = {}
    def from_preds(tag):
        return lambda items: [json.loads(l)["pred"] for l in open(OUT / f"preds_{tag}.jsonl", encoding="utf-8")]
    # (set, second opinion, its predictions, prompt suffix of both runs: "" = wikt-sense-v1)
    runs = [("zh-cpp", "g2pM 0.1.2.5", second_zh, ""), ("ja-bench", "pyopenjtalk-plus 0.4.1.post10", second_ja, "")]
    runs += [(s, "MiMo-V2.5-Pro (Zyphra Cloud)" + (f", prompt {v[1:]}" if v else ""), from_preds(f"{s}_mimo-v2.5-pro{v}"), v)
             for s in ("ru-stoliar", "fr-wikt", "de-wikt", "ja-bench", "ja-kanji", "ja-aozora", "ja-modern", "ja-joyo", "zh-cpp")
             for v in ("", "_ja-v2", "_ja-v3")
             if (OUT / f"preds_{s}_mimo-v2.5-pro{v}.jsonl").exists() and (OUT / f"preds_{s}_think{v}.jsonl").exists()]
    dev_pool = collections.defaultdict(list)      # prompt -> agreement hits on dev words of the Japanese sets
    for name, tool, fn, v in runs:
        items = [json.loads(l) for l in open(OUT / f"items_{name}.jsonl", encoding="utf-8")]
        llm = [json.loads(l)["pred"] for l in open(OUT / f"preds_{name}_think{v}.jsonl", encoding="utf-8")]
        lemmas = sorted({it["lemma"] for it in items})
        second = fn(items)

        def stats(idx):
            alone = [int(second[i] == items[i]["gold"]) for i in idx]
            agree = [i for i in idx if second[i] is not None and second[i] == llm[i]]
            h = [int(llm[i] == items[i]["gold"]) for i in agree]
            lo, hi = bootstrap_ci(h) if h else (0.0, 0.0)
            lo2, hi2 = bootstrap_ci(alone)
            return {"n": len(idx), "second_alone": round(sum(alone) / len(alone), 4), "second_alone_ci": [round(lo2, 4), round(hi2, 4)],
                    "agree_coverage": round(len(agree) / len(idx), 4), "agree_acc": round(sum(h) / len(h), 4) if h else None,
                    "agree_ci": [round(lo, 4), round(hi, 4)], "agree_passes_0.975": bool(h) and lo >= 0.975}
        allx = list(range(len(items)))
        dev = [i for i in allx if lemmas.index(items[i]["lemma"]) % 2 == 0]
        res.setdefault(name, {})[tool] = {
            "llm": f"Qwen3.8-27B reasoning on (labeler_gold_{name}_think{v}.json)", "all": stats(allx),
            "dev": stats(dev), "test": stats([i for i in allx if lemmas.index(items[i]["lemma"]) % 2 == 1])}
        print(name, tool, json.dumps(res[name][tool]), flush=True)
        if name in ("ja-bench", "ja-kanji") and tool.startswith("MiMo"):     # the sets the prompt was chosen on
            dev_pool[v[1:] or "wikt-sense-v1"] += [(second[i] is not None and second[i] == llm[i],
                                                   llm[i] == items[i]["gold"]) for i in dev]
    # Japanese prompt, chosen on dev words only (ja-bench + ja-kanji pooled): highest Qwen ∧ MiMo agreement accuracy,
    # ties by coverage. Test words are read for the chosen prompt; the rule was fixed before the variants ran.
    if len(dev_pool) > 1:
        sel = {p: {"dev_agree_acc": round(sum(c for a, c in v if a) / max(1, sum(a for a, _ in v)), 4),
                   "dev_coverage": round(sum(a for a, _ in v) / len(v), 4), "dev_n": len(v)} for p, v in dev_pool.items()}
        chosen = max(sel, key=lambda p: (sel[p]["dev_agree_acc"], sel[p]["dev_coverage"]))
        res["ja_prompt_selection"] = {"rule": "dev words of ja-bench + ja-kanji pooled; Qwen ∧ MiMo agreement accuracy, "
                                              "ties by coverage", "candidates": sel, "chosen": chosen}
        print("ja prompt selection", json.dumps(res["ja_prompt_selection"]), flush=True)
    res["ja_three_way"] = ja_three_way(bootstrap_ci)
    print("ja three-way", json.dumps({k: v for k, v in res["ja_three_way"].items() if k != "rule"}), flush=True)
    (REPO / "assets" / "gop" / "labeler_second_opinion.json").write_text(json.dumps(res, indent=1))


#: Fixed 2026-11-05, before any three-way number was computed.
JA_THREE_RULE = (
    "the Japanese exemplar labeler is Qwen3.8-27B (reasoning on, prompt ja-v3) ∧ MiMo-V2.5-Pro (ja-v3) ∧ OpenJTalk "
    "(pyopenjtalk-plus 0.4.1.post10, second_ja: the one option whose kana its sentence reading contains, else no "
    "answer); a label is kept only when all three pick the same option. It is held to the word-level modern gold, "
    "ja-bench and ja-modern pooled (the kind of target the staged ja set has and the kind of text the mined "
    "transcripts are), each split by word as for every labeler check (sorted, even dev, odd test). Dev first: test is "
    "read only if the pooled dev agreement accuracy's 2.5th item-bootstrap percentile is >= 0.975, and the labeler "
    "passes iff the pooled test one is too. ja-aozora (literary), ja-kanji and ja-joyo (kanji level) are reported on "
    "all items and decide nothing.")
JA_DECIDING = ("ja-bench", "ja-modern")
JA_REPORTED = ("ja-aozora", "ja-kanji", "ja-joyo")


def ja_three_way(bootstrap_ci):
    def load(name):
        items = [json.loads(l) for l in open(OUT / f"items_{name}.jsonl", encoding="utf-8")]
        q = [json.loads(l)["pred"] for l in open(OUT / f"preds_{name}_think_ja-v3.jsonl", encoding="utf-8")]
        m = [json.loads(l)["pred"] for l in open(OUT / f"preds_{name}_mimo-v2.5-pro_ja-v3.jsonl", encoding="utf-8")]
        o = second_ja(items)
        lemmas = sorted({it["lemma"] for it in items})
        return [(lemmas.index(it["lemma"]) % 2 == 0, a is not None and a == b == c, a == it["gold"])
                for it, a, b, c in zip(items, q, m, o)]

    def stats(rows):
        h = [int(ok) for _, agree, ok in rows if agree]
        lo, hi = bootstrap_ci(h) if h else (0.0, 0.0)
        return {"n": len(rows), "coverage": round(len(h) / max(len(rows), 1), 4),
                "acc": round(sum(h) / len(h), 4) if h else None, "ci": [round(lo, 4), round(hi, 4)],
                "passes_0.975": bool(h) and lo >= 0.975}
    deciding = [r for name in JA_DECIDING for r in load(name)]
    out = {"rule": JA_THREE_RULE, "dev": stats([r for r in deciding if r[0]])}
    out["test"] = (stats([r for r in deciding if not r[0]]) if out["dev"]["passes_0.975"]
                   else "unread: dev did not clear the bar")
    out["passes"] = isinstance(out["test"], dict) and out["test"]["passes_0.975"]
    out["reported"] = {name: stats(load(name)) for name in JA_REPORTED}
    return out


if __name__ == "__main__":
    main()
