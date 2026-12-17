"""Build assets/gop/context_lexicon_en.json: the readings the span graders give the words AROUND a target word
(utils.pron_span.context_lexicon). Entries: every lowercase word of misaki's `us_gold` dictionary (the Kokoro
venv ships it), its DEFAULT reading turned into recognizer IPA by `utils.pron.misaki_to_ipa`. Weak forms: the
reduced readings of 23 function words, as they are said inside a sentence; `--weak-forms on|off` says which of the
two the graders use for those words.

    python scripts/prep/build_context_lexicon.py --weak-forms off [--out PATH] [--gold PATH]
"""
import argparse
import datetime
import glob
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.atomic import write_json_atomic  # noqa: E402
from utils.pron import misaki_to_ipa  # noqa: E402

def _default_gold() -> Path:
    if os.environ.get("MISAKI_GOLD"):
        return Path(os.environ["MISAKI_GOLD"])
    kokoro_venv = os.environ.get("KOKORO_VENV", str(Path.home() / ".venvs/kokoro"))
    hits = sorted(glob.glob(f"{kokoro_venv}/lib/python*/site-packages/misaki/data/us_gold.json"))
    return Path(hits[0]) if hits else Path("misaki/data/us_gold.json")

GOLD = _default_gold()
WEAK_FORMS = {"a": "ə", "an": "ən", "the": "ðə", "to": "tə", "of": "əv", "at": "ət", "as": "əz", "and": "ənd",
              "for": "fɚ", "from": "fɹəm", "was": "wəz", "were": "wɚ", "are": "ɚ", "can": "kən", "some": "səm",
              "but": "bət", "or": "ɚ", "has": "həz", "have": "həv", "had": "həd", "them": "ðəm", "than": "ðən",
              "your": "jɚ"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weak-forms", choices=("on", "off"), required=True)
    ap.add_argument("--gold", default=str(GOLD))
    ap.add_argument("--out", default=str(REPO / "assets" / "gop" / "context_lexicon_en.json"))
    args = ap.parse_args()
    entries = {}
    for w, v in json.loads(Path(args.gold).read_text(encoding="utf-8")).items():
        ps = v if isinstance(v, str) else (v.get("DEFAULT") if isinstance(v, dict) else None)
        if ps and w == w.lower():
            entries[w] = misaki_to_ipa(ps)
    out = {"date": datetime.date.today().isoformat(),
           "source": "misaki us_gold.json (DEFAULT readings, lowercase words), via utils.pron.misaki_to_ipa",
           "used_by": "utils.pron_span.span_scorer: the words around the target of the span graders "
                      "(pseudoword, phoneseq); the target keeps its own readings",
           "weak_forms_on": args.weak_forms == "on", "weak_forms": WEAK_FORMS, "entries": entries}
    write_json_atomic(args.out, out, ensure_ascii=False)
    print(f"{len(entries)} entries, weak forms {args.weak_forms} -> {args.out}")


if __name__ == "__main__":
    main()
