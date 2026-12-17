"""The contract every set adapter follows (scripts/results_doc/set_items/__init__.py).

An adapter turns one scored leaf of a family set into per-item detail for the explorer's
drawer: what the item asked for, what the scorer heard, and the verdict.

    Adapter(files, describe, load)

files     leaf-relative names of the files `load` reads (missing ones are fine); they key
          the server's cache, so list every file whose change must refresh the drawer.
describe  lang -> the set's descriptor (JSON), shown once above the rows:
            grade   the verdict's label ("entity match", "intended reading", "Kana-CER")
            kind    "pass" (item.ok is 1 / 0 / None) or "value" (item.value is a number)
            unit    the value's unit ("%", "PER", "0–5", …); "" for pass
            higher  True when a larger value is better (value kind)
            expect  label of what the item asked for ("expected spoken form", "intended reading")
            heard   label of what the scorer measured ("heard", "transcribed", "counted")
            note    one sentence: what one item is and how it is graded
            pairs   pairwise sets only: {"grade": the pair verdict's label, "note": what one
                    pair is}. The drawer then shows one row per pair, its members side by
                    side; a pair is right in a draw when every member is, and a pair with
                    an ungraded member in any draw is left out (the report's pair rule)
load      (leaf, data, lang) -> {uttid: item}; `leaf` is the absolute result dir
          results/<model>/<set>/<lang>, `data` the absolute data/<set>/<lang>. One entry per
          scored uttid of the leaf (a unit that covers several uttids, e.g. a punctuation
          pair, gives each of them the unit's verdict). item fields, all optional:
            ok        1 / 0, or None when the scorer could not grade the item (pass kind)
            value     the graded number (value kind)
            expect    what the item asked for, as text
            heard     what the scorer heard / measured, as text
            evidence  the scorer's own detail, short ("margin=-2.4", "PER 0.31")
            tags      short item metadata ["class: money", "rare cluster"]
            units     1 / 0 per graded unit when the family grades several units in one item
                      (norm: its spans); `ok` is then 1 only when every unit is right, and the
                      drawer's pass rate is over units, as the families view grades it
            focus     [start, end) character span of the graded words in the item's text
          pairwise sets add:
            pair      the pair id, shared by the members of one pair
            member    this member's label ("plain .", "marked ?", "sense: noun")
            measures  {name: formatted value} the scorer measured on this member, compared
                      side by side with the other member's
            partner   the other member when it lies outside this leaf (stylechan: the same
                      system's take on the neutral prompt): {member, measures, wav,
                      prompt_wav}; `wav` / `prompt_wav` are repo-relative paths that the
                      server turns into the row's `partner_url` / `partner_prompt_url`
          The dispatcher adds `draws` (the verdict per draw) and, for the families of
          RESULTS_CONDITIONS.md, `failed` (the failure reason, with the failure value set);
          adapters do not apply the failure rule themselves.
"""
import json
import os
from typing import Callable, NamedTuple


class Adapter(NamedTuple):
    files: tuple
    describe: Callable
    load: Callable


def read_jsonl(path):
    """The records of a JSONL file ([] when missing); blank lines skipped."""
    try:
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    except OSError:
        return []


def provenance(data):
    """{uttid: item} of data/<set>/<lang>/provenance.json ({} when the set has none)."""
    try:
        with open(os.path.join(data, "provenance.json"), encoding="utf-8") as fh:
            items = json.load(fh).get("items", [])
    except OSError:
        return {}
    return {it["uttid"]: it for it in items if "uttid" in it}
