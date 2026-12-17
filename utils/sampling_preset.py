"""Resolve a named sampling preset into CLI flags for one generation path.

Sampling used to be declared in four places with three different sets of
values: the served request models, the eval client's argparse defaults, and a
hand-copied ``gen_args`` string per sbatch script. A job that forgot to pass
``gen_args`` silently inherited the released-model preset, which is what made
results/s1dac_50k score 25.72 against 5.19 for the same checkpoint.

Presets live in utils/sampling_presets.json. They are MODEL-SPECIFIC -- see the
_comment block there. This module only resolves and renders them; it holds no
values of its own.

The two generation paths spell the same knobs differently, so each preset is
rendered per dialect:

    served   scripts/gen/generate_zonos2.py   --repetition-penalty / --repetition-window
    lingua   apps.zonos.generate          --rep-penalty        / --rep-window

Usage:
    python3 utils/sampling_preset.py s1dac --dialect lingua
    python3 utils/sampling_preset.py zonos2_released --dialect served
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PRESETS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "sampling_presets.json")

# preset key -> flag name, per dialect. Keys absent from a dialect's map are not
# emitted for it (e.g. batch size is a lingua-only concern).
_DIALECTS = {
    "served": {
        "temperature": "--temperature",
        "topk": "--topk",
        "top_p": "--top-p",
        "min_p": "--min-p",
        "max_tokens": "--max-tokens",
        "repetition_window": "--repetition-window",
        "repetition_penalty": "--repetition-penalty",
        "repetition_codebooks": "--repetition-codebooks",
    },
    "lingua": {
        "temperature": "--temperature",
        "topk": "--topk",
        "top_p": "--top-p",
        "min_p": "--min-p",
        "max_tokens": "--max-tokens",
        "repetition_window": "--rep-window",
        "repetition_penalty": "--rep-penalty",
        "repetition_codebooks": "--rep-codebooks",
    },
}


def load_presets(path: str = PRESETS_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["presets"]


def resolve(name: str, dialect: str, path: str = PRESETS_PATH) -> list[str]:
    """Render preset ``name`` as a flag list for ``dialect``."""
    presets = load_presets(path)
    if name not in presets:
        raise KeyError(
            f"unknown sampling preset {name!r}; known: {sorted(presets)}"
        )
    if dialect not in _DIALECTS:
        raise KeyError(
            f"unknown dialect {dialect!r}; known: {sorted(_DIALECTS)}"
        )
    preset = presets[name]
    flags: list[str] = []
    for key, flag in _DIALECTS[dialect].items():
        if key in preset:
            flags += [flag, str(preset[key])]
    return flags


# The lingua offline path (apps/zonos/sampling_presets.py) carries the same
# numbers in Python, because that repo's venv cannot import this one. Two
# copies drift silently, so make the drift assertable.
LINGUA_PRESETS_DEFAULT = (
    os.environ.get("LINGUA_SAMPLING_PRESETS", "")
)
_LINGUA_FIELD_MAP = {
    "temperature": "temperature",
    "topk": "topk",
    "top_p": "top_p",
    "min_p": "min_p",
    "repetition_penalty": "repetition_penalty",
    "repetition_window": "repetition_window",
    "repetition_codebooks": "repetition_codebooks",
}


def verify_lingua(preset_name: str, lingua_path: str) -> list[str]:
    """Return a list of mismatch descriptions between this repo and lingua."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_lingua_presets", lingua_path)
    module = importlib.util.module_from_spec(spec)
    # @dataclass resolves its own module out of sys.modules during class
    # creation, so the module must be registered BEFORE exec_module.
    sys.modules["_lingua_presets"] = module
    spec.loader.exec_module(module)
    theirs = module.NAMED.get(preset_name)
    if theirs is None:
        return [f"lingua has no preset named {preset_name!r}"]
    ours = load_presets()[preset_name]
    problems = []
    for our_key, their_attr in _LINGUA_FIELD_MAP.items():
        if our_key not in ours:
            continue
        mine, thine = ours[our_key], getattr(theirs, their_attr)
        if float(mine) != float(thine):
            problems.append(f"{our_key}: eval={mine} lingua={thine}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", nargs="?")
    parser.add_argument("--dialect", choices=sorted(_DIALECTS))
    parser.add_argument(
        "--verify-lingua",
        nargs="?",
        const=LINGUA_PRESETS_DEFAULT,
        default=None,
        metavar="PATH",
        help="assert the shared presets match apps/zonos/sampling_presets.py "
        "in the lingua checkout, then exit",
    )
    args = parser.parse_args()
    if args.verify_lingua is not None:
        shared = [n for n in load_presets() if n in ("s1dac",)]
        failed = False
        for name in shared:
            problems = verify_lingua(name, args.verify_lingua)
            if problems:
                failed = True
                for line in problems:
                    print(f"MISMATCH {name}: {line}", file=sys.stderr)
            else:
                print(f"OK {name}: eval and lingua agree")
        return 1 if failed else 0
    if not args.preset or not args.dialect:
        parser.error("preset and --dialect are required unless --verify-lingua")
    try:
        print(" ".join(resolve(args.preset, args.dialect)))
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
