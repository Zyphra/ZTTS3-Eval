#!/usr/bin/env python3
"""The fixed roster of the condition cross (assets/roster.json), for shell callers.

    roster.py names                 the roster systems, in file order
    roster.py supports SYS SET LANG exit 0 when SYS runs SET/LANG, else 1
    roster.py draws SYS FAMILY      draws per item for SYS on FAMILY
    roster.py known SYS             exit 0 for a roster name or any omni_* name

`supports` and `draws` exit 2 with "unknown system <name>" for a name not on
the roster. FAMILY_DRAWS is the only place draw counts are defined; a
deterministic system has one draw everywhere.
"""
import json
import sys
from pathlib import Path

ROSTER = Path(__file__).resolve().parent.parent / "assets" / "roster.json"
# Families whose metric is the prompt speaker, the prompt emotion or the prompt's
# speaking style / channel: a preset voice cannot be graded on them.
CLONE_FAMILIES = ("vbsent", "emotionx", "emotion", "stylechan")
# irregular, irregular_hard (2026-12-12): one draw left a 261-word set at +-3.5 points per system.
# pseudoword_v2 (2026-12-13): the rebuilt invented-word set, generated with three draws from the start.
FAMILY_DRAWS = {"entityx": 3, "nsw": 3, "norm": 3, "normcase": 3, "homograph": 3, "joyo": 3,
                "irregular": 3, "irregular_hard": 3, "pseudoword_v2": 3}


def load(path=ROSTER):
    return json.loads(Path(path).read_text())


def system(name, roster=None):
    for s in (roster or load())["systems"]:
        if s["name"] == name:
            return s
    return None


def family_of(set_name):
    """`vbsent_room` -> `vbsent`; a bare family name is returned unchanged."""
    return set_name.rsplit("_", 1)[0] if "_" in set_name else set_name


def supports(name, set_name, lang, roster=None):
    s = system(name, roster)
    if s is None:
        raise KeyError(name)
    if lang not in s["langs"]:
        return False
    return s["clone"] or family_of(set_name) not in CLONE_FAMILIES


def draws(name, family, roster=None):
    s = system(name, roster)
    if s is None:
        raise KeyError(name)
    return 1 if s["deterministic"] else FAMILY_DRAWS.get(family, 1)


def main(argv):
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    cmd, args = argv[0], argv[1:]
    try:
        if cmd == "names" and not args:
            for s in load()["systems"]:
                print(s["name"])
            return 0
        if cmd == "supports" and len(args) == 3:
            return 0 if supports(*args) else 1
        if cmd == "draws" and len(args) == 2:
            print(draws(*args))
            return 0
        if cmd == "known" and len(args) == 1:
            return 0 if args[0].startswith("omni_") or system(args[0]) else 1
    except KeyError as e:
        print(f"unknown system {e.args[0]}", file=sys.stderr)
        return 2
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
