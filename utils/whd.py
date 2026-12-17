"""Corrections to Wikipedia Homograph Data (`vendor/whd/data`) that every reader applies.

The vendored files stay as published; these are the errors found in them, with the
evidence. `scripts/prep/build_eval_sets.py` applies them when it builds `homograph_*`
(so a rebuild reproduces the shipped provenance) and
`scripts/score/score_whd_forced_choice.load_inventory` when it lists the readings.
"""

#: wordid -> the corrected `pronunciation` (WHD notation, `'` before the stressed syllable)
PRON_FIXES = {
    # WHD drops the /k/ of the verb ("ə'pɹɑːsəˌmeɪt"); the adjective carries it ("ə'pɹɑːksəmət")
    "approximate_vrb": "ə'pɹɑːksəˌmeɪt",
}

#: WHD sentence id -> (the wordid whose pronunciation the sentence really asks for, the
#: item's category, why). A relabelled item keeps its slot in the set; its minimal pair is
#: dissolved when both members then ask for the same reading.
SENTENCE_FIXES = {
    "eval/bass.tsv:10": ("bass_corp", "name", "\"Richard Bass\" is a surname, read /bæs/; WHD "
                                              "labels it the music sense /beɪs/"),
    # 2026-12-07, QA review of homograph_clean/en (homograph_en_1424, homograph_en_1433)
    "train/transport.tsv:31": ("transport_nou", "noun", "\"sent to transport carriers\": a noun compound "
                                                        "(/ˈtɹænsˌpɔːɹt/); WHD labels it the verb"),
    "eval/upset.tsv:3": ("upset_vrb", "adjective (predicative)",
                         "\"Upset and unaware of ...\": the predicative adjective, read /ʌpˈsɛt/ like the "
                         "verb; WHD labels it the noun /ˈʌpˌsɛt/"),
}

#: WHD sentence id -> why the sentence cannot test its reading. A dropped item keeps its slot
#: (and its pair id) in the set with `excluded` = why; the scorer grades it NA, so its pair
#: drops out of pair accuracy. Found by the QA review of homograph_clean/en (2026-12-07).
SENTENCE_DROPS = {
    "train/buffet.tsv:30": "\"Gemeinhardt and Buffet\": the French maker Buffet Crampon, read /byˈfɛ/, "
                           "neither English reading",
    "eval/contest.tsv:1": "\"He did no contest the seat\": a typo (for \"did not\") that reads as the noun",
    "train/estimate.tsv:83": "\"variously estimate at\": a typo for \"estimated\"",
    "train/blessed.tsv:72": "\"in Jesus' time blessed was ...\": the word is mentioned, not used",
    "train/conflict.tsv:64": "\"comes to conflict with\": the noun reading is defensible",
    "eval/increment.tsv:9": "pads marked \"Increment,\": a button label, not a verb in the sentence",
}


def pronunciation(wordid: str, whd_pronunciation: str) -> str:
    """The reading's pronunciation in WHD notation, corrected where WHD is wrong."""
    return PRON_FIXES.get(wordid, whd_pronunciation)
