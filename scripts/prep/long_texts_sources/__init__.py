"""Registry of source documents for `scripts/prep/acquire_long_texts.py`.

`oration_<lang>.py` holds one language's `oration` sources (speeches, sermons, lectures
delivered aloud, cleaned for TTS/ASR scoring); `longform.py` holds the prose sources of
every language. Each module defines `SOURCES` (a list of `common.entry(...)`). Registry
order = module order below = order in `docs.jsonl`.
"""
from . import (longform, oration_de, oration_en, oration_es, oration_fr, oration_it,
               oration_ja, oration_ru, oration_zh)

SOURCES = (oration_zh.SOURCES + oration_ja.SOURCES + oration_de.SOURCES
           + oration_fr.SOURCES + oration_es.SOURCES + oration_it.SOURCES
           + oration_ru.SOURCES + oration_en.SOURCES + longform.SOURCES)
