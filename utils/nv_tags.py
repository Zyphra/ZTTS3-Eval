"""The NVMOS non-verbal tag vocabulary (github.com/yongaifadian1/NVMOS README).

Stdlib only: imported by `utils/text_norm.py` (main venv) and by
`scripts/score/score_nvmos.py`, which runs inside the NVMOS venv where neither
`zhconv` nor `jiwer` is installed.
"""
import re

NVMOS_TAGS = ("ahem", "chuckle", "cough", "cry", "exhale", "hiss", "hum", "inhale", "laugh",
              "moan", "pant", "sigh", "smack", "sneeze", "sniffle", "snore")
NV_TAG_RE = re.compile(r"\[(?:%s)\]" % "|".join(NVMOS_TAGS))
