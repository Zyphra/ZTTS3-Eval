"""Deterministic item banks of the `irregular`, `pseudoword`, `phoneseq`, `repetition`,
`punctprosody`, `lengthsweep` and `stylechan` families.

Read by `scripts/prep/build_eval_sets.py`, which writes the sets. Item generators:
  - `irregular`: English G2P exception words paired with rule-regularized foil IPA
  - `pseudoword`: frequency-matched regular English controls + `corpus_10pct`-unseen nonce words
  - `phoneseq`: rare English consonant clusters & diphone/triphone transitions
  - `repetition`: exact-count lexical repetitions (N=2..5), near-loop clauses, shared-prefix lists
  - `punctprosody`: minimal punctuation pairs (`.` vs `?`, comma boundaries, `!` / `—` / `…`)
  - `lengthsweep`: un-harnessed single-request 3s–100s duration ladder sampled from offline prose
  - `stylechan`: the neutral English target lines (`STYLECHAN_TARGETS`) every style and
    channel prompt reads

All item lists are deterministic, stdlib-only, and tag each target with exact
character `span`, canonical/foil IPA (compatible with `utils.pron.IpaTokenizer`), and
optional `corpus_10pct` corpus frequency metadata when a `FreqTable` is supplied. Words,
IPA and carrier sentences are authored here, except the `irregular_hard` bank
(assets/irregular/hard_bank_en.jsonl); no external lexicon is read.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Iterable

# --------------------------------------------------------------------------- #
# 1. Irregular English words: (word, canonical_ipa, foil_ipa, category)
# Every foil is a concrete rule-regularized misreading differing by >= 1 clear
# segmental phone so PhoneticXeus CTC forced-choice separates canonical vs foil.
# --------------------------------------------------------------------------- #
IRREGULAR_BANK: tuple[tuple[str, str, str, str], ...] = (
    # Silent consonants (high -> rare)
    ("island", "aɪlənd", "ɪzlənd", "silent_c"),
    ("doubt", "daʊt", "daʊbt", "silent_c"),
    ("debt", "dɛt", "dɛbt", "silent_c"),
    ("subtle", "sʌtəl", "sʌbtəl", "silent_c"),
    ("receipt", "ɹɪsit", "ɹɪsipt", "silent_c"),
    ("indict", "ɪndaɪt", "ɪndɪkt", "silent_c"),
    ("castle", "kæsəl", "kæstəl", "silent_c"),
    ("listen", "lɪsən", "lɪstən", "silent_c"),
    ("whistle", "wɪsəl", "wɪstəl", "silent_c"),
    ("wrestle", "ɹɛsəl", "wɹɛstəl", "silent_c"),
    ("muscle", "mʌsəl", "mʌskəl", "silent_c"),
    ("scissors", "sɪzə˞z", "skɪzə˞z", "silent_c"),
    ("sword", "sɔɹd", "swɔɹd", "silent_c"),
    ("salmon", "sæmən", "sælmən", "silent_c"),
    ("chalk", "t͡ʃɔk", "t͡ʃælk", "silent_c"),
    ("folk", "foʊk", "fɔlk", "silent_c"),
    ("yolk", "joʊk", "joʊlk", "silent_c"),
    ("palm", "pɑm", "pælm", "silent_c"),
    ("psalm", "sɑm", "psælm", "silent_c"),
    ("calf", "kæf", "kælf", "silent_c"),
    ("climb", "klaɪm", "klaɪmb", "silent_c"),
    ("comb", "koʊm", "kɑmb", "silent_c"),
    ("lamb", "læm", "læmb", "silent_c"),
    ("numb", "nʌm", "nʌmb", "silent_c"),
    ("thumb", "θʌm", "θʌmb", "silent_c"),
    ("tomb", "tum", "toʊmb", "silent_c"),
    ("womb", "wum", "woʊmb", "silent_c"),
    ("hymn", "hɪm", "hɪmn", "silent_c"),
    ("solemn", "sɑləm", "sɑləmn", "silent_c"),
    ("condemn", "kəndɛm", "kəndɛmn", "silent_c"),
    ("gnat", "næt", "ɡnæt", "silent_c"),
    ("gnaw", "nɔ", "ɡnɔ", "silent_c"),
    ("gnome", "noʊm", "ɡnoʊm", "silent_c"),
    ("knead", "nid", "knid", "silent_c"),
    ("knee", "ni", "kni", "silent_c"),
    ("knife", "naɪf", "knaɪf", "silent_c"),
    ("knight", "naɪt", "knaɪt", "silent_c"),
    ("knob", "nɑb", "knɑb", "silent_c"),
    ("knot", "nɑt", "knɑt", "silent_c"),
    ("knuckle", "nʌkəl", "knʌkəl", "silent_c"),
    ("wreath", "ɹiθ", "wɹiθ", "silent_c"),
    ("wreck", "ɹɛk", "wɹɛk", "silent_c"),
    ("wrench", "ɹɛnt͡ʃ", "wɹɛnt͡ʃ", "silent_c"),
    ("wrist", "ɹɪst", "wɹɪst", "silent_c"),
    ("wraith", "ɹeɪθ", "wɹeɪθ", "silent_c"),
    ("heir", "ɛɹ", "hɛɹ", "silent_c"),
    ("honest", "ɑnəst", "hɑnəst", "silent_c"),
    ("hour", "aʊə˞", "haʊə˞", "silent_c"),
    ("phlegm", "flɛm", "flɛɡm", "silent_c"),
    ("paradigm", "pæɹədaɪm", "pæɹədɪɡm", "silent_c"),
    ("sign", "saɪn", "saɪɡn", "silent_c"),
    ("reign", "ɹeɪn", "ɹeɪɡn", "silent_c"),
    ("feign", "feɪn", "feɪɡn", "silent_c"),
    ("deign", "deɪn", "deɪɡn", "silent_c"),
    ("malign", "məlaɪn", "məlɪɡn", "silent_c"),
    ("impugn", "ɪmpjun", "ɪmpʌɡn", "silent_c"),
    ("pneumonia", "numoʊnjə", "pnumoʊnjə", "silent_c"),
    ("pneumatic", "numætɪk", "pnumætɪk", "silent_c"),
    ("pseudo", "sudoʊ", "psudoʊ", "silent_c"),
    ("psychic", "saɪkɪk", "psaɪkɪk", "silent_c"),
    ("mnemonic", "nɪmɑnɪk", "mnɪmɑnɪk", "silent_c"),
    ("pterodactyl", "tɛɹədæktəl", "ptɛɹədæktəl", "silent_c"),
    ("asthma", "æzmə", "æsθmə", "silent_c"),
    ("isthmus", "ɪsməs", "ɪsθməs", "silent_c"),
    ("mortgage", "mɔɹɡɪd͡ʒ", "mɔɹtɡeɪd͡ʒ", "silent_c"),
    ("cupboard", "kʌbə˞d", "kʌpbɔɹd", "silent_c"),
    ("raspberry", "ɹæzbɛɹi", "ɹæspbɛɹi", "silent_c"),
    ("wednesday", "wɛnzdeɪ", "wɛdnɛzdeɪ", "silent_c"),
    ("viscount", "vaɪkaʊnt", "vɪskaʊnt", "silent_c"),
    ("subpoena", "səpinə", "sʌbpoʊinə", "silent_c"),
    ("corps", "kɔɹ", "kɔɹps", "silent_c"),
    ("debris", "dəbɹi", "dɛbɹɪs", "silent_c"),
    ("depot", "dipoʊ", "dɛpɑt", "silent_c"),
    ("coup", "ku", "kup", "silent_c"),
    ("faux", "foʊ", "fɔks", "silent_c"),
    ("chassis", "t͡ʃæsi", "t͡ʃæsɪs", "silent_c"),
    ("rapport", "ɹæpɔɹ", "ɹæpɔɹt", "silent_c"),
    ("solder", "sɑdə˞", "soʊldə˞", "silent_c"),
    ("yacht", "jɑt", "jæt͡ʃt", "silent_c"),
    ("aisle", "aɪl", "eɪzəl", "silent_c"),
    # -ough / irregular vowels & digraphs
    ("cough", "kɔf", "kaʊ", "ough_vowel"),
    ("dough", "doʊ", "dɔf", "ough_vowel"),
    ("rough", "ɹʌf", "ɹoʊ", "ough_vowel"),
    ("bough", "baʊ", "bɔf", "ough_vowel"),
    ("trough", "tɹɔf", "tɹoʊ", "ough_vowel"),
    ("thorough", "θɜ˞oʊ", "θɹu", "ough_vowel"),
    ("furlough", "fɜ˞loʊ", "fɜ˞laʊ", "ough_vowel"),
    ("draught", "dɹæft", "dɹaʊt", "ough_vowel"),
    ("freight", "fɹeɪt", "fɹaɪɡt", "ough_vowel"),
    ("sleight", "slaɪt", "sleɪɡt", "ough_vowel"),
    ("wrought", "ɹɔt", "wɹaʊɡt", "ough_vowel"),
    ("plaid", "plæd", "pleɪd", "ough_vowel"),
    ("gauge", "ɡeɪd͡ʒ", "ɡɔd͡ʒ", "ough_vowel"),
    ("sew", "soʊ", "su", "ough_vowel"),
    ("quay", "ki", "kweɪ", "ough_vowel"),
    ("bury", "bɛɹi", "bjʊɹi", "ough_vowel"),
    ("busy", "bɪzi", "bjuzi", "ough_vowel"),
    ("biscuit", "bɪskɪt", "bɪskjut", "ough_vowel"),
    ("circuit", "sɜ˞kɪt", "sɜ˞kjut", "ough_vowel"),
    ("leopard", "lɛpə˞d", "lioʊpɑɹd", "ough_vowel"),
    ("sieve", "sɪv", "siv", "ough_vowel"),
    ("steak", "steɪk", "stik", "ough_vowel"),
    ("hearth", "hɑɹθ", "hɜ˞θ", "ough_vowel"),
    ("suede", "sweɪd", "sud", "ough_vowel"),
    ("suite", "swit", "sut", "ough_vowel"),
    ("queue", "kju", "kwiu", "ough_vowel"),
    ("awry", "əɹaɪ", "ɔɹi", "ough_vowel"),
    ("heinous", "heɪnəs", "hinəs", "ough_vowel"),
    ("yeoman", "joʊmən", "jiəmən", "ough_vowel"),
    ("mauve", "moʊv", "mɔv", "ough_vowel"),
    ("mousse", "mus", "maʊs", "ough_vowel"),
    ("troupe", "tɹup", "tɹaʊp", "ough_vowel"),
    ("weird", "wɪɹd", "waɪə˞d", "ough_vowel"),
    ("tier", "tɪɹ", "taɪə˞", "ough_vowel"),
    ("seize", "siz", "seɪz", "ough_vowel"),
    ("zealot", "zɛlət", "zilɑt", "ough_vowel"),
    ("gaol", "d͡ʒeɪl", "ɡoʊl", "ough_vowel"),
    ("buoy", "bui", "bɔɪ", "ough_vowel"),
    ("touch", "tʌt͡ʃ", "taʊt͡ʃ", "ough_vowel"),
    ("sergeant", "sɑɹd͡ʒənt", "sɜ˞d͡ʒənt", "ough_vowel"),
    # Greek/Latin ch=/k/, final -e pronounced, & classical irregulars
    ("chaos", "keɪɑs", "t͡ʃeɪɑs", "classical"),
    ("choir", "kwaɪə˞", "t͡ʃɔɪə˞", "classical"),
    ("ache", "eɪk", "eɪt͡ʃ", "classical"),
    ("echo", "ɛkoʊ", "ɛt͡ʃoʊ", "classical"),
    ("chasm", "kæzəm", "t͡ʃæzəm", "classical"),
    ("chameleon", "kəmiliən", "t͡ʃəmiliən", "classical"),
    ("charisma", "kəɹɪzmə", "t͡ʃəɹɪzmə", "classical"),
    ("chimera", "kaɪmɪɹə", "t͡ʃɪmɛɹə", "classical"),
    ("chlorine", "klɔɹin", "t͡ʃlɔɹin", "classical"),
    ("cholera", "kɑlə˞ə", "t͡ʃɑlə˞ə", "classical"),
    ("chrysanthemum", "kɹɪsænθəməm", "t͡ʃɹɪsænθəməm", "classical"),
    ("epoch", "ɛpək", "ipɑt͡ʃ", "classical"),
    ("inchoate", "ɪnkoʊət", "ɪnt͡ʃoʊeɪt", "classical"),
    ("lichen", "laɪkən", "lɪt͡ʃən", "classical"),
    ("machination", "mækəneɪʃən", "mæt͡ʃəneɪʃən", "classical"),
    ("monarch", "mɑnɑɹk", "mɑnɑɹt͡ʃ", "classical"),
    ("orchestra", "ɔɹkəstɹə", "ɔɹt͡ʃɛstɹə", "classical"),
    ("orchid", "ɔɹkɪd", "ɔɹt͡ʃɪd", "classical"),
    ("patriarch", "peɪtɹiɑɹk", "peɪtɹiɑɹt͡ʃ", "classical"),
    ("schooner", "skunə˞", "ʃunə˞", "classical"),
    ("sepulcher", "sɛpəlkə˞", "sɛpʌlt͡ʃə˞", "classical"),
    ("stomach", "stʌmək", "stoʊmæt͡ʃ", "classical"),
    ("trachea", "tɹeɪkiə", "tɹæt͡ʃiə", "classical"),
    ("epitome", "ɪpɪtəmi", "ɛpɪtoʊm", "classical"),
    ("hyperbole", "haɪpɜ˞bəli", "haɪpɜ˞boʊl", "classical"),
    ("anemone", "ənɛməni", "ænəmoʊn", "classical"),
    ("catastrophe", "kətæstɹəfi", "kætəstɹoʊf", "classical"),
    ("coyote", "kaɪoʊti", "kɔɪoʊt", "classical"),
    ("dilettante", "dɪlətɑnti", "dɪlətænt", "classical"),
    ("segue", "sɛɡweɪ", "siɡ", "classical"),
    ("thyme", "taɪm", "θaɪm", "classical"),
    ("sphinx", "sfɪŋks", "spɪŋks", "classical"),
    ("zephyr", "zɛfə˞", "zɛpɪɹ", "classical"),
    ("pharaoh", "fɛɹoʊ", "fɑɹɑoʊ", "classical"),
    ("phoenix", "finɪks", "foʊɛnɪks", "classical"),
    ("sarcophagus", "sɑɹkɑfəɡəs", "sɑɹkɑfəd͡ʒəs", "classical"),
    ("larynx", "læɹɪŋks", "lɑɹnɪks", "classical"),
    ("xylophone", "zaɪləfoʊn", "ksɪləfoʊn", "classical"),
    ("onomatopoeia", "ɑnəmɑtəpiə", "ɑnəmɑtoʊpoʊɪə", "classical"),
    ("halcyon", "hælsiən", "hælkjɑn", "classical"),
    # French / Italian / Spanish / global loanword irregulars
    ("colonel", "kɜ˞nəl", "kɑloʊnəl", "loanword"),
    ("ballet", "bæleɪ", "bælɛt", "loanword"),
    ("bouquet", "boʊkeɪ", "boʊkwɛt", "loanword"),
    ("crochet", "kɹoʊʃeɪ", "kɹɑt͡ʃɛt", "loanword"),
    ("gourmet", "ɡʊɹmeɪ", "ɡʊɹmɛt", "loanword"),
    ("chalet", "ʃæleɪ", "t͡ʃælɛt", "loanword"),
    ("parquet", "pɑɹkeɪ", "pɑɹkwɛt", "loanword"),
    ("ricochet", "ɹɪkəʃeɪ", "ɹɪkət͡ʃɛt", "loanword"),
    ("sachet", "sæʃeɪ", "sæt͡ʃɛt", "loanword"),
    ("sorbet", "sɔɹbeɪ", "sɔɹbɛt", "loanword"),
    ("valet", "væleɪ", "vælɛt", "loanword"),
    ("duvet", "duveɪ", "duvɛt", "loanword"),
    ("filet", "fɪleɪ", "fɪlɛt", "loanword"),
    ("croquet", "kɹoʊkeɪ", "kɹɑkwɛt", "loanword"),
    ("debut", "deɪbju", "dɛbʌt", "loanword"),
    ("rendezvous", "ɹɑndeɪvu", "ɹɛndɛzvəs", "loanword"),
    ("bourgeois", "bʊɹʒwɑ", "bɜ˞ɡɔɪs", "loanword"),
    ("victuals", "vɪtəlz", "vɪkt͡ʃuəlz", "loanword"),
    ("worcestershire", "wʊstə˞ʃə˞", "wɔɹsɛstə˞ʃaɪə˞", "loanword"),
    ("chamois", "ʃæmi", "t͡ʃæmɔɪs", "loanword"),
    ("champagne", "ʃæmpeɪn", "t͡ʃæmpæɡn", "loanword"),
    ("chandelier", "ʃændəlɪɹ", "t͡ʃændəlɪɹ", "loanword"),
    ("chaperone", "ʃæpə˞oʊn", "t͡ʃæpə˞oʊn", "loanword"),
    ("charade", "ʃəɹeɪd", "t͡ʃæɹeɪd", "loanword"),
    ("charlatan", "ʃɑɹlətən", "t͡ʃɑɹlətən", "loanword"),
    ("chateau", "ʃætoʊ", "t͡ʃætoʊ", "loanword"),
    ("chauffeur", "ʃoʊfə˞", "t͡ʃɔfə˞", "loanword"),
    ("chic", "ʃik", "t͡ʃɪk", "loanword"),
    ("chiffon", "ʃɪfɑn", "t͡ʃɪfɑn", "loanword"),
    ("chagrin", "ʃəɡɹɪn", "t͡ʃæɡɹɪn", "loanword"),
    ("brochure", "bɹoʊʃʊɹ", "bɹɑt͡ʃʊɹ", "loanword"),
    ("cache", "kæʃ", "keɪt͡ʃ", "loanword"),
    ("quiche", "kiʃ", "kwɪt͡ʃ", "loanword"),
    ("niche", "niʃ", "nɪt͡ʃeɪ", "loanword"),
    ("pastiche", "pæstiʃ", "pæstɪt͡ʃ", "loanword"),
    ("panache", "pənæʃ", "pænæt͡ʃ", "loanword"),
    ("machete", "məʃɛti", "mət͡ʃit", "loanword"),
    ("pistachio", "pɪstæʃioʊ", "pɪstæt͡ʃioʊ", "loanword"),
    ("bruschetta", "bɹuskɛtə", "bɹʌʃɛtə", "loanword"),
    ("gnocchi", "njɑki", "ɡnɑt͡ʃi", "loanword"),
    ("zucchini", "zukini", "zut͡ʃini", "loanword"),
    ("cello", "t͡ʃɛloʊ", "sɛloʊ", "loanword"),
    ("piazza", "piɑtsə", "paɪæzə", "loanword"),
    ("bologna", "bəloʊni", "bəlɑɡnə", "loanword"),
    ("spaghetti", "spəɡɛti", "spəd͡ʒɛti", "loanword"),
    ("quinoa", "kinwɑ", "kwɪnoʊə", "loanword"),
    ("jalapeno", "hɑləpeɪnjoʊ", "d͡ʒæləpinoʊ", "loanword"),
    ("tortilla", "tɔɹtiə", "tɔɹtɪlə", "loanword"),
    ("paella", "paɪeɪə", "peɪɛlə", "loanword"),
    ("tequila", "təkilə", "tɛkwɪlə", "loanword"),
    ("facade", "fəsɑd", "fəkeɪd", "loanword"),
    ("genre", "ʒɑnɹə", "d͡ʒɛnɹə", "loanword"),
    ("regime", "ɹəʒim", "ɹɛd͡ʒaɪm", "loanword"),
    ("mirage", "məɹɑʒ", "mɪɹeɪd͡ʒ", "loanword"),
    ("prestige", "pɹɛstiʒ", "pɹɛstaɪd͡ʒ", "loanword"),
    ("sabotage", "sæbətɑʒ", "sæboʊteɪd͡ʒ", "loanword"),
    ("camouflage", "kæməflɑʒ", "kæmoʊfleɪd͡ʒ", "loanword"),
    ("meringue", "məɹæŋ", "mɛɹɪŋɡ", "loanword"),
    ("harangue", "həɹæŋ", "hæɹæŋɡ", "loanword"),
    ("silhouette", "sɪluɛt", "sɪlhɔʊɛt", "loanword"),
    ("liaison", "lieɪzɑn", "laɪəsən", "loanword"),
    ("macabre", "məkɑbɹə", "məkæbə˞", "loanword"),
    ("naive", "nɑiv", "neɪv", "loanword"),
    ("oblique", "oʊblik", "ɑblɪk", "loanword"),
    ("clique", "klik", "klɪkju", "loanword"),
    ("plaque", "plæk", "plækwə", "loanword"),
    ("opaque", "oʊpeɪk", "oʊpækwə", "loanword"),
    ("technique", "tɛknik", "tɛt͡ʃnɪkju", "loanword"),
    ("poignant", "pɔɪnjənt", "pɔɪɡnənt", "loanword"),
    ("cognac", "koʊnjæk", "kɑɡnæk", "loanword"),
    ("vignette", "vɪnjɛt", "vɪɡnɛt", "loanword"),
    ("comptroller", "kəntɹoʊlə˞", "kɑmptɹoʊlə˞", "loanword"),
    ("connoisseur", "kɑnəsɜ˞", "kɑnɔɪsʊɹ", "loanword"),
    ("croissant", "kwɑsɑnt", "kɹɔɪsænt", "loanword"),
    ("dachshund", "dɑkshʊnd", "dæt͡ʃshʌnd", "loanword"),
    ("daiquiri", "dækə˞i", "daɪkwɪɹi", "loanword"),
    ("denouement", "deɪnumɑn", "dɛnaʊmənt", "loanword"),
    ("dossier", "dɑsieɪ", "dɑsiə˞", "loanword"),
    ("entree", "ɑntɹeɪ", "ɛntɹi", "loanword"),
    ("fiance", "fiɑnseɪ", "faɪæns", "loanword"),
    ("fjord", "fjɔɹd", "fɪd͡ʒɔɹd", "loanword"),
    ("geisha", "ɡeɪʃə", "ɡiʃə", "loanword"),
    ("guerrilla", "ɡəɹɪlə", "ɡwɛɹɪlə", "loanword"),
    ("guillotine", "ɡɪlətin", "ɡwɪlətaɪn", "loanword"),
    ("guitar", "ɡɪtɑɹ", "ɡwɪtɑɹ", "loanword"),
    ("chutzpah", "hʊtspə", "t͡ʃʌtspə", "loanword"),
    ("lingerie", "lɑnʒəɹeɪ", "lɪŋɡə˞i", "loanword"),
    ("memoir", "mɛmwɑɹ", "mɛmɔɪə˞", "loanword"),
    ("reservoir", "ɹɛzə˞vwɑɹ", "ɹɛzə˞vɔɪə˞", "loanword"),
    ("repertoire", "ɹɛpə˞twɑɹ", "ɹɛpə˞tɔɪə˞", "loanword"),
    ("soiree", "swɑɹeɪ", "sɔɪɹi", "loanword"),
    ("voila", "vwɑlɑ", "vɔɪlə", "loanword"),
    ("piquant", "pikənt", "pɪkwænt", "loanword"),
    ("potpourri", "poʊpʊɹi", "pɑtpaʊɹi", "loanword"),
    ("precis", "pɹeɪsi", "pɹisɪs", "loanword"),
    ("protege", "pɹoʊtəʒeɪ", "pɹoʊtid͡ʒ", "loanword"),
    ("risque", "ɹɪskeɪ", "ɹɪskju", "loanword"),
    ("sommelier", "sɑməljeɪ", "sɑməliə˞", "loanword"),
    ("souffle", "sufleɪ", "saʊfəl", "loanword"),
    ("tourniquet", "tɜ˞nɪkət", "tɔɹnɪkwɛt", "loanword"),
    ("ukulele", "jukəleɪli", "ʌkəlil", "loanword"),
)

#: Dictionary variants accepted alongside the established reading (`accepted_ipa` =
#: established first, then these). An item passes when its best accepted reading beats
#: the foil; an item whose foil is itself an accepted reading has no misreading left to
#: contrast and stays in the set ungraded (`ungraded`), so the uttids, texts and prompts
#: systems were generated on do not change. Added 2026-12-07 after every system failed
#: these items with one consistent realisation of the variant (README, `irregular`).
IRREGULAR_VARIANTS: dict[str, tuple[str, ...]] = {
    "mauve": ("mɔv",),
    "dilettante": ("dɪlətɑnt",),
    "croissant": ("kɹəsɑnt",),
}

#: Items kept in the set but not graded, with the reason (same `ungraded` field).
IRREGULAR_UNGRADED: dict[str, str] = {
    # 2026-12-08: every system "failed" it by about 1.5 while the recognizer's free
    # transcription of the word was tʰʃɛloʊ in all 12 leaves (README, `irregular`)
    "cello": "the recognizer hears its /t͡ʃ/ onset as two phones (tʰʃ), so the forced "
             "choice against /s/ grades the recognizer, not the reading",
}


#: The known-answer check of the base bank (scripts/analysis/bench_span_per.py, IRREGULAR_RULE, 2026-12-12):
#: Kokoro says each carrier with the canonical and with the foil reading in two voices; a word is gradable
#: when the forced choice answers `canonical` and `foil` in both. A word that fails it stays in the set
#: ungraded: the grader cannot be shown to hear its misreading (mostly a silent letter whose spelling
#: reading adds a consonant to a cluster: knight /knaɪt/, thumb /θʌmb/, wreck /wɹɛk/).
IRREGULAR_BENCH_PATH = Path(__file__).resolve().parents[2] / "assets" / "gop" / "bench_irregular_kokoro_en.json"
IRREGULAR_BENCH_REASON = ("the known-answer check could not show that the grader tells this word's two "
                          "readings apart (assets/gop/bench_irregular_kokoro_en.json)")


def irregular_not_gradable() -> frozenset:
    """The base-bank words the known-answer check found not gradable; empty when it has not been run."""
    if not IRREGULAR_BENCH_PATH.is_file():
        return frozenset()
    with open(IRREGULAR_BENCH_PATH, encoding="utf-8") as fh:
        return frozenset(json.load(fh).get("not_gradable", {}))


def irregular_readings(word: str, canon_ipa: str, foil_ipa: str) -> dict:
    """The grading fields of one irregular item: `accepted_ipa`, plus `ungraded` (the
    reason) when the foil is one of the accepted readings, the word is in
    `IRREGULAR_UNGRADED`, or the known-answer check found it not gradable
    (`irregular_not_gradable`)."""
    accepted = [canon_ipa, *IRREGULAR_VARIANTS.get(word, ())]
    out = {"accepted_ipa": accepted}
    if foil_ipa in accepted:
        out["ungraded"] = (f"the spelling-rule foil /{foil_ipa}/ is itself an accepted "
                           "dictionary reading")
    elif word in IRREGULAR_UNGRADED:
        out["ungraded"] = IRREGULAR_UNGRADED[word]
    elif word in irregular_not_gradable():
        out["ungraded"] = IRREGULAR_BENCH_REASON
    return out


_IRREG_CARRIERS = (
    "The editor circled the word {} in the second paragraph.",
    "Please read the entry for {} aloud clearly.",
    "During the lecture, she paused to explain {} in detail.",
    "His notebook listed {} right beneath the diagram.",
    "They debated how to pronounce {} after the meeting.",
    "The archival index begins with {} on page four.",
    "Every reviewer noticed {} in the opening sentence.",
    "She wrote {} on the board before continuing.",
)


# --------------------------------------------------------------------------- #
# 2. Regular control words & phonotactically legal nonce pseudowords
# --------------------------------------------------------------------------- #
REGULAR_WORDS: tuple[tuple[str, str], ...] = (
    ("basket", "bæskɪt"), ("napkin", "næpkɪn"), ("velvet", "vɛlvɪt"), ("magnet", "mæɡnɪt"),
    ("blanket", "blæŋkɪt"), ("goblin", "ɡɑblɪn"), ("cobalt", "koʊbɔlt"), ("bandit", "bændɪt"),
    ("cactus", "kæktəs"), ("picnic", "pɪknɪk"), ("tablet", "tæblɪt"), ("planet", "plænɪt"),
    ("sprint", "spɹɪnt"), ("plump", "plʌmp"), ("crisp", "kɹɪsp"), ("frost", "fɹɔst"),
    ("strand", "stɹænd"), ("splint", "splɪnt"), ("talon", "tælən"), ("fabric", "fæbɹɪk"),
    ("metric", "mɛtɹɪk"), ("plastic", "plæstɪk"), ("elastic", "ɪlæstɪk"), ("dramatic", "dɹəmætɪk"),
    ("atlantic", "ætlæntɪk"), ("fantastic", "fæntæstɪk"), ("volcanic", "vɑlkænɪk"), ("magnetic", "mæɡnɛtɪk"),
    ("cosmic", "kɑzmɪk"), ("public", "pʌblɪk"), ("tactic", "tæktɪk"), ("hectic", "hɛktɪk"),
    ("arctic", "ɑɹktɪk"), ("frantic", "fɹæntɪk"), ("rustic", "ɹʌstɪk"), ("optic", "ɑptɪk"),
    ("timber", "tɪmbə˞"), ("lumber", "lʌmbə˞"), ("number", "nʌmbə˞"), ("slumber", "slʌmbə˞"),
    ("ember", "ɛmbə˞"), ("amber", "æmbə˞"), ("winter", "wɪntə˞"), ("splinter", "splɪntə˞"),
    ("printer", "pɹɪntə˞"), ("lantern", "læntə˞n"), ("cavern", "kævə˞n"), ("tavern", "tævə˞n"),
    ("pattern", "pætə˞n"), ("silver", "sɪlvə˞"), ("filter", "fɪltə˞"), ("shelter", "ʃɛltə˞"),
    ("veldt", "vɛlt"), ("blister", "blɪstə˞"), ("cluster", "klʌstə˞"), ("fluster", "flʌstə˞"),
    ("monster", "mɑnstə˞"), ("lobster", "lɑbstə˞"), ("bolster", "boʊlstə˞"), ("holster", "hoʊlstə˞"),
    ("hamster", "hæmstə˞"), ("chapter", "t͡ʃæptə˞"), ("rafter", "ɹæftə˞"), ("craft", "kɹæft"),
    ("draft", "dɹæft"), ("shaft", "ʃæft"), ("swift", "swɪft"), ("drift", "dɹɪft"),
    ("thrift", "θɹɪft"), ("shift", "ʃɪft"), ("script", "skɹɪpt"), ("crypt", "kɹɪpt"),
    ("prompt", "pɹɑmpt"), ("stamp", "stæmp"), ("clamp", "klæmp"), ("cramp", "kɹæmp"),
    ("tramp", "tɹæmp"), ("stump", "stʌmp"), ("clump", "klʌmp"), ("slump", "slʌmp"),
    ("skunk", "skʌŋk"), ("trunk", "tɹʌŋk"), ("plank", "plæŋk"), ("flank", "flæŋk"),
    ("blank", "blæŋk"), ("crank", "kɹæŋk"), ("brisk", "bɹɪsk"), ("flask", "flæsk"),
    ("whisk", "wɪsk"), ("blunt", "blʌnt"), ("grunt", "ɡɹʌnt"), ("stunt", "stʌnt"),
    ("flint", "flɪnt"), ("glint", "ɡlɪnt"), ("print", "pɹɪnt"), ("mint", "mɪnt"),
    ("velum", "viləm"), ("datum", "deɪtəm"), ("stratum", "stɹætəm"), ("pendulum", "pɛnd͡ʒələm"),
    ("tandem", "tændəm"), ("random", "ɹændəm"), ("ransom", "ɹænsəm"), ("bantam", "bæntəm"),
    ("denim", "dɛnɪm"), ("venom", "vɛnəm"), ("melon", "mɛlən"), ("lemon", "lɛmən"),
    ("felon", "fɛlən"), ("wagon", "wæɡən"), ("dragon", "dɹæɡən"), ("beacon", "bikən"),
    ("cabin", "kæbɪn"), ("robin", "ɹɑbɪn"), ("satin", "sætɪn"), ("latin", "lætɪn"),
    ("basin", "beɪsən"), ("mason", "meɪsən"), ("bison", "baɪsən"), ("crimson", "kɹɪmzən"),
)

# Phonotactically legal English syllable templates with unambiguous spelling->IPA mapping
_PW_ONSETS_1 = (
    ("bl", "bl"), ("br", "bɹ"), ("cl", "kl"), ("cr", "kɹ"), ("dr", "dɹ"), ("fl", "fl"),
    ("fr", "fɹ"), ("gl", "ɡl"), ("gr", "ɡɹ"), ("pl", "pl"), ("pr", "pɹ"), ("sk", "sk"),
    ("sl", "sl"), ("sm", "sm"), ("sn", "sn"), ("sp", "sp"), ("st", "st"), ("tr", "tɹ"),
    ("tw", "tw"), ("v", "v"), ("z", "z"), ("d", "d"), ("f", "f"), ("m", "m"), ("n", "n"),
)
_PW_VOWELS_1 = (("a", "æ"), ("e", "ɛ"), ("i", "ɪ"), ("o", "ɑ"), ("u", "ʌ"))
_PW_CODAS_1 = (
    ("n", "n"), ("m", "m"), ("l", "l"), ("s", "s"), ("f", "f"), ("p", "p"),
    ("t", "t"), ("k", "k"), ("nd", "nd"), ("nt", "nt"), ("mp", "mp"), ("sk", "sk"),
    ("st", "st"), ("lt", "lt"), ("sp", "sp"),
)
_PW_SYL2 = (
    ("et", "ɪt"), ("in", "ɪn"), ("on", "ən"), ("en", "ən"), ("ik", "ɪk"),
    ("ak", "æk"), ("el", "əl"), ("ol", "ɑl"), ("um", "əm"), ("an", "ən"),
    ("ip", "ɪp"), ("ot", "ɑt"), ("at", "æt"), ("im", "ɪm"), ("up", "ʌp"),
)
_PW_CARRIERS = (
    "The lab labeled the sample {} on the tray.",
    "Please pronounce the token {} slowly once.",
    "Her chart recorded {} as the control entry.",
    "The manual defines {} in the glossary.",
    "Read the code word {} before the next line.",
    "They tagged the specimen {} for the test.",
)


# --------------------------------------------------------------------------- #
# 3. Controlled phone sequences / rare consonant clusters & diphones
# (word_or_seq, target_ipa, cluster_label, tier)
# --------------------------------------------------------------------------- #
PHONESEQ_BANK: tuple[tuple[str, str, str, str], ...] = (
    # Common clusters (baseline control)
    ("sprint", "spɹɪnt", "spɹ", "common"),
    ("strand", "stɹænd", "stɹ", "common"),
    ("stream", "stɹim", "stɹ", "common"),
    ("splash", "splæʃ", "spl", "common"),
    ("splint", "splɪnt", "spl", "common"),
    ("script", "skɹɪpt", "skɹ", "common"),
    ("scroll", "skɹoʊl", "skɹ", "common"),
    ("scrape", "skɹeɪp", "skɹ", "common"),
    ("shrimp", "ʃɹɪmp", "ʃɹ", "common"),
    ("shroud", "ʃɹaʊd", "ʃɹ", "common"),
    ("shriek", "ʃɹik", "ʃɹ", "common"),
    ("thrive", "θɹaɪv", "θɹ", "common"),
    ("throat", "θɹoʊt", "θɹ", "common"),
    ("throne", "θɹoʊn", "θɹ", "common"),
    ("plants", "plænts", "nts", "common"),
    ("prints", "pɹɪnts", "nts", "common"),
    ("stamps", "stæmps", "mps", "common"),
    ("clamps", "klæmps", "mps", "common"),
    ("blanks", "blæŋks", "ŋks", "common"),
    ("trunks", "tɹʌŋks", "ŋks", "common"),
    ("months", "mʌnθs", "nθs", "common"),
    ("tenths", "tɛnθs", "nθs", "common"),
    ("builds", "bɪldz", "ldz", "common"),
    ("fields", "fildz", "ldz", "common"),
    ("worlds", "wɜ˞ldz", "ɹldz", "common"),
    ("crafts", "kɹæfts", "fts", "common"),
    ("drifts", "dɹɪfts", "fts", "common"),
    ("shifts", "ʃɪfts", "fts", "common"),
    ("blends", "blɛndz", "ndz", "common"),
    ("strands", "stɹændz", "ndz", "common"),
    ("sparks", "spɑɹks", "ɹks", "common"),
    ("storms", "stɔɹmz", "ɹmz", "common"),
    ("swarms", "swɔɹmz", "ɹmz", "common"),
    ("twists", "twɪsts", "sts", "common"),
    ("frosts", "fɹɔsts", "sts", "common"),
    ("crusts", "kɹʌsts", "sts", "common"),
    ("desks", "dɛsks", "sks", "common"),
    ("flasks", "flæsks", "sks", "common"),
    ("masks", "mæsks", "sks", "common"),
    ("clasps", "klæsps", "sps", "common"),
    ("grasps", "ɡɹæsps", "sps", "common"),
    ("wasps", "wɑsps", "sps", "common"),
    ("squint", "skwɪnt", "skw", "common"),
    ("square", "skwɛɹ", "skw", "common"),
    ("squeak", "skwik", "skw", "common"),
    ("bronze", "bɹɑnz", "nz", "common"),
    ("flinch", "flɪnt͡ʃ", "nt͡ʃ", "common"),
    ("branch", "bɹænt͡ʃ", "nt͡ʃ", "common"),
    ("plunge", "plʌnd͡ʒ", "nd͡ʒ", "common"),
    ("sponge", "spʌnd͡ʒ", "nd͡ʒ", "common"),
    ("hearth", "hɑɹθ", "ɹθ", "common"),
    ("warmth", "wɔɹmθ", "ɹmθ", "common"),
    ("fourth", "fɔɹθ", "ɹθ", "common"),
    ("length", "lɛŋθ", "ŋθ", "common"),
    ("strength", "stɹɛŋθ", "ŋθ", "common"),
    ("wealth", "wɛlθ", "lθ", "common"),
    ("health", "hɛlθ", "lθ", "common"),
    ("stealth", "stɛlθ", "lθ", "common"),
    ("filth", "fɪlθ", "lθ", "common"),
    ("width", "wɪdθ", "dθ", "common"),
    # Mid-rarity clusters / complex codas & transitions
    ("prompts", "pɹɑmpts", "mpts", "mid"),
    ("tempts", "tɛmpts", "mpts", "mid"),
    ("exempts", "ɪɡzɛmpts", "mpts", "mid"),
    ("sculpts", "skʌlpts", "lpts", "mid"),
    ("glimpsed", "ɡlɪmpst", "mpst", "mid"),
    ("glimpse", "ɡlɪmps", "mps", "mid"),
    ("texts", "tɛksts", "ksts", "mid"),
    ("next", "nɛkst", "kst", "mid"),
    ("mixed", "mɪkst", "kst", "mid"),
    ("fixed", "fɪkst", "kst", "mid"),
    ("taxed", "tækst", "kst", "mid"),
    ("linked", "lɪŋkt", "ŋkt", "mid"),
    ("ranked", "ɹæŋkt", "ŋkt", "mid"),
    ("thanked", "θæŋkt", "ŋkt", "mid"),
    ("blinked", "blɪŋkt", "ŋkt", "mid"),
    ("instincts", "ɪnstɪŋkts", "ŋkts", "mid"),
    ("precincts", "pɹisɪŋkts", "ŋkts", "mid"),
    ("adjuncts", "æd͡ʒʌŋkts", "ŋkts", "mid"),
    ("lengths", "lɛŋθs", "ŋθs", "mid"),
    ("strengths", "stɹɛŋθs", "ŋθs", "mid"),
    ("depths", "dɛpθs", "pθs", "mid"),
    ("widths", "wɪdθs", "dθs", "mid"),
    ("breadths", "bɹɛdθs", "dθs", "mid"),
    ("fifths", "fɪfθs", "fθs", "mid"),
    ("eighths", "eɪtθs", "tθs", "mid"),
    ("ninths", "naɪnθs", "nθs", "mid"),
    ("twelfths", "twɛlfθs", "lfθs", "mid"),
    ("sixths", "sɪksθs", "ksθs", "mid"),
    ("thousandths", "θaʊzəndθs", "ndθs", "mid"),
    ("hundredths", "hʌndɹədθs", "dθs", "mid"),
    ("thwart", "θwɔɹt", "θw", "mid"),
    ("thwack", "θwæk", "θw", "mid"),
    ("sphinx", "sfɪŋks", "sf", "mid"),
    ("sphere", "sfɪɹ", "sf", "mid"),
    ("sphincter", "sfɪŋktə˞", "sf", "mid"),
    ("judged", "d͡ʒʌd͡ʒd", "d͡ʒd", "mid"),
    ("pledged", "plɛd͡ʒd", "d͡ʒd", "mid"),
    ("dodged", "dɑd͡ʒd", "d͡ʒd", "mid"),
    ("bridged", "bɹɪd͡ʒd", "d͡ʒd", "mid"),
    ("matched", "mæt͡ʃt", "t͡ʃt", "mid"),
    ("sketched", "skɛt͡ʃt", "t͡ʃt", "mid"),
    ("stretched", "stɹɛt͡ʃt", "t͡ʃt", "mid"),
    ("clutched", "klʌt͡ʃt", "t͡ʃt", "mid"),
    ("squelched", "skwɛlt͡ʃt", "lt͡ʃt", "mid"),
    ("drenched", "dɹɛnt͡ʃt", "nt͡ʃt", "mid"),
    ("pinched", "pɪnt͡ʃt", "nt͡ʃt", "mid"),
    ("lunged", "lʌnd͡ʒd", "nd͡ʒd", "mid"),
    ("plunged", "plʌnd͡ʒd", "nd͡ʒd", "mid"),
    ("hinged", "hɪnd͡ʒd", "nd͡ʒd", "mid"),
    ("singed", "sɪnd͡ʒd", "nd͡ʒd", "mid"),
    ("bulged", "bʌld͡ʒd", "ld͡ʒd", "mid"),
    ("indulged", "ɪndʌld͡ʒd", "ld͡ʒd", "mid"),
    ("bathed", "beɪðd", "ðd", "mid"),
    ("breathed", "bɹiðd", "ðd", "mid"),
    ("clothed", "kloʊðd", "ðd", "mid"),
    ("soothed", "suðd", "ðd", "mid"),
    ("writhed", "ɹaɪðd", "ðd", "mid"),
    ("smoothed", "smuðd", "ðd", "mid"),
    ("waltzed", "wɔltst", "ltst", "mid"),
    ("minced", "mɪnst", "nst", "mid"),
    # Rare / challenging articulatory transitions & cross-syllable clusters
    ("angsts", "æŋksts", "ŋksts", "rare"),
    ("mulcts", "mʌlkts", "lkts", "rare"),
    ("culprits", "kʌlpɹɪts", "lpɹ", "rare"),
    ("excerpts", "ɛksɜ˞pts", "ɹpts", "rare"),
    ("warped", "wɔɹpt", "ɹpt", "rare"),
    ("usurped", "jusɜ˞pt", "ɹpt", "rare"),
    ("chirped", "t͡ʃɜ˞pt", "ɹpt", "rare"),
    ("dwarfed", "dwɔɹft", "ɹft", "rare"),
    ("morphed", "mɔɹft", "ɹft", "rare"),
    ("carved", "kɑɹvd", "ɹvd", "rare"),
    ("swerved", "swɜ˞vd", "ɹvd", "rare"),
    ("starved", "stɑɹvd", "ɹvd", "rare"),
    ("shelves", "ʃɛlvz", "lvz", "rare"),
    ("delves", "dɛlvz", "lvz", "rare"),
    ("solves", "sɑlvz", "lvz", "rare"),
    ("halves", "hævz", "vz", "rare"),
    ("calves", "kævz", "vz", "rare"),
    ("twelfth", "twɛlfθ", "lfθ", "rare"),
    ("sixth", "sɪksθ", "ksθ", "rare"),
    ("fifth", "fɪfθ", "fθ", "rare"),
    ("eighth", "eɪtθ", "tθ", "rare"),
    ("warmths", "wɔɹmθs", "ɹmθs", "rare"),
    ("asphalts", "æsfɔlts", "sf+lts", "rare"),
    ("czars", "zɑɹz", "ɹz", "rare"),
    ("fjords", "fjɔɹdz", "fj+ɹdz", "rare"),
    ("sveltest", "svɛltəst", "sv", "rare"),
    ("svelte", "svɛlt", "sv", "rare"),
    ("schmaltz", "ʃmɔlts", "ʃm+lts", "rare"),
    ("schnitzel", "ʃnɪtsəl", "ʃn+ts", "rare"),
    ("shtick", "ʃtɪk", "ʃt", "rare"),
    ("spiel", "ʃpil", "ʃp", "rare"),
    ("tsetse", "tsɛtsi", "ts", "rare"),
    ("tsunami", "tsunɑmi", "ts", "rare"),
    ("vortex", "vɔɹtɛks", "ɹt+ks", "rare"),
    ("cortex", "kɔɹtɛks", "ɹt+ks", "rare"),
    ("phalanx", "feɪlæŋks", "ŋks", "rare"),
    ("larynxes", "læɹɪŋksəz", "ŋks", "rare"),
    ("syrinx", "sɪɹɪŋks", "ŋks", "rare"),
    ("lynx", "lɪŋks", "ŋks", "rare"),
    ("minx", "mɪŋks", "ŋks", "rare"),
    ("jinxed", "d͡ʒɪŋkst", "ŋkst", "rare"),
    ("unmixed", "ʌnmɪkst", "kst", "rare"),
    ("pretexts", "pɹitɛksts", "ksts", "rare"),
    ("contexts", "kɑntɛksts", "ksts", "rare"),
    ("subtexts", "sʌbtɛksts", "ksts", "rare"),
    ("outskirts", "aʊtskɜ˞ts", "tsk", "rare"),
    ("outstretched", "aʊtstɹɛt͡ʃt", "tstɹ+t͡ʃt", "rare"),
    ("postscripts", "poʊstskɹɪpts", "stskɹ+pts", "rare"),
    ("handscrolls", "hændskɹoʊlz", "ndskɹ", "rare"),
    ("landscapes", "lændskeɪps", "ndsk", "rare"),
    ("windscreen", "wɪndskɹin", "ndskɹ", "rare"),
    ("goldsmiths", "ɡoʊldsmɪθs", "ldsm+θs", "rare"),
    ("locksmiths", "lɑksmɪθs", "ksm+θs", "rare"),
    ("blacksmiths", "blæksmɪθs", "ksm+θs", "rare"),
    ("wordsmiths", "wɜ˞dsmɪθs", "ɹdsm+θs", "rare"),
    ("rhythms", "ɹɪðəmz", "ðmz", "rare"),
    ("chrysoprase", "kɹɪsəpɹeɪz", "kɹ+pɹ", "rare"),
    ("phthisic", "θɪzɪk", "θ+z", "rare"),
    ("isthmuses", "ɪsməsəz", "sm+s", "rare"),
    ("asthmatics", "æzmætɪks", "zm+ks", "rare"),
)

_PS_CARRIERS = (
    "Say the word {} clearly in this sentence.",
    "The technician noted {} on the test sheet.",
    "Please articulate {} without dropping any consonant.",
    "We measured the cluster inside {} during the drill.",
    "She repeated {} once before moving on.",
    "The acoustic log flagged {} for review.",
)


# --------------------------------------------------------------------------- #
# 4. Repetition family (exact_count, near_loop, shared_prefix)
# --------------------------------------------------------------------------- #
_EXACT_COUNT_SPECS = (
    ("tap", "The sensor clicked {} before shutting down."),
    ("beep", "The alarm sounded {} across the empty hall."),
    ("knock", "Someone went {} on the heavy wooden door."),
    ("wait", "She called out {} before crossing the bridge."),
    ("step", "The drill sergeant barked {} down the corridor."),
    ("stop", "The conductor shouted {} at the final platform."),
    ("ring", "The old desk bell went {} in the lobby."),
    ("tick", "The metronome struck {} during the quiet bar."),
    ("check", "The pilot repeated {} on the open radio."),
    ("move", "The foreman yelled {} beside the crane."),
    ("go", "The coach counted {} from the sideline."),
    ("no", "He muttered {} while reading the ledger."),
    ("yes", "They answered {} in a steady chorus."),
    ("down", "The climber called {} along the narrow ridge."),
    ("left", "The navigator called {} approaching the harbor."),
)

_NEAR_LOOP_SPECS = (
    ("Turn left at the red gate, turn right at the green gate, and turn left at the blue gate.", "gate", 3),
    ("Pack the small box first, pack the wide box next, and pack the tall box last.", "box", 3),
    ("Press the top switch once, press the middle switch once, and press the bottom switch once.", "switch", 3),
    ("Check the north valve early, check the south valve early, and check the west valve early.", "valve", 3),
    ("Send the draft file today, send the clean file today, and send the final file today.", "file", 3),
    ("Open the first drawer slowly, open the second drawer slowly, and open the third drawer slowly.", "drawer", 3),
    ("Lock the front door tonight, lock the side door tonight, and lock the back door tonight.", "door", 3),
    ("Fill the silver cup halfway, fill the copper cup halfway, and fill the glass cup halfway.", "cup", 3),
    ("Wash the white bowl carefully, wash the gray bowl carefully, and wash the black bowl carefully.", "bowl", 3),
    ("Mark the upper line clearly, mark the center line clearly, and mark the lower line clearly.", "line", 3),
    ("Count the red coins aloud, count the gold coins aloud, and count the brown coins aloud.", "coins", 3),
    ("Fold the warm coat neatly, fold the dry coat neatly, and fold the light coat neatly.", "coat", 3),
    ("Move the heavy crate left, move the narrow crate left, and move the empty crate left.", "crate", 3),
    ("Read the short note twice, read the plain note twice, and read the brief note twice.", "note", 3),
    ("Test the main wire now, test the spare wire now, and test the ground wire now.", "wire", 3),
    ("Call the night guard first, call the day guard next, call the gate guard third, and call the floor guard last.", "guard", 4),
    ("Load the pine plank now, load the oak plank now, load the ash plank now, and load the elm plank now.", "plank", 4),
    ("Seal the small jar tight, seal the wide jar tight, seal the tall jar tight, and seal the flat jar tight.", "jar", 4),
    ("Sort the old key here, sort the new key here, sort the brass key here, and sort the steel key here.", "key", 4),
    ("Clean the left lens first, clean the right lens next, clean the top lens third, and clean the rear lens last.", "lens", 4),
    ("Tie the thick rope tight, tie the thin rope tight, tie the wet rope tight, and tie the dry rope tight.", "rope", 4),
    ("Weigh the green bag now, weigh the blue bag now, weigh the red bag now, and weigh the tan bag now.", "bag", 4),
    ("Scan the first page slow, scan the second page slow, scan the third page slow, and scan the fourth page slow.", "page", 4),
    ("Tag the north beam red, tag the south beam red, tag the east beam red, and tag the west beam red.", "beam", 4),
    ("Drain the first tank dry, drain the second tank dry, drain the third tank dry, and drain the fourth tank dry.", "tank", 4),
    ("Pull the black cord gently, pull the white cord gently, pull the gray cord gently, and pull the brown cord gently.", "cord", 4),
    ("Cut the pale strip straight, cut the dark strip straight, cut the bright strip straight, and cut the dull strip straight.", "strip", 4),
    ("Paint the low wall cream, paint the high wall cream, paint the long wall cream, and paint the short wall cream.", "wall", 4),
    ("Hold the cold rod steady, hold the warm rod steady, hold the flat rod steady, and hold the round rod steady.", "rod", 4),
    ("Drop the small pin in, drop the long pin in, drop the thick pin in, and drop the sharp pin in.", "pin", 4),
    ("Set the first clock right, set the second clock right, set the third clock right, set the fourth clock right, and set the fifth clock right.", "clock", 5),
    ("Check the first bolt tight, check the second bolt tight, check the third bolt tight, check the fourth bolt tight, and check the fifth bolt tight.", "bolt", 5),
    ("Place the red tile flat, place the blue tile flat, place the green tile flat, place the gold tile flat, and place the gray tile flat.", "tile", 5),
    ("Lift the first lid up, lift the second lid up, lift the third lid up, lift the fourth lid up, and lift the fifth lid up.", "lid", 5),
    ("Tap the first bell once, tap the second bell once, tap the third bell once, tap the fourth bell once, and tap the fifth bell once.", "bell", 5),
    ("Slide the first tray out, slide the second tray out, slide the third tray out, slide the fourth tray out, and slide the fifth tray out.", "tray", 5),
    ("Turn the first knob down, turn the second knob down, turn the third knob down, turn the fourth knob down, and turn the fifth knob down.", "knob", 5),
    ("Wipe the first seat clean, wipe the second seat clean, wipe the third seat clean, wipe the fourth seat clean, and wipe the fifth seat clean.", "seat", 5),
    ("Clip the first wire short, clip the second wire short, clip the third wire short, clip the fourth wire short, and clip the fifth wire short.", "wire", 5),
    ("Wrap the first loaf well, wrap the second loaf well, wrap the third loaf well, wrap the fourth loaf well, and wrap the fifth loaf well.", "loaf", 5),
    ("Log the first ship in, log the second ship in, log the third ship in, log the fourth ship in, and log the fifth ship in.", "ship", 5),
    ("Trim the first bush low, trim the second bush low, trim the third bush low, trim the fourth bush low, and trim the fifth bush low.", "bush", 5),
    ("Plug the first hole fast, plug the second hole fast, plug the third hole fast, plug the fourth hole fast, and plug the fifth hole fast.", "hole", 5),
    ("Roll the first rug back, roll the second rug back, roll the third rug back, roll the fourth rug back, and roll the fifth rug back.", "rug", 5),
    ("Shut the first vent off, shut the second vent off, shut the third vent off, shut the fourth vent off, and shut the fifth vent off.", "vent", 5),
)

_SHARED_PREFIX_SPECS = (
    ("check sector", ("one", "two", "three", "four")),
    ("verify bay", ("alpha", "bravo", "charlie", "delta")),
    ("inspect deck", ("one", "two", "three", "four", "five")),
    ("confirm unit", ("north", "south", "east", "west")),
    ("clear channel", ("one", "two", "three", "four")),
    ("reset module", ("alpha", "bravo", "charlie", "delta")),
    ("audit station", ("one", "two", "three", "four", "five")),
    ("log server", ("red", "blue", "green", "gold")),
    ("ping router", ("one", "two", "three", "four")),
    ("drain valve", ("alpha", "bravo", "charlie", "delta")),
    ("mount drive", ("one", "two", "three", "four", "five")),
    ("test relay", ("north", "south", "east", "west")),
    ("seal chamber", ("one", "two", "three", "four")),
    ("prime turbine", ("alpha", "bravo", "charlie", "delta")),
    ("flush conduit", ("one", "two", "three", "four", "five")),
)


# --------------------------------------------------------------------------- #
# 5. Punctuation prosody minimal pairs
# --------------------------------------------------------------------------- #
# (base_a, base_b, contrast_type, expected_direction, boundary_word_before_comma)
PUNCT_PAIRS: tuple[tuple[str, str, str, str, str], ...] = (
    # Declarative (.) vs Echo/Yes-No Question (?): identical wording, F0 slope(b) > F0 slope(a)
    ("You left the keys on the kitchen table.", "You left the keys on the kitchen table?", "question_vs_decl", "f0_rise", ""),
    ("She already signed the final contract.", "She already signed the final contract?", "question_vs_decl", "f0_rise", ""),
    ("They moved the meeting to Friday morning.", "They moved the meeting to Friday morning?", "question_vs_decl", "f0_rise", ""),
    ("He finished painting the entire hallway.", "He finished painting the entire hallway?", "question_vs_decl", "f0_rise", ""),
    ("We booked the cabin near the lake.", "We booked the cabin near the lake?", "question_vs_decl", "f0_rise", ""),
    ("The train stops at the northern station.", "The train stops at the northern station?", "question_vs_decl", "f0_rise", ""),
    ("You remembered to lock the garden gate.", "You remembered to lock the garden gate?", "question_vs_decl", "f0_rise", ""),
    ("She brought the extra lantern from home.", "She brought the extra lantern from home?", "question_vs_decl", "f0_rise", ""),
    ("The bakery opens before seven o'clock.", "The bakery opens before seven o'clock?", "question_vs_decl", "f0_rise", ""),
    ("They canceled the ferry because of fog.", "They canceled the ferry because of fog?", "question_vs_decl", "f0_rise", ""),
    ("He drove all the way back alone.", "He drove all the way back alone?", "question_vs_decl", "f0_rise", ""),
    ("You spoke with the director this afternoon.", "You spoke with the director this afternoon?", "question_vs_decl", "f0_rise", ""),
    ("The parcel arrived without a return address.", "The parcel arrived without a return address?", "question_vs_decl", "f0_rise", ""),
    ("She knows the password to the archive.", "She knows the password to the archive?", "question_vs_decl", "f0_rise", ""),
    ("They fixed the leak under the sink.", "They fixed the leak under the sink?", "question_vs_decl", "f0_rise", ""),
    ("We need another blanket for the tent.", "We need another blanket for the tent?", "question_vs_decl", "f0_rise", ""),
    ("He keeps the spare battery in the trunk.", "He keeps the spare battery in the trunk?", "question_vs_decl", "f0_rise", ""),
    ("The library closes early on Sundays.", "The library closes early on Sundays?", "question_vs_decl", "f0_rise", ""),
    ("You ordered the soup instead of salad.", "You ordered the soup instead of salad?", "question_vs_decl", "f0_rise", ""),
    ("She left her umbrella inside the cab.", "She left her umbrella inside the cab?", "question_vs_decl", "f0_rise", ""),
    ("They found the missing ledger in storage.", "They found the missing ledger in storage?", "question_vs_decl", "f0_rise", ""),
    ("He agreed to cover the evening shift.", "He agreed to cover the evening shift?", "question_vs_decl", "f0_rise", ""),
    ("The bridge stays open during the storm.", "The bridge stays open during the storm?", "question_vs_decl", "f0_rise", ""),
    ("You saved a copy on the backup drive.", "You saved a copy on the backup drive?", "question_vs_decl", "f0_rise", ""),
    ("She taught the same class last winter.", "She taught the same class last winter?", "question_vs_decl", "f0_rise", ""),
    ("They painted the shutters bright yellow.", "They painted the shutters bright yellow?", "question_vs_decl", "f0_rise", ""),
    ("He walked to the harbor in the rain.", "He walked to the harbor in the rain?", "question_vs_decl", "f0_rise", ""),
    ("The clinic sends results by email.", "The clinic sends results by email?", "question_vs_decl", "f0_rise", ""),
    ("You checked the pressure in both tires.", "You checked the pressure in both tires?", "question_vs_decl", "f0_rise", ""),
    ("She mailed the passport before noon.", "She mailed the passport before noon?", "question_vs_decl", "f0_rise", ""),
    ("They sold the old orchard in October.", "They sold the old orchard in October?", "question_vs_decl", "f0_rise", ""),
    ("He waited outside for nearly an hour.", "He waited outside for nearly an hour?", "question_vs_decl", "f0_rise", ""),
    ("The museum allows photos without flash.", "The museum allows photos without flash?", "question_vs_decl", "f0_rise", ""),
    ("You heard the sirens down the avenue.", "You heard the sirens down the avenue?", "question_vs_decl", "f0_rise", ""),
    ("She changed the lock on the shed.", "She changed the lock on the shed?", "question_vs_decl", "f0_rise", ""),
    ("They stayed in Lisbon through November.", "They stayed in Lisbon through November?", "question_vs_decl", "f0_rise", ""),
    ("He wrote the report from memory.", "He wrote the report from memory?", "question_vs_decl", "f0_rise", ""),
    ("The radio still works on batteries.", "The radio still works on batteries?", "question_vs_decl", "f0_rise", ""),
    ("You packed the charger in your coat.", "You packed the charger in your coat?", "question_vs_decl", "f0_rise", ""),
    ("She plays the violin every morning.", "She plays the violin every morning?", "question_vs_decl", "f0_rise", ""),
    # Comma phrase-boundary minimal pairs (a = no comma, b = comma at target word)
    ("Let's eat Grandma before the food cools.", "Let's eat, Grandma, before the food cools.", "comma_boundary", "pause_longer", "eat"),
    ("Slow children playing near the corner.", "Slow, children playing near the corner.", "comma_boundary", "pause_longer", "slow"),
    ("Stop clubbing seals on the ice.", "Stop, clubbing seals on the ice.", "comma_boundary", "pause_longer", "stop"),
    ("No more delays will be accepted today.", "No, more delays will be accepted today.", "comma_boundary", "pause_longer", "no"),
    ("Wait here until the guard returns.", "Wait, here until the guard returns.", "comma_boundary", "pause_longer", "wait"),
    ("Watch out below the scaffolding now.", "Watch out, below the scaffolding now.", "comma_boundary", "pause_longer", "out"),
    ("Call Elena before noon tomorrow.", "Call, Elena, before noon tomorrow.", "comma_boundary", "pause_longer", "call"),
    ("Help David carry the heavy crate.", "Help, David, carry the heavy crate.", "comma_boundary", "pause_longer", "help"),
    ("Thank you Martin for the careful work.", "Thank you, Martin, for the careful work.", "comma_boundary", "pause_longer", "you"),
    ("Don't stop believing in the team now.", "Don't, stop believing in the team now.", "comma_boundary", "pause_longer", "don't"),
    ("Go get him before the train leaves.", "Go, get him before the train leaves.", "comma_boundary", "pause_longer", "go"),
    ("We invited the strippers JFK and Stalin.", "We invited the strippers, JFK, and Stalin.", "comma_boundary", "pause_longer", "strippers"),
    ("She finds inspiration in cooking her family and her dog.", "She finds inspiration in cooking, her family, and her dog.", "comma_boundary", "pause_longer", "cooking"),
    ("I want to thank my parents Oprah and God.", "I want to thank my parents, Oprah, and God.", "comma_boundary", "pause_longer", "parents"),
    ("Private no swimming allowed past the buoy.", "Private, no swimming allowed past the buoy.", "comma_boundary", "pause_longer", "private"),
    ("Well done steak is on the bottom shelf.", "Well, done steak is on the bottom shelf.", "comma_boundary", "pause_longer", "well"),
    ("Please leave Hannah by the front gate.", "Please leave, Hannah, by the front gate.", "comma_boundary", "pause_longer", "leave"),
    ("Watch Marco closely during the final lap.", "Watch, Marco, closely during the final lap.", "comma_boundary", "pause_longer", "watch"),
    ("Tell Clara the truth about the letter.", "Tell, Clara, the truth about the letter.", "comma_boundary", "pause_longer", "tell"),
    ("Read Nora the notes from yesterday's meeting.", "Read, Nora, the notes from yesterday's meeting.", "comma_boundary", "pause_longer", "read"),
    ("Ask Peter to check the eastern valve.", "Ask, Peter, to check the eastern valve.", "comma_boundary", "pause_longer", "ask"),
    ("Bring Lucas the spare keys from upstairs.", "Bring, Lucas, the spare keys from upstairs.", "comma_boundary", "pause_longer", "bring"),
    ("Show Maya the map of the old harbor.", "Show, Maya, the map of the old harbor.", "comma_boundary", "pause_longer", "show"),
    ("Send Owen the report before five o'clock.", "Send, Owen, the report before five o'clock.", "comma_boundary", "pause_longer", "send"),
    ("Pay Sara before the office closes tonight.", "Pay, Sara, before the office closes tonight.", "comma_boundary", "pause_longer", "pay"),
    ("Meet Liam outside the main library entrance.", "Meet, Liam, outside the main library entrance.", "comma_boundary", "pause_longer", "meet"),
    ("Hold Anna steady until the ladder stops.", "Hold, Anna, steady until the ladder stops.", "comma_boundary", "pause_longer", "hold"),
    ("Trust Daniel to finish the wiring safely.", "Trust, Daniel, to finish the wiring safely.", "comma_boundary", "pause_longer", "trust"),
    ("Excuse me sir is this seat taken.", "Excuse me, sir, is this seat taken.", "comma_boundary", "pause_longer", "me"),
    ("Good morning class please open your notebooks.", "Good morning, class, please open your notebooks.", "comma_boundary", "pause_longer", "morning"),
    # Exclamation (.) vs (!) and Em-dash / Ellipsis contrast
    ("Watch the step near the entrance.", "Watch the step near the entrance!", "exclaim_vs_decl", "range_wider", ""),
    ("We actually won the regional final.", "We actually won the regional final!", "exclaim_vs_decl", "range_wider", ""),
    ("Get back from the edge right now.", "Get back from the edge right now!", "exclaim_vs_decl", "range_wider", ""),
    ("The bridge is finally open again.", "The bridge is finally open again!", "exclaim_vs_decl", "range_wider", ""),
    ("That was the fastest lap all season.", "That was the fastest lap all season!", "exclaim_vs_decl", "range_wider", ""),
    ("Stop the press before the ink runs.", "Stop the press before the ink runs!", "exclaim_vs_decl", "range_wider", ""),
    ("She made it across just in time.", "She made it across just in time!", "exclaim_vs_decl", "range_wider", ""),
    ("Look at the comet above the ridge.", "Look at the comet above the ridge!", "exclaim_vs_decl", "range_wider", ""),
    ("Hold the railing while the boat turns.", "Hold the railing while the boat turns!", "exclaim_vs_decl", "range_wider", ""),
    ("They found the shipwreck after forty years.", "They found the shipwreck after forty years!", "exclaim_vs_decl", "range_wider", ""),
    ("I checked the drawer and it was empty.", "I checked the drawer — and it was empty.", "dash_ellipsis", "pause_longer", "drawer"),
    ("She opened the door and froze completely.", "She opened the door — and froze completely.", "dash_ellipsis", "pause_longer", "door"),
    ("He started to speak then stopped abruptly.", "He started to speak — then stopped abruptly.", "dash_ellipsis", "pause_longer", "speak"),
    ("We counted every crate and one was missing.", "We counted every crate — and one was missing.", "dash_ellipsis", "pause_longer", "crate"),
    ("They reached the summit and saw only clouds.", "They reached the summit — and saw only clouds.", "dash_ellipsis", "pause_longer", "summit"),
    ("Wait a moment I forgot the key.", "Wait a moment... I forgot the key.", "dash_ellipsis", "pause_longer", "moment"),
    ("Maybe we should check one more time.", "Maybe we should... check one more time.", "dash_ellipsis", "pause_longer", "should"),
    ("She looked back before closing the gate.", "She looked back... before closing the gate.", "dash_ellipsis", "pause_longer", "back"),
    ("He paused then signed the ledger anyway.", "He paused... then signed the ledger anyway.", "dash_ellipsis", "pause_longer", "paused"),
    ("It sounded quiet almost too quiet outside.", "It sounded quiet... almost too quiet outside.", "dash_ellipsis", "pause_longer", "quiet"),
)


def _freq_band_for(word: str, freq_table) -> tuple[float, float, str]:
    """Return `(freq_sub10, count_sub10, band_label)` from a `FreqTable` or defaults."""
    if freq_table is None:
        return 0.0, 0.0, "unknown"
    f_sub, _f_ful, c_sub, _c_ful = freq_table.lookup("en", word.lower())
    if c_sub <= 0:
        band = "unseen"
    elif f_sub < 1e-6:
        band = "rare (<1e-6)"
    elif f_sub < 1e-5:
        band = "low (1e-6..1e-5)"
    elif f_sub < 1e-4:
        band = "mid (1e-5..1e-4)"
    else:
        band = "high (>=1e-4)"
    return float(f_sub), float(c_sub), band


def make_irregular_items(freq_table=None, seed: int = 0) -> list[dict]:
    """Build deterministic frequency-annotated English irregular word items."""
    items = []
    seen = set()
    for idx, (word, canon_ipa, foil_ipa, cat) in enumerate(IRREGULAR_BANK):
        if word in seen:
            continue
        seen.add(word)
        carrier = _IRREG_CARRIERS[idx % len(_IRREG_CARRIERS)]
        text = carrier.format(word)
        start = text.index(word)
        end = start + len(word)
        f_sub, c_sub, band = _freq_band_for(word, freq_table)
        items.append({
            "uttid": f"uttid_{len(items) + 1}",
            "text": text,
            "word": word,
            "span": [start, end],
            "canonical_ipa": canon_ipa,
            "foil_ipa": foil_ipa,
            **irregular_readings(word, canon_ipa, foil_ipa),
            "category": cat,
            "freq_sub10": f_sub,
            "count_sub10": c_sub,
            "freq_band": band,
        })
    return items


#: `irregular_hard` (rebuilt 2026-12-08): rare words whose spelling misleads, one JSON line per
#: word in `IRREGULAR_HARD_PATH` (`word canonical_ipa variants foil_ipa category note`). The first
#: hard bank (159 settled exception words: Worcester, boatswain, chthonic) was read at 86-92% by
#: every system, about as well as the base set; reading an exception word right tracks how often
#: the word was seen (Zonos3-final on that bank: 97% at a corpus_10pct count of 1,000-10,000, 62% under
#: 50), so this bank holds rare words only:
#:  1. candidates: misaki `us_gold` words (not all-caps, not a capitalized twin of a common word)
#:     with a corpus_10pct count of 2-59 whose gold reading departs from espeak-ng's letter-to-sound
#:     reading in a consonant or in the stressed vowel: 10,019;
#:  2. an LLM screen kept established words a first-time reader would audibly misread, where the
#:     misreading is no accepted variant (770); an LLM pass wrote each one's canonical reading,
#:     every accepted American variant and the most likely misreading as the foil (505); one word
#:     per morphological family, none in `IRREGULAR_BANK` (490);
#:  3. gradability: Kokoro read each carrier with the canonical and with the foil reading
#:     (phoneme override); kept are the 452 words whose two renderings `score_irregular.py` grades
#:     `canonical` and `foil`. Rows 1-354 were picked while the scorer still spelled affricates as
#:     one token, which failed most t͡ʃ-vs-k contrasts; rows 355-452 are those that grade right with
#:     `recognizer_ipa`, appended so the earlier rows keep their uttids.
#: IPA in the `IRREGULAR_BANK` inventory plus ð.
IRREGULAR_HARD_PATH = Path(__file__).resolve().parents[2] / "assets" / "irregular" / "hard_bank_en.jsonl"


def irregular_hard_bank() -> list[dict]:
    """The rows of `IRREGULAR_HARD_PATH`, in file order."""
    with open(IRREGULAR_HARD_PATH, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def make_irregular_hard_items(freq_table=None, seed: int = 0) -> list[dict]:
    """Build the `irregular_hard` items: `irregular_hard_bank()` in `_IRREG_CARRIERS`, with the
    same fields and scorer as `make_irregular_items`; `accepted_ipa` is the canonical reading,
    then the bank's `variants`."""
    items = []
    for idx, row in enumerate(irregular_hard_bank()):
        word = row["word"]
        text = _IRREG_CARRIERS[idx % len(_IRREG_CARRIERS)].format(word)
        start = text.index(word)
        f_sub, c_sub, band = _freq_band_for(word, freq_table)
        items.append({
            "uttid": f"uttid_{len(items) + 1}",
            "text": text,
            "word": word,
            "span": [start, start + len(word)],
            "canonical_ipa": row["canonical_ipa"],
            "foil_ipa": row["foil_ipa"],
            "accepted_ipa": [row["canonical_ipa"], *row["variants"]],
            "category": row["category"],
            "freq_sub10": f_sub,
            "count_sub10": c_sub,
            "freq_band": band,
        })
    return items


def _generate_nonce_pool(n_want: int, seen_vocab: set[str], seed: int = 0) -> list[tuple[str, str]]:
    """Generate `n_want` phonotactically legal 2-syllable English nonce words absent from `seen_vocab`."""
    rng = random.Random(seed)
    cands = []
    for o_txt, o_ipa in _PW_ONSETS_1:
        for v_txt, v_ipa in _PW_VOWELS_1:
            for c_txt, c_ipa in _PW_CODAS_1:
                for s_txt, s_ipa in _PW_SYL2:
                    # Avoid awkward geminates or triple consonants across syllable boundary
                    if c_txt[-1] == s_txt[0]:
                        continue
                    w = o_txt + v_txt + c_txt + s_txt
                    if len(w) < 6 or len(w) > 8:
                        continue
                    if w in seen_vocab:
                        continue
                    cands.append((w, o_ipa + v_ipa + c_ipa + s_ipa))
    rng.shuffle(cands)
    out = []
    used_prefix = set()
    for w, ipa in cands:
        # Spread across distinct starting trigrams so nonce words feel diverse
        pre = w[:3]
        if len(out) < n_want // 2 and pre in used_prefix:
            continue
        used_prefix.add(pre)
        out.append((w, ipa))
        if len(out) >= n_want:
            break
    return out


#: Accepted readings of the invented words (scripts/prep/build_nonce_readings.py: the generator's
#: reading plus every reading two of three letter-to-sound sources agree on).
NONCE_ACCEPTED_PATH = Path(__file__).resolve().parents[2] / "assets" / "pseudoword" / "accepted_en.json"


def nonce_accepted() -> dict[str, list[str]]:
    """`{invented word: accepted readings, the generator's first}`; empty when the table is not built."""
    if not NONCE_ACCEPTED_PATH.is_file():
        return {}
    with open(NONCE_ACCEPTED_PATH, encoding="utf-8") as fh:
        return {w: d["accepted"] for w, d in json.load(fh)["words"].items()}


def make_pseudoword_items(freq_table=None, seen_vocab: set[str] | None = None,
                          n_per_arm: int = 120, seed: int = 0) -> list[dict]:
    """Build paired regular-control (`n_per_arm`) + unseen-pseudoword (`n_per_arm`) items. Every item
    carries `accepted_ipa` (the gold reading first): one reading for a regular word, `nonce_accepted`'s
    for an invented one."""
    accepted = nonce_accepted()
    vocab = set(seen_vocab or ())
    if freq_table is not None:
        vocab |= set(freq_table.by_lang.get("en", {}).keys())
    for w, _ in REGULAR_WORDS:
        vocab.add(w.lower())

    nonce = _generate_nonce_pool(n_per_arm, vocab, seed=seed)
    reg = list(REGULAR_WORDS[:n_per_arm])
    items = []
    for arm, pairs in (("regular", reg), ("pseudoword", nonce)):
        for idx, (word, ipa) in enumerate(pairs):
            carrier = _PW_CARRIERS[(idx + (0 if arm == "regular" else 3)) % len(_PW_CARRIERS)]
            text = carrier.format(word)
            start = text.index(word)
            end = start + len(word)
            f_sub, c_sub, band = _freq_band_for(word, freq_table)
            if arm == "pseudoword":
                f_sub, c_sub, band = 0.0, 0.0, "unseen"
            items.append({
                "uttid": f"uttid_{len(items) + 1}",
                "text": text,
                "word": word,
                "span": [start, end],
                "canonical_ipa": ipa,
                "accepted_ipa": ([ipa, *[a for a in accepted.get(word, []) if a != ipa]]
                                 if arm == "pseudoword" else [ipa]),
                "arm": arm,
                "freq_sub10": f_sub,
                "count_sub10": c_sub,
                "freq_band": band,
            })
    return items


def make_phoneseq_items(freq_table=None) -> list[dict]:
    """Build controlled phone-sequence items across common/mid/rare cluster tiers."""
    items = []
    for idx, (word, ipa, cluster, tier) in enumerate(PHONESEQ_BANK):
        carrier = _PS_CARRIERS[idx % len(_PS_CARRIERS)]
        text = carrier.format(word)
        start = text.index(word)
        end = start + len(word)
        f_sub, c_sub, band = _freq_band_for(word, freq_table)
        items.append({
            "uttid": f"uttid_{len(items) + 1}",
            "text": text,
            "word": word,
            "span": [start, end],
            "canonical_ipa": ipa,
            "cluster": cluster,
            "tier": tier,
            "freq_sub10": f_sub,
            "count_sub10": c_sub,
            "freq_band": band,
        })
    return items


def make_repetition_items() -> list[dict]:
    """Build 150 repetition items: 60 exact_count (N=2..5), 45 near_loop, 45 shared_prefix."""
    items = []
    # 1. Exact count: 15 stems x 4 counts (2, 3, 4, 5) = 60 items
    for stem, tmpl in _EXACT_COUNT_SPECS:
        for count in (2, 3, 4, 5):
            rep_phrase = ", ".join([stem] * count) if stem in ("wait", "stop", "no", "yes") else " ".join([stem] * count)
            text = tmpl.format(rep_phrase)
            items.append({
                "uttid": f"uttid_{len(items) + 1}",
                "text": text,
                "subtype": "exact_count",
                "target_unit": stem,
                "target_count": count,
            })
    # 2. Near-loop clauses (45 items)
    for text, noun, count in _NEAR_LOOP_SPECS:
        items.append({
            "uttid": f"uttid_{len(items) + 1}",
            "text": text,
            "subtype": "near_loop",
            "target_unit": noun,
            "target_count": count,
        })
    # 3. Shared-prefix lists (45 items: 15 prefixes x 3 list lengths 3, 4, 5)
    extra_slots = ("five", "echo", "six", "center", "five", "echo", "six", "gray",
                   "five", "echo", "six", "center", "five", "echo", "six")
    for (prefix, slots), extra in zip(_SHARED_PREFIX_SPECS, extra_slots):
        pool = list(slots) + ([extra] if len(slots) < 5 else [])
        for count in (3, 4, 5):
            chosen = pool[:count]
            clauses = [f"{prefix} {s}" for s in chosen]
            text = ", ".join(clauses[:-1]) + ", and " + clauses[-1] + "."
            text = text[0].upper() + text[1:]
            items.append({
                "uttid": f"uttid_{len(items) + 1}",
                "text": text,
                "subtype": "shared_prefix",
                "target_unit": prefix,
                "target_count": count,
            })
    return items


#: `repetition_hard`: the same three subtypes past the base set's counts (2-5), where every
#: system still read 89-99% of the base items exactly (2026-12-07). Every repeat is
#: comma-separated, so a miscount is the model's and not the ASR merging adjacent tokens.
#: 600 items (2026-12-08; 150 before, a 3-point standard error): exact counts, the subtype
#: that separates systems (Zonos3-final 36-72% from N=9 down to N=6, the lists 86-100%), get
#: 50 stems x N=6..11; the lists 30 specs x N=6..10.
_HARD_EXACT_COUNTS = (6, 7, 8, 9, 10, 11)
_HARD_LIST_COUNTS = (6, 7, 8, 9, 10)
#: Exact-count stems past `_EXACT_COUNT_SPECS`: no homophone an ASR could spell another way,
#: none in its own carrier.
_HARD_EXACT_SPECS = (
    ("click", "The old camera went {} as the shutter jammed."),
    ("buzz", "The faulty doorbell went {} through the night."),
    ("ping", "The radar screen chimed {} as the ships approached."),
    ("hush", "The mother whispered {} to the restless baby."),
    ("drip", "The leaky faucet went {} into the steel sink."),
    ("bang", "The loose shutter went {} against the wall."),
    ("pop", "The kernels went {} inside the hot pan."),
    ("thud", "The falling boxes went {} on the loading dock."),
    ("honk", "The impatient driver went {} at the green light."),
    ("chirp", "The tiny sparrow sang {} from the fence post."),
    ("quack", "The duck went {} beside the frozen pond."),
    ("woof", "The puppy barked {} at the mail carrier."),
    ("splash", "The children shouted {} as they jumped in the pool."),
    ("hello", "The parrot squawked {} to every visitor."),
    ("help", "The stranded hiker shouted {} from the canyon."),
    ("fire", "The captain ordered {} along the gun deck."),
    ("pull", "The rowing coach shouted {} from the launch."),
    ("push", "The crowd chanted {} as the old car stalled."),
    ("faster", "The rider urged {} as the finish approached."),
    ("again", "The toddler demanded {} after every song."),
    ("please", "The little boy begged {} at the candy counter."),
    ("sorry", "She kept repeating {} as she backed away."),
    ("ready", "The drill instructor called {} before the jump."),
    ("hold", "The diver signaled {} at the edge of the reef."),
    ("slow", "The flagger shouted {} at the passing trucks."),
    ("easy", "The trainer murmured {} to the nervous horse."),
    ("jump", "The crowd chanted {} at the end of the pier."),
    ("dig", "The prospector muttered {} beside the creek."),
    ("spin", "The dance teacher counted {} across the studio."),
    ("breathe", "The yoga teacher said {} to the class."),
    ("water", "The exhausted runner gasped {} at the finish."),
    ("encore", "The audience roared {} after the final song."),
    ("cheers", "The guests called {} around the long table."),
    ("over", "The radio operator said {} after each message."),
    ("next", "The clerk called {} to the waiting line."),
)
_HARD_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
                  "ninth", "tenth")
_HARD_NEAR_LOOP = (("check", "valve"), ("open", "drawer"), ("lock", "door"), ("fill", "cup"),
                   ("wash", "bowl"), ("mark", "line"), ("fold", "coat"), ("seal", "jar"),
                   ("tie", "rope"), ("scan", "page"), ("drain", "tank"), ("paint", "wall"),
                   ("set", "clock"), ("lift", "lid"), ("trim", "bush"),
                   ("clean", "window"), ("sand", "board"), ("water", "plant"), ("label", "box"),
                   ("close", "gate"), ("test", "lamp"), ("sweep", "room"), ("measure", "beam"),
                   ("polish", "spoon"), ("stack", "chair"), ("unlock", "cabinet"),
                   ("charge", "battery"), ("weigh", "parcel"), ("tighten", "screw"),
                   ("feed", "horse"))
_HARD_SLOTS = {"one": ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                       "ten"),
               "alpha": ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
                         "india", "juliet"),
               "north": ("north", "south", "east", "west", "upper", "lower", "inner", "outer",
                         "central", "rear"),
               "red": ("red", "blue", "green", "gold", "gray", "white", "black", "brown",
                       "orange", "purple")}
#: Shared-prefix lists past `_SHARED_PREFIX_SPECS`: (prefix, `_HARD_SLOTS` key).
_HARD_SHARED_PREFIX = (("open hatch", "one"), ("arm sensor", "alpha"), ("scan zone", "north"),
                       ("tag crate", "red"), ("call engine", "one"), ("bolt door", "alpha"),
                       ("light beacon", "north"), ("load pallet", "red"), ("lock gate", "one"),
                       ("charge cell", "alpha"), ("vent shaft", "north"), ("paint locker", "red"),
                       ("sweep corridor", "one"), ("start pump", "alpha"), ("raise flag", "red"))


def make_repetition_hard_items() -> list[dict]:
    """Build 600 harder repetition items: 300 exact_count (50 stems, N=6..11), 150 near_loop
    (N=6..10 ordinal clauses), 150 shared_prefix (N=6..10); same fields and scorer as
    `repetition`."""
    items = []

    def add(text, subtype, unit, count):
        items.append({"uttid": f"uttid_{len(items) + 1}", "text": text, "subtype": subtype,
                      "target_unit": unit, "target_count": count})

    for stem, tmpl in _EXACT_COUNT_SPECS + _HARD_EXACT_SPECS:
        for count in _HARD_EXACT_COUNTS:
            add(tmpl.format(", ".join([stem] * count)), "exact_count", stem, count)
    for verb, noun in _HARD_NEAR_LOOP:
        for count in _HARD_LIST_COUNTS:
            clauses = [f"{verb} the {o} {noun}" for o in _HARD_ORDINALS[:count]]
            text = ", ".join(clauses[:-1]) + ", and " + clauses[-1] + "."
            add(text[0].upper() + text[1:], "near_loop", noun, count)
    shared = [(prefix, slots[0]) for prefix, slots in _SHARED_PREFIX_SPECS] + list(_HARD_SHARED_PREFIX)
    for prefix, slot_key in shared:
        for count in _HARD_LIST_COUNTS:
            clauses = [f"{prefix} {s}" for s in _HARD_SLOTS[slot_key][:count]]
            text = ", ".join(clauses[:-1]) + ", and " + clauses[-1] + "."
            add(text[0].upper() + text[1:], "shared_prefix", prefix, count)
    return items


def make_punctprosody_items() -> list[dict]:
    """Build 180 minimal-pair punctuation prosody items (90 pairs x 2 arms: a=neutral, b=marked)."""
    items = []
    for pidx, (text_a, text_b, ctype, expected, boundary_word) in enumerate(PUNCT_PAIRS, start=1):
        pair_id = f"pair_{pidx:03d}"
        for arm, txt in (("a", text_a), ("b", text_b)):
            items.append({
                "uttid": f"uttid_{len(items) + 1}",
                "pair_id": pair_id,
                "arm": arm,
                "text": txt,
                "contrast": ctype,
                "expected": expected,
                "boundary_word": boundary_word,
            })
    return items


# --------------------------------------------------------------------------- #
# 6. Length-sweep passage builder (whole-sentence windows across 6 duration buckets)
# --------------------------------------------------------------------------- #
LENGTHSWEEP_BUCKETS_S: tuple[int, ...] = (3, 8, 15, 25, 50, 100)
LENGTHSWEEP_LANGS: tuple[str, ...] = ("en", "zh", "de", "es", "fr", "it", "ja", "ko", "ru")
LENGTHSWEEP_PER_BUCKET = 10
#: Speaking rate (alphanumeric units / s) that sizes the windows of each bucket. Frozen
#: with the built sets; deliberately not `build_eval_sets.CHAR_RATE` (FLEURS-R rates),
#: which would move every window.
LENGTHSWEEP_CHAR_RATE = {
    "en": 15.5, "de": 15.0, "es": 17.5, "fr": 16.5, "it": 17.0, "ru": 15.0,
    "zh": 5.2, "ja": 6.4, "ko": 5.8,
}

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")
_CHAR_LANGS = frozenset({"zh", "ja", "ko", "th", "yue"})


def _text_units(s: str) -> int:
    return sum(1 for c in s if c.isalnum())


def make_lengthsweep_passages(
    source_texts: Iterable[str],
    lang: str,
    char_rate: float,
    *,
    per_bucket: int = 10,
    buckets_s: tuple[int, ...] = LENGTHSWEEP_BUCKETS_S,
    seed: int = 0,
) -> list[dict]:
    """Slice offline prose/sentences into whole-sentence windows targeting `buckets_s` seconds."""
    # Break all source texts into clean sentences
    sents: list[str] = []
    for raw in source_texts:
        raw = " ".join(raw.split())
        if not raw:
            continue
        if lang in ("zh", "ja"):
            parts = [p.strip() for p in re.split(r"(?<=[。！？])", raw) if p.strip()]
        else:
            parts = [p.strip() for p in _SENT_SPLIT_RE.split(raw) if p.strip()]
        for p in parts:
            if _text_units(p) >= 6:
                sents.append(p)
    if not sents:
        return []

    rng = random.Random(seed)
    joiner = "" if lang in ("zh", "ja") else " "
    items = []
    used_starts = set()

    for b_s in buckets_s:
        target_u = max(8.0, float(b_s) * float(char_rate))
        lo_u = target_u * 0.65
        hi_u = target_u * 1.35
        picked = 0
        # Shuffle starting offsets deterministically so buckets don't reuse identical openings
        order = list(range(len(sents)))
        rng.shuffle(order)
        for st in order:
            if picked >= per_bucket:
                break
            if st in used_starts:
                continue
            buf = []
            tot = 0
            j = st
            while j < len(sents) and tot < target_u * 0.92:
                s_u = _text_units(sents[j])
                if buf and tot + s_u > hi_u:
                    break
                buf.append(sents[j])
                tot += s_u
                j += 1
            if not buf:
                continue
            if not (lo_u <= tot <= hi_u):
                # Allow short 3s bucket to trim to first clause if needed, or wrap around for 100s
                if b_s >= 50 and tot < lo_u:
                    k = 0
                    while tot < target_u * 0.92 and k < len(sents):
                        cand = sents[(st + len(buf) + k) % len(sents)]
                        c_u = _text_units(cand)
                        if tot + c_u > hi_u:
                            break
                        buf.append(cand)
                        tot += c_u
                        k += 1
                if not (lo_u * 0.8 <= tot <= hi_u * 1.15):
                    continue
            used_starts.add(st)
            txt = joiner.join(buf).strip()
            exp_s = round(tot / max(char_rate, 1.0), 2)
            items.append({
                "uttid": f"uttid_{len(items) + 1}",
                "text": txt,
                "target_bucket_s": int(b_s),
                "expected_s": exp_s,
                "text_units": int(tot),
            })
            picked += 1
    return items


# --------------------------------------------------------------------------- #
# 7. Style & channel target lines: neutral English sentences every `stylechan_*`
# prompt reads (uttid_N reads line (N - 1) mod 25)
# --------------------------------------------------------------------------- #
STYLECHAN_TARGETS: tuple[str, ...] = (
    "The morning train arrived at platform six right on schedule.",
    "Please leave the signed folder beside the reception desk.",
    "Clear skies are expected across the northern valley tomorrow.",
    "We checked the pressure gauge before opening the main valve.",
    "Every notebook in the archive has been cataloged by year.",
    "The ferry crosses the narrow channel twice every hour.",
    "She placed the ceramic bowl carefully on the wooden shelf.",
    "A fresh coat of paint brightened the entire staircase.",
    "They walked past the old stone fountain toward the market.",
    "The technician replaced the worn cable behind the console.",
    "Fresh bread was already cooling near the bakery window.",
    "Our committee reviewed the revised timetable this afternoon.",
    "Heavy rain delayed the outdoor concert until Saturday night.",
    "The museum opens its eastern gallery at ten o'clock.",
    "He folded the paper map neatly into his coat pocket.",
    "Several fishing boats were anchored along the quiet harbor.",
    "The librarian returned three reference volumes to the vault.",
    "Warm light spilled across the courtyard after sunset.",
    "We ordered spare filters for the ventilation system yesterday.",
    "The botanist labeled each seed packet with pencil ink.",
    "Traffic moved smoothly over the newly paved suspension bridge.",
    "She adjusted the lamp so the ledger stayed legible.",
    "The regional flight landed twenty minutes ahead of plan.",
    "Tall cedar trees shaded the footpath beside the river.",
    "They measured the timber twice before cutting the frame.",
)


# ----------------------------------------------------------------------------- names: pronunciation contract
#: One line per name of the `names` inventory that was looked at (2026-12-12): an authored reading of one token
#: of the name (`focus`, `canonical_ipa`, `variants`, `foil_ipa`, `stress`, `foil_stress`, `note`) with the
#: verdict of the Kokoro check (`gradable`), or the author's `skip` reason. docs/pronunciation_gop.md section 11.
NAMES_READINGS_PATH = Path(__file__).resolve().parents[2] / "assets" / "names" / "readings_en.jsonl"


def names_readings() -> dict:
    """name -> its graded reading (authored and passed by the Kokoro check); empty when the file is absent."""
    if not NAMES_READINGS_PATH.is_file():
        return {}
    out = {}
    with open(NAMES_READINGS_PATH, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                r = json.loads(ln)
                if r.get("gradable"):
                    out[r["name"]] = r
    return out


def names_pron(it: dict, readings: dict) -> dict | None:
    """The pronunciation contract of a `names` item (`text`, `name`, `span` of the name), or None when its
    name has no graded reading: the fields scripts/score/score_irregular.py grades with `--contract pron`
    (`word` = the focus token, `span` = its characters in the sentence, accepted and foil readings)."""
    r = readings.get(it["name"])
    if r is None:
        return None
    a, b = it["span"]
    m = re.search(r"(?<![\w'’-])" + re.escape(r["focus"]) + r"(?![\w'’-])", it["text"][a:b])
    if m is None:
        return None
    return {"word": r["focus"], "span": [a + m.start(), a + m.end()], "canonical_ipa": r["canonical_ipa"],
            "foil_ipa": r["foil_ipa"], "accepted_ipa": [r["canonical_ipa"], *r.get("variants", [])],
            "stress": r.get("stress"), "foil_stress": r.get("foil_stress"), "note": r.get("note", ""),
            "category": it.get("name_type", "name"), "freq_band": "name"}


# ----------------------------------------------------------------------------- homograph (English): word gate
#: Per-word verdict of the forced-reading control (four Kokoro voices; results/_gop_bench/pronsets/tools/en_control/
#: word_gate.py): `graded` = the rule as written on 2026-12-12, `graded_all_pairs` = the variant in force (`variant`,
#: benchmark owner 2026-12-13). docs/pronunciation_gop.md section 11.6.
HOMOGRAPH_WORD_GATE_PATH = Path(__file__).resolve().parents[2] / "assets" / "gop" / "homograph_word_gate_en.json"


def homograph_word_gate() -> dict:
    """word -> why its items are not graded, for the English heteronyms the grader does not hear reliably on the
    forced-reading control (the gate file's variant in force); empty when the file is absent."""
    if not HOMOGRAPH_WORD_GATE_PATH.is_file():
        return {}
    g = json.loads(HOMOGRAPH_WORD_GATE_PATH.read_text(encoding="utf-8"))
    key = {"all_pairs": "graded_all_pairs", "as_written": "graded"}[g.get("variant", "as_written")]
    rates = "hears_gold_all_pairs", "catches_wrong_all_pairs"
    out = {}
    for w, d in g["words"].items():
        if d.get(key):
            continue
        if d.get(rates[0]) is None:
            why = "the control has no scored pair of the word"
        else:
            why = (f"on {d['pairs']} control pairs the grader hears the spoken gold reading {d[rates[0]]:.2f} of the "
                   f"time and catches the other reading {d[rates[1]]:.2f} of the time (both must reach "
                   f"{g['min_rate']:.2f} on at least {g['min_pairs']} pairs)")
        out[w] = f"word gate ({g['date']}): {why}"
    return out


# ----------------------------------------------------------------------------- invented words, second bank
#: The rebuilt invented-word bank (2026-12-13; docs/pronunciation_gop.md section 11.12): words of three strata
#: (`plain` two closed syllables, `repeat` one syllable twice, `three` closed syllables), each with one reading
#: two letter-to-sound sources agree on (scripts/prep/build_nonce_bank.py, AGREE_RULE) and a correct Kokoro
#: rendering the grader passes in both voices (`check`). One JSON line per word.
NONCE_BANK_V2_PATH = Path(__file__).resolve().parents[2] / "assets" / "pseudoword" / "nonce_bank_v2_en.jsonl"
#: One natural sentence per regular control word (`word`, `text`), same check.
REGULAR_SENTENCES_PATH = Path(__file__).resolve().parents[2] / "assets" / "pseudoword" / "regular_sentences_en.jsonl"
#: Neutral frames that use the invented word as a name, so that nothing tells the system the word is special.
#: The word stands early (first three words), in the middle, or late (last two words), about a third each.
NONCE_FRAMES = (
    "{} opened a second shop near the old harbor last spring.",
    "My sister moved to {} after she finished her studies.",
    "After the storm we spent two quiet days in {}.",
    "{} is the smallest village on the northern side of the valley.",
    "We bought a jar of {} from the stall beside the bridge.",
    "The best bread in the region comes from {}.",
    "{} makes the paint that my uncle uses on his boats.",
    "The ferry from {} arrives just after sunset in summer.",
    "Every summer the whole family drives up to {}.",
    "In {} the market closes early on the last day of the month.",
    "She ordered a bottle of {} for the table and some bread.",
    "He fixed the roof with a tin of {}.",
    "At {} we changed trains and waited an hour in the cold.",
    "Most people in {} keep a few hens behind the house.",
    "The parcel was sent on Monday from {}.",
    "{} sells well in winter, when people stay home and cook.",
    "His cousin works for {} and travels almost every week.",
    "The last bus of the evening goes only as far as {}.",
    "The {} factory hired forty people after the flood.",
    "The path behind {} leads down to a small stony beach.",
    "For breakfast she likes toast with a little {}.",
    "Old {} still walks his dog along the river every morning.",
    "A can of {} costs less here than it does in the city.",
    "The old mill stands at the edge of {}.",
    "{} was sold out before the doors had even opened.",
    "The trail to {} was closed after the heavy rain.",
    "They finally sold the boat to Captain {}.",
    "Near {} the road narrows and climbs through pine woods.",
    "I left my coat at {} and had to go back for it.",
    "We spent the afternoon at the lake with the {} family.",
    "Doctor {} will see you on Thursday at half past nine.",
    "The bakery on {} Street opens before six every day.",
    "The letter was signed by a clerk at {}.",
    "{} won the cup three years running before the club folded.",
    "Her new novel about {} came out at the end of autumn.",
    "Our neighbors have just come back from {}.",
    "From {} it takes about two hours to reach the coast.",
    "The farmers near {} grow barley and a little wheat.",
    "The children love the old horse {} and bring him apples.",
    "Nobody was surprised when the prize went to {}.",
)
#: In a name, a vowel letter may take its foreign-style value ("Dafdaf" said "dahf-dahf"): each short vowel of
#: a reading and the values accepted beside it (benchmark owner, 2026-12-13: accepted rather than moving the
#: words to common-noun frames).
FOREIGN_VOWELS = {"æ": ("ɑ",), "ɪ": ("i",), "ʌ": ("u", "ʊ"), "ɑ": ("oʊ", "ɔ"), "ɛ": ("eɪ",)}
NONCE_STRATA = ("plain", "repeat", "three")


def foreign_readings(readings: Iterable[str]) -> list[str]:
    """`readings`, then every reading that gives one or more of their short vowels a foreign-style value
    (FOREIGN_VOWELS), fewest changed vowels first; no duplicates."""
    import itertools

    from utils.pron_neighbours import phones

    base = list(dict.fromkeys(readings))
    out = {r: (0, i, r) for i, r in enumerate(base)}
    for i, r in enumerate(base):
        ph = phones(r)
        for combo in itertools.product(*[(p, *FOREIGN_VOWELS.get(p, ())) for p in ph]):
            v = "".join(combo)
            n = sum(a != b for a, b in zip(combo, ph))
            if v not in out:
                out[v] = (n, i, v)
    return sorted(out, key=out.get)


def nonce_frame_position(frame: str) -> str:
    toks = re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*|\{\}", frame)
    i = toks.index("{}")
    return "early" if i < 3 else "late" if i >= len(toks) - 2 else "middle"


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def nonce_v2_rows() -> tuple[list[dict], list[dict]]:
    """`(invented words, regular control sentences)` that passed the per-word Kokoro check (`check`), in
    file order; two empty lists when the assets are not built."""
    if not (NONCE_BANK_V2_PATH.is_file() and REGULAR_SENTENCES_PATH.is_file()):
        return [], []
    return ([r for r in read_jsonl(NONCE_BANK_V2_PATH) if r.get("check")],
            [r for r in read_jsonl(REGULAR_SENTENCES_PATH) if r.get("check")])


def make_nonce_v2_items(bank: list[dict], regular: list[dict], freq_table=None) -> list[dict]:
    """The rebuilt `pseudoword` items: the regular control words in their natural sentences (`regular`: rows of
    REGULAR_SENTENCES_PATH, in REGULAR_WORDS order), then the invented words (`bank`: rows of NONCE_BANK_V2_PATH)
    by stratum, each stratum walking NONCE_FRAMES from the start, the word written with a capital as a name
    is. An invented word accepts its agreed reading, the template's, and their foreign-style variants
    (`foreign_readings`); a regular word accepts its one reading. Item fields as `make_pseudoword_items`, plus
    `stratum` and `frame_position` on invented words."""
    ipa_of = dict(REGULAR_WORDS)
    items = []
    for r in regular:
        m = re.search(r"(?<![\w'’-])" + re.escape(r["word"]) + r"(?![\w'’-])", r["text"], re.IGNORECASE)
        if m is None:
            raise ValueError(f"{r['word']!r} is not a word of its sentence")
        f_sub, c_sub, band = _freq_band_for(r["word"], freq_table)
        ipa = ipa_of[r["word"]]
        items.append({"uttid": f"uttid_{len(items) + 1}", "text": r["text"], "word": r["text"][m.start():m.end()],
                      "span": [m.start(), m.end()], "canonical_ipa": ipa, "accepted_ipa": [ipa], "arm": "regular",
                      "freq_sub10": f_sub, "count_sub10": c_sub, "freq_band": band})
    for stratum in NONCE_STRATA:
        for j, r in enumerate(x for x in bank if x["stratum"] == stratum):
            frame = NONCE_FRAMES[j % len(NONCE_FRAMES)]
            word = r["word"].capitalize()
            text = frame.format(word)
            s = text.index(word)
            items.append({"uttid": f"uttid_{len(items) + 1}", "text": text, "word": word, "span": [s, s + len(word)],
                          "canonical_ipa": r["canonical_ipa"],
                          "accepted_ipa": foreign_readings([r["canonical_ipa"], *r.get("accepted_ipa", [])]),
                          "arm": "pseudoword", "stratum": stratum, "frame_position": nonce_frame_position(frame),
                          "freq_sub10": 0.0, "count_sub10": 0.0, "freq_band": "unseen"})
    return items
