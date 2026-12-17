"""German `oration` sources: lectures, speeches, sermons and academy addresses delivered
aloud (authors died before 1955; Gutenberg / de.wikisource), cleaned for TTS/ASR scoring.

Selection (25 documents, 16 authors): Fichte's *Reden an die deutsche Nation* (first
generation) trimmed to 5 of the 14 so that no author dominates the candidate pool; KEEP
documents first, then the KEEP-EDITED ones (delivered, but printed from notes or revised:
Weber, Harnack, Freud 1909) where volume or diversity needs them.
Left out on purpose: every DROP-* verdict (numeral- or citation-dense speeches), nine
Fichte Reden, 14 Harnack lectures, further Abbe/Rathenau/Löhe/Bezzel documents (the other
sermons have one or two windows each).
Every document is cut with `start`/`end` where the page carries a heading or a trailer;
`start` is also moved forward by a few paragraphs in three documents (Abbe 1902, Freud "Traum und Telepathie",
Scherr) so that none of the evenly spread candidate windows ends on `7.` of `des 7.
Jahrhunderts` or inside a quotation (the builder's sentence splitter cuts after an ordinal dot).
"""
from scripts.prep.long_texts_sources.common import entry as _e, ws as _ws, gb as _gb

# --- shared cleaning rules (applied via `sub`, in this order) -------------------------
#: a numbered-section marker at the start of a paragraph or after a sentence end
ENUM = [(r"^\d{1,2}\.\s+", ""),
        (r"(?<=[:;?!,.] )\d{1,2}\.\s+(?=[A-Za-zÄÖÜäöü])", "")]
#: line-break hyphenation left in the text: `Vor- lesung` -> `Vorlesung`
HYPH = [(r"(?<=[a-zäöüß])- (?!(?:und|oder|bis|sowie|noch|auch)\b)(?=[a-zäöüß])", "")]
#: abbreviations spoken as words; the sentence splitter would cut at their period
ABBR = [(r"\bd\. ?h\.", "das heißt"), (r"\bz\. ?B\.", "zum Beispiel"),
        (r"\bd\. ?i\.", "das ist"),
        (r"(?:\bu\. ?s\. ?w\.|\busw\.)(?=\s+[A-ZÄÖÜ„»]|\s*$)", "und so weiter."),
        (r"\bu\. ?s\. ?w\.|\busw\.", "und so weiter"),
        (r"\bv\. ?Chr\.(?: G\.)?", "vor Christus"),
        (r"\betc\.(?=\s+[A-ZÄÖÜ„»]|\s*$)", "et cetera."), (r"\betc\.", "et cetera"),
        (r"\bbzw\.|\bbezw\.", "beziehungsweise"), (r"\bProz\.", "Prozent"),
        (r"\bM\. ?H\.", "Meine Herren"), (r"\bDr\. ", "Doktor ")]
#: editor's brackets `[word]` -> `word`
UNBRACKET = [(r"\[([^\[\]]*)\]", r"\1")]
#: paragraph-initial dash of a printed interjection (`— Es klingt ja so ...`)
LEAD_DASH = [(r"(?:^|(?<=[.!?…] )|(?<=[.!?…][“”»«] ))[—–]\s+", "")]
#: scripture header, bare verse citations and enumerated outline lines of a sermon
SERMON_DROP = [r"^(?:[1-3]\.\s)?[A-ZÄÖÜ][a-zäöüß]{1,6}\.?\s?\d+[,:]",
               r"^(?:[1-3]\.\s)?Mose \d+", r"^Nr\. \d+", r"^\d+\.\s.{0,140}$"]
#: a Bible reference in parentheses: `(1. Tim. 3, 16)`
BIBREF = [(r"\s*\((?:[1-3]\.\s?)?[A-ZÄÖÜ][a-zäöüß]{1,6}\.?\s?\d+[,.:]\s?\d+[^()]*\)", "")]

_FICHTE = [  # (ordinal title, start, end)
    ("Zweite", "Das von mir vorgeschlagene", "an ihn machen dürfte, zu genügen."),
    ("Fünfte", "Zum Behuf einer Schilderung der", "uns unter seinen Schutz zu begeben."),
    ("Siebente", "Es sind in den vorigen Reden", "ansprechen und bezeugen wollen."),
    ("Zehnte", "Die Anführung des Zöglings, zuerst", "außerhalb des Planes dieser Reden."),
    ("Dreizehnte", "Es sei noch ein Mehreres von", "der richtenden Nachwelt überlassen!"),
]
_FICHTE_NO = {"Zweite": 2, "Fünfte": 5, "Siebente": 7, "Zehnte": 10, "Dreizehnte": 13}

SOURCES = [
    _e("oration", "de", f"de_fichte_{_FICHTE_NO[o]:02d}", f"Reden an die deutsche Nation: {o} Rede",
       "Johann Gottlieb Fichte", 1814, "lecture", _gb(48340), s, en, sub=ENUM + HYPH + ABBR)
    for o, s, en in _FICHTE
] + [
    _e("oration", "de", "de_weber_wissenschaft", "Wissenschaft als Beruf", "Max Weber", 1920,
       "lecture", _ws("de", page="Wissenschaft als Beruf"),
       sub=[(r": ,(Was sollen wir tun\? Wie sollen wir leben\?)'", r": ‚\1‘")] + HYPH + ABBR),
    _e("oration", "de", "de_weber_politik", "Politik als Beruf", "Max Weber", 1920, "lecture",
       _ws("de", page="Politik als Beruf"), "Was verstehen wir unter Politik?",
       "der hat den „Beruf“ zur Politik.", sub=HYPH + ABBR),
    _e("oration", "de", "de_abbe_1894_freisinn", "Zwei Vorträge im Freisinnigen Verein Jena",
       "Ernst Abbe", 1905, "lecture", _gb(19755), "Meine Herren!",
       "politischen Bestrebungen gewinnen.",
       drop=[r"^\[Fußnote", r"^[A-Z]\. [A-ZÄÖÜ][a-zäöüß]+\.$"],
       sub=[(r"\s*\((?:Pause|Beifall|Heiterkeit|Lachen|Bravo)[^)]*\)", "")]
           + LEAD_DASH + UNBRACKET + HYPH + ABBR),
    _e("oration", "de", "de_abbe_1902_arbeiterausschuss", "Über die Aufgaben des Arbeiterausschusses",
       "Ernst Abbe", 1905, "lecture", _gb(19755), "Der Anlaß dazu ist zunächst in dem Umstande ",
       "mit uns wieder aufnehmen wollen.", drop=[r"^\[Fußnote"], sub=HYPH + ABBR),
    _e("oration", "de", "de_harnack_04", "Das Wesen des Christentums: Vierte Vorlesung",
       "Adolf von Harnack", 1930, "lecture",
       _ws("de", page="Das Wesen des Christentums/Vierte Vorlesung"),
       drop=[r"[\u0370-\u03ff]", r"^Das Reich Gottes und sein Kommen\.$"],
       sub=ENUM + HYPH + ABBR),
    _e("oration", "de", "de_harnack_09", "Das Wesen des Christentums: Neunte Vorlesung",
       "Adolf von Harnack", 1930, "lecture",
       _ws("de", page="Das Wesen des Christentums/Neunte Vorlesung"),
       drop=[r"[\u0370-\u03ff]", r"^Das Reich Gottes und sein Kommen\.$"],
       sub=ENUM + HYPH + ABBR),
    _e("oration", "de", "de_freud_psychoanalyse", "Über Psychoanalyse: Fünf Vorlesungen (Clark University)",
       "Sigmund Freud", 1939, "lecture", _gb(20613), "Meine Damen und Herren! Es ist mir",
       "die Sie mir geschenkt haben.", drop=[r"^\[Fußnote"], sub=HYPH + ABBR),
    _e("oration", "de", "de_freud_telepathie", "Traum und Telepathie", "Sigmund Freud", 1939,
       "lecture", _gb(31560), "Dies der Traum. Vier- oder fünfmal bin ich d",
       "Urteil, ich weiß nichts darüber.", drop=[r"^\[Fußnote", r"^\d+\.$"],
       sub=HYPH + ABBR),
    _e("oration", "de", "de_nietzsche_homer", "Homer und die klassische Philologie",
       "Friedrich Nietzsche", 1900, "lecture", _ws("de", pageid=288416), sub=HYPH + ABBR),
    _e("oration", "de", "de_wien_relativitaet",
       "Die Relativitätstheorie vom Standpunkte der Physik und Erkenntnislehre",
       "Wilhelm Wien", 1928, "lecture", _ws("de", pageid=290565),
       "Es gereicht mir zur besonderen", sub=[(r"\s*\(vgl\.\s*\)", "")] + ABBR),
    _e("oration", "de", "de_jahn_hermann", "Gottfried Hermann: Eine Gedächtnissrede",
       "Otto Jahn", 1869, "memorial oration", _ws("de", pageid=110605), None,
       "sein Andenken heilig zu halten.",
       sub=[(r"\s*\((?:[^()]*\d{4}[^()]*)\)", "")] + HYPH + ABBR),
    _e("oration", "de", "de_foerster_philologie", "Die klassische Philologie der Gegenwart",
       "Richard Foerster", 1922, "rectoral address", _ws("de", pageid=263045),
       sub=HYPH + ABBR),
    _e("oration", "de", "de_wilamowitz_neujahr",
       "Neujahrsrede 1900 in der Friedrich-Wilhelm-Universität",
       "Ulrich von Wilamowitz-Moellendorff", 1931, "speech", _ws("de", pageid=10667),
       "Also begrüßen die Erzengel", drop=[r"^Dein Anblick gibt den Engeln"],
       sub=HYPH + ABBR),
    _e("oration", "de", "de_ostwald_kunst_wissenschaft", "Kunst und Wissenschaft",
       "Wilhelm Ostwald", 1932, "lecture", _ws("de", pageid=258885),
       "Das Verhältnis von Wissenschaft", "unsere Betrachtungen schließen.", sub=ABBR),
    _e("oration", "de", "de_scherr_mohammed", "Mohammed und sein Werk", "Johannes Scherr",
       1886, "lecture", _ws("de", pageid=300566), "Die Wahl meines Gegenstandes trägt, will mir",
       sub=HYPH + ABBR),
    _e("oration", "de", "de_schiller_universalgeschichte",
       "Was heißt und zu welchem Ende studiert man Universalgeschichte?",
       "Friedrich Schiller", 1805, "lecture", _ws("de", pageid=4500),
       sub=[(r",\s*meine h\. H\. H\.,", ",")] + LEAD_DASH + ABBR),
    _e("oration", "de", "de_blass_astronomie", "Einiges aus der Geschichte der Astronomie im Alterthum",
       "Friedrich Blass", 1907, "speech", _gb(39553), "Hochansehnliche Versammlung!",
       "edeln menschlichen Strebens.", drop=[r"^\[Fußnote"],
       sub=[(r"\s*GOTT SEGNE UND ERHALTE.*$", "")] + HYPH + ABBR),
    _e("oration", "de", "de_rathenau_hauptausschuss",
       "Rede vor dem Hauptausschuß des Reichstages (7. März 1922)", "Walther Rathenau", 1922,
       "speech", _gb(20937), "Im Mittelpunkt unserer gesamten", "Befriedung der Erde bilden wird!",
       drop=[r"^\[Fußnote"], sub=HYPH + ABBR),
    _e("oration", "de", "de_loehe_459558", "Am Sonntag Rogate 1834", "Wilhelm Löhe", 1872,
       "sermon", _ws("de", pageid=459558), drop=SERMON_DROP,
       sub=[(r"^_I\.\s+", ""), (r"\bII\.\s+", "")] + ENUM + BIBREF + UNBRACKET + HYPH + ABBR),
    _e("oration", "de", "de_loehe_459562", "Am Montag nach Exaudi 1834", "Wilhelm Löhe", 1872,
       "sermon", _ws("de", pageid=459562), drop=SERMON_DROP, sub=ENUM + BIBREF + UNBRACKET + HYPH + ABBR),
]
