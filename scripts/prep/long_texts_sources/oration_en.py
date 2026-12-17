"""English `oration` sources: parliamentary and public speeches, lectures and sermons
delivered aloud (authors died before 1955; Gutenberg / en.wikisource), cleaned for TTS/ASR
scoring.

Selection (25 documents, 24 authors, British and American, 1775-1917): one document per
author (two Newman sermons, each short), English originals only (no translations), each
long enough for at least one 4-6 minute window.
Left out on purpose: citation-dense sermons (Edwards' *Sinners in the Hands of an Angry
God*: a verse reference in roman numerals every few sentences), texts that print their
section heads run into the sentence (Drummond's *The Greatest Thing in the World*), and
speeches that only survive as excerpts.
Every document is cut with `start`/`end` past the editor's introduction and before the
footnotes; the trade figures of Burke's speech (paragraphs carrying six-digit sums), the
newspaper inquest report quoted in Ruskin's lecture and Balfour's interjections in
Gladstone's speech are dropped.
"""
from scripts.prep.long_texts_sources.common import entry as _e, ws as _ws, gb as _gb

# --- shared cleaning rules (applied via `sub`, in this order) -------------------------
#: archaic spellings and ligatures an ASR transcript never reproduces (`to-day` -> `today`,
#: `mediæval` -> `mediaeval`)
ORTHO = [(r"\b([Tt])o-(day|morrow|night)\b", r"\1o\2"),
         (r"\b([Ss])hew(n|s|ed|ing)?\b", r"\1how\2"),
         (r"\b([Cc])onnexion", r"\1onnection"),
         (r"\b([Cc])ooe(?=perat|rdinat)", r"\1oo"),
         (r"\bShakspeare", "Shakespeare"),
         ("æ", "ae"), ("Æ", "Ae"), ("œ", "oe"), ("Œ", "Oe"),
         # pounds sterling printed `700l.`
         (r"(\d[\d,]*)l\.(?= [a-z])", r"\1 pounds"), (r"(\d[\d,]*)l\.", r"\1 pounds."),
         # editor's brackets `[Kingsley]` -> `Kingsley`
         (r"\[([^\[\]]*)\]", r"\1")]
#: A lowercase word after "?" or "!" starts a new sentence for the splitter: capitalise it
#: (`Alas! alas!`, `"Cast!" you say`), so no window opens on a lowercase fragment.
CAPS = ([(rf"(?<=[?!] ){c}", c.upper()) for c in "abcdefghijklmnopqrstuvwxyz"]
        + [(rf"(?<=[?!][\"”’)] ){c}", c.upper()) for c in "abcdefghijklmnopqrstuvwxyz"])
#: the Hansard reporter's identification of a member: `(Sir John Walsh.)`, `(Mr Horace Twiss.)`
MEMBER = [r"\s*\((?:Sir|Mr\.?|Lord) [^()]*\)"]
#: a reporter's stage direction: `(Cheers.)`, `("Hear, hear.")`
REACTION = [r"\s*\([^()]*(?:[Cc]heers|[Ll]aughter|[Hh]ear, hear|[Cc]ries|[Aa]pplause"
            r"|[Mm]embers?:|Saunderson:)[^()]*\)"]
#: a printer's page number `{12}` left in the text
PAGENUM = [r"\s*\{\d+\}"]


def _o(doc_id, title, author, died, genre, fetch, start=None, end=None, strip=(), drop=(),
       sub=()):
    return _e("oration", "en", doc_id, title, author, died, genre, fetch, start, end,
              strip=strip, drop=drop, sub=list(sub) + ORTHO + CAPS)


SOURCES = [
    # ---- speeches ----
    _o("en_burke_conciliation", "Speech on Conciliation with America (House of Commons, 22 March 1775)",
       "Edmund Burke", 1797, "speech", _gb(5655), "I hope, Sir, that notwithstanding the austerity",
       'to represent them in the High Court of Parliament."', drop=[r"\d{3},\d{3}"]),
    _o("en_macaulay_reform", "Parliamentary Reform (House of Commons, 2 March 1831)",
       "Thomas Babington Macaulay", 1859, "speech", _gb(2170),
       "It is a circumstance, Sir, of happy augury", "the dissolution of social order.",
       strip=MEMBER),
    _o("en_emerson_american_scholar", "The American Scholar (Phi Beta Kappa oration, 1837)",
       "Ralph Waldo Emerson", 1882, "speech", _ws("en", page="The American Scholar"),
       "I greet you on the re-commencement", "which also inspires all men."),
    _o("en_bright_war_russia", "War with Russia: The Queen's Message (House of Commons, 31 March 1854)",
       "John Bright", 1889, "speech", _gb(7080), "There are two reasons which may induce",
       "foundation of Christian morality.", strip=MEMBER),
    _o("en_lincoln_cooper_union", "Address at Cooper Institute (27 February 1860)",
       "Abraham Lincoln", 1865, "speech", _gb(48364),
       "Mr. President and fellow citizens of New York:", "do our duty as we understand it.",
       sub=[(r"^MR\. PRESIDENT AND FELLOW-CITIZENS OF NEW YORK:—",
             "Mr. President and fellow citizens of New York: "),
            (r"^1st\. ", "First, "), (r"^2d\. ", "Second, "), (r"^3d\. ", "Third, ")]),
    _o("en_douglass_john_brown", "John Brown: An Address at Storer College, Harper's Ferry (1881)",
       "Frederick Douglass", 1895, "speech", _gb(31839), "Not to fan the flame",
       "the lost cause of the century.",
       sub=[(r"\bWm\. H\. Seward", "William H. Seward"), (r"\blbs\. ", "pounds "),
            (r"\bGov\. ", "Governor ")]),
    _o("en_gladstone_home_rule", "Home Rule: Speech on the Address (House of Commons, February 1888)",
       "William Ewart Gladstone", 1898, "speech", _gb(41194),
       "In following the right honorable gentleman", "a truly and not a nominally United Empire.",
       strip=[r"^MR\. GLADSTONE\.\s*", r"^Mr\. Gladstone\.\s*"] + REACTION + MEMBER,
       drop=[r"^Mr\. Balfour\."]),
    _o("en_stanton_solitude", "The Solitude of Self (House Judiciary Committee, 1892)",
       "Elizabeth Cady Stanton", 1902, "speech", _ws("en", page="Solitude of Self"),
       sub=[(r"\bon one mitigate", "no one mitigate")]),  # transcription misprint
    _o("en_washington_simplicity", "Character Building: The Virtue of Simplicity",
       "Booker T. Washington", 1915, "address", _gb(60484),
       "I hope that you all paid strict attention", "the country expect you to do.",
       drop=[r"^\["]),
    _o("en_roosevelt_citizenship", "Citizenship in a Republic (Sorbonne, 23 April 1910)",
       "Theodore Roosevelt", 1919, "speech", _gb(13930), "Strange and impressive associations",
       "the teaching and uplifting of mankind."),
    _o("en_wilson_war_message", "The Call to War (Joint Session of Congress, 2 April 1917)",
       "Woodrow Wilson", 1924, "speech", _gb(17427), "I have called the Congress into extraordinary",
       "God helping her, she can do no other."),
    # ---- lectures ----
    _o("en_carlyle_hero_poet", "On Heroes, Hero-Worship, and the Heroic in History: Lecture III, "
       "The Hero as Poet (12 May 1840)", "Thomas Carlyle", 1881, "lecture", _gb(1091),
       "The Hero as Divinity, the Hero as Prophet, are", "what we had to say of the Hero-Poet."),
    _o("en_beecher_north_south", "Conflict of Northern and Southern Theories of Man and Society "
       "(New York, 14 January 1855)", "Henry Ward Beecher", 1887, "lecture", _gb(25653),
       "The questions which have provoked discussion", "and God save the right!"),
    _o("en_faraday_candle_1", "The Chemical History of a Candle: Lecture I (1860)",
       "Michael Faraday", 1867, "lecture", _gb(14474), "I purpose, in return for the honour",
       "with these illustrations."),
    _o("en_huxley_organic_nature", "Lectures to Working Men: Lecture I, The Present Condition "
       "of Organic Nature (1862)", "Thomas Henry Huxley", 1895, "lecture", _gb(2921),
       "When it was my duty to consider", "epochs preceding our own.",
       strip=[r"\s*\[\*[^\]]*\]", r"\s*\((?:[a-z](?: [a-z])*, )?Fig\. \d\)"],
       sub=[(r"given in Fig\. 1,", "given in the first diagram,")]),
    _o("en_ruskin_kings_treasuries", "Sesame and Lilies: Lecture I, Of Kings' Treasuries "
       "(Manchester, 1864)", "John Ruskin", 1900, "lecture", _gb(1293),
       "My first duty this evening", "doors not of robbers’, but of Kings’ Treasuries.",
       strip=PAGENUM + [r"^[IVX]+\.\s+", r"^\(\d\)\s*"],
       # Greek words; the inquest report quoted from the Daily Telegraph (shillings, pence, lb.)
       drop=[r"[\u0370-\u03ff\u1f00-\u1fff]", r"^An inquiry was held on Friday"],
       sub=[(r"Acts xix\. 19", "Acts nineteen, verse nineteen")]),
    _o("en_ingersoll_individuality", "Individuality (1873)", "Robert G. Ingersoll", 1899,
       "lecture", _gb(38098), "On every hand are the enemies", "is the supreme sovereign of itself."),
    _o("en_wilde_english_renaissance", "The English Renaissance of Art (New York, 9 January 1882)",
       "Oscar Wilde", 1900, "lecture", _gb(774), "Among the many debts which we owe",
       "the secret of life is in art.", strip=PAGENUM),
    _o("en_arnold_literature_science", "Literature and Science (1882)", "Matthew Arnold", 1888,
       "lecture", _gb(44919), "Practical people talk with a smile",
       "to the need in him for beauty."),
    _o("en_james_pragmatism_1", "Pragmatism: Lecture I, The Present Dilemma in Philosophy (1906)",
       "William James", 1910, "lecture", _gb(5116), "In the preface to that admirable collection",
       "that you require.",
       strip=[r"\s*\([^()]*, (?:[IVX]+, )?\d+\)"],  # book-and-page citations
       sub=[(r" \.\.\.(?= |$)", "")]),
    _o("en_conwell_acres", "Acres of Diamonds", "Russell H. Conwell", 1925, "lecture", _gb(368),
       "When going down the Tigris", "great in his own Philadelphia.",
       strip=[r"\*"], sub=[(r"87 1/2", "eighty-seven and a half")]),
    # ---- sermons ----
    _o("en_newman_lapse_of_time", "Parochial and Plain Sermons VII.1: The Lapse of Time",
       "John Henry Newman", 1890, "sermon", _gb(24256), "Solomon's advice that we should do",
       "hope and pray for His coming."),
    _o("en_newman_self_denial", "Parochial and Plain Sermons VII.7: The Duty of Self-Denial",
       "John Henry Newman", 1890, "sermon", _gb(24256), "Self-denial of some kind or other is involved",
       "a way opened for you into heaven."),
    _o("en_brooks_life_of_service", "The Beauty of a Life of Service", "Phillips Brooks", 1893,
       "sermon", _gb(14497), "I should like to read to you again", "Claim your freedom in service."),
    _o("en_moody_weighed", "Weighed and Wanting: Weighed in the Balances", "Dwight L. Moody", 1899,
       "sermon", _gb(33340), "In the fifth chapter of Daniel", "what He would have us to do.",
       sub=[(r"the first seventeen verses of Exodus xx\.", "the first seventeen verses of the "
             "twentieth chapter of Exodus.")]),
]
