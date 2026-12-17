"""Italian oration sources: parliamentary speeches, commemorative orations, academic and
congress addresses, and lectures, cut from Wikisource (it) and Project Gutenberg."""
from scripts.prep.long_texts_sources.common import entry as _e, ws as _ws, gb as _gb

# Old elided plural prepositions (a' de' ne' co' pe' su' da') -> modern spelling, so the
# reference text matches how an ASR transcribes the word. Only whole-word tokens that are
# not themselves preceded by an apostrophe; ordinary elisions (d'altra, l'un, un po') are untouched.
_APOS = [(rf"(?<![\w'’]){k}['’]\s?(?=[A-Za-zà-ùÀ-Ù])", v + " ")
         for k, v in (("a", "ai"), ("da", "dai"), ("de", "dei"), ("ne", "nei"),
                      ("co", "coi"), ("pe", "pei"), ("su", "sui"), ("que", "quei"))]
# A paragraph's final fragment without a sentence-final mark (page-break truncation, verse
# quotation omitted by the transcription, lead-in to a dropped quotation) is cut back to the
# last full sentence. `_TAIL_KC` keeps a lead-in ending in ':' (its quotation follows in the
# next paragraph); `_TAIL` cuts it too (its verse is missing).
_TAIL = r"(?<=[.!?…»”\")])(?:\s+|(?=—))[^.!?…»”\")]*$"
_TAIL_KC = r"(?<=[.!?…»”\")])(?:\s+|(?=—))[^.!?…»”\")]*[^.!?…»”\")\s:]$"
# Dash left at the start/end of a paragraph by a dropped quotation or verse block.
_DASH = [(r"\s+—\s*$", ""), (r"\s+—\s*(?=[.,;:!?])", ""), (r"^—\s*", "")]


# Old accent spelling -> modern (perchè -> perché, nè -> né, sè -> sé, cosí -> così, piú -> più, giá -> già):
# the ASR hypothesis is spelled the modern way and the scorer does not fold accents.
_ORTHO = [(r"(?<=ch)è\b", "é"), (r"\bnè\b", "né"), (r"\bNè\b", "Né"), (r"\bsè\b", "sé"),
          (r"(?<=\w)í\b", "ì"), (r"(?<=\w)ú\b", "ù"), (r"(?<=\w)ó\b", "ò"),
          (r"(?<=\w)á\b", "à"),
          # stress marks of old typesetting inside a word (seguíto, scôrta, cómpito); not French Nôtre/rêveur
          (r"í(?=\w)", "i"), (r"ú(?=\w)", "u"), (r"ó(?=\w)", "o"), (r"á(?=\w)", "a"),
          (r"ô(?!tre\b)", "o"), (r"ê(?!veur)", "e"),
          # space before punctuation left by the transcription
          (r"\s+(?=[.,;:!?])", "")]
# A lowercase word after "?" or "!" starts a new sentence for the splitter: capitalise it.
_CAPS = [(rf"(?<=[?!] ){c}", c.upper()) for c in "abcdefghilmnopqrstuvz"]


def _o(doc_id, title, author, died, genre, fetch, start, end, strip=(), drop=(), sub=(),
       tail=_TAIL_KC):
    return _e("oration", "it", doc_id, title, author, died, genre, fetch, start, end,
              strip=list(strip) + [tail], drop=drop, sub=list(sub) + _APOS + _ORTHO)


# --- Cavour, parliamentary speeches (Atti ufficiali, via it.wikisource) ---
_CAV_STRIP = [
    r"^(?:CAVOUR|Cavour|Il Presidente del Consiglio|Il presidente del Consiglio|Presidente del Consiglio)(?: \([^()]*\))?\. ",
    r"^Cavour, ministro[^.]*\. ",
    r"^\.{3,}\s*",
    r"\s?\((?:[^()]|\([^()]*\))*\)\s*$",
    r"\s?\([^()]{0,200}\)",
]
# Other deputies' interjections, session headings, notes on the vote.
_CAV_DROP = [
    r"^(?:Voci?(?: [a-z]+)*|Una voce(?: [a-z]+)*|Valerio|Moia|Menabrea|Chenal|Ghiglini|Chiarle|Farina Paolo|Costa di Beauregard|Buffa|Ravina|Iosti|Di Revel)\. ",
    r"^\(?Seduta", r"^\d+\.$",
    r"(?:fu approvat[oa] con|approvò con|il Senato votò|l.approvò pochi|acclamò Roma|^FINE)",
    r"^\[",
]
# "...." -> "." and a stray " . " inside a sentence (typo of the transcription).
_CAV_SUB = [(r"\s*\.{4,}", "."), (r"\s\.\s(?=[a-zà-ù])", " "), (r"(?<=\. )lo non\b", "Io non")]


def _cav(doc_id, title, pageid, start, end, drop=(), sub=()):
    return _o(doc_id, "Il conte di Cavour in parlamento/" + title, "Camillo Benso di Cavour",
              1861, "speech", _ws("it", pageid=pageid), start, end, strip=_CAV_STRIP,
              drop=_CAV_DROP + list(drop), sub=_CAV_SUB + list(sub))


# --- De Sanctis, lectures on Manzoni (notes of the course, KEEP-EDITED) ---
def _ds(doc_id, title, pageid, start, end):
    return _o(doc_id, "Alessandro Manzoni (De Sanctis)/Lezioni/" + title, "Francesco De Sanctis",
              1883, "lecture", _ws("it", pageid=pageid), start, end,
              strip=[r"\[[^\]]*\]", r"\s?\([^()]{0,200}\)"], drop=[r"^\["], sub=_DASH + [(r"\bnei’ ", "nei ")], tail=_TAIL)


SOURCES = [
    # ---- Ada Negri, commemorative orations (Gutenberg 36062) ----
    _o("it_negri_ravizza", "Orazioni: Alessandrina Ravizza", "Ada Negri", 1945,
       "commemorative oration", _gb(36062), "Alessandrina Ravizza camminava", "ed ella risponderà."),
    _o("it_negri_majno", "Orazioni: Ersilia Majno", "Ada Negri", 1945, "commemorative oration",
       _gb(36062), "Il quattordici dicembre del 1902", "venga il tuo regno."),
    # ---- Pascoli ----
    _o("it_pascoli_medici",
       "Ai medici condotti (discorso nell'aula di Augusto Murri, Bologna, 4 maggio 1908)",
       "Giovanni Pascoli", 1912, "speech", _ws("it", pageid=120390), None,
       "antesignani dell'Era nuova.",
       drop=[r"^iuventas aut qui vitam"],
       sub=[(r"^che lasciano di sé memoria per il ben che fecero agli uomini\.\s*", "")]),
    _o("it_pascoli_proletaria", "La grande proletaria si è mossa", "Giovanni Pascoli", 1912,
       "speech", _ws("it", page="La grande proletaria si è mossa"),
       "Prima ella mandava altrove", "fatti anche gl’italiani.", sub=_DASH),
    # ---- Righi, opening address of the physicists' congress ----
    _o("it_righi_materia", "Discorso al congresso dei fisici", "Augusto Righi", 1920,
       "congress address", _ws("it", pageid=31649), "È agli illustri colleghi",
       "rappresentare la struttura della materia.", sub=[(r"\bsig\.\s+", "signor ")]),
    # ---- Fogazzaro ----
    _o("it_fogazzaro_dolore", "Il dolore nell'arte", "Antonio Fogazzaro", 1911, "lecture",
       _gb(32599), "Sull'orlo di un lago bizzarro", "regno di Dio.", tail=_TAIL),
    # ---- Ferrero, lectures (Roma nella cultura moderna; Milano and Firenze) ----
    _o("it_ferrero_roma", "Roma nella cultura moderna", "Guglielmo Ferrero", 1942, "lecture",
       _gb(78636), "Salendo oggi, per il cortese invito", "due continenti....",
       strip=["„"], drop=[r"^„?Aetas parentum peior"]),
    _o("it_ferrero_milano", "La guerra europea: il discorso di Milano", "Guglielmo Ferrero", 1942,
       "lecture", _gb(73717), "L’europeo che viaggia l’America", "le cose difficili."),
    _o("it_ferrero_firenze", "La guerra europea: il discorso di Firenze", "Guglielmo Ferrero",
       1942, "lecture", _gb(73717), "La guerra europea — questo terremoto",
       "per il vero progresso del mondo."),
    # ---- Foscolo, inaugural lecture at Pavia ----
    _o("it_foscolo_letteratura", "Discorso sulla origine e sull'ufficio della letteratura",
       "Ugo Foscolo", 1827, "lecture", _ws("it", pageid=278590), "Solenne principio agli studi sogliono",
       "alcun danno alle lettere ed all’Italia.", strip=[r"^[IVXL]+\. "],
       sub=[(r"\s\(pur troppo!\)", ", pur troppo,")] + _CAPS),
    # ---- Rapisardi ----
    _o("it_rapisardi_morale_arte", "La morale dell'arte", "Mario Rapisardi", 1912, "lecture",
       _ws("it", pageid=53933), "Lasciate ch'io vi discorra un po'",
       "e rappiccata qua e là col pan masticato.", drop=[r"^Discorso tenuto nella"], tail=_TAIL),
    # ---- Levati, eulogy of Parini (1813) ----
    _o("it_levati_parini",
       "Elogio di Giuseppe Parini recitato nel giorno 16 novembre 1813 in occasione dell'aprimento delle scuole del Liceo di Milano in Porta Nuova",
       "Ambrogio Levati", 1841, "eulogy", _ws("it", pageid=34694),
       "Allorché, Eccellentissimo Signor Conte", "sotto la terra le tue commosse reliquie.",
       drop=[r"^DAI TIPI"],
       sub=[(r"^ALLORCHÈ", "Allorchè"), (r"\bSig\.", "Signor"), (r"\bSigg\.", "Signori")]),
    # ---- Ardigò, Garibaldi commemoration (the dated battle chronology in the middle is skipped) ----
    _o("it_ardigo_commemorazione_A", "Discorso di commemorazione di Garibaldi (parte I)",
       "Roberto Ardigò", 1920, "speech", _ws("it", pageid=169091), "La fede nel bene: ecco il conforto",
       "l’amore più strapotente della grande anima di Garibaldi.", strip=["\ufeff"]),
    _o("it_ardigo_garibaldi", "Giuseppe Garibaldi", "Roberto Ardigò", 1920, "speech",
       _ws("it", pageid=169090), "È morto!", "popolo tocco dalla magia di questo nome.",
       strip=["\ufeff"]),
    # ---- Cavour: subset of the fourteen speeches (the numeral-heavy ones are left out) ----
    _cav("it_cavour_congresso_parigi", "Il congresso di Parigi", 963244,
         "Signori, onde rispondere nel miglior", "difficoltà nella loro attuazione.",
         # French quotation of the Congress protocol
         sub=[(r"\s*L’articolo 4 dice che: «Tous les plénipotentiaires.*?en Belgique\.»", "")]),
    _cav("it_cavour_congiure",
         "Intorno al progetto di legge relativo alle congiure contro i sovrani esteri", 963739,
         "Signori deputati, la giunta, a cui venne", "alle nostre cure un generoso Sovrano."),
    _cav("it_cavour_corporazioni", "Intorno alla soppressione di alcune corporazioni religiose", 963095,
         "Signori, questa legge non deve avere", "di questo nobile ed illustre consesso.",
         drop=[r"^SENATORE DELLA TORRE\."]),
    _cav("it_cavour_questione_roma", "La questione di Roma", 962467,
         "Signori deputati, l’onorevole deputato", "al vero spirito del cattolicismo.»"),
    _cav("it_cavour_annessione",
         "Sul progetto di legge per l'annessione delle provincie meridionali", 964245,
         "Signori Deputati, s’io avessi nutrito", "liberamente delle proprie sorti."),
    _cav("it_cavour_nizza_savoia", "Sulla cessione di Nizza e Savoia alla Francia", 964203,
         "Signori deputati, quasi tutti gli", "di questo primo italiano Parlamento."),
    # ---- Carducci (printed text of the oration, KEEP-EDITED) ----
    _o("it_carducci_garibaldi", "Per la morte di Giuseppe Garibaldi", "Giosuè Carducci", 1907,
       "funeral oration", _ws("it", pageid=160676), "Questi vostri plausi, o signori, mi",
       "ancora alla vittoria e alla gloria.", drop=[r"^Bologna, Zanichelli"], tail=_TAIL,
       # misprints of the transcription; the last sentence of one paragraph is unreadable and cut
       sub=_DASH + [(r"il poterei Avanti", "il potere! Avanti"), (r"Generale tomi cavalcando", "Generale torni cavalcando"),
                    (r"\bs\* ", "s’"), (r"\b([sSvVlLdD])’ (?=[a-zà-ù])", r"\1’"), (r"\bco ’l\b", "col"),
                    (r"dèi genere", "del genere"), (r"\. l’eroe \(Fece", ". L’eroe fece"),
                    (r"(?<=\. )cos[ií] ", "Così "), (r"^cos[ií] ", "Così "), (r"\s*Ma vorrei che i partiti, dal monarchico.*$", "")]),
    # ---- De Sanctis: subset of the sixteen lectures (KEEP-EDITED) ----
    _ds("it_desanctis_manzoni_II", "II. L'ideale religioso degl' «Inni» - Adelchi", 749672,
        "Cerchiamo dunque di fissar bene i", "sviluppi nelle seguenti lezioni."),
    _ds("it_desanctis_manzoni_IV", "IV. Il «Cinque maggio»", 749835,
        "Dunque seguiamo il Manzoni nella", "ai Promessi Sposi, il suo capolavoro."),
    _ds("it_desanctis_manzoni_X", "X. La «Morale cattolica» e i «Promessi Sposi»", 752288,
        "Abbiam notato nel Manzoni due forze: il", "che cosa, senza saperlo, egli ha fatto."),
    _ds("it_desanctis_manzoni_XIII", "XIII. La forma dei «Promessi Sposi» - Don Abbondio", 752485,
        "Siamo giunti ormai al più alto punto", "e tutto lo sviluppo di questo carattere."),
]
