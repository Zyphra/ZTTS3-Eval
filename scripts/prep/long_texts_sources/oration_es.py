"""Spanish oration registry: speeches, parliamentary debates, lectures, academy addresses."""
from scripts.prep.long_texts_sources.common import entry as _e, ws as _ws, gb as _gb, az as _az

# Stage directions and parliamentary interjections printed in the minutes.
_STAGE = (r"\s*\((?:(?:El|La) (?:señor|Sr\.|señora)[^()]*|Un señor[^()]*|Varios[^()]*"
          r"|Muchos[^()]*|Aprobación\.?|Aplausos\.?|Risas\.?|Rumores\.?|Fuertes protestas\.?"
          r"|Denegaciones[^()]*|Movimiento[^()]*|En este momento[^()]*|A continuación[^()]*"
          r"|Señalando[^()]*|No, no\.?|Sí, sí\.?)\)")
_APL = (r"\((?:[^()]*?)(?:aplauso|Aplauso|murmullo|Murmullo|rumor|Rumor|risas|Risas|Sensaci"
        r"|sensaci|Voces|voces|Interrupci|Ovaci|ovaci|Muy bien|Momentos de|Hilaridad"
        r"|Bien, bien)[^()]*\)|\(El Sr\.[^()]*(?:\([^()]*\))?[^()]*\)"
        r"|\[(?:Muy bien|Aplausos?)[^\]]*\]")
# Cyrillic look-alikes that crept into the Wikisource transcriptions.
_CYR = [(r"(?<=europea)\u0430", "")] + [
    (c, r) for c, r in zip("аеорсухіг", "aeopcyxir")] + [("п", "n"), ("в", "s"), ("б", "ó")]


# Abbreviations that the sentence splitter (utils/longform_harness) would cut after, and
# OCR slips; expanded or repaired so that no window can end inside "art. 17" or "Sres.".
_FIX = [(r"(?:^|(?<=[.!?»”\"] ))Sres\.", "Señores"), (r"\bSres\.", "señores"),
        (r"\bart\.(?= [\dIVXL])", "artículo"), (r"\bArt\.(?= [\dIVXL])", "Artículo"),
        (r"\bpágs\.(?= \d)", "páginas"), (r"\bpág\.(?= \d)", "página"),
        (r"\bnúm\.(?= \d)", "número"), (r"\bcap\.(?= [\dIVXL])", "capítulo"),
        (r"\.\.\. (?=[a-záéíóúñü])", ", "),
        (r" ([,;:])(?= )", r"\1"),
        (r"(?<=[a-záéíóúñ])\d{1,2}(?=[.,;:?!)»” ]|$)", ""),  # footnote call numbers
        (r"\bSr \.", "Sr."), (r"\bSS\. SS\.", "Sus Señorías"), (r"\bS\.S\.", "S. S."),
        (r"\bVd\.", "usted"), (r"\bEmmo\.", "Eminentísimo"), (r"\bi([OA]h!)", r"¡\1")]


def _parl(name_re):
    """(strip, drop) for Diario de Sesiones pages: keep one speaker, drop the others."""
    drop = [r"^(?:El|La) Sr ?\.? (?!(?:%s)\b)[A-ZÁÉÍÓÚÑ ]{3,}(?:\([^)]*\))?\s?:" % name_re,
            r"^(?:El|La) Sr ?\.? (?:Ministro|Presidente|Vicepresidente|Secretario)\b[^:]{0,60}:",
            r"^\(\.\.\.\)", r"^El Sr\.[^:]{0,40}(?:continúa|sigue) en el uso",
            r"^Continuando la discusi", r"^Sigue la discusi"]
    strip = [r"^(?:El|La) Sr ?\.? (?:%s)\b[^:]{0,40}:\s*" % name_re, _APL]
    return strip, drop


def _o(doc_id, title, author, died, genre, fetch, start=None, end=None, strip=(), drop=(),
       sub=()):
    return _e("oration", "es", doc_id, title, author, died, genre, fetch, start, end,
              strip=[*strip, _STAGE], drop=drop, sub=[*_CYR, *_FIX, *sub])


SOURCES = []
_S, _D = _parl("SALMERON|SALMERÓN|Salmeron|Salmerón")
SOURCES += [
    _o("es_donoso_dictadura", "Discurso sobre la dictadura", "Juan Donoso Cortés", 1853,
       "parliamentary speech", _ws("es", pageid=49215), "Señores:", "votaremos lo mas saludable.",
       strip=[r"^El Sr\. marques de VALDEGAMAS : ",
              r"\((?:Muchas voces|Varios señores|dirigiéndose)[^()]*\)"],
       drop=[r"^El Sr\. SECRETARIO"],
       sub=[(r"por la» márgenes", "por las márgenes"), (r"^SEÑORES:", "Señores:")]),
    _o("es_donoso_biblia", "Discurso de recepción en la Academia Española (1848)",
       "Juan Donoso Cortés", 1853, "academy address", _ws("es", pageid=18770),
       "Llamado por vuestra elección", "y a los que, como yo, la necesitan."),
    _o("es_salmeron_internacional_1", "Defensa de la Internacional (1ª parte, 26-10-1871)",
       "Nicolás Salmerón", 1908, "parliamentary speech", _ws("es", pageid=419959),
       strip=_S, drop=[*_D, r"^Eran las cinco y media\.$"]),
]
_S, _D = _parl("PI Y MARGALL|PÍ Y MARGALL|Pi y Margall")
SOURCES += [
    _o("es_pi_cortes_1871b", "Discurso sobre la AIT (2-11-1871)",
       "Francisco Pi y Margall", 1901, "parliamentary speech", _ws("es", pageid=17141),
       strip=_S, drop=_D, sub=[("[«»]", "")]),
    _o("es_pi_aniversario", "Discurso conmemorando el 18 aniversario de la República",
       "Francisco Pi y Margall", 1901, "speech", _ws("es", pageid=25325)),
]
_S, _D = _parl("CASTELAR|Castelar")
SOURCES += [
    _o("es_castelar_cultos", "Defensa de la libertad de cultos (12-4-1869)",
       "Emilio Castelar", 1899, "parliamentary speech", _ws("es", pageid=414212),
       strip=_S, drop=_D, sub=[("[«»]", "")]),  # quotations run across sentences: unquote
    _o("es_azana_paz", "Discurso «Paz, Piedad y Perdón»", "Manuel Azaña", 1940, "speech",
       _ws("es", pageid=419138), None, "Paz, Piedad y Perdón."),
    _o("es_azana_art26", "Política religiosa: el artículo 26 (13-10-1931)", "Manuel Azaña",
       1940, "parliamentary speech", _ws("es", pageid=401909),
       "Señores Diputados, se me permitirá", None,
       strip=[r"^El Sr\. Ministro de la GUERRA:\s*", _APL],
       drop=[r"^El Sr\. (?:PRESIDENTE|Ministro de la GUERRA \(Azaña\))"]),
    _o("es_bolivar_angostura", "Discurso de Angostura", "Simón Bolívar", 1830, "speech",
       _ws("es", pageid=2656), None, "yo he terminado las mías.",
       sub=[(r"\. \. \.\?", "...?"), (r"^Señor\. ¡dichoso", "¡Señor! ¡Dichoso")]),
    _o("es_goma_hispanidad", "Apología de la Hispanidad (Buenos Aires, 1934)",
       "Isidro Gomá y Tomás", 1940, "speech", _ws("es", pageid=332954),
       "Nunca, en funciones de orador", "destinos de nuestra raza.", strip=[_APL],
       # a two-sentence quotation: unquote it so no window starts inside it
       sub=[("«(Acaso jamás llevó)", r"\1"), (r"no se lavará nunca\.»", "no se lavará nunca.")]),
]
for _k, _t, _pid, _g, _s in [
        ("ateneo", "Conferencia en el Ateneo de Lima (1886)", 25407, "lecture",
         "Si los hombres de genio"),
        ("esclavas", "Las esclavas de la Iglesia (1904)", 25029, "lecture", "Agradezco a los miembros"),
        ("partidos", "Los partidos y la Unión Nacional (1898)", 24259, "lecture",
         "Cumpliendo con el mandato")]:
    SOURCES.append(_o("es_gprada_" + _k, _t, "Manuel González Prada", 1918, _g,
                      _ws("es", pageid=_pid), _s, None,
                      strip=[_APL, r"\s\(\d{1,3}\)"] + ([r"\s*\(1[0-9]{3}\)"] if _k == "ateneo" else []),
                      sub=[(r"(?<=\. )\)(?=Dónde)", "¿"), (r"\)(?=Cáceres anuló)", "¿"),
                           (r"Y \(ni una sola voz protesta!", "Y ¡ni una sola voz protesta!")]
                      if _k == "partidos" else
                      [(r"d'ltalia", "d'Italia")] if _k == "esclavas" else []))
SOURCES += [
    _o("es_lorca_duende", "Teoría y juego del duende", "Federico García Lorca", 1936, "lecture",
       _ws("es", pageid=7741)),
    _o("es_bello_universidad", "Discurso en la inauguración de la Universidad de Chile (1843)",
       "Andrés Bello", 1865, "speech", _ws("es", pageid=3432),
       sub=[(r"represen ten", "representen"), (r"¿cui bono\? y que", "«cui bono» y que")]),
    _o("es_lastarria_sociedad", "Discurso de incorporación a una Sociedad de Literatura (1842)",
       "José Victorino Lastarria", 1888, "speech", _ws("es", pageid=5997),
       "Al presentarme por primera vez", sub=[("” \\.", "”.")]),
    _o("es_rivas_academia",
       "Discurso de recepción en la Real Academia de la Historia (1853)",
       "Ángel de Saavedra, duque de Rivas", 1865, "academy address", _ws("es", pageid=6686)),
    _o("es_murguia_galicia", "Galicia regionalista (Certamen de Pontevedra, 1886)",
       "Manuel Murguía", 1923, "speech", _ws("es", pageid=223840),
       sub=[(r"comunista;\.", "comunista;"), (r"llevan\. sus", "llevan sus")]),
    _o("es_seco_regionalismo", "El Regionalismo (Cámara de Comercio)",
       "Francisco Seco de Lucena", 1904, "lecture", _ws("es", pageid=74882),
       "Señores: El recuerdo con que", None, drop=[r"^He dicho\.?$", r"^.{1,40}$"]),
    _o("es_decoud_paraguay", "La literatura en el Paraguay (Ateneo Paraguayo, 1889)",
       "José Segundo Decoud", 1909, "lecture", _ws("es", pageid=365272),
       drop=[r"^He dicho\.?$"],
       sub=[(r"aque\. lla", "aquella"), (r"grandes\. naciones", "grandes naciones")]),
    _o("es_lugones_leonardo", "Elogio de Leonardo", "Leopoldo Lugones", 1938, "lecture",
       _ws("es", page="Elogio de Leonardo"), "Saludemos en nombre de Leonardo"),
    _o("es_rfm_transicion", "Disertación 5-11-1910", "Ricardo Flores Magón", 1922, "lecture",
       _ws("es", page="Discurso pronunciado por RFM el 5 de noviembre de 1910"),
       None, "la felicidad de los pueblos."),
    _o("es_gutierrez_saber", "Fisonomía del saber español (Salón Literario, 1837)",
       "Juan María Gutiérrez", 1878, "speech",
       _ws("es", page="Fisonomía del saber español cual deba ser entre nosotros")),
]
