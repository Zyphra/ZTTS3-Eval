"""Japanese oration sources: spoken lectures and speeches from Aozora Bunko (public domain).

Selection: lectures and addresses delivered aloud (verdicts KEEP / KEEP-EDITED), modern
orthography (no 旧字体 / 歴史的仮名遣い authors: Naito, Orikuchi, Fukuzawa are excluded).
Natsume Soseki and Okuma Shigenobu are trimmed to six documents each so that no author
exceeds ~35% of the candidate pool; Soseki's 文芸の哲学的基礎 (author-revised paper),
道楽と職業 and 教育と文芸 (reporter's account), and Okuma's shorter speeches are left out.
Iha, Nitobe 人格を認知せざる国民 and Okuma 総理退任の辞 are left out (numeral- and
citation-dense).
"""
from scripts.prep.long_texts_sources.common import entry as _e, ws as _ws, gb as _gb, az as _az  # noqa: F401

#: Stage directions, editorial asides, page references (shared by every entry).
_STAGE = [
    r"（[^（）]*(?:拍手|喝采|笑|ノウノウ|ヒヤヒヤ|呼ぶ者|手真似|本を手|本を指|文責)[^（）]*）",
    r"（[A-Za-z“][^（）]*）",
    r"（[^（）]*(?:参照|見よ|頁の|頁\）)[^（）]*）",
    r"（[^（）]*頁）",
]
#: Soseki's lecture enumerators （一） （二） / （い） （ろ）.
_ENUM = [r"（[一二三四五六七八九十]+）\s*", r"（[いろはにほへと]）\s*"]
_GAIJI = ["※"]
#: Paragraphs of 30 or more Latin letters (quoted English verse, glossaries).
_LATIN = r"(?:[A-Za-z][^A-Za-z]*){30}"
#: A parenthesis holding whole sentences is unwrapped: the sentence splitter would end
#: a unit on the 。 inside it and start the next one with the dangling ）.
_UNWRAP = [(r"（([^（）]*。)）", r"\1")]
_OKUMA_STRIP = _STAGE + [r"（[^（）]*(?:拍手|喝采)[^（）]*）", r"〔[^〕]*〕"]


def _okuma(slug, title, file):
    return _e("oration", "ja", f"ja_okuma_{slug}", title, "大隈重信", 1922, "speech",
              _az("001879", file), strip=_OKUMA_STRIP, sub=_UNWRAP)


SOURCES = [
    # ---- 夏目漱石 Natsume Soseki (1916): lectures ----
    _e("oration", "ja", "ja_soseki_02", "私の個人主義", "夏目漱石", 1916, "lecture",
       _az("000148", "772_ruby_33099.zip"), strip=_STAGE + _ENUM, sub=_UNWRAP),
    _e("oration", "ja", "ja_soseki_03", "現代日本の開化", "夏目漱石", 1916, "lecture",
       _az("000148", "759_ruby_3240.zip"), strip=_STAGE + _ENUM, sub=_UNWRAP),
    _e("oration", "ja", "ja_soseki_04", "模倣と独立", "夏目漱石", 1916, "lecture",
       _az("000148", "1747_ruby_5349.zip"), strip=_STAGE + _ENUM, drop=_GAIJI, sub=_UNWRAP),
    _e("oration", "ja", "ja_soseki_sousaka", "創作家の態度", "夏目漱石", 1916, "lecture",
       _az("000148", "1102_ruby_4488.zip"), strip=_STAGE + _ENUM,
       drop=_GAIJI + [r"Ａ′|x2＋y2", _LATIN], sub=_UNWRAP),
    _e("oration", "ja", "ja_soseki_nakami", "中味と形式", "夏目漱石", 1916, "lecture",
       _az("000148", "788_ruby_2857.zip"), strip=_STAGE + _ENUM, sub=_UNWRAP),
    _e("oration", "ja", "ja_soseki_dotoku", "文芸と道徳", "夏目漱石", 1916, "lecture",
       _az("000148", "756_ruby_2948.zip"), strip=_STAGE + _ENUM, drop=_GAIJI, sub=_UNWRAP),
    # ---- 大隈重信 Okuma Shigenobu (1922): speeches ----
    _okuma("gakumon", "学問の独立と東京専門学校の創立", "57902_ruby_65950.zip"),
    _okuma("bunmei", "吾人の文明運動", "58116_ruby_64912.zip"),
    _okuma("shigyo2", "始業式に臨みて", "58118_ruby_64288.zip"),
    _okuma("toa", "東亜の平和を論ず", "57987_ruby_67695.zip"),
    _okuma("heiwa", "平和事業の将来", "57988_ruby_66485.zip"),
    _okuma("fukuzawa", "明治文明史上に於ける福沢翁", "57989_ruby_63792.zip"),
    # ---- 石原莞爾 Ishiwara Kanji (1949): 1940 lecture, stenographic record ----
    _e("oration", "ja", "ja_ishiwara_saishu", "最終戦争論", "石原莞爾", 1949, "lecture",
       _az("000230", "1154_ruby_3529.zip"), start="戦争は武力をも直接使用して",
       end="確信するものであります。",
       strip=_STAGE + [r"（[^（）]*(?:図|表)[^（）]*）"], drop=_GAIJI, sub=_UNWRAP),
    # ---- 内村鑑三 Uchimura Kanzo (1930) ----
    _e("oration", "ja", "ja_uchimura_isan", "後世への最大遺物", "内村鑑三", 1930, "lecture",
       _az("000034", "519_ruby_2965.zip"), start="時は夏でございますし、処は山の絶頂でございます。",
       strip=_STAGE + [r"（[^（）]*(?:“|天路|書函|天才)[^（）]*）"], sub=_UNWRAP),
    _e("oration", "ja", "ja_uchimura_denmark", "デンマルク国の話", "内村鑑三", 1930, "lecture",
       _az("000034", "233_ruby_2990.zip"), start="今日は少しこの世のことについて",
       strip=_STAGE + [r"（[^（）]*[章節][^（）]*）", r"（(?:力)）"], sub=_UNWRAP),
    # ---- 新渡戸稲造 Nitobe Inazo (1933) ----
    _e("oration", "ja", "ja_nitobe_kyoikuka", "教育家の教育", "新渡戸稲造", 1933, "speech",
       _az("000718", "50895_ruby_40240.zip"), strip=_STAGE, sub=_UNWRAP),
    _e("oration", "ja", "ja_nitobe_yuugi", "イエスキリストの友誼", "新渡戸稲造", 1933, "speech",
       _az("000718", "50746_ruby_39523.zip"),
       strip=_STAGE + [r"（七月十七日講演）", r"〔[^〕]*〕",
                       r"\s*[A-Za-z][A-Za-z\-]*(?:[ ,]+[A-Za-z][A-Za-z\-]*)*"],
       drop=[r"^今より後われ爾曹を僕と称ず"], sub=_UNWRAP),
    _e("oration", "ja", "ja_nitobe_jinkaku", "人格の養成", "新渡戸稲造", 1933, "speech",
       _az("000718", "50727_ruby_38730.zip"), strip=_STAGE,
       sub=_UNWRAP + [(r"(?<=[ぁ-んー一-龥])ッ", "っ")]),
    # ---- 有島武郎 Arishima Takeo (1923): 1922 address to tenant farmers ----
    _e("oration", "ja", "ja_arishima_kosakunin", "小作人への告別", "有島武郎", 1923, "speech",
       _az("000025", "213_ruby_20456.zip"), start="農繁の時節にわざわざ", strip=_STAGE,
       sub=_UNWRAP),
]
