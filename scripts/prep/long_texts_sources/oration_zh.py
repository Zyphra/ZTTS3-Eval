"""zh oration registry: lectures and speeches delivered aloud (Sun Yat-sen, Lu Xun,
Liang Qichao, Cai Yuanpei, Chen Duxiu, Li Dazhao, Jiang Kanghu), vernacular register.

Verdicts: KEEP = author's own text of a delivered address; KEEP-EDITED = recorded by a
note-taker or revised for print, still delivered aloud. `strip`/`sub`/`drop` act on the
fetched (mostly Traditional-character) text; the acquirer converts to Simplified last."""
from scripts.prep.long_texts_sources.common import entry as _e, ws as _ws

# Latin glosses in parentheses: （Self Determination of Peoples）
LATIN = r"[（(][A-Za-z][A-Za-z0-9 .,;:'’\-&．]*[）)]"
# Sun Yat-sen editions: numbered footnote 1[...], inline editors' notes [按：...],
# footnote digits, '##' markup, <> / 〔〕 editorial insertions (brackets only; content kept)
SUN = [r"[０-９]+\s*\[[^\]]*\]", r"\[按：[^\]]*\]", LATIN, r"[０-９]+", r"#+", r"[〔〕<>\[\]]"]
SUN_DROP = [r"^[*＊]"]            # editor's note on the series
LUXUN = [r"〔\d+〕", LATIN]       # footnote call-outs 〔1〕
# Latin words spoken inside the sentence, put into Chinese (no wording otherwise changed)
LATIN_SUB = [
    (r"一名Ein Puppenheim，", ""), (r"Puppe", "這個字"), (r"Die Frau vom Meer，", ""),
    (r"note－book", "筆記本"), (r"Ahasvar的", "一個猶太人的"), (r"Ahasvar不准他", "那猶太人不准他"),
    (r"Ahasvar從此", "那猶太人從此"), (r"Alps山", "阿爾卑斯山"),
    (r"God", "神"), (r"(?<![A-Za-z])Yes(?![A-Za-z])", "是"), (r"(?<![A-Za-z])No(?![A-Za-z])", "不"),
    (r"Renaissance，", "“再生”，"), (r"或者簡直不會寫，或者說道：Chang。", "或者簡直不會寫。"),
    (r"Erotic（色情的）", "色情的"), (r"Salon", "沙龍"),
]

# A full stop inside a quotation (followed by more quoted text) becomes a comma, so that a
# window never opens or ends in the middle of a quotation ("……。"…" / "“……。).
QUOTE_STOP = (r"。(?=[^“”「」]+[”」])", "，")
DASHES = (r"--", "——")           # Wikisource markup for a dash

SOURCES = []
_SANMIN = ([f"三民主義/民族主義第{n}講" for n in "一二三四五六"]
           + [f"三民主義/民權主義第{n}講" for n in "一二三四五六"]
           + [f"三民主義/民生主義第{n}講" for n in "一二三四"])
# 7 of the 16 lectures (balance: Sun may not dominate the candidate pool); 16 is left out
# (Cantonese 系 and written-style supplement), 12 ends on a note to readers.
_SANMIN_KEPT = (2, 4, 6, 7, 9, 13, 15)
for _i, _t in enumerate(_SANMIN, 1):
    if _i in _SANMIN_KEPT:
        SOURCES.append(_e("oration", "zh", f"zh_sanmin_{_i:02d}", _t, "孫中山 Sun Yat-sen", 1925,
                          "lecture", _ws("zh", page=_t), strip=SUN, drop=SUN_DROP, sub=[DASHES, QUOTE_STOP]))

_SUN_SPEECH = dict(strip=[r"〔[^〕]*〕", r"\[[^\]]*\]", r"（杭州[^）]*）"] + SUN[2:],
                   drop=[r"^[*＊]|^[１-９0-9]+按"])
for _id, _t, _page in [
        ("zh_sun_shenhu", "在神戶歡迎會的演說", "在神戶歡迎會的演說"),
        ("zh_sun_jizhe", "在上海新聞記者招待會的演說", "在上海新聞記者招待會的演說"),
        ("zh_sun_diyibu", "改造中國之第一步", "改造中國之第一步")]:
    SOURCES.append(_e("oration", "zh", _id, _t, "孫中山 Sun Yat-sen", 1925, "speech",
                      _ws("zh", page=_page), sub=[DASHES, QUOTE_STOP], **_SUN_SPEECH))

_LX = "魯迅 Lu Xun"
for _id, _t, _page, _kw in [
        ("zh_luxun_nala", "娜拉走後怎樣", "娜拉走後怎樣", {}),
        ("zh_luxun_geming", "革命時代的文學", "革命時代的文學", {}),
        ("zh_luxun_tiancai", "未有天才之前", "未有天才之前", {}),
        ("zh_luxun_weijin", "魏晉風度及文章與藥及酒之關係", "魏晋风度及文章与药及酒之关系",
         {"end": "现在这个题目总算是讲完了。"}),
        ("zh_luxun_dushu", "讀書雜談", "讀書雜談", {}),
        ("zh_luxun_zhengzhi", "文藝與政治的歧途", "文藝与政治的歧途",
         {"extra": [r"一作[「“][^」”]*[」”]"]}),
        ("zh_luxun_zhishi", "關於知識階級", "关于知识阶级", {}),
        ("zh_luxun_wusheng", "無聲的中國", "無聲的中國", {}),
        ("zh_luxun_laodiaozi", "老調子已經唱完", "老調子已經唱完", {}),
        ("zh_luxun_xinwenxue", "現今的新文學的概觀", "現今的新文學的概觀", {}),
        ("zh_luxun_shanghai", "上海文藝之一瞥", "上海文藝之一瞥",
         {"end": "今天就這樣爲止罷。", "extra": [r"\+"]}),
        ("zh_luxun_zuolian", "對於左翼作家聯盟的意見", "對於左翼作家聯盟的意見", {}),
        ("zh_luxun_jinchun", "今春的兩種感想", "今春的两种感想", {})]:
    SOURCES.append(_e("oration", "zh", _id, _t, _LX, 1936, "lecture", _ws("zh", page=_page),
                      end=_kw.get("end"), strip=LUXUN[:1] + _kw.get("extra", []) + LUXUN[1:],
                      sub=LATIN_SUB + [QUOTE_STOP], drop=[r"^〔\d+〕"]))

_LQ = "梁啟超 Liang Qichao"
for _id, _t, _page, _kw in [
        ("zh_liang_weixue", "為學與做人", "為學與做人", {}),
        ("zh_liang_jingye", "敬業與樂業", "敬業與樂業", {}),
        ("zh_liang_kexue", "科學精神與東西文化", "科學精神与東西文化", {}),
        ("zh_liang_wenhuashi", "研究文化史的幾個重要問題", "研究文化史的幾個重要問題",
         {"start": "我現在回看這篇舊著", "end": "盡夠成立哩。",
          "extra": [r"（原著[^）]*）", r"（看《[^》]*》）"]})]:
    SOURCES.append(_e("oration", "zh", _id, _t, _LQ, 1929, "lecture", _ws("zh", page=_page),
                      start=_kw.get("start"), end=_kw.get("end"),
                      strip=[LATIN] + _kw.get("extra", []), sub=[QUOTE_STOP]))

# "第一是黑暗的強權論消滅，光明的互助論發展 從陸謨克…": section heading merged into the paragraph
_CAI_HEADING = (r"^(第[一二三四五六]是[^ 。]{3,60}) (?=\S)", r"\1。")
for _id, _t, _page, _sub in [
        ("zh_cai_heian", "黑暗與光明的消長", "黑暗與光明的消長", [_CAI_HEADING]),
        ("zh_cai_guowen", "國文之將來", "國文之將來——在北京女子高等師範學校演說詞", []),
        ("zh_cai_wenhua", "何謂文化", "何謂文化", [])]:
    SOURCES.append(_e("oration", "zh", _id, _t, "蔡元培 Cai Yuanpei", 1940, "speech",
                      _ws("zh", page=_page), strip=[LATIN, r"[〈〉]"], sub=_sub + [QUOTE_STOP]))

_CD = "陳獨秀 Chen Duxiu"
for _id, _t, _page in [
        ("zh_chen_mobilize", "怎樣才能夠發動民眾", "怎樣才能夠發動民眾——十一月在武大講演"),
        ("zh_chen_victory", "我們要得到怎樣的勝利及怎樣得到勝利",
         "我們要得到怎樣的勝利及怎樣得到勝利——十月十五日在漢口青年會講演"),
        ("zh_chen_kangri", "抗日戰爭之意義", "抗日戰爭之意義——十月六日在武昌華中大學講演"),
        ("zh_chen_capitalism", "資本主義在中國", "資本主義在中國——在重慶民生公司講演")]:
    SOURCES.append(_e("oration", "zh", _id, _t, _CD, 1942, "lecture", _ws("zh", page=_page),
                      sub=[(r"（，）", "，"), (r"^(第[一二三四五六七八九十])[ 　]", r"\1，"), QUOTE_STOP]))

SOURCES.append(_e("oration", "zh", "zh_li_lenin", "在列寧逝世二周年紀念大會上的演講",
                  "李大釗 Li Dazhao", 1927, "speech",
                  _ws("zh", page="在列宁逝世二周年纪念大会上的演讲"), strip=[r"【[^】]*】", LATIN],
                  sub=[QUOTE_STOP]))
SOURCES.append(_e("oration", "zh", "zh_li_shumin", "庶民的勝利", "李大釗 Li Dazhao", 1927,
                  "speech", _ws("zh", page="庶民的勝利"), strip=[LATIN], sub=[QUOTE_STOP]))
SOURCES.append(_e("oration", "zh", "zh_jiang_huaiyou", "在北京懷幼學校演說詞",
                  "江亢虎 Jiang Kanghu", 1954, "speech", _ws("zh", page="在北京懷幼學校演說詞"),
                  strip=[LATIN], drop=[r"Template:"], sub=[QUOTE_STOP]))
