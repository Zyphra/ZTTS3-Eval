"""Pure functions of `scripts/prep/acquire_long_texts.py`, on inline fixtures (no network).

These are the parts that fail silently: a stray `<br />` end tag closing a
paragraph early drops most of a Wikisource page, a footnote body or heading
leaking into a window becomes spoken text, and a shared fetch whose second
document starts matching inside the first duplicates a speech.
"""
import io
import unittest
import zipfile

from scripts.prep.acquire_long_texts import (clean_paragraphs, paragraphs_aozora,
                                        paragraphs_gutenberg,
                                        paragraphs_wikisource_html, select_span)


def _src(kind="gutenberg", lang="en", **kw):
    return {"fetch": {"kind": kind}, "lang": lang, "drop": [], "strip": [], **kw}


class GutenbergTests(unittest.TestCase):
    def test_body_is_joined_and_cleaned(self):
        text = ("Title page\r\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n\r\n"
                "CHAPTER ONE.\r\n\r\n"
                "The _quick_ fox[12] jumped\r\nover the lazy dog.\r\n\r\n"
                "[12] Note.\r\n\r\n"
                "*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\nlicense\r\n")
        paras = paragraphs_gutenberg(text.encode("utf-8-sig"), "en")
        self.assertEqual(clean_paragraphs(paras, _src()),
                         ["The quick fox jumped over the lazy dog."])


class AozoraTests(unittest.TestCase):
    def test_header_ruby_annotations_and_footer_are_removed(self):
        text = ("題名\r\n作者\r\n\r\n" + "-" * 30 + "\r\n【記号について】\r\n"
                + "-" * 30 + "\r\n［＃３字下げ］見出し\r\n"
                "　｜漢字《かんじ》を読む。\r\n二行目です。\r\n\r\n"
                "底本：「全集」\r\n")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("work.txt", text.encode("cp932"))
        paras = [p for p in paragraphs_aozora(buf.getvalue()) if p]
        self.assertEqual(paras, ["見出し", "漢字を読む。", "二行目です。"])


class WikisourceTests(unittest.TestCase):
    def test_br_does_not_close_the_paragraph_and_noise_is_skipped(self):
        html = ('<p>Text<sup class="reference">[1]</sup> more<br />line</p>'
                '<div class="licenseContainer"><p>License.</p></div>'
                "<table><tr><td><p>Cell.</p></td></tr></table><p>Second.</p>")
        self.assertEqual(paragraphs_wikisource_html(html), ["Text more line", "Second."])


class SelectSpanTests(unittest.TestCase):
    PARAS = ["A start.", "A end.", "B start.", "B end."]

    def test_second_entry_of_a_shared_fetch_searches_after_the_first(self):
        lo, hi = select_span(self.PARAS, None, "A end.", 0)
        self.assertEqual((lo, hi), (0, 1))
        self.assertEqual(select_span(self.PARAS, "B", "end.", hi + 1), (2, 3))

    def test_missing_start_is_an_error_not_a_silent_empty_doc(self):
        with self.assertRaises(SystemExit):
            select_span(self.PARAS, "C start", None, 0)
        with self.assertRaises(SystemExit):
            select_span(self.PARAS, "B", "nowhere.", 0)


class CleaningTests(unittest.TestCase):
    def test_strip_then_sub_then_drop_apply_per_paragraph(self):
        src = _src(lang="it", drop=[r"^NOTA"], strip=[r"\(applausi\)"],
                   sub=[[r"\bperchè\b", "perché"], [r"\ba'\s?", "ai "]])
        paras = ["NOTA dell'editore.", "Parlo a' signori (applausi) perchè sì.", "Titolo"]
        self.assertEqual(clean_paragraphs(paras, src), ["Parlo ai signori perché sì."])

    def test_a_paragraph_without_sentence_final_mark_is_dropped(self):
        self.assertEqual(clean_paragraphs(["Capitolo secondo", "Fine."], _src()), ["Fine."])

    def test_english_capitals_are_lowercased_after_headings_are_dropped(self):
        paras = ["LECTURE III.", "WHEN Henry VIII spoke, it DREW crowds. “NO,” I’M sure; IT IS GOOD."]
        self.assertEqual(clean_paragraphs(paras, _src()),
                         ["When Henry VIII spoke, it drew crowds. “No,” I’m sure; it is good."])
        self.assertEqual(clean_paragraphs(["Il DUCE parlò."], _src(lang="it")), ["Il DUCE parlò."])


if __name__ == "__main__":
    unittest.main()
