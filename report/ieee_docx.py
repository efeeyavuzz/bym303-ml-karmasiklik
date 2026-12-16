"""python-docx ile IEEE konferans (US Letter, 2 sütun) biçim yardımcıları.

Ölçüler IEEE 'conference-template-letter.docx' ile uyumludur: üst 0,75", alt 1", yanlar 0,625",
sütun 3,5" + 0,25" ara; Times New Roman; gövde 10 pt, özet 9 pt, başlık 24 pt, şekil/tablo yazısı 8 pt.
"""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

FONT = "Times New Roman"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def _set_cols(section, n, space_in=0.25):
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(space_in * 1440)))


def _run(p, text, size=10, bold=False, italic=False, small_caps=False, sup=False):
    r = p.add_run(text)
    r.font.name = FONT
    r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    r.font.size = Pt(size)
    r.bold, r.italic = bold, italic
    r.font.small_caps = small_caps
    r.font.superscript = sup
    return r


def _fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0, indent=0.0, line=1.0):
    pf = p.paragraph_format
    pf.alignment = align
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.first_line_indent = Inches(indent) if indent else None
    pf.line_spacing = line
    return p


class IEEEDoc:
    def __init__(self):
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name, st.font.size = FONT, Pt(10)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        s = self.doc.sections[0]
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.top_margin, s.bottom_margin = Inches(0.75), Inches(1.0)
        s.left_margin = s.right_margin = Inches(0.625)
        _set_cols(s, 1)
        self.h1 = 0
        self.h2 = 0
        self.fig = 0
        self.tab = 0
        self.eq = 0

    # ---- Başlık bloğu (tek sütun) ----
    def title(self, text):
        _run(_fmt(self.doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, after=6), text, 24)

    def authors(self, blocks):
        """blocks: [(ad, [satırlar...]), ...] yan yana tablo hücrelerinde."""
        t = self.doc.add_table(rows=1, cols=len(blocks))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for cell, (name, lines) in zip(t.rows[0].cells, blocks):
            p = _fmt(cell.paragraphs[0], WD_ALIGN_PARAGRAPH.CENTER)
            _run(p, name, 11)
            for ln in lines:
                _run(_fmt(cell.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER), ln, 10,
                     italic=ln.startswith("("))
        _fmt(self.doc.add_paragraph(), after=6)

    def start_two_columns(self):
        s = self.doc.add_section(WD_SECTION.CONTINUOUS)
        _set_cols(s, 2)

    # ---- Özet / anahtar kelimeler ----
    def abstract(self, label, text):
        p = _fmt(self.doc.add_paragraph(), after=4, indent=0.14)
        _run(p, label + "—", 9, bold=True, italic=True)
        _run(p, text, 9, bold=True)

    def keywords(self, label, text):
        p = _fmt(self.doc.add_paragraph(), after=6, indent=0.14)
        _run(p, label + "—", 9, bold=True, italic=True)
        _run(p, text, 9, bold=True)

    # ---- Bölümler ----
    def heading(self, text):
        self.h1 += 1
        self.h2 = 0
        p = _fmt(self.doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4)
        p.paragraph_format.keep_with_next = True
        _run(p, f"{ROMAN[self.h1 - 1]}. {text}", 10, small_caps=True)

    def subheading(self, text):
        self.h2 += 1
        p = _fmt(self.doc.add_paragraph(), WD_ALIGN_PARAGRAPH.LEFT, before=4, after=2)
        p.paragraph_format.keep_with_next = True
        _run(p, f"{chr(64 + self.h2)}. {text}", 10, italic=True)

    def para(self, text, indent=True):
        """Gövde paragrafı. **kalın** ve _italik_ işaretleri desteklenir."""
        p = _fmt(self.doc.add_paragraph(), indent=0.14 if indent else 0.0)
        self._rich(p, text, 10)
        return p

    def bullets(self, items):
        for it in items:
            p = _fmt(self.doc.add_paragraph(), indent=0.0)
            p.paragraph_format.left_indent = Inches(0.18)
            p.paragraph_format.first_line_indent = Inches(-0.12)
            self._rich(p, "• " + it, 10)

    def _rich(self, p, text, size):
        """**kalın** ve __italik__ (çift alt çizgi; tek alt çizgi P_avg gibi adlarda serbest)."""
        import re
        for tok in re.split(r"(\*\*[^*]+\*\*|__.+?__)", text):
            if not tok:
                continue
            if tok.startswith("**"):
                _run(p, tok[2:-2], size, bold=True)
            elif tok.startswith("__") and tok.endswith("__") and len(tok) > 4:
                _run(p, tok[2:-2], size, italic=True)
            else:
                _run(p, tok, size)

    def equation(self, text):
        """Ortalanmış denklem, sağda numara: (1)."""
        self.eq += 1
        p = _fmt(self.doc.add_paragraph(), WD_ALIGN_PARAGRAPH.LEFT, before=3, after=3)
        tabs = p.paragraph_format.tab_stops
        tabs.add_tab_stop(Inches(1.75), WD_TAB_ALIGNMENT.CENTER)
        tabs.add_tab_stop(Inches(3.5), WD_TAB_ALIGNMENT.RIGHT)
        _run(p, "\t" + text, 10, italic=True)
        _run(p, f"\t({self.eq})", 10)
        return self.eq

    # ---- Şekil ve tablo ----
    def figure(self, path, caption, width=3.45):
        self.fig += 1
        p = _fmt(self.doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, before=4)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Inches(width))
        c = _fmt(self.doc.add_paragraph(), before=2, after=6)
        _run(c, f"Şekil {self.fig}. ", 8)
        _run(c, caption, 8)
        return self.fig

    def table(self, title, header, rows, widths=None, size=7, note=None):
        self.tab += 1
        p = _fmt(self.doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, before=6)
        p.paragraph_format.keep_with_next = True
        _run(p, f"TABLO {ROMAN[self.tab - 1]}", 8, small_caps=True)
        p2 = _fmt(self.doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER, after=2)
        p2.paragraph_format.keep_with_next = True
        _run(p2, title, 8, small_caps=True)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, row in enumerate([header] + rows):
            for j, val in enumerate(row):
                cell = t.rows[i].cells[j]
                cp = _fmt(cell.paragraphs[0],
                          WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
                _run(cp, str(val), size, bold=(i == 0))
                if widths:
                    cell.width = Inches(widths[j])
            # Grup satırı (yalnızca ilk hücre dolu): tüm sütunlara yayılır, kalın yazılır.
            if i > 0 and len(row) > 1 and all(str(x) == "" for x in row[1:]):
                merged = t.rows[i].cells[0].merge(t.rows[i].cells[-1])
                for extra in merged.paragraphs[1:]:
                    extra._element.getparent().remove(extra._element)
                for r in merged.paragraphs[0].runs:
                    r.bold = True
        if note:
            n = _fmt(self.doc.add_paragraph(), before=1, after=6)
            _run(n, note, 7, italic=True)
        else:
            _fmt(self.doc.add_paragraph(), after=4)
        return self.tab

    def references(self, refs):
        for i, r in enumerate(refs, 1):
            p = _fmt(self.doc.add_paragraph(), WD_ALIGN_PARAGRAPH.JUSTIFY)
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            _run(p, f"[{i}] ", 8)
            self._rich(p, r, 8)

    def save(self, path):
        self.doc.save(str(path))
