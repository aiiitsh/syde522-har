# Minimal IEEE-conference-style document helpers (python-docx), 2 columns, US letter, Times 10 pt.
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
J, C, L = WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT

class Paper:
    def __init__(self):
        self.d = Document()
        st = self.d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        pf = st.paragraph_format; pf.space_after = Pt(0); pf.space_before = Pt(0); pf.line_spacing = 1.0
        self._setup(self.d.sections[0], 1)
    def _setup(self, sec, cols):
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
        sec.top_margin, sec.bottom_margin = Inches(0.75), Inches(1.0)
        sec.left_margin = sec.right_margin = Inches(0.625)
        sp = sec._sectPr
        for c in sp.findall(qn("w:cols")): sp.remove(c)
        c = OxmlElement("w:cols"); c.set(qn("w:num"), str(cols)); c.set(qn("w:space"), "360"); sp.append(c)
    def columns(self, n):
        self._setup(self.d.add_section(WD_SECTION.CONTINUOUS), n)
    def page_break(self, cols=2):
        self._setup(self.d.add_section(WD_SECTION.NEW_PAGE), cols)
    def runs(self, p, text, size=10, bold=False, italic=False):
        # **bold** and *italic* inline markup
        import re
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not part: continue
            b, i, t = bold, italic, part
            if part.startswith("**"): b, t = True, part[2:-2]
            elif part.startswith("*"): i, t = True, part[1:-1]
            r = p.add_run(t); r.font.size = Pt(size); r.bold = b; r.italic = i; r.font.name = "Times New Roman"
        return p
    def para(self, text="", size=10, align=J, indent=True, before=0, after=0, bold=False, italic=False, keep=False):
        p = self.d.add_paragraph(); p.alignment = align
        p.paragraph_format.first_line_indent = Inches(0.14) if indent else None
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
        if keep: p.paragraph_format.keep_with_next = True
        if text: self.runs(p, text, size, bold, italic)
        return p
    def heading(self, t):
        p = self.para("", align=C, indent=False, before=8, after=4, keep=True)
        r = p.add_run(t); r.font.size = Pt(10); r.font.small_caps = True; r.font.name = "Times New Roman"
    def sub(self, t):
        p = self.para("", align=L, indent=False, before=4, after=2, keep=True)
        r = p.add_run(t); r.italic = True; r.font.size = Pt(10); r.font.name = "Times New Roman"
    def figure(self, png, width_in, caption):
        p = self.para("", align=C, indent=False, before=4, after=2, keep=True)
        p.add_run().add_picture(png, width=Inches(width_in))
        self.para(caption, size=8, align=J, indent=False, after=6)
    def table(self, rows, widths, caption, size=8, header=True):
        cap = self.para("", align=C, indent=False, before=6, after=2, keep=True)
        r = cap.add_run(caption.split("|")[0]); r.font.size = Pt(8); r.font.small_caps = True
        if "|" in caption:
            c2 = self.para("", align=C, indent=False, after=3, keep=True); r = c2.add_run(caption.split("|")[1]); r.font.size = Pt(8); r.font.small_caps = True
        t = self.d.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.autofit = False
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j); cell.width = widths[j]
                p = cell.paragraphs[0]; p.paragraph_format.first_line_indent = None
                rr = p.add_run(str(val)); rr.font.size = Pt(size); rr.bold = header and i == 0; rr.font.name = "Times New Roman"
        for j, w in enumerate(widths): t.columns[j].width = w
        for j, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))): gc.set(qn("w:w"), str(int(widths[j].inches * 1440)))
        self.para("", after=4)
    def save(self, path): self.d.save(path)
