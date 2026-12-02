"""Convert report_ppt/index.html (from build_ppt_report.py) into a Word file.
Usage: python -I src/build_ppt_docx.py report_ppt/index.html report_ppt/report.docx"""
import os, sys, re
from bs4 import BeautifulSoup, NavigableString
from docx import Document
from docx.shared import Pt, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SRC, OUT = sys.argv[1:3]
BASE = os.path.dirname(os.path.abspath(SRC))
soup = BeautifulSoup(open(SRC, encoding="utf-8").read(), "html.parser")

BODY_KO, BODY_EN, MONO = "맑은 고딕", "Calibri", "Consolas"
ACCENT = RGBColor(0x8A, 0x15, 0x38)
GREY = RGBColor(0x55, 0x55, 0x55)
TEXT_W = Cm(16.0)  # A4 21 cm - 2.5 cm margins

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.5))
sec.top_margin = sec.bottom_margin = Cm(2.3)


def set_font(target, ko=BODY_KO, en=BODY_EN, size=None, bold=None, color=None):
    f = target.font
    f.name = en
    rpr = target.element.get_or_add_rPr() if hasattr(target.element, "get_or_add_rPr") else target.element.rPr
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
    for k in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(k), en)
    rf.set(qn("w:eastAsia"), ko)
    if size: f.size = Pt(size)
    if bold is not None: f.bold = bold
    if color is not None: f.color.rgb = color


st = doc.styles
set_font(st["Normal"], size=10.5)
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.4
for name, size, before in (("Title", 18, 0), ("Heading 1", 14, 18), ("Heading 2", 12, 12)):
    s = st[name]
    set_font(s, size=size, bold=True, color=ACCENT if name != "Heading 2" else RGBColor(0x22, 0x22, 0x22))
    s.paragraph_format.space_before = Pt(before)
    s.paragraph_format.space_after = Pt(6)
    s.paragraph_format.keep_with_next = True
# Title style carries a bottom border by default; drop it.
pbdr = st["Title"].element.find(qn("w:pPr"))
if pbdr is not None:
    b = pbdr.find(qn("w:pBdr"))
    if b is not None: pbdr.remove(b)


def add_runs(par, node, bold=False, italic=False, sub=False, sup=False, mono=False, size=None, color=None):
    """Append inline content of an HTML node to a docx paragraph."""
    for ch in node.children:
        if isinstance(ch, NavigableString):
            txt = re.sub(r"\s+", " ", str(ch))
            if not txt: continue
            r = par.add_run(txt)
            r.bold, r.italic = bold or None, italic or None
            r.font.subscript, r.font.superscript = sub or None, sup or None
            if mono: set_font(r, en=MONO)
            if size: r.font.size = Pt(size)
            if color is not None: r.font.color.rgb = color
        elif ch.name == "br":
            par.add_run().add_break()
        else:
            add_runs(par, ch, bold or ch.name in ("b", "strong"), italic or ch.name in ("i", "em"),
                     sub or ch.name == "sub", sup or ch.name == "sup", mono, size, color)


def para(node=None, text=None, style=None, align=None, **kw):
    p = doc.add_paragraph(style=style)
    if align is not None: p.alignment = align
    if text is not None:
        r = p.add_run(text)
        if kw.get("bold"): r.bold = True
        if kw.get("size"): r.font.size = Pt(kw["size"])
        if kw.get("color") is not None: r.font.color.rgb = kw["color"]
        if kw.get("italic"): r.italic = True
    elif node is not None:
        add_runs(p, node, size=kw.get("size"), color=kw.get("color"))
    return p


def shade(cell_or_par_el, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    return shd


def cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for side, sz in (("top", top), ("bottom", bottom)):
        if sz:
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), "333333")
            b.append(e)
    tcPr.append(b)


def figure(fig):
    img = fig.find("img")
    path = os.path.join(BASE, img["src"])
    from PIL import Image
    w, h = Image.open(path).size
    width = TEXT_W if w / h >= 1.5 else Cm(16.0 * (w / h) / 1.5)
    if w < 1000: width = Cm(10.0)  # small block diagram (PI controller)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=width)
    cap = fig.find("figcaption")
    c = para(cap, size=9, align=WD_ALIGN_PARAGRAPH.LEFT)
    c.paragraph_format.space_after = Pt(12)


def equation(div):
    body = div.find(class_="eqb").get_text()
    num = div.find("span").get_text()
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    widths = (Cm(14.5), Cm(1.5))
    for c, w in zip(t.rows[0].cells, widths):
        c.width = w
    c0, c1 = t.rows[0].cells
    c0._tc.get_or_add_tcPr().append(shade(None, "F5EEF0"))
    lines = body.split("\n")
    p = c0.paragraphs[0]
    for i, ln in enumerate(lines):
        if i: p.add_run().add_break()
        r = p.add_run(ln); set_font(r, en=MONO, size=9.5)
    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.25
    q = c1.paragraphs[0]; q.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    q.add_run(num).font.size = Pt(10)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def table(tw, cap):
    tb = tw.find("table")
    rows = tb.find_all("tr")
    # build grid honoring rowspan/colspan
    grid, spans = {}, []
    for ri, tr in enumerate(rows):
        ci = 0
        for cell in tr.find_all(["td", "th"]):
            while (ri, ci) in grid: ci += 1
            rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
            for a in range(rs):
                for b in range(cs):
                    grid[(ri + a, ci + b)] = cell if (a, b) == (0, 0) else None
            if rs > 1 or cs > 1: spans.append((ri, ci, ri + rs - 1, ci + cs - 1))
            ci += cs
    nr, nc = max(r for r, _ in grid) + 1, max(c for _, c in grid) + 1
    if cap is not None:
        cp = para(cap, size=9.5); cp.paragraph_format.keep_with_next = True
        cp.paragraph_format.space_before = Pt(6); cp.paragraph_format.space_after = Pt(3)
    t = doc.add_table(rows=nr, cols=nc)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    nhead = len(tb.find("thead").find_all("tr")) if tb.find("thead") else 1
    for (ri, ci), cell in grid.items():
        if cell is None: continue
        c = t.cell(ri, ci)
        p = c.paragraphs[0]
        p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1.15
        add_runs(p, cell, bold=cell.name == "th", size=9)
        if "n" in (cell.get("class") or []): p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        elif cell.name == "th": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if ri < nr - 1: p.paragraph_format.keep_with_next = True  # keep table on one page
    # column widths proportional to content length (Hangul counts double)
    def wlen(s): return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s.strip())
    need = [6] * nc
    for (ri, ci), cell in grid.items():
        if cell is not None and int(cell.get("colspan", 1)) == 1:
            need[ci] = max(need[ci], min(wlen(cell.get_text()), 40))
    tot = sum(need); widths = [int(TEXT_W * n / tot) for n in need]
    t.autofit = False
    for ri in range(nr):
        for ci in range(nc):
            t.cell(ri, ci).width = widths[ci]
    for r0, c0, r1, c1 in spans:
        t.cell(r0, c0).merge(t.cell(r1, c1))
    for ri in range(nr):
        for ci in range(nc):
            c = t.cell(ri, ci)
            top = 12 if ri == 0 else (6 if ri == nhead else None)
            bottom = 12 if ri == nr - 1 else None
            if top or bottom: cell_borders(c, top, bottom)
            if ri < nhead: c._tc.get_or_add_tcPr().append(shade(None, "F3F0F1"))
        tr = t.rows[ri]._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); tr.append(cs)
    note = tw.find_next_sibling()
    return t


def ordered(ol, numbered=True):
    for i, li in enumerate(ol.find_all("li", recursive=False), 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.space_after = Pt(3)
        label = f"[{i}] " if "ref" in (ol.get("class") or []) else f"{i}. "
        p.add_run(label)
        add_runs(p, li, size=10 if "ref" in (ol.get("class") or []) else None)


# ---------- walk ----------
wrap = soup.find(class_="wrap")
hdr = wrap.find("header")
para(text=hdr.find(class_="kicker").get_text(), size=9, color=ACCENT, align=WD_ALIGN_PARAGRAPH.CENTER)
t = doc.add_paragraph(style="Title"); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_runs(t, hdr.find("h1"))
para(text=hdr.find(class_="en").get_text(), italic=True, size=10.5, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER)
para(text=hdr.find(class_="by").get_text(), size=10, align=WD_ALIGN_PARAGRAPH.CENTER).paragraph_format.space_after = Pt(18)


def walk(container):
    kids = [k for k in container.children if getattr(k, "name", None)]
    i = 0
    while i < len(kids):
        el = kids[i]; cls = el.get("class") or []
        if el.name == "header" or "toc" in cls:
            pass
        elif el.name == "section":
            walk(el)
        elif el.name == "h2":
            doc.add_heading(el.get_text(), level=1)
        elif el.name == "h3":
            doc.add_heading(el.get_text(), level=2)
        elif el.name == "p":
            if "tnote" in cls:
                p = para(el, size=8.5, color=GREY); p.paragraph_format.space_after = Pt(10)
            elif "kw" in cls:
                para(el, size=10)
            else:
                p = para(el); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif el.name == "figure":
            figure(el)
        elif "eqn" in cls:
            equation(el)
        elif "tcap" in cls:
            table(kids[i + 1], el); i += 1
        elif "tw" in cls:
            table(el, None)
        elif el.name == "ol":
            ordered(el)
        elif el.name == "ul":
            ordered(el)
        else:
            para(el)
        i += 1


walk(wrap)

# page numbers in footer
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run()
for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if tag:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
    r._r.append(e)
r.font.size = Pt(9)

doc.core_properties.title = re.sub(r"\s+", " ", hdr.find("h1").get_text(" "))
doc.save(OUT)
print("saved", OUT)
