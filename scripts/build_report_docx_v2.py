"""Convert `report_v2/研究报告_v2.md` into a publication-grade Word (.docx) & PDF via Microsoft Word COM.

Features:
- Formal Tongji University Course Project Cover Page (ready for student name / ID fill-in)
- Clean academic typography: Microsoft YaHei (headings & tables) + SimSun/Calibri (body text), 1.3x line spacing
- Automatic Markdown parsing: H1/H2/H3 headings, bullet/numbered lists, bold/inline-code spans,
  multi-column Markdown tables (styled with Navy header + zebra striping), fenced pseudocode/code blocks
  (shaded callout box), blockquotes (left-accent callout), and embedded centered high-res PNG figures
- Running header + automatic Word page numbering in footer
- Direct export to `report_v2/作业三_报告_2452628_倪绍鑫.pdf` via Word COM (zero layout drift!)
"""

from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP_DIR = os.path.join(ROOT, "report_v2")
MD_PATH = os.path.join(REP_DIR, "研究报告_v2.md")
DOCX_PATH = os.path.join(REP_DIR, "作业三_报告_2452628_倪绍鑫.docx")
PDF_PATH = os.path.join(REP_DIR, "作业三_报告_2452628_倪绍鑫.pdf")

import docx
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

NAVY_HEX = "0F2942"
TEAL_HEX = "00897B"
LIGHT_HEX = "F4F7FA"
CODE_HEX = "F1F5F9"
CALLOUT_HEX = "E8F5E9"
BORDER_HEX = "CBD5E1"

NAVY_RGB = RGBColor(15, 41, 66)
TEAL_RGB = RGBColor(0, 137, 123)
DARK_RGB = RGBColor(30, 38, 46)
MUTED_RGB = RGBColor(92, 107, 122)
WHITE_RGB = RGBColor(255, 255, 255)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color=BORDER_HEX, sz="4"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_run_font(run, cn_font="SimSun", en_font="Calibri", size_pt=10.5, bold=False, italic=False, color=DARK_RGB):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), cn_font)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)


def _clean_latex_math(s: str) -> str:
    """Convert inline/display LaTeX formulas into crisp, readable Unicode typography with zero raw backslashes."""
    # First strip structural wrappers that can live inside \frac{...}{...}
    pre_repl = [
        (r"\\left", ""),
        (r"\\right", ""),
        (r"\\mathcal\{([A-Za-z0-9_]+)\}", r"\1"),
        (r"\\mathbb\{R\}", "ℝ"),
        (r"\\mathbb\{E\}", "𝔼"),
        (r"\\mathbb\{I\}", "𝕀"),
        (r"\\text\{([^}]*)\}", r"\1"),
        (r"\\mathrm\{([^}]*)\}", r"\1"),
        (r"\\hat\{([^}]*)\}", r"\1̂"),
        (r"\\bar\{([^}]*)\}", r"\1̄"),
    ]
    for pat, rep in pre_repl:
        s = re.sub(pat, rep, s)

    # Iteratively replace \frac{a}{b} (supports nested braces after stripping wrappers)
    for _ in range(4):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
        if s_new == s:
            break
        s = s_new

    repl = [
        (r"\\sum", "∑"),
        (r"\\max", "max"),
        (r"\\min", "min"),
        (r"\\sin", "sin"),
        (r"\\cos", "cos"),
        (r"\\leftarrow", "←"),
        (r"\\lambda", "λ"),
        (r"\\gamma", "γ"),
        (r"\\sigma", "σ"),
        (r"\\alpha", "α"),
        (r"\\beta", "β"),
        (r"\\tau", "τ"),
        (r"\\psi", "ψ"),
        (r"\\Delta", "Δ"),
        (r"\\pi", "π"),
        (r"\\theta", "θ"),
        (r"\\phi", "φ"),
        (r"\\approx", "≈"),
        (r"\\times", "×"),
        (r"\\cdot", "·"),
        (r"\\pm", "±"),
        (r"\\sim", "~"),
        (r"\\mid", "|"),
        (r"\\in", "∈"),
        (r"\\le(?![a-zA-Z])", "≤"),
        (r"\\ge(?![a-zA-Z])", "≥"),
        (r"\\to(?![a-zA-Z])", "→"),
        (r"\\big\(", "("),
        (r"\\big\)", ")"),
        (r"\\Big\(", "("),
        (r"\\Big\)", ")"),
        (r"\\qquad", "    "),
        (r"\\quad", "   "),
        (r"\\[,;!]", " "),
        (r"\\%", "%"),
        (r"\\\{", "{"),
        (r"\\\}", "}"),
    ]
    for pat, rep in repl:
        s = re.sub(pat, rep, s)
    # Clean remaining braces around subscripts/superscripts
    for _ in range(3):
        s_new = re.sub(r"_\{([^{}]+)\}", r"_\1", s)
        s_new = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", s_new)
        if s_new == s:
            break
        s = s_new
    s = re.sub(r"\s{2,}", " ", s)
    return s.replace("$", "").strip()


MATH_DIR = os.path.join(REP_DIR, "_math")


def render_display_math(latex: str) -> tuple[str, float]:
    """Render a display formula with matplotlib mathtext (Computer Modern) -> (png path, width in inches)."""
    import hashlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    os.makedirs(MATH_DIR, exist_ok=True)
    plt.rcParams["mathtext.fontset"] = "cm"
    dpi = 300
    path = os.path.join(MATH_DIR, hashlib.md5(latex.encode("utf-8")).hexdigest()[:12] + ".png")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${latex}$", fontsize=12.5, color="#1A2B4A")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.03, transparent=False, facecolor="white")
    plt.close(fig)
    w_px = Image.open(path).size[0]
    return path, w_px / dpi


def _math_runs(s: str) -> list[tuple[str, str]]:
    """Inline LaTeX -> [(text, 'base' | 'sub' | 'sup')] so subscripts/superscripts become real Word sub/superscripts."""
    for pat, rep in [
        (r"\\left", ""), (r"\\right", ""),
        (r"\\mathcal\{([^}]*)\}", r"\1"), (r"\\mathbb\{R\}", "ℝ"), (r"\\mathbb\{E\}", "𝔼"), (r"\\mathbb\{I\}", "𝕀"),
        (r"\\text\{([^}]*)\}", r"\1"), (r"\\mathrm\{([^}]*)\}", r"\1"),
        (r"\\hat\{([^}]*)\}", "\\1\u0302"), (r"\\bar\{([^}]*)\}", "\\1\u0304"),
    ]:
        s = re.sub(pat, rep, s)
    for _ in range(4):
        s_new = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if s_new == s:
            break
        s = s_new
    for pat, rep in [
        (r"\\sum", "∑"), (r"\\max", "max"), (r"\\min", "min"), (r"\\leftarrow", "←"),
        (r"\\lambda", "λ"), (r"\\gamma", "γ"), (r"\\sigma", "σ"), (r"\\alpha", "α"), (r"\\beta", "β"), (r"\\tau", "τ"),
        (r"\\psi", "ψ"), (r"\\Delta", "Δ"), (r"\\pi", "π"), (r"\\theta", "θ"), (r"\\phi", "φ"),
        (r"\\approx", "≈"), (r"\\times", "×"), (r"\\cdot", "·"), (r"\\pm", "±"), (r"\\sim", "~"), (r"\\mid", "|"),
        (r"\\in(?![a-zA-Z])", "∈"), (r"\\leq?(?![a-zA-Z])", "≤"), (r"\\geq?(?![a-zA-Z])", "≥"), (r"\\to(?![a-zA-Z])", "→"),
        (r"\\[,;!]", " "), (r"\\q?quad", " "), (r"\\%", "%"), (r"\\\{", "{"), (r"\\\}", "}"),
    ]:
        s = re.sub(pat, rep, s)
    s = s.replace("\\", "")
    runs: list[tuple[str, str]] = []
    buf, i = "", 0
    while i < len(s):
        ch = s[i]
        if ch in "_^" and i + 1 < len(s):
            if buf:
                runs.append((buf, "base")); buf = ""
            mode = "sub" if ch == "_" else "sup"
            if s[i + 1] == "{":
                depth, j = 1, i + 2
                while j < len(s) and depth:
                    depth += {"{": 1, "}": -1}.get(s[j], 0)
                    j += 1
                runs.append((s[i + 2 : j - 1].replace("{", "").replace("}", "").replace("_", "").replace("^", ""), mode))
                i = j
            else:
                runs.append((s[i + 1], mode))
                i += 2
            continue
        if ch not in "{}":
            buf += ch
        i += 1
    if buf:
        runs.append((buf, "base"))
    return runs


def add_math_inline(p, latex: str, size_pt: float, color, bold=False):
    for txt, mode in _math_runs(latex):
        r = p.add_run(txt)
        set_run_font(r, "SimSun", "Cambria Math", size_pt, italic=False, bold=bold, color=color)
        if mode == "sub":
            r.font.subscript = True
        elif mode == "sup":
            r.font.superscript = True


def add_inline_formatted(p, text: str, size_pt=10.5, base_color=DARK_RGB, cn_font="SimSun", en_font="Calibri", force_bold=False):
    """Parse **bold**, *italic*, `code`, and $math$ inline cleanly."""
    token_re = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\$[^$]+\$|\*[^*]+\*)")
    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            set_run_font(r, cn_font, en_font, size_pt, bold=force_bold, color=base_color)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(_clean_latex_math(tok[2:-2].replace("`", "")))
            set_run_font(r, "Microsoft YaHei", en_font, size_pt, bold=True, color=NAVY_RGB if base_color == DARK_RGB else base_color)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, "Microsoft YaHei", "Consolas", max(9.0, size_pt - 0.8), bold=force_bold, color=RGBColor(15, 76, 117))
        elif tok.startswith("$") and tok.endswith("$"):
            add_math_inline(p, tok[1:-1], size_pt, base_color, bold=force_bold)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(_clean_latex_math(tok[1:-1]))
            set_run_font(r, cn_font, en_font, size_pt, italic=True, bold=force_bold, color=base_color)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_font(r, cn_font, en_font, size_pt, bold=force_bold, color=base_color)


def add_page_number_field(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1); run._r.append(instrText); run._r.append(fldChar2); run._r.append(fldChar3)


def add_cover_page(doc: Document):
    # Top spacer
    for _ in range(2):
        doc.add_paragraph()

    p0 = doc.add_paragraph()
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r0 = p0.add_run("同济大学 ·《机器人智能控制》课程个人研究项目报告")
    set_run_font(r0, "Microsoft YaHei", "Arial", 14, bold=True, color=TEAL_RGB)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(18)

    p1 = doc.add_paragraph()
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p1.paragraph_format.line_spacing = 1.25
    r1 = p1.add_run("面向异质交互交通的风险感知潜在世界模型\n高速换道决策研究")
    set_run_font(r1, "Microsoft YaHei", "Arial", 24, bold=True, color=NAVY_RGB)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(8)
    p2.paragraph_format.space_after = Pt(28)
    r2 = p2.add_run("Risk-Aware Latent World Model and Constrained Imagination RL\nfor Interactive Highway Lane-Changing")
    set_run_font(r2, "Microsoft YaHei", "Calibri", 12.5, italic=True, color=MUTED_RGB)

    # Decorative accent divider
    p_line = doc.add_paragraph()
    p_line.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_l = p_line.add_run("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    set_run_font(r_l, "Microsoft YaHei", "Arial", 11, color=TEAL_RGB)

    p_sp2 = doc.add_paragraph()
    p_sp2.paragraph_format.space_before = Pt(24)

    # Student & Project Info Table
    info_rows = [
        ("课程名称", "机器人智能控制（篇章三 · 强化学习个人作业 3）"),
        ("姓　　名", "倪绍鑫"),
        ("学　　号", "2452628"),
        ("提交日期", "2026 年 12 月"),
    ]
    tbl = doc.add_table(rows=len(info_rows), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (k, v) in enumerate(info_rows):
        c0, c1 = tbl.rows[i].cells
        c0.width = Cm(4.2); c1.width = Cm(11.5)
        set_cell_margins(c0, 100, 100, 140, 140)
        set_cell_margins(c1, 100, 100, 140, 140)
        set_cell_shading(c0, LIGHT_HEX)
        set_cell_shading(c1, "FFFFFF" if i % 2 == 0 else LIGHT_HEX)
        p_k = c0.paragraphs[0]; p_k.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rk = p_k.add_run(k); set_run_font(rk, "Microsoft YaHei", "Calibri", 11, bold=True, color=NAVY_RGB)
        p_v = c1.paragraphs[0]
        rv = p_v.add_run(v); set_run_font(rv, "SimSun", "Calibri", 11, color=DARK_RGB)
    set_table_borders(tbl)

    doc.add_page_break()


def add_shaded_box(doc: Document, lines: list[str], fill_hex: str = CODE_HEX, border_hex: str = TEAL_HEX, mono: bool = True):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(16.0)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, 110, 110, 160, 140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
            f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'</w:tcBorders>'
        )
    )
    for idx, ln in enumerate(lines):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.15
        if mono:
            r = p.add_run(ln)
            set_run_font(r, "Microsoft YaHei", "Consolas", 9.0, color=DARK_RGB)
        else:
            add_inline_formatted(p, ln, size_pt=10.0)
    p_after = doc.add_paragraph()
    p_after.paragraph_format.space_before = Pt(0); p_after.paragraph_format.space_after = Pt(4)


def add_md_table(doc: Document, md_lines: list[str]):
    rows = []
    for ln in md_lines:
        parts = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in parts if c):
            continue
        rows.append(parts)
    if len(rows) < 2:
        return
    headers = rows[0]
    body = rows[1:]
    n_cols = len(headers)
    tbl = doc.add_table(rows=len(body) + 1, cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, htxt in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, NAVY_HEX)
        set_cell_margins(cell, 70, 70, 80, 80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
        add_inline_formatted(p, htxt, size_pt=9.2, base_color=WHITE_RGB, cn_font="Microsoft YaHei", force_bold=True)

    for i, rdata in enumerate(body):
        row_obj = tbl.rows[i + 1]
        is_hl = any(("Safe-Interactive Dreamer" in c and "**" in c) or ("Full Safe-Interactive Dreamer" in c) for c in rdata)
        bg = "E0F2F1" if is_hl else ("FFFFFF" if i % 2 == 0 else LIGHT_HEX)
        for j in range(min(n_cols, len(rdata))):
            cell = row_obj.cells[j]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, 55, 55, 75, 75)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.12
            add_inline_formatted(p, rdata[j], size_pt=8.8, cn_font="Microsoft YaHei" if j == 0 else "SimSun")

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0); p_sp.paragraph_format.space_after = Pt(4)


def build_docx():
    doc = Document()

    # Page margins & Running Header/Footer
    for sec in doc.sections:
        sec.top_margin = Cm(2.2); sec.bottom_margin = Cm(2.2)
        sec.left_margin = Cm(2.4); sec.right_margin = Cm(2.4)
        sec.different_first_page_header_footer = True

        hdr_p = sec.header.paragraphs[0]
        hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hdr_p.add_run("同济大学《机器人智能控制》个人作业 3 · 面向异质交互交通的风险感知潜在世界模型高速换道决策研究")
        set_run_font(hr, "Microsoft YaHei", "Calibri", 8.5, color=MUTED_RGB)

        ftr_p = sec.footer.paragraphs[0]
        ftr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = ftr_p.add_run("— 第 "); set_run_font(r1, "SimSun", "Calibri", 9.0, color=MUTED_RGB)
        r_pg = ftr_p.add_run(); set_run_font(r_pg, "SimSun", "Calibri", 9.0, color=MUTED_RGB)
        add_page_number_field(r_pg)
        r2 = ftr_p.add_run(" 页 —"); set_run_font(r2, "SimSun", "Calibri", 9.0, color=MUTED_RGB)

    add_cover_page(doc)

    raw_lines = open(MD_PATH, "r", encoding="utf-8").read().splitlines()
    i = 0
    fig_counter = 0
    # Skip top title/meta block (already on Cover Page) until `## 摘要`
    while i < len(raw_lines) and not raw_lines[i].startswith("## 摘要"):
        i += 1

    while i < len(raw_lines):
        line = raw_lines[i]
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Fenced code / pseudocode block
        if stripped.startswith("```"):
            block = []
            i += 1
            while i < len(raw_lines) and not raw_lines[i].strip().startswith("```"):
                block.append(raw_lines[i])
                i += 1
            i += 1
            add_shaded_box(doc, block, fill_hex=CODE_HEX, border_hex=NAVY_HEX, mono=True)
            continue

        # Display math block $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(6)
            png, w_in = render_display_math(stripped[2:-2].strip())
            p.add_run().add_picture(png, width=Inches(min(w_in, 6.2)))
            i += 1
            continue

        # Blockquote callout
        if stripped.startswith(">"):
            q_lines = []
            while i < len(raw_lines) and raw_lines[i].strip().startswith(">"):
                q_lines.append(raw_lines[i].strip().lstrip(">").strip())
                i += 1
            add_shaded_box(doc, q_lines, fill_hex=CALLOUT_HEX, border_hex=TEAL_HEX, mono=False)
            continue

        # Markdown Table
        if stripped.startswith("|") and stripped.endswith("|"):
            t_lines = []
            while i < len(raw_lines) and raw_lines[i].strip().startswith("|"):
                t_lines.append(raw_lines[i])
                i += 1
            add_md_table(doc, t_lines)
            continue

        # Embedded Image ![caption](path)
        m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if m_img:
            cap, rel_p = m_img.group(1), m_img.group(2)
            img_abs = os.path.normpath(os.path.join(REP_DIR, rel_p))
            if os.path.exists(img_abs):
                fig_counter += 1
                p_im = doc.add_paragraph()
                p_im.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_im.paragraph_format.space_before = Pt(6); p_im.paragraph_format.space_after = Pt(2)
                p_im.paragraph_format.keep_with_next = True
                p_im.add_run().add_picture(img_abs, width=Inches(6.05))
                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_before = Pt(2); p_cap.paragraph_format.space_after = Pt(8)
                rc = p_cap.add_run(f"图 {fig_counter}  {cap}")
                set_run_font(rc, "Microsoft YaHei", "Calibri", 9.5, bold=True, color=MUTED_RGB)
            i += 1
            continue

        # Headings
        if stripped.startswith("## "):
            txt = stripped[3:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14); p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            pPr = p._p.get_or_add_pPr()
            pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="3" w:color="{TEAL_HEX}"/></w:pBdr>'))
            r = p.add_run(txt)
            set_run_font(r, "Microsoft YaHei", "Arial", 14.5, bold=True, color=NAVY_RGB)
            i += 1
            continue

        if stripped.startswith("### "):
            txt = stripped[4:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(txt)
            set_run_font(r, "Microsoft YaHei", "Arial", 12.0, bold=True, color=TEAL_RGB)
            i += 1
            continue

        if stripped.startswith("#### "):
            txt = stripped[5:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(7); p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(txt)
            set_run_font(r, "Microsoft YaHei", "Arial", 10.8, bold=True, color=NAVY_RGB)
            i += 1
            continue

        # Bullet / Numbered list item
        m_bul = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        m_num = re.match(r"^(\s*)(\d+\.)\s+(.*)$", line)
        if m_bul:
            indent_lv = len(m_bul.group(1)) // 2
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.65 + 0.5 * indent_lv)
            p.paragraph_format.first_line_indent = Cm(-0.35)
            p.paragraph_format.space_before = Pt(1.5); p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.28
            rb = p.add_run("▪ " if indent_lv > 0 else "• ")
            set_run_font(rb, "Microsoft YaHei", "Arial", 10.0, bold=True, color=TEAL_RGB)
            add_inline_formatted(p, m_bul.group(2), size_pt=10.5)
            i += 1
            continue

        if m_num:
            indent_lv = len(m_num.group(1)) // 2
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.70 + 0.5 * indent_lv)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            p.paragraph_format.space_before = Pt(1.5); p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.28
            rn = p.add_run(m_num.group(2) + " ")
            set_run_font(rn, "Microsoft YaHei", "Calibri", 10.5, bold=True, color=NAVY_RGB)
            add_inline_formatted(p, m_num.group(3), size_pt=10.5)
            i += 1
            continue

        # Normal paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.32
        if not stripped.startswith("**关键词**"):
            p.paragraph_format.first_line_indent = Cm(0.74)
        add_inline_formatted(p, stripped, size_pt=10.5)
        i += 1

    doc.save(DOCX_PATH)
    print(f"Saved Word report: {DOCX_PATH}", flush=True)


if __name__ == "__main__":
    build_docx()
