#!/usr/bin/env python3
"""
Build Submission-Ready IEEE CS College Region Full Paper (.docx)
================================================================
Enforces exact formatting guidelines from the IEEE CS College Region spec:
  - Word Limit: 3000 - 5000 words (verified automatically)
  - Font: Times New Roman
  - Body Font Size: 12 pt
  - Heading Font Size: 14 pt (Bold)
  - Line Spacing: 1.5
  - Referencing Style: APA 7th Edition (with 0.5 in hanging indent)
  - Embedded high-resolution figures and cleanly styled academic tables
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parent.parent
MD_PATH = REPO_ROOT / "paper" / "PocketSkydive_IEEE_CS_Full_Paper.md"
DOCX_PATH = REPO_ROOT / "paper" / "PocketSkydive_IEEE_CS_Full_Paper.docx"

FIGURE_MAP = {
    "C-7235f382a8c4": REPO_ROOT / "results" / "figures" / "olmoe_l4_w4a16_streaming_race.png",
    "C-0de0f346e641": REPO_ROOT / "results" / "figures" / "kv_quality_wikitext2_ruler_l4.png",
    "C-25d90f7518ab": REPO_ROOT / "results" / "figures" / "kv_perchannel_fix_l4.png",
}


def clean_tokens(text: str) -> str:
    text = re.sub(r"\s*\[\[claim:[^\]]+\]\]", "", text)
    text = re.sub(r"\s*\[live\]", "", text)
    # Convert inline LaTeX to clean Unicode academic notation for Word
    replacements = [
        (r"\$\\downarrow\$", "↓"),
        (r"\$\\Delta\$", "Δ"),
        (r"\$\\alpha = 1\.051\$", "α = 1.051"),
        (r"\$\\ell\s*\+\s*2\$", "l + 2"),
        (r"\$\\ell\s*\+\s*1\$", "l + 1"),
        (r"\$\\ell\s*-\s*2\$", "l − 2"),
        (r"\$k\$", "k"),
        (r"\$\\ell \\bmod 2\$", "l mod 2"),
        (r"\$\\ell \\bmod 3\$", "l mod 3"),
        (r"\$\(\\ell \+ 2\) \\bmod 2 = \\ell \\bmod 2\$", "(l + 2) mod 2 = l mod 2"),
        (r"\$\\ell\$", "l"),
        (r"\$h_\{\\ell-2\}\$", "h_(l−2)"),
        (r"\$b \\in \[0\.15, 0\.35\]\$", "b ∈ [0.15, 0.35]"),
        (r"\$k \\ll E\$", "k << E"),
        (r"\$L\$", "L"),
        (r"\$E\$", "E"),
        (r"\$M\$", "M"),
        (r"\$p \\ge \\tau_p\$", "p ≥ τ_p"),
        (r"\$\\tau_p = 0\.02\$", "τ_p = 0.02"),
        (r"\$M \\in \\\{4, 8\\\}\$", "M ∈ {4, 8}"),
        (r"\$K \\in \\mathbb\{R\}\^\{S \\times d\}\$", "K ∈ R^(S×d)"),
        (r"\$V \\in \\mathbb\{R\}\^\{S \\times d\}\$", "V ∈ R^(S×d)"),
        (r"\$S\$", "S"),
        (r"\$d = 128\$", "d = 128"),
        (r"\$d\$", "d"),
        (r"\$K\$", "K"),
        (r"\$\\text\{softmax\}\(q K\^\\top / \\sqrt\{d\}\)\$", "softmax(q Kᵀ / √d)"),
        (r"\$H = H\^\\top = H\^\{-1\}\$", "H = Hᵀ = H⁻¹"),
        (r"\$O\(d \\log d\)\$", "O(d log d)"),
        (r"\$s_\{\\text\{sink\}\} = 4\$", "s_sink = 4"),
        (r"\$c \\in \\\{0, \\dots, d-1\\\}\$", "c ∈ {0, ..., d − 1}"),
        (r"\$\(z_c, s_c\)\$", "(z_c, s_c)"),
        (r"\$T = 0\.12\$", "T = 0.12"),
        (r"\$p_i\$", "p_i"),
        (r"\$s_\{\(1\)\} \\ge s_\{\\min\}\$", "s_(1) ≥ s_min"),
        (r"\$\\Delta s \\ge 0\.10\$", "Δs ≥ 0.10"),
        (r"\$H_\{\\text\{norm\}\} \\le 0\.76\$", "H_norm ≤ 0.76"),
    ]
    for pat, rep in replacements:
        text = re.sub(pat, rep, text)
    # Strip any remaining inline backticks so bold+code spans never leave literal `
    text = text.replace("`", "")
    return text.strip()


def set_run_font(run, size_pt: int = 12, bold: bool = False, italic: bool = False) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:cs"), "Times New Roman")


def add_formatted_runs(p, text: str, size_pt: int = 12, base_bold: bool = False, base_italic: bool = False) -> None:
    """Parse **bold**, *italic*, and `code` inline spans cleanly into Times New Roman runs."""
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            set_run_font(r, size_pt, base_bold, base_italic)
        tok = m.group(0)
        if tok.startswith("**"):
            r = p.add_run(tok[2:-2])
            set_run_font(r, size_pt, True, base_italic)
        elif tok.startswith("*"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, size_pt, base_bold, True)
        elif tok.startswith("`"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, size_pt, base_bold, base_italic)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_font(r, size_pt, base_bold, base_italic)


def style_paragraph(p, line_spacing: float = 1.5, space_after: float = 6.0, space_before: float = 0.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY) -> None:
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    p.alignment = align


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_markdown_table(doc: Document, lines: List[str]) -> None:
    rows = []
    for ln in lines:
        if re.match(r"^\|\s*:?---", ln.strip()):
            continue
        cells = [clean_tokens(c.strip()) for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    if not rows:
        return

    ncols = len(rows[0])
    tbl = doc.add_table(rows=len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"

    for r_idx, row in enumerate(rows):
        for c_idx in range(min(ncols, len(row))):
            cell = tbl.cell(r_idx, c_idx)
            cell.text = ""
            p = cell.paragraphs[0]
            style_paragraph(p, line_spacing=1.15, space_after=2, space_before=2,
                            align=WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER)
            if r_idx == 0:
                set_cell_shading(cell, "E8EEF5")
                add_formatted_runs(p, row[c_idx], size_pt=10, base_bold=True)
            else:
                add_formatted_runs(p, row[c_idx], size_pt=10, base_bold=False)


def build_docx() -> None:
    raw = MD_PATH.read_text(encoding="utf-8")
    raw = re.sub(r"^---.*?---\s*", "", raw, flags=re.S)
    lines = raw.splitlines()

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    in_references = False
    fig_counter = 0
    tbl_counter = 0
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        stripped = ln.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Paper Title (# )
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.5, space_after=8, space_before=0, align=WD_ALIGN_PARAGRAPH.CENTER)
            add_formatted_runs(p, clean_tokens(stripped[2:]), size_pt=14, base_bold=True)
            i += 1
            continue

        # Author / Affiliation lines right under title
        if stripped.startswith("**Vijay Prakash Sahu**") or stripped.startswith("*Independent Researcher") or stripped.startswith("*Repository:"):
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.25, space_after=2, space_before=0, align=WD_ALIGN_PARAGRAPH.CENTER)
            add_formatted_runs(p, clean_tokens(stripped), size_pt=12)
            i += 1
            continue

        # Major Section Heading (## ) -> 14 pt Bold Times New Roman
        if stripped.startswith("## "):
            heading_text = clean_tokens(stripped[3:])
            in_references = heading_text.lower() == "references"
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.5, space_after=6, space_before=12, align=WD_ALIGN_PARAGRAPH.LEFT)
            add_formatted_runs(p, heading_text, size_pt=14, base_bold=True)
            i += 1
            continue

        # Subsection Heading (### ) -> 12 pt Bold Times New Roman
        if stripped.startswith("### "):
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.5, space_after=4, space_before=8, align=WD_ALIGN_PARAGRAPH.LEFT)
            add_formatted_runs(p, clean_tokens(stripped[4:]), size_pt=12, base_bold=True)
            i += 1
            continue

        # Embedded Figure token
        fm = re.match(r"^\[\[figure:(C-[a-z0-9]+)\]\]$", stripped)
        if fm:
            cid = fm.group(1)
            fig_path = FIGURE_MAP.get(cid)
            if fig_path and fig_path.exists():
                p = doc.add_paragraph()
                style_paragraph(p, line_spacing=1.15, space_after=4, space_before=8, align=WD_ALIGN_PARAGRAPH.CENTER)
                p.add_run().add_picture(str(fig_path), width=Inches(6.2))
            i += 1
            continue

        # Figure caption
        if stripped.startswith("Figure:"):
            fig_counter += 1
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.3, space_after=10, space_before=2, align=WD_ALIGN_PARAGRAPH.CENTER)
            add_formatted_runs(p, f"**Figure {fig_counter}.** " + clean_tokens(stripped[len("Figure:"):]), size_pt=11, base_italic=True)
            i += 1
            continue

        # Table caption
        if stripped.startswith("Table:"):
            tbl_counter += 1
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.3, space_after=10, space_before=3, align=WD_ALIGN_PARAGRAPH.LEFT)
            add_formatted_runs(p, f"**Table {tbl_counter}.** " + clean_tokens(stripped[len("Table:"):]), size_pt=11, base_italic=True)
            i += 1
            continue

        # Markdown Table block
        if stripped.startswith("|"):
            tlines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            add_markdown_table(doc, tlines)
            continue

        # Display equations
        if stripped.startswith("$$"):
            eq_txt = stripped.strip("$").strip()
            if "q_{t,c}" in eq_txt:
                pretty = "q_(t,c) = clip(round((K_(t,c) − z_c) / s_c), 0, 15),   s_c = (max_t K_(t,c) − min_t K_(t,c)) / 15,   z_c = min_t K_(t,c)     (1)"
            elif "H_{\\text{norm}}" in eq_txt:
                pretty = "Δs = s_(1) − s_(2),     H_norm(p) = −(1 / ln N) · Σ_(i=1..N) p_i ln(p_i)     (2)"
            else:
                pretty = clean_tokens(eq_txt)
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.5, space_after=6, space_before=4, align=WD_ALIGN_PARAGRAPH.CENTER)
            add_formatted_runs(p, pretty, size_pt=12, base_italic=True)
            i += 1
            continue

        # Bullet / Numbered list items
        bm = re.match(r"^([-*]|\d+\.)\s+(.*)$", stripped)
        if bm and not in_references:
            prefix, body = bm.group(1), bm.group(2)
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.5, space_after=4, space_before=0, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.2)
            bullet = "• " if prefix in ("-", "*") else f"{prefix} "
            add_formatted_runs(p, bullet + clean_tokens(body), size_pt=12)
            i += 1
            continue

        # APA 7th Edition Reference entry (0.5 in hanging indent)
        if in_references:
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.5, space_after=6, space_before=0, align=WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.left_indent = Inches(0.5)
            p.paragraph_format.first_line_indent = Inches(-0.5)
            add_formatted_runs(p, clean_tokens(stripped), size_pt=12)
            i += 1
            continue

        # Standard body paragraph
        p = doc.add_paragraph()
        style_paragraph(p, line_spacing=1.5, space_after=6, space_before=0, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        add_formatted_runs(p, clean_tokens(stripped), size_pt=12)
        i += 1

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_PATH))

    # Verify exact Word count inside generated .docx
    para_words = sum(len(p.text.split()) for p in doc.paragraphs)
    tbl_words = sum(len(c.text.split()) for t in doc.tables for row in t.rows for c in row.cells)
    total_words = para_words + tbl_words
    print(f"Saved -> {DOCX_PATH}")
    print(f"Paragraph words: {para_words} | Table words: {tbl_words} | TOTAL .docx words: {total_words}")
    assert 3000 <= total_words <= 5000, f"Word count {total_words} outside 3000-5000 limit!"
    print("[PASS] Word count strictly within 3000-5000 IEEE CS College Region limit!")


if __name__ == "__main__":
    build_docx()
