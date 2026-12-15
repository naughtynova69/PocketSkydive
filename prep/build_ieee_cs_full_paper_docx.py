#!/usr/bin/env python3
"""
Build Submission-Ready IEEE CS College Region Full Paper (.docx)
================================================================
Enforces exact formatting guidelines from the IEEE CS College Region spec:
  - Word Limit: 3000 - 5000 words (verified automatically)
  - Font: Times New Roman
  - Body Font Size: 12 pt
  - Heading Font Size: 14 pt (Bold), Subsection 12 pt (Bold) with keep_with_next & outline levels
  - Line Spacing: 1.5 (widow/orphan control enabled)
  - Referencing Style: APA 7th Edition (with 0.5 in hanging indent)
  - Academic Tables: Captions ABOVE table, fixed 6.5 in width, proportional cols, repeating header row, cantSplit
  - Display Equations: Real Word subscripts/superscripts + right-aligned tab stop for equation numbers
  - Footer: Centered Times New Roman 10 pt page numbers
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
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
    # Convert inline LaTeX into clean Unicode + internal sub/sup markers ({{sub:...}}, {{sup:...}})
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
        (r"\$h_\{\\ell-2\}\$", "h{{sub:l−2}}"),
        (r"\$b \\in \[0\.15, 0\.35\]\$", "b ∈ [0.15, 0.35]"),
        (r"\$k \\ll E\$", "k ≪ E"),
        (r"\$L\$", "L"),
        (r"\$E\$", "E"),
        (r"\$M\$", "M"),
        (r"\$p \\ge \\tau_p\$", "p ≥ τ{{sub:p}}"),
        (r"\$\\tau_p = 0\.02\$", "τ{{sub:p}} = 0.02"),
        (r"\$M \\in \\\{4, 8\\\}\$", "M ∈ {4, 8}"),
        (r"\$K \\in \\mathbb\{R\}\^\{S \\times d\}\$", "K ∈ ℝ{{sup:S×d}}"),
        (r"\$V \\in \\mathbb\{R\}\^\{S \\times d\}\$", "V ∈ ℝ{{sup:S×d}}"),
        (r"\$S\$", "S"),
        (r"\$d = 128\$", "d = 128"),
        (r"\$d\$", "d"),
        (r"\$K\$", "K"),
        (r"\$\\text\{softmax\}\(q K\^\\top / \\sqrt\{d\}\)\$", "softmax(q K{{sup:T}} / √d)"),
        (r"\$H = H\^\\top = H\^\{-1\}\$", "H = H{{sup:T}} = H{{sup:−1}}"),
        (r"\$O\(d \\log d\)\$", "O(d log d)"),
        (r"\$s_\{\\text\{sink\}\} = 4\$", "s{{sub:sink}} = 4"),
        (r"\$c \\in \\\{0, \\dots, d-1\\\}\$", "c ∈ {0, …, d − 1}"),
        (r"\$\(z_c, s_c\)\$", "(z{{sub:c}}, s{{sub:c}})"),
        (r"\$T = 0\.12\$", "T = 0.12"),
        (r"\$p_i\$", "p{{sub:i}}"),
        (r"\$s_\{\(1\)\} \\ge s_\{\\min\}\$", "s{{sub:(1)}} ≥ s{{sub:min}}"),
        (r"\$\\Delta s \\ge 0\.10\$", "Δs ≥ 0.10"),
        (r"\$H_\{\\text\{norm\}\} \\le 0\.76\$", "H{{sub:norm}} ≤ 0.76"),
    ]
    for pat, rep in replacements:
        text = re.sub(pat, rep, text)
    text = text.replace("`", "")
    return text.strip()


def set_run_font(
    run,
    size_pt: float = 12,
    bold: bool = False,
    italic: bool = False,
    subscript: bool = False,
    superscript: bool = False,
) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.subscript = subscript
    run.font.superscript = superscript
    run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:cs"), "Times New Roman")


def _emit_scripted_runs(p, text: str, size_pt: float, bold: bool, italic: bool) -> None:
    """Emit runs supporting real Word {{sub:...}} and {{sup:...}} spans."""
    script_pat = re.compile(r"(\{\{sub:[^}]+\}\}|\{\{sup:[^}]+\}\})")
    pos = 0
    for m in script_pat.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            set_run_font(r, size_pt, bold, italic)
        tok = m.group(0)
        if tok.startswith("{{sub:"):
            r = p.add_run(tok[6:-2])
            set_run_font(r, size_pt, bold, italic, subscript=True)
        else:
            r = p.add_run(tok[6:-2])
            set_run_font(r, size_pt, bold, italic, superscript=True)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_font(r, size_pt, bold, italic)


def add_formatted_runs(p, text: str, size_pt: float = 12, base_bold: bool = False, base_italic: bool = False) -> None:
    """Parse **bold**, *italic*, and real sub/superscripts cleanly into Times New Roman runs."""
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            _emit_scripted_runs(p, text[pos : m.start()], size_pt, base_bold, base_italic)
        tok = m.group(0)
        if tok.startswith("**"):
            _emit_scripted_runs(p, tok[2:-2], size_pt, True, base_italic)
        else:
            _emit_scripted_runs(p, tok[1:-1], size_pt, base_bold, True)
        pos = m.end()
    if pos < len(text):
        _emit_scripted_runs(p, text[pos:], size_pt, base_bold, base_italic)


def set_outline_level(p, level: int) -> None:
    """Set Word outlineLvl (0 = Heading 1, 1 = Heading 2) so Navigation Pane & PDF bookmarks work."""
    ppr = p._p.get_or_add_pPr()
    ol = OxmlElement("w:outlineLvl")
    ol.set(qn("w:val"), str(level))
    ppr.append(ol)


def style_paragraph(
    p,
    line_spacing: float = 1.5,
    space_after: float = 6.0,
    space_before: float = 0.0,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    keep_with_next: bool = False,
) -> None:
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    pf.keep_with_next = keep_with_next
    pf.widow_control = True
    p.alignment = align


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top: int = 45, bottom: int = 45, left: int = 55, right: int = 55) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def set_table_borders_academic(tbl) -> None:
    """Clean academic booktabs-inspired borders: crisp top/bottom/header rules + subtle inner grid."""
    tbl_pr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="1F2937"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1F2937"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D1D5DB"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def add_page_number_footer(section) -> None:
    """Add clean centered Times New Roman 10pt page numbers in footer."""
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    set_run_font(run, size_pt=10)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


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
    total_w_in = 6.5  # 8.5in page - 1.0in left - 1.0in right
    if ncols >= 8:
        col0_w = 1.65
        font_pt = 8.5
    elif ncols >= 6:
        col0_w = 1.85
        font_pt = 9.0
    else:
        col0_w = 1.95
        font_pt = 10.0
    other_w = (total_w_in - col0_w) / max(1, ncols - 1)
    col_widths = [Inches(col0_w)] + [Inches(other_w)] * (ncols - 1)

    tbl = doc.add_table(rows=len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Fixed 6.5in table width in XML so Word & Google Docs never crush or overflow columns
    tbl_pr = tbl._tbl.tblPr
    tbl_w = parse_xml(f'<w:tblW {nsdecls("w")} w:w="{int(total_w_in * 1440)}" w:type="dxa"/>')
    tbl_layout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tbl_pr.append(tbl_w)
    tbl_pr.append(tbl_layout)
    set_table_borders_academic(tbl)

    for r_idx, row in enumerate(rows):
        tr_pr = tbl.rows[r_idx]._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))

        for c_idx in range(min(ncols, len(row))):
            cell = tbl.cell(r_idx, c_idx)
            cell.width = col_widths[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_pr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(col_widths[c_idx].inches * 1440)}" w:type="dxa"/>'))
            set_cell_margins(cell, top=42, bottom=42, left=48, right=48)
            cell.text = ""
            p = cell.paragraphs[0]
            style_paragraph(
                p,
                line_spacing=1.12,
                space_after=1,
                space_before=1,
                align=WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER,
            )
            if r_idx == 0:
                set_cell_shading(cell, "E8EEF5")
                add_formatted_runs(p, row[c_idx], size_pt=font_pt, base_bold=True)
            else:
                if r_idx % 2 == 0:
                    set_cell_shading(cell, "F9FAFB")
                add_formatted_runs(p, row[c_idx], size_pt=font_pt, base_bold=False)

    # Subtle spacer below table so following paragraph never crowds bottom border
    sp = doc.add_paragraph()
    style_paragraph(sp, line_spacing=1.0, space_after=6, space_before=0, align=WD_ALIGN_PARAGRAPH.LEFT)


def build_docx() -> None:
    raw = MD_PATH.read_text(encoding="utf-8")
    raw = re.sub(r"^---.*?---\s*", "", raw, flags=re.S)
    lines = raw.splitlines()

    doc = Document()
    for sec in doc.sections:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
        add_page_number_footer(sec)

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
            style_paragraph(p, line_spacing=1.35, space_after=8, space_before=0, align=WD_ALIGN_PARAGRAPH.CENTER, keep_with_next=True)
            add_formatted_runs(p, clean_tokens(stripped[2:]), size_pt=14, base_bold=True)
            i += 1
            continue

        # Author / Affiliation lines right under title
        if stripped.startswith("**Vijay Prakash Sahu**") or stripped.startswith("*Independent Researcher") or stripped.startswith("*Repository:"):
            p = doc.add_paragraph()
            is_repo = stripped.startswith("*Repository:")
            style_paragraph(p, line_spacing=1.25, space_after=10 if is_repo else 2, space_before=0, align=WD_ALIGN_PARAGRAPH.CENTER, keep_with_next=not is_repo)
            add_formatted_runs(p, clean_tokens(stripped), size_pt=12)
            i += 1
            continue

        # Major Section Heading (## ) -> 14 pt Bold Times New Roman + keep_with_next + outlineLvl 0
        if stripped.startswith("## "):
            heading_text = clean_tokens(stripped[3:])
            in_references = heading_text.lower() == "references"
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.5, space_after=6, space_before=12, align=WD_ALIGN_PARAGRAPH.LEFT, keep_with_next=True)
            set_outline_level(p, 0)
            add_formatted_runs(p, heading_text, size_pt=14, base_bold=True)
            i += 1
            continue

        # Subsection Heading (### ) -> 12 pt Bold Times New Roman + keep_with_next + outlineLvl 1
        if stripped.startswith("### "):
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.5, space_after=4, space_before=8, align=WD_ALIGN_PARAGRAPH.LEFT, keep_with_next=True)
            set_outline_level(p, 1)
            add_formatted_runs(p, clean_tokens(stripped[4:]), size_pt=12, base_bold=True)
            i += 1
            continue

        # Embedded Figure token (keep_with_next=True so image stays glued to Figure caption!)
        fm = re.match(r"^\[\[figure:(C-[a-z0-9]+)\]\]$", stripped)
        if fm:
            cid = fm.group(1)
            fig_path = FIGURE_MAP.get(cid)
            if fig_path and fig_path.exists():
                p = doc.add_paragraph()
                style_paragraph(p, line_spacing=1.15, space_after=4, space_before=8, align=WD_ALIGN_PARAGRAPH.CENTER, keep_with_next=True)
                p.add_run().add_picture(str(fig_path), width=Inches(6.2))
            i += 1
            continue

        # Figure caption (stays below figure)
        if stripped.startswith("Figure:"):
            fig_counter += 1
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.3, space_after=10, space_before=2, align=WD_ALIGN_PARAGRAPH.CENTER)
            add_formatted_runs(p, f"**Figure {fig_counter}.** " + clean_tokens(stripped[len("Figure:"):]), size_pt=11, base_italic=True)
            i += 1
            continue

        # Standalone Table caption (if placed above table in markdown)
        if stripped.startswith("Table:"):
            tbl_counter += 1
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.3, space_after=4, space_before=8, align=WD_ALIGN_PARAGRAPH.LEFT, keep_with_next=True)
            add_formatted_runs(p, f"**Table {tbl_counter}.** " + clean_tokens(stripped[len("Table:"):]), size_pt=11, base_italic=True)
            i += 1
            continue

        # Markdown Table block — look ahead for trailing `Table:` caption and hoist it ABOVE table (IEEE/APA standard!)
        if stripped.startswith("|"):
            tlines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            # Look ahead past blank lines for `Table:` caption
            look = i
            while look < len(lines) and not lines[look].strip():
                look += 1
            if look < len(lines) and lines[look].strip().startswith("Table:"):
                tbl_counter += 1
                cap_txt = lines[look].strip()[len("Table:"):]
                p = doc.add_paragraph()
                style_paragraph(p, line_spacing=1.3, space_after=4, space_before=8, align=WD_ALIGN_PARAGRAPH.LEFT, keep_with_next=True)
                add_formatted_runs(p, f"**Table {tbl_counter}.** " + clean_tokens(cap_txt), size_pt=11, base_italic=True)
                i = look + 1
            add_markdown_table(doc, tlines)
            continue

        # Display equations with real Word subscripts/superscripts + right-aligned equation number tab stop!
        if stripped.startswith("$$"):
            eq_txt = stripped.strip("$").strip()
            eq_num = ""
            if "q_{t,c}" in eq_txt:
                pretty = "q{{sub:t,c}} = clip(round((K{{sub:t,c}} − z{{sub:c}}) / s{{sub:c}}), 0, 15),   s{{sub:c}} = (max{{sub:t}} K{{sub:t,c}} − min{{sub:t}} K{{sub:t,c}}) / 15,   z{{sub:c}} = min{{sub:t}} K{{sub:t,c}}"
                eq_num = "(1)"
            elif "H_{\\text{norm}}" in eq_txt:
                pretty = "Δs = s{{sub:(1)}} − s{{sub:(2)}},     H{{sub:norm}}(p) = −(1 / ln N) · Σ{{sub:i=1..N}} p{{sub:i}} ln(p{{sub:i}})"
                eq_num = "(2)"
            else:
                pretty = clean_tokens(eq_txt)
            p = doc.add_paragraph()
            style_paragraph(p, line_spacing=1.5, space_after=6, space_before=4, align=WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(3.25), WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
            add_formatted_runs(p, "\t" + pretty, size_pt=11.5, base_italic=True)
            if eq_num:
                r_num = p.add_run("\t" + eq_num)
                set_run_font(r_num, size_pt=11.5, bold=False, italic=False)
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

    # Verify exact Word count & zero leftover markup inside generated .docx
    para_words = sum(len(p.text.split()) for p in doc.paragraphs)
    tbl_words = sum(len(c.text.split()) for t in doc.tables for row in t.rows for c in row.cells)
    total_words = para_words + tbl_words
    leftover_p = sum(1 for p in doc.paragraphs if any(x in p.text for x in ("**", "`", "$", "{{sub:", "{{sup:")))
    leftover_t = sum(1 for t in doc.tables for row in t.rows for c in row.cells if any(x in c.text for x in ("**", "`", "$", "{{sub:", "{{sup:")))
    print(f"Saved -> {DOCX_PATH}")
    print(f"Paragraph words: {para_words} | Table words: {tbl_words} | TOTAL .docx words: {total_words}")
    assert 3000 <= total_words <= 5000, f"Word count {total_words} outside 3000-5000 limit!"
    assert leftover_p == 0 and leftover_t == 0, f"Leftover markup found: p={leftover_p}, t={leftover_t}"
    print("[PASS] Word count strictly within 3000-5000 IEEE CS College Region limit!")
    print("[PASS] Spotless .docx: 0 leftover markup, captions above tables, real Word sub/superscripts, page numbers!")


if __name__ == "__main__":
    build_docx()
