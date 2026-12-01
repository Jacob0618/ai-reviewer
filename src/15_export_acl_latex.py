#!/usr/bin/env python3
"""
Exports paper/paper_draft.md into an Overleaf-ready Official ACL Two-Column
LaTeX submission package in paper/acl_submission/ (using official acl.sty,
acl_natbib.bst, custom.bib, and K-Dense vector PDF figures).
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "paper" / "paper_draft.md"
ACL_RES = ROOT / "resources" / "acl_style"
OUT_DIR = ROOT / "paper" / "acl_submission"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def escape_tex_prose(s: str) -> str:
    """Convert markdown inline syntax + math into clean, compilable LaTeX."""
    # Protect inline math $...$ first
    math_chunks: List[str] = []
    def _save_math(m):
        idx = len(math_chunks)
        math_chunks.append(m.group(0))
        return f"@@MATH{idx}@@"

    # Unescape markdown \$ before protecting math
    s = s.replace(r"\$", "@@DOLLAR@@")
    s = re.sub(r"\$[^$]+\$", _save_math, s)

    # Inline code `...` -> \texttt{...}
    code_chunks: List[str] = []
    def _save_code(m):
        idx = len(code_chunks)
        inner = m.group(1)
        inner = (inner.replace("\\", "\\textbackslash{}")
                      .replace("_", "\\_")
                      .replace("%", "\\%")
                      .replace("&", "\\&")
                      .replace("#", "\\#")
                      .replace("^", "\\^{}")
                      .replace("−", "-")
                      .replace("–", "--")
                      .replace("→", "$\\rightarrow$"))
        code_chunks.append(f"\\texttt{{{inner}}}")
        return f"@@CODE{idx}@@"
    s = re.sub(r"`([^`]+)`", _save_code, s)

    # Bold and italic
    s = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\emph{\1}", s)

    # Escape TeX specials in remaining prose
    s = s.replace("&", "\\&").replace("%", "\\%").replace("#", "\\#").replace("_", "\\_")
    # Unicode math/punctuation -> LaTeX
    s = (s.replace("×", "$\\times$")
          .replace("±", "$\\pm$")
          .replace("≥", "$\\ge$")
          .replace("≤", "$\\le$")
          .replace("→", "$\\rightarrow$")
          .replace("Δ", "$\\Delta$")
          .replace("κ", "$\\kappa$")
          .replace("ρ", "$\\rho$")
          .replace("—", "---")
          .replace("–", "--")
          .replace("−", "$-$")
          .replace("@@DOLLAR@@", "\\$"))

    # Citations
    s = s.replace("(Liang et al., 2024; Du et al., 2024; Tyser et al., 2024)", "\\citep{liang2024can,du2024llms,tyser2024ai}")
    s = s.replace("(Liang et al., 2024; Tyser et al., 2024; Du et al., 2024)", "\\citep{liang2024can,tyser2024ai,du2024llms}")
    s = s.replace("Baumann et al. (2026)", "\\citet{baumann2026llm}")

    for idx, ch in enumerate(code_chunks):
        s = s.replace(f"@@CODE{idx}@@", ch)
    for idx, mh in enumerate(math_chunks):
        # Fix common unicode inside math
        mh_clean = mh.replace("−", "-").replace("×", "\\times ").replace("→", "\\rightarrow ")
        s = s.replace(f"@@MATH{idx}@@", mh_clean)
    return s


def convert_table(lines: List[str], tbl_idx: int, caption: str = "") -> str:
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    header = rows[0]
    body = rows[2:]  # skip separator row
    ncols = len(header)
    col_spec = "l" + "c" * (ncols - 1)
    env = "table*" if ncols >= 5 else "table"
    cap_tex = escape_tex_prose(caption) if caption else f"Summary of empirical measurements (Table {tbl_idx})."
    out = [
        f"\\begin{{{env}}}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        f"\\resizebox{{\\linewidth}}{{!}}{{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(escape_tex_prose(c) for c in header) + " \\\\",
        "\\midrule",
    ]
    for r in body:
        out.append(" & ".join(escape_tex_prose(c) for c in r) + " \\\\")
    out += [
        "\\bottomrule",
        "\\end{tabular}}",
        f"\\caption{{{cap_tex}}}",
        f"\\label{{tab:t{tbl_idx}}}",
        f"\\end{{{env}}}",
        "",
    ]
    return "\n".join(out)


def main() -> None:
    # Copy official ACL style assets
    for fn in ("acl.sty", "acl_natbib.bst"):
        shutil.copy2(ACL_RES / fn, OUT_DIR / fn)

    md_lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    title = ""
    abstract_lines: List[str] = []
    body_tex: List[str] = []

    i = 0
    in_abstract = False
    in_refs = False
    in_appendix = False
    tbl_idx = 0
    fig_idx = 0
    pending_tbl_cap = ""

    while i < len(md_lines):
        ln = md_lines[i]
        st = ln.strip()

        if st.startswith("# ") and not title:
            title = escape_tex_prose(st[2:].strip())
            i += 1
            continue
        if st in ("**Anonymous ACL Submission**", "**Anonymous Submission**") or st == "---":
            i += 1
            continue
        if st == "## Abstract":
            in_abstract = True
            i += 1
            continue
        if st.startswith("## "):
            in_abstract = False
            sec_title = st[3:].strip()
            if sec_title == "References":
                in_refs = True
                i += 1
                continue
            in_refs = False
            if sec_title == "Data and Code Availability":
                body_tex.append("\\section*{Data and Code Availability}\n")
                i += 1
                continue
            if sec_title.startswith("Appendix"):
                if not in_appendix:
                    body_tex.append("\\bibliography{custom}\n\\appendix\n")
                    in_appendix = True
                clean_t = re.sub(r"^Appendix\s+[A-Z]:\s*", "", sec_title)
                body_tex.append(f"\\section{{{escape_tex_prose(clean_t)}}}\n")
            else:
                clean_t = re.sub(r"^\d+\.\s*", "", sec_title)
                body_tex.append(f"\\section{{{escape_tex_prose(clean_t)}}}\n")
            i += 1
            continue
        if in_refs:
            i += 1
            continue
        if in_abstract:
            if st:
                abstract_lines.append(escape_tex_prose(st))
            i += 1
            continue
        if st.startswith("### "):
            sub_t = re.sub(r"^(?:[A-Z]|\d+)\.\d+\s*", "", st[4:].strip())
            body_tex.append(f"\\subsection{{{escape_tex_prose(sub_t)}}}\n")
            i += 1
            continue
        if st.startswith("> "):
            body_tex.append(f"\\begin{{quote}}\n{escape_tex_prose(st[2:].strip())}\n\\end{{quote}}\n")
            i += 1
            continue
        # Capture bold Nature-style table title right before a markdown table
        m_tcap = re.match(r"^\*\*(?:Supplementary\s+)?Table\s+\d+\s*[|:]\s*(.+)\*\*$", st)
        if m_tcap:
            pending_tbl_cap = m_tcap.group(1).strip()
            i += 1
            continue
        # Image + following caption line
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", st)
        if m_img:
            fig_idx += 1
            rel_path = m_img.group(2).replace(".png", ".pdf")
            cap = m_img.group(1)
            raw_cap = ""
            if i + 2 < len(md_lines) and (md_lines[i + 2].strip().startswith("**Fig.") or md_lines[i + 2].strip().startswith("**Supplementary Fig.") or md_lines[i + 2].strip().startswith("*")):
                raw_cap = md_lines[i + 2].strip()
                i += 2
            elif i + 1 < len(md_lines) and (md_lines[i + 1].strip().startswith("**Fig.") or md_lines[i + 1].strip().startswith("**Supplementary Fig.") or md_lines[i + 1].strip().startswith("*")):
                raw_cap = md_lines[i + 1].strip()
                i += 1
            if raw_cap:
                if raw_cap.startswith("***") and raw_cap.endswith("*"):
                    raw_cap = raw_cap[1:-1].strip()
                elif raw_cap.startswith("*") and not raw_cap.startswith("**") and raw_cap.endswith("*"):
                    raw_cap = raw_cap[1:-1].strip()
                # Remove leading "**Fig. N | " / "**Supplementary Fig. N | " preserving bold title
                if re.match(r"^\*\*(?:Supplementary\s+)?(?:Fig\.|Figure)\s+[A0-9]+\s*[|:]\s*", raw_cap):
                    cap = re.sub(r"^\*\*(?:Supplementary\s+)?(?:Fig\.|Figure)\s+[A0-9]+\s*[|:]\s*", "**", raw_cap)
                else:
                    cap = re.sub(r"^(?:Appendix\s+|Supplementary\s+)?(?:Fig\.|Figure)\s+[A0-9]+(?:\s*\([^)]*\))?[:|]\s*", "", raw_cap)
            body_tex.append(
                "\\begin{figure*}[t]\n"
                "  \\centering\n"
                f"  \\includegraphics[width=\\textwidth]{{{rel_path}}}\n"
                f"  \\caption{{{escape_tex_prose(cap)}}}\n"
                f"  \\label{{fig:f{fig_idx}}}\n"
                "\\end{figure*}\n"
            )
            i += 1
            continue
        # Markdown table block
        if st.startswith("|") and i + 1 < len(md_lines) and md_lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < len(md_lines) and md_lines[i].strip().startswith("|"):
                tbl_lines.append(md_lines[i])
                i += 1
            tbl_idx += 1
            body_tex.append(convert_table(tbl_lines, tbl_idx, caption=pending_tbl_cap))
            pending_tbl_cap = ""
            continue
        # Numbered list
        if re.match(r"^\d+\.\s+", st):
            body_tex.append("\\begin{enumerate}")
            while i < len(md_lines) and re.match(r"^\d+\.\s+", md_lines[i].strip()):
                item = re.sub(r"^\d+\.\s+", "", md_lines[i].strip())
                body_tex.append(f"  \\item {escape_tex_prose(item)}")
                i += 1
            body_tex.append("\\end{enumerate}\n")
            continue
        # Bullet list
        if st.startswith("- "):
            body_tex.append("\\begin{itemize}")
            while i < len(md_lines) and md_lines[i].strip().startswith("- "):
                item = md_lines[i].strip()[2:]
                body_tex.append(f"  \\item {escape_tex_prose(item)}")
                i += 1
            body_tex.append("\\end{itemize}\n")
            continue
        if st:
            body_tex.append(escape_tex_prose(st) + "\n")
        i += 1

    tex_doc = (
        "% Official ACL Two-Column Submission Package (compatible with Overleaf / pdfLaTeX)\n"
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[preprint]{acl}\n"
        "\\usepackage{times}\n"
        "\\usepackage{latexsym}\n"
        "\\usepackage[T1]{fontenc}\n"
        "\\usepackage[utf8]{inputenc}\n"
        "\\usepackage{microtype}\n"
        "\\usepackage{graphicx}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{amsmath,amssymb}\n\n"
        f"\\title{{{title}}}\n"
        "\\author{Anonymous ACL Submission}\n\n"
        "\\begin{document}\n"
        "\\maketitle\n\n"
        "\\begin{abstract}\n"
        + "\n".join(abstract_lines)
        + "\n\\end{abstract}\n\n"
        + "\n".join(body_tex)
        + "\n\\end{document}\n"
    )
    out_tex = OUT_DIR / "main.tex"
    out_tex.write_text(tex_doc, encoding="utf-8")
    print(f"Exported official Overleaf ACL package -> {out_tex} ({len(tex_doc)} chars, {fig_idx} figures, {tbl_idx} tables)", flush=True)


if __name__ == "__main__":
    main()
