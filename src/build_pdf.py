"""Compile paper/paper_draft.md into a publication-grade academic PDF via headless Chrome.

Zero external network dependencies: converts LaTeX inline/display math cleanly to
academic HTML/Unicode typography and embeds local figures as file:// URIs.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
import markdown

ROOT = Path("/Users/qixuansun/Desktop/ai reviewer")
MD_PATH = ROOT / "paper" / "paper_draft.md"
HTML_PATH = ROOT / "paper" / "paper_draft.html"
PDF_PATH = ROOT / "paper" / "paper_draft.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def latex_to_html(expr: str, display: bool = False) -> str:
    """Convert clean LaTeX math expressions used in the paper to crisp HTML."""
    s = expr.strip()

    # Protect escaped braces and underscores inside \text{...}
    def _repl_text(m: re.Match) -> str:
        inner = m.group(1).replace(r"\_", "_")
        return f'<span class="m-rm">{inner}</span>'

    s = re.sub(r"\\text\{([^{}]*)\}", _repl_text, s)
    s = re.sub(r"\\mathcal\{A\}", '<span class="m-cal">A</span>', s)
    s = re.sub(r"\\binom\{([^{}]+)\}\{([^{}]+)\}", r"C(\1,\2)", s)
    s = re.sub(r"\\bar\{([^{}]+)\}", r"\1&#772;", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"&radic;\1", s)

    replacements = [
        (r"\\times(?![A-Za-z])", "&times;"),
        (r"\\cdot(?![A-Za-z])", "&middot;"),
        (r"\\pm(?![A-Za-z])", "&plusmn;"),
        (r"\\approx(?![A-Za-z])", "&approx;"),
        (r"\\le(?![A-Za-z])", "&le;"),
        (r"\\ge(?![A-Za-z])", "&ge;"),
        (r"\\implies(?![A-Za-z])", "&rArr;"),
        (r"\\to(?![A-Za-z])", "&rarr;"),
        (r"\\in(?![A-Za-z])", "&isin;"),
        (r"\\chi(?![A-Za-z])", "&chi;"),
        (r"\\rho(?![A-Za-z])", "&rho;"),
        (r"\\beta(?![A-Za-z])", "&beta;"),
        (r"\\kappa(?![A-Za-z])", "&kappa;"),
        (r"\\Delta(?![A-Za-z])", "&Delta;"),
        (r"\\Pr(?![A-Za-z])", '<span class="m-rm">Pr</span>'),
        (r"\\;", "&ensp;"),
        (r"\\\{", "{"),
        (r"\\\}", "}"),
        (r"\\_", "_"),
        (r"\\%", "%"),
        (r"--", "&ndash;"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)

    # Superscripts and subscripts: ^{...}, _{...}, ^x, _x
    s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9\+\-])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)

    cls = "math-display" if display else "math-inline"
    return f'<span class="{cls}">{s}</span>'


def preprocess_markdown(md_text: str) -> str:
    """Extract and convert display/inline math safely while leaving currency ($64.28) intact."""
    placeholders: dict[str, str] = {}
    counter = 0

    def _stash(html: str) -> str:
        nonlocal counter
        key = f"@@MATH{counter}@@"
        counter += 1
        placeholders[key] = html
        return key

    # 1. Display math $$...$$
    def _disp(m: re.Match) -> str:
        return _stash(f'<div class="math-block">{latex_to_html(m.group(1), display=True)}</div>')

    text = re.sub(r"\$\$([\s\S]*?)\$\$", _disp, md_text)

    # 2. Protect explicitly escaped USD currency amounts (\$140.61) without disturbing math ($1.50$, $0.0002$)
    text = re.sub(r"\\\$", "@@DOLLAR@@", text)

    # 3. Inline math $...$ (single line, non-empty, not starting/ending with space)
    def _inl(m: re.Match) -> str:
        inner = m.group(1)
        return _stash(latex_to_html(inner, display=False))

    text = re.sub(r"\$([^\n$]+?)\$", _inl, text)

    # Restore currency dollar signs
    text = text.replace("@@DOLLAR@@", "$")

    # Convert markdown to HTML
    html_body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "smarty"],
    )

    # Restore math HTML
    for k, v in placeholders.items():
        html_body = html_body.replace(k, v)

    return html_body


def postprocess_html(body: str) -> str:
    """Structure official ACL two-column layout: full-width title, col-1 abstract, full-width figures & tables."""
    # Consume figure + following italic caption <p><em>...</em></p> cleanly without duplicating alt text
    def _fig_cap_wrap(m: re.Match) -> str:
        alt = m.group(1)
        src = m.group(2)
        cap = m.group(3)
        return (
            f'<figure class="paper-figure">'
            f'<img src="{src}" alt="{alt}" />'
            f'<figcaption>{cap}</figcaption>'
            f'</figure>'
        )

    body = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]*)"\s*/?></p>\s*<p>(?:<em>)?(<strong>(?:Supplementary\s+)?Fig\.\s+\d+[\s\S]*?)(?:</em>)?</p>',
        _fig_cap_wrap,
        body,
    )

    def _fig_wrap(m: re.Match) -> str:
        alt = m.group(1)
        src = m.group(2)
        return (
            f'<figure class="paper-figure">'
            f'<img src="{src}" alt="{alt}" />'
            f'<figcaption>{alt}</figcaption>'
            f'</figure>'
        )

    body = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]*)"\s*/?></p>',
        _fig_wrap,
        body,
    )

    # Remove standalone <hr /> dividers from markdown so ACL two-column flow stays seamless
    body = re.sub(r"<hr\s*/?>", "", body)

    # Style the title & author metadata block before <h2>Abstract</h2>
    parts = body.split("<h2>Abstract</h2>", 1)
    if len(parts) == 2:
        header_part, rest = parts
        header_part = f'<header class="paper-header">{header_part}</header>'
        abs_split = rest.split("<h2>", 1)
        if len(abs_split) == 2:
            abs_html = f'<section class="abstract-box"><h2>Abstract</h2>{abs_split[0]}</section>'
            body = header_part + abs_html + "<h2>" + abs_split[1]
        else:
            body = header_part + "<h2>Abstract</h2>" + rest

    # Wrap tables cleanly for full double-column width
    body = body.replace("<table>", '<div class="table-wrap"><table>').replace(
        "</table>", "</table></div>"
    )
    body = re.sub(
        r'<p><strong>((?:Supplementary\s+)?Table\s+\d+\s*[|:][\s\S]*?)</strong></p>\s*<div class="table-wrap">',
        r'<div class="table-wrap"><p class="table-caption"><strong>\1</strong></p>',
        body,
    )
    return body


CSS = """
@page {
  size: A4;
  margin: 2.5cm 2.5cm 2.5cm 2.5cm;
  @bottom-center {
    content: counter(page);
    font-family: "Times New Roman", "Nimbus Roman", Georgia, serif;
    font-size: 9pt;
    color: #222;
  }
}

* { box-sizing: border-box; }
body {
  font-family: "Times New Roman", "Nimbus Roman", "STIXGeneral", Georgia, serif;
  font-size: 9.6pt;
  line-height: 1.32;
  color: #111;
  margin: 0;
  padding: 0;
  text-align: justify;
  hyphens: auto;
  column-count: 2;
  column-gap: 0.6cm;
  column-fill: balance;
}

.paper-header {
  column-span: all;
  text-align: center;
  margin: 0 0 14pt 0;
  padding: 2pt 8pt 10pt 8pt;
}
.paper-header h1 {
  font-size: 14.5pt;
  line-height: 1.22;
  font-weight: 700;
  margin: 0 0 8pt 0;
  text-align: center;
  color: #000;
}
.paper-header p {
  font-size: 10.5pt;
  font-weight: 700;
  color: #111;
  margin: 2pt 0;
  text-align: center;
}

.abstract-box {
  margin: 0 4pt 10pt 4pt;
  padding: 0 4pt 4pt 4pt;
  font-size: 9.1pt;
  line-height: 1.28;
}
.abstract-box h2 {
  font-size: 11pt;
  font-weight: 700;
  margin: 0 0 5pt 0;
  border: none;
  color: #000;
  text-align: center;
}
.abstract-box p { margin: 0 0 5pt 0; }

h2 {
  font-size: 11pt;
  font-weight: 700;
  color: #000;
  margin: 11pt 0 4.5pt 0;
  padding: 0;
  border: none;
  page-break-after: avoid;
  break-after: avoid;
  text-align: left;
}
h3 {
  font-size: 10pt;
  font-weight: 700;
  color: #111;
  margin: 8.5pt 0 3pt 0;
  page-break-after: avoid;
  break-after: avoid;
  text-align: left;
}
p { margin: 0 0 5.5pt 0; }
ul, ol { margin: 2pt 0 5.5pt 0; padding-left: 14pt; }
li { margin-bottom: 2.5pt; }

blockquote {
  margin: 5pt 0 6.5pt 0;
  padding: 4pt 8pt;
  background: #f8f9fa;
  border-left: 2pt solid #0072B2;
  font-size: 9pt;
  color: #111;
}

code {
  font-family: "Menlo", "Consolas", "Courier New", monospace;
  font-size: 7.8pt;
  background: #f2f4f7;
  padding: 0.4pt 2pt;
  border-radius: 1.5pt;
  color: #111;
}

/* ACL Booktabs-style Full-Width Tables (table*) */
.table-wrap {
  column-span: all;
  margin: 8pt 0 10pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}
.table-caption {
  margin: 0 0 3.5pt 0;
  font-size: 8.6pt;
  text-align: left;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 7.6pt;
  line-height: 1.22;
  text-align: left;
}
thead tr {
  border-top: 1.3pt solid #000;
  border-bottom: 0.75pt solid #000;
  background: #fafafa;
}
th {
  padding: 3.5pt 3.5pt;
  font-weight: 700;
  color: #000;
  vertical-align: bottom;
}
td {
  padding: 2.8pt 3.5pt;
  border-bottom: 0.3pt solid #e0e0e0;
  vertical-align: top;
}
tbody tr:last-child td {
  border-bottom: 1.3pt solid #000;
}

/* ACL Full-Width Figures (figure*) */
figure.paper-figure {
  column-span: all;
  margin: 8pt 0 10pt 0;
  padding: 3pt 0;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
  border: none;
  background: #ffffff;
}
figure.paper-figure img {
  width: 100%;
  max-height: 4.9in;
  object-fit: contain;
  display: block;
  margin: 0 auto 4pt auto;
}
figure.paper-figure figcaption {
  font-size: 8.4pt;
  line-height: 1.28;
  color: #222;
  text-align: justify;
  padding: 0 2pt;
}

/* Math typography */
.math-inline {
  font-family: "Times New Roman", "Georgia", serif;
  font-style: italic;
  white-space: nowrap;
}
.math-display {
  font-family: "Times New Roman", "Georgia", serif;
  font-style: italic;
}
.math-block {
  text-align: center;
  margin: 7pt 0;
  padding: 5pt 8pt;
  background: #fafafa;
  border-radius: 3pt;
  font-size: 9.2pt;
  overflow-x: auto;
}
.m-rm { font-style: normal; font-family: "Times New Roman", serif; }
.m-cal { font-style: italic; font-weight: 700; font-family: "Georgia", serif; }
sup, sub { font-size: 72%; line-height: 0; }

a { color: #1d4e89; text-decoration: none; }
"""


def build_pdf(md_path: Path = MD_PATH, html_path: Path = HTML_PATH, pdf_path: Path = PDF_PATH) -> None:
    md_text = md_path.read_text(encoding="utf-8")
    body = preprocess_markdown(md_text)
    body = postprocess_html(body)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Moving Targets in Automated Peer Review</title>
  <style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""
    html_path.write_text(full_html, encoding="utf-8")

    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        f"--print-to-pdf={pdf_path}",
        "--no-pdf-header-footer",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not pdf_path.exists():
        print("Chrome stderr:", res.stderr, file=sys.stderr)
        raise RuntimeError(f"PDF build failed (code={res.returncode})")
    print(f"Built PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
