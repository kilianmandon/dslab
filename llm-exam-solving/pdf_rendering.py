import base64
import mimetypes
import re
import tempfile
import threading
from pathlib import Path

import pypandoc
from playwright.sync_api import sync_playwright

# Point this at a local MathJax install (npm i mathjax@3) to avoid the CDN.
# Set to None to use pandoc's default CDN URL.
MATHJAX_URL = Path('node_modules/mathjax/es5/tex-chtml-full.js').resolve().as_uri()

PANDOC_FORMAT = ('markdown+tex_math_single_backslash+tex_math_dollars'
                 '+lists_without_preceding_blankline+hard_line_breaks+pipe_tables')

CSS = r"""
@page { size: A4; margin: 18mm 17mm 20mm 17mm; }
html { font-size: 10.5pt; }
body {
  max-width: none; margin: 0; padding: 0;
  font-family: "Latin Modern Roman", "CMU Serif", "STIX Two Text", "TeX Gyre Pagella",
               "Charter", "Bitstream Charter", "DejaVu Serif", serif;
  line-height: 1.38; color: #111; hyphens: auto; text-align: left;
  -webkit-print-color-adjust: exact; print-color-adjust: exact;
}
img { max-width: min(100%, 9cm); max-height: 6.5cm; width: auto; height: auto; display: block; margin: 0.6em auto; break-inside: avoid; } figure { margin: 0.8em 0; break-inside: avoid; }
p { margin: 0.45em 0; }
strong { font-weight: 700; }

/* Headings: the first bold-only paragraph of each subtask reads like a heading */
h1, h2, h3, h4 { font-weight: 700; line-height: 1.2; break-after: avoid; margin: 1.1em 0 0.4em; }
h1 { font-size: 1.45em; border-bottom: 1.5px solid #222; padding-bottom: 0.2em; }
h2 { font-size: 1.25em; }
h3 { font-size: 1.1em; }
p:has(> strong:only-child) { break-after: avoid; margin-top: 1em; }
body > p:first-child:has(> strong:only-child) { font-size: 1.3em; border-bottom: 1.2px solid #222;
  padding-bottom: 0.15em; margin: 0 0 0.6em; }

ul, ol { margin: 0.35em 0; padding-left: 1.6em; }
li { margin: 0.18em 0; }
li > p { margin: 0.1em 0; }

/* Display math: centred, never split across pages */
mjx-container[display="true"] { margin: 0.65em 0 !important; break-inside: avoid; }
mjx-container { font-size: 103% !important; }

/* Tables */
table {
  width: 100%; table-layout: auto; border-collapse: collapse; margin: 0.8em 0;
  font-size: 0.86em; line-height: 1.3; break-inside: auto;
}
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td {
  border-top: 0.6px solid #bbb; padding: 0.35em 0.45em;
  vertical-align: top; text-align: left; overflow-wrap: break-word;
}
thead th { border-top: 1.4px solid #222; border-bottom: 1px solid #222; }
tbody tr:last-child td { border-bottom: 1.4px solid #222; }
table mjx-container { font-size: 95% !important; }

code { font-family: "Latin Modern Mono", "DejaVu Sans Mono", monospace; font-size: 0.92em; }
pre { background: #f5f5f5; padding: 0.5em 0.7em; border-radius: 3px; font-size: 0.85em;
      white-space: pre-wrap; break-inside: avoid; }
blockquote { margin: 0.6em 0; padding-left: 0.8em; border-left: 3px solid #ccc; color: #333; }
hr { border: none; border-top: 1px solid #aaa; margin: 1.2em 0; }
"""

# After MathJax has typeset: shrink display equations and tables that are wider
# than the text column instead of letting them run off the page.
FIT_JS = r"""
() => {
  const body = document.body;
  const maxW = body.clientWidth;
  // pandoc fixes column widths from the markdown dash counts; let the browser size them
  document.querySelectorAll('table colgroup').forEach(c => c.remove());
  let shrunk = 0;
  for (const el of document.querySelectorAll('mjx-container[display="true"]')) {
    const w = el.firstElementChild ? el.firstElementChild.getBoundingClientRect().width : el.scrollWidth;
    if (w > maxW) {
      const f = Math.max(0.55, (maxW / w) * 0.98);
      el.style.setProperty('font-size', (f * 103) + '%', 'important');
      shrunk++;
    }
  }
  for (const t of document.querySelectorAll('table')) {
    const w = t.scrollWidth;
    if (w > maxW + 1) {
      const f = Math.max(0.6, (maxW / w) * 0.98);
      t.style.fontSize = (f * 0.86) + 'em';
      shrunk++;
    }
  }
  return shrunk;
}
"""

_render_lock = threading.Lock()

def inline_images(html, artifacts_dir: Path):
    IMG_SRC = re.compile(r'(<img\b[^>]*?\bsrc=")([^"]+)(")')
    ALLOWED_SUFFIXES = ('.png',)
    def sub(m):
        name = Path(m.group(2)).name
        p = artifacts_dir / name
        if not p.is_file() or not p.suffix.lower() in ALLOWED_SUFFIXES:
            return f'{m.group(1)}{m.group(3)} data-missing="{name}"'
        mime = mimetypes.guess_type(p.name)[0]
        b64 = base64.b64encode(p.read_bytes()).decode()
        return f'{m.group(1)}data:{mime};base64,{b64}{m.group(3)}'

    return IMG_SRC.sub(sub, html)

def markdown_to_pdf_chromium(md_text, out_file, artifacts_dir=None):
    extra = ['--standalone', '--metadata', 'pagetitle=Solution']
    extra.append(f'--mathjax={MATHJAX_URL}' if MATHJAX_URL else '--mathjax')
    html = pypandoc.convert_text(md_text, to='html5', format=PANDOC_FORMAT, extra_args=extra)

    if artifacts_dir is not None:
      html = inline_images(html, Path(artifacts_dir))

    html = html.replace('</head>', f'<style>{CSS}</style>\n</head>', 1)
    has_math = 'mathjax' in html.lower()

    with _render_lock, sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        # Load from a file (not set_content) so a local file:// MathJax can be loaded
        with tempfile.NamedTemporaryFile('w', suffix='.html', delete=False, encoding='utf-8') as f:
            f.write(html)
        page.goto(Path(f.name).as_uri(), wait_until='networkidle')
        n_errors = 0
        if has_math:
            try:
                page.wait_for_function('window.MathJax?.startup?.promise', timeout=60_000)
                page.evaluate('MathJax.startup.promise')
                n_errors = page.locator('mjx-merror').count()
            except Exception:
                n_errors = -1
        page.evaluate('document.fonts.ready')
        page.evaluate(FIT_JS)
        page.pdf(path=out_file, prefer_css_page_size=True, print_background=True,
                 display_header_footer=True,
                 header_template='<span></span>',
                 footer_template='<div style="font-size:8pt;width:100%;text-align:center;color:#777;">'
                                 '<span class="pageNumber"></span> / <span class="totalPages"></span></div>')
        browser.close()
    Path(f.name).unlink(missing_ok=True)
    return n_errors