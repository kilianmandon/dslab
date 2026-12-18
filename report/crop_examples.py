#!/usr/bin/env python3
"""Vector versions of the appendix example drawings (Kimi K3.1 Pro, run 2).

example_code/*.py is the model's own code from the run logs (igen_r2_imggen / igen_r2_chem, exams 05 and 08). It is
run unchanged in the solver's sandbox; a hook also saves each figure as PDF. The PNGs of this re-run were
pixel-identical to the originals (17 Dec 2026). Then the drawings are only cropped and arranged:
  ex_newman_*_eclipsed.pdf   the three eclipsed views (120, 0, 240 degrees) side by side
  ex_mo_*_crop.pdf           without empty margins; (generic) without the title
ocdraw's grid() embeds its cells as images, so the single projections are saved from the same newman() calls.

Run: llm-exam-solving/.venv/bin/python report/crop_examples.py
"""
import sys
import tempfile
from pathlib import Path
import numpy as np
import pymupdf
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'llm-exam-solving'))
from code_execution import run_python  # noqa: E402
F = HERE / 'figures'
HOOK = '''
import matplotlib; matplotlib.use("Agg"); matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.figure as _mf
_orig = _mf.Figure.savefig
def _save(self, fname, *a, **k):
    r = _orig(self, fname, *a, **k)
    if str(fname).endswith(".png"): _orig(self, str(fname)[:-4] + ".pdf", *a, **k)
    return r
_mf.Figure.savefig = _save
'''
SINGLE = '\nfor _a, _d in zip(angles, Ds): _d.save(f"/out/single_{_a}.png")\n'


def rerun(name, extra=''):
    out = Path(tempfile.mkdtemp())
    run_python(HOOK + (HERE / 'example_code' / f'{name}.py').read_text() + extra, timeout=120, out_dir=out, allow_output=True)
    return out


def ink(page, clip=None, pad=3):
    """Bounding box of everything that is not white, in points."""
    z, clip = 3, clip or page.rect
    p = page.get_pixmap(matrix=pymupdf.Matrix(z, z), clip=clip, alpha=False)
    a = np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, 3).min(2) < 235
    y, x = np.where(a.any(1))[0], np.where(a.any(0))[0]
    return pymupdf.Rect(p.x / z + x[0] / z - pad, p.y / z + y[0] / z - pad, p.x / z + x[-1] / z + pad, p.y / z + y[-1] / z + pad) & page.rect


def arrange(cells, name):
    """cells: (document, clip); side by side at the same scale, bottoms (captions) aligned."""
    cw, ch = max(c.width for _, c in cells), max(c.height for _, c in cells)
    gap = .18 * cw if len(cells) > 1 else 0
    doc = pymupdf.open()
    page = doc.new_page(width=len(cells) * cw + (len(cells) - 1) * gap, height=ch)
    for i, (src, c) in enumerate(cells):
        x = i * (cw + gap) + (cw - c.width) / 2
        page.show_pdf_page(pymupdf.Rect(x, ch - c.height, x + c.width, ch), src, 0, clip=c)
    doc.save(F / f'{name}.pdf', garbage=4, deflate=True)
    print(name, [round(v) for v in page.rect], 'raster images:', len(page.get_images()))


# Newman projections: 3 x 2 grid in one figure, eclipsed views at (row 0, column 1), (1, 0) and (1, 2)
d = pymupdf.open(rerun('newman_generic') / 'newman_loesung.pdf')
b, rows = ink(d[0]), ((.10, .525), (.535, .955))
cell = lambda r, c: pymupdf.Rect(b.x0 + b.width * c / 3, b.y0 + b.height * rows[r][0], b.x0 + b.width * (c + 1) / 3, b.y0 + b.height * rows[r][1])
arrange([(d, ink(d[0], cell(r, c))) for r, c in ((0, 1), (1, 0), (1, 2))], 'ex_newman_generic_eclipsed')
o = rerun('newman_ocdraw', SINGLE)
docs = [pymupdf.open(o / f'single_{a}.pdf') for a in (120, 0, 240)]
arrange([(d, ink(d[0])) for d in docs], 'ex_newman_ocdraw_eclipsed')

# hexatriene orbitals
d = pymupdf.open(rerun('mo_generic') / 'hueckel_hexatrien.pdf')
b = ink(d[0])
arrange([(d, ink(d[0], pymupdf.Rect(b.x0, b.y0 + .07 * b.height, b.x1, b.y1)))], 'ex_mo_generic_crop')
d = pymupdf.open(rerun('mo_ocdraw') / 'hueckel_hexatrien_loesung.pdf')
arrange([(d, ink(d[0]))], 'ex_mo_ocdraw_crop')
