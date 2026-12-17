"""Exam excerpts and model drawings for the deck -> img/ex_*.png.   python3 assets.py   (needs pymupdf, pillow)"""
from pathlib import Path
import pymupdf
from PIL import Image, ImageChops
H = Path(__file__).resolve().parent; R = H.parents[1]; I = H / 'img'
EX = R / 'llm-exam-solving/exams'; SOL = R / 'rubric-generation/exam_solutions/ac_praktikum_solutions'; OUT = R / 'llm-exam-solving/out'


def crop(pdf, page, box, name):
    pymupdf.open(pdf)[page].get_pixmap(dpi=260, clip=pymupdf.Rect(box)).save(I / f'ex_{name}.png')


def draw(src, name, box=None):
    im = Image.open(src).convert('RGB')
    if box: w, h = im.size; im = im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    b = ImageChops.difference(im, Image.new('RGB', im.size, 'white')).getbbox(); p = 12
    im.crop((max(0, b[0] - p), max(0, b[1] - p), min(im.width, b[2] + p), min(im.height, b[3] + p))).save(I / f'ex_{name}.png')


g = lambda k: next((EX / 'allg_chem_1_oc_image_gen').glob(f'image_gen_{k}_*.pdf'))
crop(g('01'), 1, (78, 82, 400, 280), 'q_names'); crop(g('05'), 2, (70, 132, 520, 390), 'q_newman')
crop(g('06'), 1, (78, 96, 535, 355), 'q_rings'); crop(g('08'), 1, (78, 120, 535, 488), 'q_mo')
crop(EX / 'ac_praktikum/ac_praktikum_2019_S.pdf', 5, (54, 494, 552, 594), 'now_3b')
crop(SOL / 'ac_praktikum_2012_W_solution.pdf', 0, (66, 583, 532, 724), 'old_1c')
crop(SOL / 'ac_praktikum_2012_W_solution.pdf', 1, (66, 70, 532, 282), 'old_1d')
k = lambda t, e, f: next((OUT / f'igen_r2_{t}/kimi').glob(f'image_gen_{e}_*/{f}'))
draw(k('imggen', '05', 'task_01/artifacts/newman_loesung.png'), 'newman_generic'); draw(k('chem', '05', 'task_01/artifacts/newman_loesung.png'), 'newman_ocdraw')
draw(k('chem', '05', 'task_09/artifacts/newman_180_gauche.png'), 'newman_gauche', (.5, .52, 1, .93))
draw(k('imggen', '08', 'task_04/artifacts/hueckel_hexatrien.png'), 'mo_generic'); draw(k('chem', '08', 'task_04/artifacts/hueckel_hexatrien_loesung.png'), 'mo_ocdraw')
draw(k('chem', '01', 'task_00/artifacts/aufgabe_1_strukturformeln.png'), 'structures')
E2 = R / 'experiments/figures/examples'
draw(E2 / 'kimi_chem_aufgabe16b_double_newman.png', 'double_newman'); draw(E2 / 'apertus_chem_aufgabe7_benzene_huckel.png', 'benzene'); draw(E2 / 'apertus_chem_aufgabe7_r1_wrong_but_full_marks.png', 'benzene_wrong')
