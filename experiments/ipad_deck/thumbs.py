"""Render step: python3 thumbs.py DECK.pdf PNG_DIR  -> PNG of every slide, and img/thumbs/ for the menu tiles."""
import json,sys,pymupdf
from pathlib import Path
H=Path(__file__).resolve().parent; T=H/'img/thumbs'; T.mkdir(exist_ok=True); R=Path(sys.argv[2]); R.mkdir(exist_ok=True)
ids=json.load(open(H/'data/slide_ids.json')); d=pymupdf.open(sys.argv[1]); assert len(d)==len(ids),(len(d),len(ids))
for i,p in zip(ids,d):
    p.get_pixmap(dpi=96).save(R/f'{i}.png'); r=p.rect
    if len(i)>1 and i!='home': p.get_pixmap(dpi=60,clip=pymupdf.Rect(0,0,r.width,r.height*.89)).save(T/f'{i}.png')
