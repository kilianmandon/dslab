"""Remove link annotations (and other annotations) from PDFs so the scoring preflight accepts them.

Chromium turns every <a> in the rendered HTML into a PDF link annotation. A markdown slip by
the formatter such as `[Fe(OH2)6](3+)` becomes a link to the "file" 3+, and the scoring
toolkit's preflight rejects the PDF ("annotations_present"). The visible text is unchanged.

Usage:
    python strip_pdf_links.py command_line_scoring/runs/ --dry-run   # report only
    python strip_pdf_links.py command_line_scoring/runs/             # fix in place
    python strip_pdf_links.py some.pdf other.pdf

Folders are searched recursively, but only PDFs directly inside a folder named RawExams are
touched (e.g. runs/*/bundle/RawExams/exam_001.pdf), so rubrics, sources and the originals in
dataset/pdfs/ are never changed. PDF files given explicitly are always processed.
"""
import argparse
import os
from pathlib import Path

import pymupdf


def strip(path, dry_run):
    doc = pymupdf.open(path)
    found = []
    for page in doc:
        for link in page.get_links():
            found.append((page.number + 1, 'link', link.get('uri') or link.get('file') or link.get('kind')))
        for annot in page.annots() or []:
            found.append((page.number + 1, f'annot:{annot.type[1]}', annot.info.get('content', '')[:40]))
    if found and not dry_run:
        for page in doc:
            for link in page.get_links():
                page.delete_link(link)
            for annot in list(page.annots() or []):
                page.delete_annot(annot)
        tmp = path.with_suffix('.tmp.pdf')
        doc.save(tmp, garbage=3, deflate=True)
        doc.close()
        os.replace(tmp, path)
    else:
        doc.close()
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+', type=Path,
                    help='PDF files, or folders searched recursively for RawExams/*.pdf')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    pdfs = []
    for p in args.paths:
        if p.is_dir():
            pdfs += sorted(f for f in p.rglob('*.pdf') if f.parent.name == 'RawExams' and f.is_file())
        else:
            pdfs.append(p)
    n_fixed = 0
    for pdf in pdfs:
        found = strip(pdf, args.dry_run)
        if found:
            n_fixed += 1
            print(f'{"would fix" if args.dry_run else "fixed"} {pdf}: '
                  + '; '.join(f'p.{p} {kind} {detail!r}' for p, kind, detail in found[:5]))
    print(f'{n_fixed}/{len(pdfs)} PDFs had annotations' + (' (dry run, nothing changed)' if args.dry_run else ''))


if __name__ == '__main__':
    main()