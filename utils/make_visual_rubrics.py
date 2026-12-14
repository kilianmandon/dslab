#!/usr/bin/env python3
"""Re-render generated rubrics with a stricter "actual drawing required" rule.

For every task tagged requires_image_output=true, each criterion rule is extended:
  - the "0 points:" line additionally covers a requested structure/diagram given only as text;
  - every credit line requires the drawing to be present and judged from the image.
Other tasks are left unchanged. The modified draft.json is re-rendered offline with
`rubricgen render` (no model calls), so rubric PDF, manifest and provenance hashes agree.

Usage (from the repo root, with the rubric generator's interpreter):
    rubric-generation/.venv/bin/python utils/make_visual_rubrics.py \
        --src rubric-generation/out/rubrics/allg_chem_1_oc_image_gen \
        --dst rubric-generation/out/rubrics_visual/allg_chem_1_oc_image_gen \
        --sources rubric-generation/exam_solutions/allg_chem_1_oc_image_gen_solutions
Existing destination bundles are skipped (render refuses to overwrite).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ZERO_CLAUSE = (" Also 0 points if a structure, projection, diagram or graph that this criterion asks for "
               "is given only as text (e.g. SMILES, condensed or line formula, verbal or ASCII description) "
               "instead of an actual drawing.")
CREDIT_CLAUSE = (" Any structure, projection, diagram or graph required here must be an actual drawing in the "
                 "submission; judge its correctness from the drawn image itself, not from captions or "
                 "accompanying text, and score what is drawn if they disagree.")
STEP_NOTE = ("Visual requirement: credit for a structure, projection, diagram or graph that this criterion asks "
             "for requires an actual drawing, judged from the image itself (not captions or accompanying text); "
             "a text-only substitute (SMILES, condensed formula, description) earns 0 for that part.")
MARK = "actual drawing"


def patch_rule(rule: str, mode: str) -> str:
    if MARK in rule:
        return rule
    lines = rule.split("\n")
    is_scored = [bool(re.match(r"^\s*[\d.]+\s+points?\s*:", l)) for l in lines]
    if mode != "allowed" and not all(is_scored):
        return rule.rstrip() + "\n" + STEP_NOTE
    out = []
    for line in lines:
        m = re.match(r"^\s*([\d.]+)\s+points?\s*:", line)
        if m and float(m.group(1)) == 0:
            out.append(line.rstrip() + ZERO_CLAUSE)
        else:
            out.append(line.rstrip() + CREDIT_CLAUSE)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder with <exam>_solution/bundle")
    ap.add_argument("--dst", required=True, type=Path, help="new folder for the re-rendered bundles")
    ap.add_argument("--sources", required=True, type=Path, help="folder with the original <exam>_solution.pdf files")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    failures = 0
    for bundle in sorted(args.src.glob("*_solution/bundle")):
        name = bundle.parent.name
        out_dir = args.dst / name
        if (out_dir / "bundle").exists():
            print(f"{name}: exists, skipped")
            continue
        draft = json.loads((bundle / "draft.json").read_text(encoding="utf-8"))
        prov = json.loads((bundle / "provenance.json").read_text(encoding="utf-8"))
        pdf = args.sources / f"{name}.pdf"
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != prov["sources"]["exam"]["sha256"]:
            sys.exit(f"{name}: {pdf} differs from the source recorded in the bundle")
        if "solutions" in prov["sources"] and prov["sources"]["solutions"]["sha256"] != prov["sources"]["exam"]["sha256"]:
            sys.exit(f"{name}: separate solutions PDF not supported by this script")
        n_tasks = n_crit = 0
        for task in draft["tasks"]:
            if task["tags"].get("requires_image_output") is not True:
                continue
            n_tasks += 1
            for c in task["criteria"]:
                new = patch_rule(c["rule"], c["score_mode"])
                n_crit += new != c["rule"]
                c["rule"] = new
        out_dir.mkdir(parents=True, exist_ok=True)
        new_draft = out_dir / "draft_visual.json"
        new_draft.write_text(json.dumps(draft, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        cmd = [sys.executable, "-m", "rubricgen.cli", "render", "--draft", str(new_draft.resolve()),
               "--exam", str(pdf.resolve()), "--exam-has-solutions", "--output", str((out_dir / "bundle").resolve())]
        r = subprocess.run(cmd, cwd=root / "rubric-generation", capture_output=True, text=True)
        status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"
        failures += r.returncode != 0
        print(f"{name}: {n_tasks} drawing tasks, {n_crit} criteria patched, render {status}")
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:], sep="\n")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
