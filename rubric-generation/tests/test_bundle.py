"""Renderer integration with the actual unmodified scoring toolkit.

Set SCORING_TOOLKIT when testing a staged standalone checkout.
"""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from pypdf import PdfReader
from reportlab.pdfgen import canvas
import pymupdf

from rubricgen.bundle import write_bundle


TOOLKIT = Path(os.environ.get("SCORING_TOOLKIT", Path(__file__).resolve().parents[2] / "command_line_scoring"))


def simple_draft():
    return {
        "schema_version": 1, "exam_id": "synthetic_renderer", "title": "Synthetic rendering test",
        "language": "en", "expected_total_max_points": 2, "review_notes": ["Synthetic demonstration only."],
        "tasks": [{
            "task_id": "1.a", "problem_id": "1", "title": "A short question", "question": "Show 1 + 1. Literal <b>markup</b> is data.",
            "max_points": 2, "question_pages": [1], "solution_pages": [1], "solution_status": "supplied",
            "reference_answer": "1 + 1 = 2", "tags": {"requires_calculations": True, "requires_image_input": False,
                "requires_image_output": False, "requires_table_interpretation": False},
            "tag_rationale": {"requires_calculations": "An addition is requested."},
            "topics": [], "review_notes": ["Diagnostic source note retained separately."],
            "criteria": [{"criterion_id": "1.a.a", "name": "Sum", "max_points": 2,
                          "rule": "Award 2 for the correct sum, otherwise 0.", "reference_answer": "2",
                          "score_mode": "allowed", "allowed_points": [0, 2], "score_step": None, "dependencies": []}],
        }],
    }


@unittest.skipUnless((TOOLKIT / "prepare_exam.py").is_file(), "Actual scoring toolkit is required")
class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.pdf"
        pdf = canvas.Canvas(str(self.source))
        # Source looks like a criterion. Rasterizing visual references must prevent
        # it being mistaken for an additional generated criterion heading.
        pdf.drawString(50, 750, "1.a.a - Original - 99 points:")
        pdf.drawString(50, 730, "Question and answer: 1 + 1 = 2")
        pdf.save()

    def test_bundle_roundtrips_toolkit_and_keeps_source_provenance(self):
        output = self.root / "bundle"
        report = write_bundle(simple_draft(), output, {"exam": self.source, "solutions": self.source}, TOOLKIT, {"mode": "synthetic_test"})
        self.assertEqual(report["criterion_count"], 1)
        self.assertEqual(report["task_count"], 1)
        self.assertEqual(len(report["toolkit_checks"]), 2)
        self.assertTrue(all(check["returncode"] == 0 for check in report["toolkit_checks"]))
        self.assertFalse(json.loads((output / "exam_config.json").read_text())["approved_for_scoring"])
        self.assertEqual((output / "Sources" / "exam.pdf").read_bytes(), self.source.read_bytes())
        text = "\n".join(page.extract_text() for page in PdfReader(output / "Rubrics" / "rubric.pdf").pages)
        self.assertIn("Literal <b>markup</b> is data.", text)
        self.assertEqual(text.count("1.a.a - Sum - 2 points:"), 1)
        self.assertNotIn("1.a.a - Original - 99 points:", text)
        self.assertNotIn("Source appendix:", text)
        self.assertEqual(report["rubric_pages"], 1)
        self.assertEqual(report["visual_reference_count"], 0)
        self.assertIn("Reference answer origin: supplied", text)
        self.assertIn("Answer: 2", text)  # The rule's "Award 2" is a score, not the expected answer.
        self.assertNotIn("Task notes", text)
        self.assertNotIn("Task tags", text)
        self.assertNotIn("Diagnostic source note retained separately.", text)
        self.assertIn("Diagnostic source note retained separately.", (output / "NOTES.txt").read_text())
        self.assertNotIn("Exam notes", text)
        self.assertNotIn("Synthetic demonstration only.", text)
        self.assertIn("Synthetic demonstration only.", (output / "NOTES.txt").read_text())
        self.assertEqual(json.loads((output / "draft.json").read_text())["review_notes"], simple_draft()["review_notes"])
        self.assertNotIn("UNREVIEWED", text)
        self.assertNotIn("NOT APPROVED", text)
        self.assertNotIn("human review", text)
        self.assertNotIn("review_status", report)
        self.assertNotIn("Not approved", json.dumps(report))
        self.assertTrue((output / "NOTES.txt").is_file())
        self.assertFalse((output / "REVIEW.txt").exists())
        summary = json.loads((output / "task_summary.json").read_text())
        self.assertEqual(summary["tags"]["requires_calculations"]["true_count"], 1)
        self.assertEqual(summary["tags"]["requires_image_input"]["false_count"], 1)

    def test_tasks_flow_together_without_changing_scoring_policies(self):
        draft = simple_draft()
        second = copy.deepcopy(draft["tasks"][0])
        second.update(task_id="1.b", title="Another short question")
        second["criteria"][0].update(criterion_id="1.b.a", name="Next sum", dependencies=["1.a.a"])
        draft["tasks"].append(second)
        draft["expected_total_max_points"] = 4
        output = self.root / "continuous"
        report = write_bundle(draft, output, {"exam": self.source, "solutions": self.source}, TOOLKIT, {})
        self.assertEqual(report["rubric_pages"], 1)
        text = PdfReader(output / "Rubrics/rubric.pdf").pages[0].extract_text()
        for task in draft["tasks"]:
            self.assertIn(task["criteria"][0]["rule"], text)
        self.assertIn("evidence dependencies: 1.a.a", text)
        items = json.loads((output / "rubric_manifest.json").read_text())["items"]
        self.assertEqual([item["rubric_item"] for item in items], ["1.a.a", "1.b.a"])
        self.assertEqual(items[1]["allowed_points"], [0, 2])
        self.assertEqual(items[1]["dependencies"], ["1.a.a"])

    def test_selected_figure_crop_survives_and_shared_figure_is_not_repeated(self):
        with pymupdf.open() as source:
            page = source.new_page(width=200, height=100)
            page.draw_rect(pymupdf.Rect(0, 0, 100, 100), color=None, fill=(1, 0, 0))
            page.draw_rect(pymupdf.Rect(100, 0, 200, 100), color=None, fill=(0, 0, 1))
            # Displayed top half is blue after a clockwise 270-degree rotation.
            page.set_rotation(270)
            source.save(self.source.with_name("figure.pdf"))
        source = self.source.with_name("figure.pdf")
        draft = simple_draft()
        first = draft["tasks"][0]
        first["visual_references"] = [{"source": "exam", "page": 1, "bbox": [0.0, 0.0, 1.0, 0.5], "caption": "Essential blue diagram."}]
        second = copy.deepcopy(first)
        second["task_id"] = "1.b"
        second["criteria"][0].update(criterion_id="1.b.a", name="Second criterion")
        second["visual_references"][0]["source"] = "solutions"  # same PDF bytes
        draft["tasks"].append(second)
        draft["expected_total_max_points"] = 4
        output = self.root / "figures"
        report = write_bundle(draft, output, {"exam": source, "solutions": source}, TOOLKIT, {})
        self.assertEqual(report["visual_reference_count"], 1)
        with pymupdf.open(output / "Rubrics/rubric.pdf") as pdf:
            text = "\n".join(page.get_text() for page in pdf)
            self.assertIn("Essential blue diagram.", text)
            self.assertIn("See Figure 1.", text)
            xrefs = {image[0] for page in pdf for image in page.get_images()}
            self.assertEqual(len(xrefs), 1)
            pixels = pymupdf.Pixmap(pdf, xrefs.pop())
            self.assertEqual(pixels.pixel(pixels.width // 2, pixels.height // 2), (0, 0, 255))
            self.assertAlmostEqual(pixels.width / pixels.height, 1.0, places=2)
        self.assertEqual((output / "Sources/exam.pdf").read_bytes(), source.read_bytes())

    def test_unknown_visual_need_preserves_cited_pages_once(self):
        draft = simple_draft()
        draft["tasks"][0]["tags"]["requires_image_input"] = None
        output = self.root / "fallback"
        report = write_bundle(draft, output, {"exam": self.source, "solutions": self.source}, TOOLKIT, {})
        self.assertEqual(report["visual_reference_count"], 1)
        text = "\n".join(page.extract_text() for page in PdfReader(output / "Rubrics/rubric.pdf").pages)
        self.assertIn("Figure 1", text)
        self.assertNotIn("1.a.a - Original - 99 points:", text)
        figures = json.loads((output / "generation_provenance.json").read_text())["visual_references"]
        self.assertIsNone(figures[0]["bbox"])

    def test_invalid_visual_source_cannot_publish_output(self):
        draft = simple_draft()
        draft["tasks"][0]["visual_references"] = [{"source": "exam", "page": 2, "bbox": None, "caption": "Missing page"}]
        output = self.root / "bad-figure"
        with self.assertRaisesRegex(ValueError, "nonexistent exam figure page"):
            write_bundle(draft, output, {"exam": self.source, "solutions": self.source}, TOOLKIT, {})
        self.assertFalse(output.exists())

    def test_invalid_manifest_cannot_publish_output(self):
        draft = simple_draft()
        draft["tasks"][0]["criteria"][0]["max_points"] = 1
        output = self.root / "invalid"
        with self.assertRaisesRegex(ValueError, "Toolkit compatibility validation failed"):
            write_bundle(draft, output, {"exam": self.source, "solutions": self.source}, TOOLKIT, {})
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".invalid.draft-*")), [])

    def test_existing_output_is_never_overwritten(self):
        output = self.root / "existing"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("existing user work")
        with self.assertRaises(FileExistsError):
            write_bundle(simple_draft(), output, {"exam": self.source}, TOOLKIT, {})
        self.assertEqual(sentinel.read_text(), "existing user work")

    def test_long_heading_fails_without_wrapping_or_publication(self):
        draft = simple_draft()
        draft["tasks"][0]["criteria"][0]["name"] = "Unreasonably long heading " * 30
        with self.assertRaisesRegex(ValueError, "cannot fit on one line"):
            write_bundle(draft, self.root / "long", {"exam": self.source, "solutions": self.source}, TOOLKIT, {})
        self.assertFalse((self.root / "long").exists())

    def test_copied_source_must_match_model_input_fingerprint(self):
        output = self.root / "changed-source"
        metadata = {"fingerprint": {"sources": {"exam": {"sha256": "0" * 64}}}}
        with self.assertRaisesRegex(ValueError, "source changed since generation"):
            write_bundle(simple_draft(), output, {"exam": self.source, "solutions": self.source}, TOOLKIT, metadata)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".changed-source.draft-*")), [])


if __name__ == "__main__":
    unittest.main()
