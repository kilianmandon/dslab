"""Renderer integration with the actual unmodified scoring toolkit.

Set SCORING_TOOLKIT when testing a staged standalone checkout.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest

from pypdf import PdfReader
from reportlab.pdfgen import canvas

from rubricgen.bundle import write_bundle


TOOLKIT = Path(os.environ.get("SCORING_TOOLKIT", Path(__file__).resolve().parents[2] / "command_line_scoring"))


def simple_draft():
    return {
        "schema_version": 1, "exam_id": "synthetic_renderer", "title": "Synthetic rendering test",
        "language": "en", "expected_total_max_points": 2, "review_notes": ["Synthetic demonstration only."],
        "tasks": [{
            "task_id": "1.a", "problem_id": "1", "title": "A short question", "question": "Show 1 + 1. Literal <b>markup</b> is data.",
            "max_points": 2, "question_pages": [1], "solution_pages": [1], "solution_status": "supplied",
            "reference_answer": "1 + 1 = 2", "tags": {"requires_calculations": True}, "tag_rationale": {"requires_calculations": "An addition is requested."},
            "topics": [], "review_notes": [],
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
        # Source looks like a criterion. Rasterizing its appendix must prevent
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
        self.assertEqual(text.count("Source appendix:"), 1)  # same source used in both roles
        self.assertIn("DRAFT - UNREVIEWED", text)
        summary = json.loads((output / "task_summary.json").read_text())
        self.assertEqual(summary["tags"]["requires_calculations"]["true_count"], 1)
        self.assertEqual(summary["tags"]["requires_image_input"]["unknown_count"], 1)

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
