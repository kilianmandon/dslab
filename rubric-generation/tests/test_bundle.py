"""Renderer integration with the actual unmodified scoring toolkit.

Set SCORING_TOOLKIT when testing a staged standalone checkout.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfReader
from reportlab.pdfgen import canvas
import pymupdf

from rubricgen.bundle import check_runtime, read_bundle_report, write_bundle


TOOLKIT = Path(os.environ.get("SCORING_TOOLKIT", Path(__file__).resolve().parents[2] / "command_line_scoring"))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prepare = self.root / "prepare_exam.py"
        self.prepare.write_text("import argparse\nargparse.ArgumentParser().parse_args()\n")
        self.template = self.root / "examples/minimal_exam/Prompts/prompt.template.txt"
        self.template.parent.mkdir(parents=True)
        self.template.write_text("Scoring prompt template.")

    @unittest.skipUnless((TOOLKIT / "prepare_exam.py").is_file(), "Actual scoring toolkit is required")
    def test_actual_runtime_can_start_without_generating_a_bundle(self):
        check_runtime(TOOLKIT)

    def test_missing_toolkit_or_template_fails_before_startup(self):
        self.prepare.unlink()
        with patch("rubricgen.bundle.subprocess.run") as run, self.assertRaisesRegex(ValueError, "entry point is missing"):
            check_runtime(self.root)
        run.assert_not_called()
        self.prepare.write_text("import argparse\nargparse.ArgumentParser().parse_args()\n")
        for contents in (None, b"\xff"):
            if contents is None:
                self.template.unlink()
            else:
                self.template.write_bytes(contents)
            with self.subTest(contents=contents), patch("rubricgen.bundle.subprocess.run") as run:
                with self.assertRaisesRegex(ValueError, "template is missing or unreadable"):
                    check_runtime(self.root)
                run.assert_not_called()

    def test_missing_font_fails_before_toolkit_startup(self):
        original_is_file = Path.is_file
        with patch.object(Path, "is_file", autospec=True,
                          side_effect=lambda path: False if path.name == "DejaVuSans.ttf" else original_is_file(path)):
            with patch("rubricgen.bundle.subprocess.run") as run, self.assertRaisesRegex(ValueError, "Required Unicode PDF font is missing"):
                check_runtime(self.root)
            run.assert_not_called()

    def test_toolkit_import_failure_reports_the_current_interpreter(self):
        self.prepare.write_text("import deliberately_missing_rubric_runtime_dependency\n")
        with self.assertRaisesRegex(ValueError, "startup failed") as caught:
            check_runtime(self.root)
        self.assertIn(sys.executable, str(caught.exception))
        self.assertIn("deliberately_missing_rubric_runtime_dependency", str(caught.exception))
        self.assertFalse(list(self.root.rglob("__pycache__")))

    def test_toolkit_startup_is_read_only_and_bounded(self):
        with patch("rubricgen.bundle.subprocess.run", side_effect=subprocess.TimeoutExpired("prepare_exam", 30)) as run:
            with self.assertRaisesRegex(ValueError, "timed out after 30 seconds"):
                check_runtime(self.root)
        self.assertEqual(run.call_args.args[0], [sys.executable, "-B", str(self.prepare), "--help"])
        self.assertEqual(run.call_args.kwargs["timeout"], 30)
        self.assertEqual(run.call_args.kwargs["env"]["PYTHONDONTWRITEBYTECODE"], "1")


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
        # A source heading must remain separate from generated rubric criteria.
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
        self.assertNotIn("visual_reference_count", report)
        self.assertIn("Reference answer origin: supplied", text)
        self.assertIn("Answer: 2", text)  # The rule's "Award 2" is a score, not the expected answer.
        self.assertNotIn("Task notes", text)
        self.assertNotIn("Task tags", text)
        self.assertNotIn("Diagnostic source note retained separately.", text)
        saved_draft = json.loads((output / "draft.json").read_text())
        self.assertIn("Diagnostic source note retained separately.", saved_draft["tasks"][0]["review_notes"])
        self.assertNotIn("Exam notes", text)
        self.assertNotIn("Synthetic demonstration only.", text)
        self.assertEqual(saved_draft["review_notes"], simple_draft()["review_notes"])
        self.assertNotIn("UNREVIEWED", text)
        self.assertNotIn("NOT APPROVED", text)
        self.assertNotIn("human review", text)
        self.assertNotIn("review_status", report)
        self.assertNotIn("Not approved", json.dumps(report))
        for obsolete in ("NOTES.txt", "generation_provenance.json", "validation_report.json"):
            self.assertFalse((output / obsolete).exists())
        self.assertFalse((output / "REVIEW.txt").exists())
        provenance = json.loads((output / "provenance.json").read_text())
        self.assertEqual(provenance["validation"], report)
        self.assertEqual(provenance["generation"], {"mode": "synthetic_test"})
        self.assertIn("renderer_sha256", provenance)
        self.assertNotIn("fingerprint_sha256", provenance)
        self.assertEqual(read_bundle_report(output), report)
        summary = json.loads((output / "tag_and_topic_summary.json").read_text())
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

    def test_visual_requirement_tags_do_not_embed_source_images(self):
        source_path = self.root / "image-source.pdf"
        with pymupdf.open(self.source) as source:
            pixels = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
            pixels.clear_with(64)
            source[0].insert_image(pymupdf.Rect(50, 100, 150, 200), pixmap=pixels)
            self.assertTrue(source[0].get_images())
            source.save(source_path)
        draft = simple_draft()
        first = draft["tasks"][0]
        for tag in ("requires_image_input", "requires_image_output", "requires_table_interpretation"):
            first["tags"][tag] = True
        second = copy.deepcopy(first)
        second["task_id"] = "1.b"
        second["criteria"][0].update(criterion_id="1.b.a", name="Second criterion")
        for tag in ("requires_image_input", "requires_image_output", "requires_table_interpretation"):
            second["tags"][tag] = None
        draft["tasks"].append(second)
        draft["expected_total_max_points"] = 4
        output = self.root / "text-rubric"
        report = write_bundle(draft, output, {"exam": source_path, "solutions": source_path}, TOOLKIT, {})
        self.assertEqual(report["rubric_pages"], 1)
        with pymupdf.open(output / "Rubrics/rubric.pdf") as pdf:
            self.assertTrue(all(not page.get_images() for page in pdf))
            text = "\n".join(page.get_text() for page in pdf)
            self.assertIn("exam PDF p. 1", text)
            self.assertIn("solutions PDF p. 1", text)
            self.assertNotIn("1.a.a - Original - 99 points:", text)
            self.assertNotIn("Figure 1", text)
        for role in ("exam", "solutions"):
            self.assertEqual((output / "Sources" / f"{role}.pdf").read_bytes(), source_path.read_bytes())
        provenance = json.loads((output / "provenance.json").read_text())
        self.assertNotIn("visual_references", provenance)

    def test_provenance_keeps_summary_and_hashes_without_duplicate_debug_records(self):
        output = self.root / "compact-provenance"
        source_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()
        fingerprint = {
            "sources": {"exam": {"sha256": source_hash}, "solutions": {"sha256": source_hash}},
            "model": "mock-model", "dpi": 120, "allow_generated_solutions": False,
            "exam_has_solutions": False, "output_language": "en",
            "code_sha256": {"pipeline.py": "internal-code-fingerprint"},
            "schemas_sha256": "internal-schema-fingerprint", "prompts_sha256": "internal-prompt-fingerprint",
        }
        metadata = {
            "fingerprint": fingerprint, "generation_method": "model", "model": "mock-model",
            "reasoning_effort": "low", "response_format": "json_object", "request_timeout_seconds": 600,
            "request_max_output_tokens": 48000,
            "call_count": 3, "correction_count": 1,
            "calls": [{"message": "internal-request-history"}],
            "schema_corrections": [{"message": "internal-correction-history"}],
        }
        report = write_bundle(simple_draft(), output, {"exam": self.source, "solutions": self.source}, TOOLKIT, metadata)
        provenance = json.loads((output / "provenance.json").read_text())
        canonical = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        expected_digest = hashlib.sha256(canonical.encode()).hexdigest()
        self.assertEqual(provenance["fingerprint_sha256"], expected_digest)
        self.assertEqual(provenance["generation"]["model"], "mock-model")
        self.assertEqual(provenance["generation"]["dpi"], 120)
        self.assertEqual(provenance["generation"]["call_count"], 3)
        self.assertEqual(provenance["generation"]["correction_count"], 1)
        self.assertEqual(provenance["generation"]["request_timeout_seconds"], 600)
        self.assertEqual(provenance["generation"]["request_max_output_tokens"], 48000)
        self.assertEqual(provenance["validation"], report)
        self.assertTrue(all(set(check) == {"operation", "returncode"} for check in report["toolkit_checks"]))
        self.assertNotIn("renderer_sha256", provenance)
        self.assertNotIn("internal-", json.dumps(provenance))
        self.assertNotIn("run", provenance)
        self.assertNotIn("calls", report)
        for role in ("exam", "solutions"):
            self.assertEqual(provenance["sources"][role]["sha256"], source_hash)
        expected_artifacts = {
            "draft.json", "Rubrics/rubric.pdf", "rubric_manifest.json", "task_tags_and_topics.json",
            "tag_and_topic_summary.json", "tag_summary.csv", "topic_summary.csv", "exam_config.json",
            "Prompts/prompt.template.txt", "Prompts/prompt.txt",
        }
        self.assertEqual(set(provenance["artifacts"]), expected_artifacts)
        for relative, digest in provenance["artifacts"].items():
            self.assertEqual(digest, hashlib.sha256((output / relative).read_bytes()).hexdigest())
        self.assertEqual(read_bundle_report(output, expected_digest), report)
        with self.assertRaisesRegex(ValueError, "does not match the generation fingerprint"):
            read_bundle_report(output, "different-fingerprint")

    def test_published_bundle_verification_detects_changed_or_missing_artifacts(self):
        output = self.root / "verify-publication"
        report = write_bundle(simple_draft(), output, {"exam": self.source, "solutions": self.source}, TOOLKIT, {})
        provenance = json.loads((output / "provenance.json").read_text())
        paths = list(provenance["artifacts"]) + ["Sources/exam.pdf", "Sources/solutions.pdf"]
        for relative in paths:
            path = output / relative
            original = path.read_bytes()
            with self.subTest(artifact=relative):
                try:
                    path.write_bytes(original + b"modified")
                    with self.assertRaisesRegex(ValueError, "missing or changed"):
                        read_bundle_report(output)
                finally:
                    path.write_bytes(original)
        missing = output / "rubric_manifest.json"
        original = missing.read_bytes()
        missing.unlink()
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            read_bundle_report(output)
        missing.write_bytes(original)
        self.assertEqual(read_bundle_report(output), report)

    def test_invalid_source_page_cannot_publish_output(self):
        for role, key in (("exam", "question_pages"), ("solutions", "solution_pages")):
            with self.subTest(source=role):
                draft = simple_draft()
                draft["tasks"][0][key] = [2]
                output = self.root / f"bad-{role}-page"
                with self.assertRaisesRegex(ValueError, f"nonexistent {role} PDF page"):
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
