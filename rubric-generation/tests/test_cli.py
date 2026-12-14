import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import pymupdf

from rubricgen import cli
from rubricgen.schema import Draft
from rubricgen.taxonomy import TAGS


class CLITests(unittest.TestCase):
    def test_models_lists_exact_ids_without_generation(self):
        provider = types.ModuleType("rubricgen.provider")
        provider.list_models = Mock(return_value=["vision/model-one", "model-two"])
        output = io.StringIO()
        with patch.dict(sys.modules, {"rubricgen.provider": provider}), contextlib.redirect_stdout(output):
            result = cli.main(["models"])
        self.assertEqual(result, 0)
        self.assertEqual(output.getvalue(), "vision/model-one\nmodel-two\n")
        provider.list_models.assert_called_once_with()

    def test_generate_forwards_explicit_inputs(self):
        pipeline = types.ModuleType("rubricgen.pipeline")
        pipeline.run_generation = Mock(return_value={"approved_for_scoring": False})
        with patch.dict(sys.modules, {"rubricgen.pipeline": pipeline}), contextlib.redirect_stdout(io.StringIO()):
            result = cli.main(["generate", "--exam", "exam.pdf", "--exam-has-solutions", "--model", "vision-model",
                               "--output", "run", "--allow-generated-solutions", "--resume"])
        self.assertEqual(result, 0)
        args = pipeline.run_generation.call_args.kwargs
        self.assertEqual(args["exam"], Path("exam.pdf"))
        self.assertEqual(args["model"], "vision-model")
        self.assertTrue(args["exam_has_solutions"])
        self.assertTrue(args["allow_generated"])
        self.assertTrue(args["resume"])
        self.assertEqual(args["reasoning_effort"], "low")
        self.assertEqual(args["timeout"], 600)
        self.assertEqual(args["max_output_tokens"], 48000)

    def test_generate_forwards_custom_output_allowance_and_xhigh(self):
        pipeline = types.ModuleType("rubricgen.pipeline")
        pipeline.run_generation = Mock(return_value={})
        with patch.dict(sys.modules, {"rubricgen.pipeline": pipeline}), contextlib.redirect_stdout(io.StringIO()):
            result = cli.main(["generate", "--exam", "exam.pdf", "--model", "vision-model",
                               "--output", "run", "--max-output-tokens", "72000", "--reasoning-effort", "xhigh"])
        self.assertEqual(result, 0)
        args = pipeline.run_generation.call_args.kwargs
        self.assertEqual(args["max_output_tokens"], 72000)
        self.assertEqual(args["reasoning_effort"], "xhigh")

    def test_generate_rejects_nonpositive_output_allowance_before_generation(self):
        pipeline = types.ModuleType("rubricgen.pipeline")
        pipeline.run_generation = Mock()
        for limit in ("0", "-1"):
            with self.subTest(limit=limit), patch.dict(sys.modules, {"rubricgen.pipeline": pipeline}), contextlib.redirect_stderr(io.StringIO()):
                result = cli.main(["generate", "--exam", "exam.pdf", "--model", "vision-model",
                                   "--output", "run", "--max-output-tokens", limit])
            self.assertEqual(result, 1)
        pipeline.run_generation.assert_not_called()

    def test_generate_accepts_exam_and_solutions_with_model_default_reasoning(self):
        pipeline = types.ModuleType("rubricgen.pipeline")
        pipeline.run_generation = Mock(return_value={})
        with patch.dict(sys.modules, {"rubricgen.pipeline": pipeline}), contextlib.redirect_stdout(io.StringIO()):
            result = cli.main(["generate", "--exam", "exam.pdf", "--model", "vision-model",
                               "--solutions", "solutions.pdf", "--output", "run", "--reasoning-effort", "default"])
        self.assertEqual(result, 0)
        args = pipeline.run_generation.call_args.kwargs
        self.assertEqual(args["exam"], Path("exam.pdf"))
        self.assertEqual(args["solutions"], Path("solutions.pdf"))
        self.assertIsNone(args["reasoning_effort"])

    def test_render_canonical_bundle_draft_without_model_calls(self):
        draft = Draft.model_validate({
            "exam_id": "offline_render", "title": "Editable rubric", "language": "en",
            "expected_total_max_points": 2, "review_notes": ["Source-reviewed correction retained."],
            "tasks": [{
                "task_id": "1.a", "problem_id": "1", "title": "Addition", "question": "Calculate 1 + 1.",
                "max_points": 2, "question_pages": [1], "solution_pages": [1],
                "solution_status": "supplied", "reference_answer": "2",
                "tags": {key: key == "requires_calculations" for key in TAGS},
                "tag_rationale": {key: "Addition only." for key in TAGS},
                "topics": [], "review_notes": [],
                "criteria": [{
                    "criterion_id": "1.a.1", "name": "Sum", "max_points": 2,
                    "rule": "Award 2 for the correct sum, otherwise 0.", "reference_answer": "2",
                    "score_mode": "allowed", "allowed_points": [0, 2],
                }],
            }],
        }).model_dump(mode="json")
        provider = types.ModuleType("rubricgen.provider")
        provider.ModelClient = Mock(side_effect=AssertionError("Offline rendering must not call the provider"))
        provider.list_models = Mock(side_effect=AssertionError("Offline rendering must not query model IDs"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "run" / "bundle"
            bundle.mkdir(parents=True)
            draft_path = bundle / "draft.json"
            draft_bytes = (json.dumps(draft, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            draft_path.write_bytes(draft_bytes)
            exam, solutions = root / "exam.pdf", root / "solutions.pdf"
            for path in (exam, solutions):
                with pymupdf.open() as pdf:
                    pdf.new_page().insert_text((50, 50), "1 + 1 = 2")
                    pdf.save(path)
            destination = root / "rendered"
            toolkit = root / "toolkit"
            with patch.dict(sys.modules, {"rubricgen.provider": provider}), \
                    patch("rubricgen.bundle.write_bundle", return_value={"task_count": 1}) as write_bundle, \
                    contextlib.redirect_stdout(io.StringIO()):
                result = cli.main([
                    "render", "--draft", str(draft_path), "--exam", str(exam),
                    "--solutions", str(solutions), "--output", str(destination), "--toolkit", str(toolkit),
                ])
            self.assertEqual(result, 0)
            write_bundle.assert_called_once_with(
                draft, destination, {"exam": exam, "solutions": solutions}, toolkit,
                {"mode": "offline_render", "call_count": 0, "exam_has_solutions": False, "draft_filename": "draft.json",
                 "draft_sha256": hashlib.sha256(draft_bytes).hexdigest()},
            )
            self.assertEqual(draft_path.read_bytes(), draft_bytes)
            self.assertFalse((root / "run" / "internal").exists())
        provider.ModelClient.assert_not_called()
        provider.list_models.assert_not_called()

    def test_error_message_redacts_key_without_traceback(self):
        provider = types.ModuleType("rubricgen.provider")
        provider.list_models = Mock(side_effect=RuntimeError("Unavailable; secret-example-key must not appear"))
        errors = io.StringIO()
        with patch.dict(sys.modules, {"rubricgen.provider": provider}), patch.dict(os.environ, {"SWISSAI_RESEARCH_API_KEY": "secret-example-key"}), contextlib.redirect_stderr(errors):
            result = cli.main(["models"])
        self.assertEqual(result, 1)
        self.assertIn("[REDACTED]", errors.getvalue())
        self.assertNotIn("secret-example-key", errors.getvalue())
        self.assertNotIn("Traceback", errors.getvalue())

    def test_solution_input_modes_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli._parser().parse_args(["render", "--draft", "draft.json", "--exam", "exam.pdf", "--solutions", "sol.pdf", "--exam-has-solutions", "--output", "out"])


if __name__ == "__main__":
    unittest.main()
