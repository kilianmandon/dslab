import contextlib
import io
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

from rubricgen import cli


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
