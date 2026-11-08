"""Invoke the public CLI without credentials, network access, or optional packages."""
from __future__ import annotations

import csv
import html
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation.tests.fixtures import ExperimentFixture, digest, read_json, write_json


ROOT = Path(__file__).resolve().parents[2]
SCORED_OUTPUTS = {"task_categories.json", "task_scores.csv", "exam_scores.csv",
                  "summary.csv", "provenance.json", "report.md"}
INDEX_OUTPUTS = {"task_categories.json", "provenance.json", "report.md"}


class CLITests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fixture = ExperimentFixture(self.root / "inputs")
        self.fixture.add_exam("EXAM_A")
        self.sample = self.fixture.add_sample("EXAM_A", "sample-1", [1.25, 0.25, 1])
        self.experiment = self.fixture.write()
        self.output = self.root / "report"

    def invoke(self, *extra):
        return subprocess.run([sys.executable, "-B", "-m", "evaluation",
                               "--config", str(self.experiment), "--output", str(self.output), *extra],
                              cwd=ROOT, capture_output=True, text=True, timeout=30)

    def assert_artifact_hashes(self, expected):
        provenance = json.loads((self.output / "provenance.json").read_text())
        self.assertEqual(set(provenance["artifacts"]), expected - {"provenance.json"})
        for name, expected_hash in provenance["artifacts"].items():
            self.assertEqual(digest(self.output / name), expected_hash, name)
        return provenance

    def test_complete_report_contains_all_documented_outputs(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual({p.name for p in self.output.iterdir()}, SCORED_OUTPUTS)
        index = json.loads((self.output / "task_categories.json").read_text())
        tasks = index["tasks"]
        self.assertEqual(len(tasks), 2)
        categories = {row["category_id"]: row for row in index["categories"]}
        self.assertEqual(categories["overall"]["members"],
                         [{"exam_id": "EXAM_A", "task_id": task["task_id"]} for task in tasks])
        for filename in ("exam_scores.csv", "summary.csv"):
            with (self.output / filename).open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            overall = next(row for row in rows if row["category_id"] == "overall")
            self.assertEqual(float(overall["mean_score_fraction"]), 0.625)
            self.assertEqual(int(overall["usable_grades"]), 1)
            self.assertEqual(overall["grading_complete"], "True")
            self.assertEqual(overall["grader_model_source"], "recorded")
            for old_name in ("completed_samples", "missing_samples", "invalid_samples", "complete",
                             "other_grader_samples", "reported_grader_model", "scored_exams", "eligible_exams"):
                self.assertNotIn(old_name, overall)
            if filename == "summary.csv":
                self.assertEqual(int(overall["exams_with_usable_grades"]), 1)
                self.assertEqual(int(overall["exams_with_category_tasks"]), 1)
        provenance = self.assert_artifact_hashes(SCORED_OUTPUTS)
        self.assertEqual(provenance["samples"][0]["sample_id"], "sample-1")
        self.assertNotIn("runs", provenance)
        for filename in ("datasets.json", "tasks.jsonl", "category_scores.csv", "coverage.csv"):
            self.assertFalse((self.output / filename).exists())
        with (self.output / "task_scores.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames.count("sample_id"), 1)
            self.assertNotIn("run_id", reader.fieldnames)
            self.assertNotIn("reported_grader_model", reader.fieldnames)
            self.assertIn("grader_model_source", reader.fieldnames)
            scores = list(reader)
        self.assertEqual(len(scores), 2)
        self.assertEqual(sum(float(row["awarded_points"]) for row in scores), 2.5)
        markdown = (self.output / "report.md").read_text()
        self.assertIn("62.5", markdown)
        self.assertLess(len(markdown.split("## Generation outcomes")[0].split()), 100)
        headers = [line for line in markdown.splitlines() if line.startswith("| Solver |")]
        metric_headers = [line for line in headers if "Mean score" in line]
        self.assertEqual(len(metric_headers), 2)
        for header in metric_headers:
            self.assertTrue(header.endswith("| Exams with usable grades | Usable grades | Mean score | Grading complete |"))
            self.assertTrue(header.startswith("| Solver | Solver settings |"))
            self.assertNotIn("| Grader |", header)
            self.assertNotIn("| Grading setup |", header)
            self.assertNotIn("| Complete |", header)
        self.assertNotIn("Solver setup", markdown)
        self.assertNotIn(provenance["samples"][0]["solver_group"][:8], markdown)
        self.assertEqual(markdown.count("grader-a"), 1)
        self.assertLess(markdown.index("## Generation outcomes"), markdown.index("## Overall scores"))

    def test_multiple_grading_conditions_remain_distinguishable(self):
        second = self.fixture.add_sample("EXAM_A", "sample-2", [0, 0, 0])
        provenance = read_json(second["provenance"])
        provenance["fingerprint"]["request"]["reasoning_effort"] = "high"
        write_json(second["provenance"], provenance)
        self.fixture.write()
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        markdown = (self.output / "report.md").read_text()
        headers = [line for line in markdown.splitlines() if "Mean score" in line and line.startswith("| Solver |")]
        for header in headers:
            self.assertIn("| Grader |", header)
            self.assertIn("| Grading setup |", header)
        with (self.output / "summary.csv").open(newline="") as stream:
            overall = [row for row in csv.DictReader(stream) if row["category_id"] == "overall"]
        self.assertEqual(len(overall), 2)
        self.assertEqual({row["grader_model"] for row in overall}, {"grader-a"})
        self.assertEqual(len({row["grading_conditions"] for row in overall}), 2)
        for row in overall:
            self.assertIn(row["grading_conditions"][:8], markdown)

    def test_existing_output_is_preserved(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("Do not replace me.\n")
        result = self.invoke()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(sentinel.read_text(), "Do not replace me.\n")
        self.assertEqual({p.name for p in self.output.iterdir()}, {"keep.txt"})

    def test_course_metadata_and_summary_use_existing_output_files(self):
        self.fixture.experiment["exams"][0]["course_id"] = "ac_praktikum"
        self.fixture.write()
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual({p.name for p in self.output.iterdir()}, SCORED_OUTPUTS)
        for filename in ("task_scores.csv", "exam_scores.csv"):
            with (self.output / filename).open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row["course_id"] == "ac_praktikum" for row in rows))
        with (self.output / "summary.csv").open(newline="") as stream:
            row = next(row for row in csv.DictReader(stream) if row["category_id"] == "course:ac_praktikum")
        self.assertEqual(float(row["mean_score_fraction"]), 0.625)
        self.assertIn("Course: ac_praktikum", (self.output / "report.md").read_text())

    def test_generation_outcomes_and_settings_remain_visible_in_existing_outputs(self):
        self.sample["metadata"].update(solver_settings={"use_coding": False},
                                        generation_status="partial", n_tasks_failed=1)
        failed = self.fixture.add_sample("EXAM_A", "failed-2", [0, 0, 0],
                                         solver_settings={"use_coding": True})
        failed["metadata"].update(generation_status="failed", n_tasks_failed=2)
        failed["result"].unlink()
        self.fixture.write()
        result = self.invoke()
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        coverage = self.assert_artifact_hashes(SCORED_OUTPUTS)["samples"]
        self.assertEqual([(row["generation_status"], row["status"]) for row in coverage],
                         [("partial", "complete"), ("failed", "missing")])
        with (self.output / "task_scores.csv").open(newline="") as stream:
            scores = list(csv.DictReader(stream))
        self.assertTrue(all(row["generation_status"] == "partial" and row["n_tasks_failed"] == "1"
                            for row in scores))
        report = html.unescape((self.output / "report.md").read_text())
        self.assertIn("Generation status: 0 ok; 1 partial; 1 failed; 0 unrecorded.", report)
        self.assertIn('"use_coding": false', report)
        self.assertIn('"use_coding": true', report)
        self.assertIn("Partial answers can still have usable grades", report)
        self.assertIn("failed-2", report)
        for section in ("Overall scores", "Category scores", "Generation outcomes"):
            contents = report.split(f"## {section}\n", 1)[1].split("\n## ", 1)[0]
            self.assertIn("| Solver | Solver settings |", contents)
            self.assertIn('| solver-a | {"use_coding": false} |', contents)
            self.assertIn('| solver-a | {"use_coding": true} |', contents)
        before_generation = report.split("## Generation outcomes", 1)[0]
        self.assertEqual(before_generation.count("<details>"), before_generation.count("</details>"))
        self.assertNotIn("<summary>Solver settings and generation outcomes</summary>", report)
        for sample in coverage:
            self.assertNotIn(sample["solver_group"][:8], report)

    def test_missing_result_publishes_coverage_and_returns_two(self):
        self.sample["result"].unlink()
        result = self.invoke()
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual({p.name for p in self.output.iterdir()}, SCORED_OUTPUTS)
        coverage = self.assert_artifact_hashes(SCORED_OUTPUTS)["samples"]
        self.assertEqual(coverage[0]["status"], "missing")
        with (self.output / "task_scores.csv").open(newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream)), [])
        with (self.output / "summary.csv").open(newline="") as stream:
            overall = next(row for row in csv.DictReader(stream) if row["category_id"] == "overall")
        self.assertEqual(overall["mean_score_fraction"], "")
        self.assertEqual(int(overall["expected_samples"]), 1)
        self.assertEqual(int(overall["missing_grades"]), 1)
        report = (self.output / "report.md").read_text()
        self.assertIn("sample-1", report)
        self.assertIn("missing", report)
        self.assertIn(coverage[0]["error"], report)

    def test_invalid_result_publishes_coverage_and_returns_two(self):
        self.sample["provenance"].unlink()
        result = self.invoke()
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        coverage = self.assert_artifact_hashes(SCORED_OUTPUTS)["samples"]
        self.assertEqual(coverage[0]["status"], "invalid")
        report = (self.output / "report.md").read_text()
        self.assertIn("sample-1", report)
        self.assertIn("invalid", report)

    def test_fatal_manifest_error_does_not_publish_output(self):
        self.fixture.experiment["samples"][0]["exam_id"] = "NO_SUCH_EXAM"
        self.fixture.write()
        result = self.invoke()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertFalse(self.output.exists())

    def test_index_only_command_publishes_categories_without_scores(self):
        self.fixture.experiment["samples"] = []
        self.fixture.write()
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual({p.name for p in self.output.iterdir()}, INDEX_OUTPUTS)
        index = json.loads((self.output / "task_categories.json").read_text())
        self.assertEqual(len(index["tasks"]), 2)
        self.assertTrue(index["categories"])
        self.assertEqual(self.assert_artifact_hashes(INDEX_OUTPUTS)["samples"], [])


class LocalPilotTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "rubric-generation/runs/ac-practical/bundle/provenance.json").is_file()
                         and (ROOT / "command_line_scoring/examples/ac_practical_swissai/evals/Exam001.json").is_file()
                         and (ROOT / "command_line_scoring/examples/ac_practical_swissai/evals/.provenance/Exam001.json").is_file(),
                         "Optional ignored AC pilot artifacts are not present")
    def test_existing_ac_pilot_reproduces_known_stored_score_totals(self):
        from evaluation.inputs import load_experiment
        from evaluation.report import build_report
        from evaluation.tests.fixtures import write_json

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ac-pilot.config.json"
            bundle = ROOT / "rubric-generation/runs/ac-practical/bundle"
            scoring = ROOT / "command_line_scoring/examples/ac_practical_swissai"
            exam_id = json.loads((bundle / "task_tags_and_topics.json").read_text())["exam_id"]
            write_json(path, {
                "schema_version": 1, "experiment_id": "local-ac-pilot",
                "exams": [{"exam_id": exam_id, "bundle": str(bundle),
                           "scoring_config": str(scoring / "exam_config.json")}],
                "samples": [{"sample_id": "pilot-1", "exam_id": exam_id, "solver_model": "unknown",
                             "result": str(scoring / "evals/Exam001.json")}],
            })
            loaded = load_experiment(path)
            report = build_report(loaded)
            self.assertEqual(len(loaded["tasks"]), 24)
            self.assertEqual(sum(len(t["criterion_ids"]) for t in loaded["tasks"]), 53)
            self.assertEqual(loaded["coverage"][0]["status"], "complete")
            categories = {row["category_id"]: row for row in report["category_scores"]}
            self.assertEqual(categories["overall"]["awarded_points"], 114)
            self.assertEqual(categories["overall"]["max_points"], 118)
            self.assertEqual(categories["tag:requires_calculations"]["awarded_points"], 52)
            self.assertEqual(categories["tag:requires_calculations"]["max_points"], 52)
            self.assertEqual(categories["tag:requires_explanation"]["awarded_points"], 44)
            self.assertEqual(categories["tag:requires_explanation"]["max_points"], 48)
            self.assertIsNone(categories["tag:requires_image_input"]["score_fraction"])


class DemoTests(unittest.TestCase):
    def test_demo_creates_two_exam_five_sample_experiment_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "demo"
            command = [sys.executable, "-B", "-m", "evaluation.demo", "--output", str(output)]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            experiment = json.loads((output / "evaluation.config.json").read_text())
            self.assertEqual(len(experiment["exams"]), 2)
            self.assertEqual(len(experiment["samples"]), 5)
            self.assertEqual({sample["solver_model"] for sample in experiment["samples"]},
                             {"solver-a", "solver-b"})
            self.assertTrue(all("strategy" not in sample for sample in experiment["samples"]))
            summary_path = output / "report/summary.csv"
            with summary_path.open(newline="") as stream:
                rows = csv.DictReader(stream)
                self.assertNotIn("strategy", rows.fieldnames)
                overall = {row["solver_model"]: row for row in rows if row["category_id"] == "overall"}
            self.assertEqual(float(overall["solver-a"]["mean_score_fraction"]), 0.375)
            self.assertEqual(float(overall["solver-b"]["mean_score_fraction"]), 0.75)
            self.assertEqual(int(overall["solver-a"]["usable_grades"]), 3)
            self.assertEqual(int(overall["solver-b"]["usable_grades"]), 2)
            previous = digest(summary_path)
            repeated = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(repeated.returncode, 1, repeated.stdout + repeated.stderr)
            self.assertEqual(digest(summary_path), previous)


if __name__ == "__main__":
    unittest.main()
