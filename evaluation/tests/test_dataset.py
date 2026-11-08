"""Portable shared-dataset inputs, using only authored offline artifacts."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from evaluation.cli import main
from evaluation.inputs import DEFAULT_GRADER_MODEL, load_dataset, load_experiment
from evaluation.report import build_report
from evaluation.shared import ExamError
from evaluation.tests.fixtures import ExperimentFixture, digest, read_json, write_json


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "dataset"
        self.fixture = ExperimentFixture(self.root / "historical")
        self.records = []
        self.add_exam("EXAM_A", "chem2022")
        self.add_sample("EXAM_A", "one", [1.25, 0.25, 1])

    def add_exam(self, exam_id, name):
        original = self.fixture.add_exam(exam_id)
        provenance = read_json(original["provenance"])
        provenance["sources"]["exam"]["original_filename"] = name + ".pdf"
        write_json(original["provenance"], provenance)
        bundle = self.dataset / "rubrics" / exam_id / "bundle"
        shutil.copytree(original["bundle"], bundle)
        for directory in ("Sources", "RawExams", "evals"):
            shutil.rmtree(bundle / directory)
        original["dataset_name"] = name

    def add_sample(self, exam_id, sample_id, points, **updates):
        original = self.fixture.add_sample(exam_id, sample_id, points)
        for source, destination in (
                (original["result"], self.dataset / "scores" / f"{sample_id}.json"),
                (original["provenance"], self.dataset / "scores/.provenance" / f"{sample_id}.json"),
                (original["submission"], self.dataset / "pdfs" / f"{sample_id}.pdf")):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        exam = self.fixture.exams[exam_id]["dataset_name"]
        record = {"sample_id": sample_id, "exam": exam,
                  "exam_pdf": f"/historical/exams/ac_praktikum/{exam}.pdf",
                  "model": "solver-a", "config": {"model": "solver-a", "use_coding": False},
                  "solution_pdf": f"pdfs/{sample_id}.pdf", "status": "ok",
                  "n_tasks_failed": 0, "t_start": len(self.records) + 100}
        record.update(updates)
        self.records.append(record)

    def write(self):
        manifest = self.dataset / "samples.jsonl"
        manifest.write_text("".join(json.dumps(record) + "\n" for record in self.records))
        return manifest

    def load(self):
        self.write()
        return load_dataset(self.dataset)

    def test_multiple_exams_and_repeated_samples_use_native_portable_artifacts(self):
        self.add_sample("EXAM_A", "two", [0, 0, 0])
        self.add_exam("EXAM_B", "chem2023")
        self.add_sample("EXAM_B", "three", [1.5, 0.5, 2], status="partial", n_tasks_failed=1)
        shutil.rmtree(self.fixture.root)
        loaded = self.load()
        self.assertEqual(len(loaded["exams"]), 2)
        self.assertEqual([row["status"] for row in loaded["coverage"]], ["complete"] * 3)
        self.assertEqual(loaded["coverage"][2]["generation_status"], "partial")
        self.assertEqual(loaded["coverage"][2]["n_tasks_failed"], 1)
        self.assertEqual(loaded["samples"][0]["solver_settings"], {"use_coding": False})
        self.assertEqual(loaded["exams"][0]["course_id"], "ac_praktikum")
        self.assertEqual(loaded["exams"][0]["source_verification"]["exam"], "unavailable")
        self.assertIsNone(loaded["config_path"])
        manifest = next(row for row in loaded["inputs"] if row["path"].endswith("samples.jsonl"))
        self.assertEqual(manifest["sha256"], digest(self.dataset / "samples.jsonl"))
        report = build_report(loaded)
        first_exam = next(row for row in report["exam_scores"]
                          if row["exam_id"] == "EXAM_A" and row["category_id"] == "overall")
        self.assertEqual(first_exam["usable_grades"], 2)
        self.assertIsNotNone(first_exam["sample_sd"])

    def test_missing_and_failed_samples_remain_expected(self):
        self.add_sample("EXAM_A", "failed", [0, 0, 0], status="failed", solution_pdf=None)
        (self.dataset / "scores/failed.json").unlink()
        (self.dataset / "scores/.provenance/failed.json").unlink()
        loaded = self.load()
        self.assertEqual(len(loaded["coverage"]), 2)
        self.assertEqual(loaded["coverage"][1]["status"], "missing")
        self.assertEqual(loaded["coverage"][1]["generation_status"], "failed")
        self.assertIsNone(loaded["coverage"][1]["grader_model_source"])

    def test_missing_rubric_is_reported_with_exam_name(self):
        self.records.append({**self.records[0], "sample_id": "other", "exam": "chem2024",
                             "exam_pdf": "/historical/exams/ac_praktikum/chem2024.pdf"})
        with self.assertRaisesRegex(ExamError, "Missing rubric bundles.*chem2024"):
            self.load()

    def test_available_exams_retains_ungraded_samples_and_audits_excluded_exams(self):
        self.add_sample("EXAM_A", "failed", [0, 0, 0], status="failed", solution_pdf=None)
        for name in ("scores/failed.json", "scores/.provenance/failed.json", "pdfs/failed.pdf"):
            (self.dataset / name).unlink()
        self.add_exam("EXAM_B", "chem2023")
        self.add_sample("EXAM_B", "ungraded", [0, 0, 0])
        (self.dataset / "scores/ungraded.json").unlink()
        self.add_exam("EXAM_C", "chem2024")
        self.add_sample("EXAM_C", "no-rubric", [0, 0, 0])
        shutil.rmtree(self.dataset / "rubrics/EXAM_C")
        self.write()

        loaded = load_dataset(self.dataset, available_exams=True)
        self.assertEqual([row["sample_id"] for row in loaded["coverage"]], ["one", "failed"])
        self.assertEqual([row["status"] for row in loaded["coverage"]], ["complete", "missing"])
        self.assertEqual(loaded["coverage"][1]["generation_status"], "failed")
        self.assertEqual(loaded["selection"], {
            "mode": "available_exams", "total_exams": 3, "total_samples": 4,
            "selected_exams": ["chem2022"], "selected_samples": 2, "skipped_samples": 2,
            "skipped_exams": [{"exam": "chem2023", "reason": "no_scores", "samples": 1},
                              {"exam": "chem2024", "reason": "no_rubric", "samples": 1}],
        })
        overall = next(row for row in build_report(loaded)["summary"] if row["category_id"] == "overall")
        self.assertEqual(overall["expected_samples"], 2)
        self.assertEqual(overall["missing_grades"], 1)
        self.assertFalse(overall["grading_complete"])
        with self.assertRaisesRegex(ExamError, "Missing rubric bundles.*chem2024"):
            load_dataset(self.dataset)

    def test_available_exams_does_not_filter_out_invalid_saved_scores(self):
        (self.dataset / "scores/one.json").write_text("{broken json")
        self.write()
        loaded = load_dataset(self.dataset, available_exams=True)
        self.assertEqual(loaded["selection"]["selected_exams"], ["chem2022"])
        self.assertEqual(loaded["coverage"][0]["status"], "invalid")
        self.assertEqual(loaded["task_scores"], [])

    def test_available_exams_preserves_rubric_identity_and_ambiguity_checks(self):
        self.add_exam("EXAM_B", "chem2023")
        sidecar = self.dataset / "scores/.provenance/one.json"
        value = read_json(sidecar)
        value["fingerprint"]["exam_id"] = "EXAM_B"
        write_json(sidecar, value)
        self.write()
        with self.assertRaisesRegex(ExamError, "source exam differs"):
            load_dataset(self.dataset, available_exams=True)
        provenance_path = self.dataset / "rubrics/EXAM_B/bundle/provenance.json"
        provenance = read_json(provenance_path)
        provenance["sources"]["exam"]["original_filename"] = "chem2022.pdf"
        write_json(provenance_path, provenance)
        sidecar.unlink()
        with self.assertRaisesRegex(ExamError, "multiple rubric bundles match"):
            load_dataset(self.dataset, available_exams=True)

    def test_available_exams_fails_clearly_when_nothing_qualifies(self):
        (self.dataset / "scores/one.json").unlink()
        self.write()
        with self.assertRaisesRegex(ExamError, "No exams have both a rubric bundle and a saved score"):
            load_dataset(self.dataset, available_exams=True)

    def test_available_exam_selection_is_published_in_existing_outputs(self):
        self.add_sample("EXAM_A", "pending", [0, 0, 0])
        (self.dataset / "scores/pending.json").unlink()
        self.records.append({**self.records[0], "sample_id": "other", "exam": "chem2024",
                             "exam_pdf": "/historical/exams/ac_praktikum/chem2024.pdf"})
        self.write()
        output = self.root / "available-report"
        stdout = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            code = main(["--dataset", str(self.dataset), "--available-exams", "--output", str(output)])
        self.assertEqual(code, 2)  # The selected exam still has an ungraded expected sample.
        self.assertIn("Selected 1/2 exams; excluded 1 exams (1 samples).", stdout.getvalue())
        selection = read_json(output / "provenance.json")["selection"]
        self.assertEqual(selection["selected_samples"], 2)
        self.assertEqual(selection["skipped_exams"], [{"exam": "chem2024", "reason": "no_rubric", "samples": 1}])
        markdown = (output / "report.md").read_text()
        self.assertIn("Using 1/2 exams with rubrics and saved grades", markdown)
        self.assertLess(markdown.index("## Overall scores"), markdown.index("<summary>Exam selection</summary>"))
        self.assertIn("chem2024 | No rubric bundle | 1", markdown)
        self.assertEqual(len(list(output.iterdir())), 6)

    def test_available_exams_flag_requires_dataset_mode(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(["--config", str(self.fixture.path), "--available-exams", "--output", str(self.root / "report")])
        self.assertEqual(error.exception.code, 2)

    def test_external_rubrics_are_discovered_recursively_without_copying(self):
        self.write()
        external = self.root / "rubric-output"
        nested = external / "course/chem2022"
        nested.parent.mkdir(parents=True)
        shutil.move(self.dataset / "rubrics/EXAM_A", nested)
        shutil.rmtree(self.dataset / "rubrics")
        loaded = load_dataset(self.dataset, rubrics=external)
        self.assertEqual(loaded["coverage"][0]["status"], "complete")
        self.assertEqual(loaded["exams"][0]["bundle_path"], str(nested / "bundle"))
        self.assertFalse((self.dataset / "rubrics").exists())

    def test_missing_sidecar_uses_labelled_glm_default_without_inventing_response_metadata(self):
        (self.dataset / "scores/.provenance/one.json").unlink()
        loaded = self.load()
        sample = loaded["coverage"][0]
        self.assertEqual(sample["status"], "complete")
        self.assertEqual(sample["provenance_status"], "missing")
        self.assertEqual(sample["grader_model"], DEFAULT_GRADER_MODEL)
        self.assertEqual(sample["grader_model_source"], "default")
        self.assertEqual(sample["grading_settings"], {
            "metadata_source": "default", "request": {"deployment": DEFAULT_GRADER_MODEL}})
        self.assertIsNone(sample["submission_sha256"])
        self.assertIsNone(sample["prompt_sha256"])
        self.assertIsNone(sample["reported_grader_model"])
        self.assertTrue(all(row["grader_model"] == DEFAULT_GRADER_MODEL and
                            row["grader_model_source"] == "default" and
                            row["reported_grader_model"] is None for row in loaded["task_scores"]))
        overall = next(row for row in build_report(loaded)["summary"] if row["category_id"] == "overall")
        self.assertEqual(overall["mean_score_fraction"], 0.625)

    def test_declared_shared_settings_do_not_replace_or_mix_with_verified_metadata(self):
        self.add_sample("EXAM_A", "two", [0, 0, 0])
        (self.dataset / "scores/.provenance/two.json").unlink()
        self.write()
        settings = {"deployment": "declared-grader", "reasoning_effort": "low", "max_output_tokens": 1000}
        loaded = load_dataset(self.dataset, grader_settings=settings)
        verified, declared = loaded["coverage"]
        self.assertEqual(verified["provenance_status"], "verified")
        self.assertEqual(verified["grader_model"], "grader-a")
        self.assertEqual(verified["grader_model_source"], "recorded")
        self.assertEqual(verified["reported_grader_model"], "grader-a")
        self.assertEqual(declared["provenance_status"], "missing")
        self.assertEqual(declared["grader_model"], "declared-grader")
        self.assertEqual(declared["grader_model_source"], "declared")
        self.assertIsNone(declared["reported_grader_model"])
        self.assertEqual(declared["grading_settings"], {"metadata_source": "declared", "request": settings})
        self.assertNotEqual(verified["grading_conditions"], declared["grading_conditions"])
        self.assertNotIn("metadata_source", verified["grading_settings"])

    def test_present_invalid_sidecar_never_uses_declared_settings_as_fallback(self):
        sidecar = self.dataset / "scores/.provenance/one.json"
        for invalid in ('{broken json', 'null', '{"schema_version": 1, "result_sha256": "wrong"}'):
            with self.subTest(sidecar=invalid):
                sidecar.write_text(invalid)
                self.write()
                loaded = load_dataset(self.dataset, grader_settings={"deployment": "declared-grader"})
                self.assertEqual(loaded["coverage"][0]["status"], "invalid")
                self.assertEqual(loaded["coverage"][0]["provenance_status"], "invalid")
                self.assertIsNone(loaded["coverage"][0]["grader_model_source"])
                self.assertEqual(loaded["task_scores"], [])

    def test_missing_sidecar_does_not_relax_score_validation_or_explicit_config_mode(self):
        (self.dataset / "scores/.provenance/one.json").unlink()
        result = self.dataset / "scores/one.json"
        data = read_json(result)
        data["grades"][0]["awarded_points"] = 100
        write_json(result, data)
        self.assertEqual(self.load()["coverage"][0]["status"], "invalid")
        self.fixture.samples["one"]["provenance"].unlink()
        strict = load_experiment(self.fixture.write())
        self.assertEqual(strict["coverage"][0]["status"], "invalid")
        self.assertEqual(strict["coverage"][0]["provenance_status"], "missing")
        self.assertIsNone(strict["coverage"][0]["grader_model"])
        self.assertIsNone(strict["coverage"][0]["grader_model_source"])

    def test_cli_reports_missing_provenance_and_accepts_external_rubrics(self):
        self.write()
        (self.dataset / "scores/.provenance/one.json").unlink()
        output = self.root / "declared-report"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = main(["--dataset", str(self.dataset), "--rubrics", str(self.dataset / "rubrics"),
                         "--grader-settings", '{"deployment":"declared-grader","reasoning_effort":"low"}',
                         "--output", str(output)])
        self.assertEqual(code, 0)
        sample = read_json(output / "provenance.json")["samples"][0]
        self.assertEqual(sample["grader_model"], "declared-grader")
        self.assertEqual(sample["provenance_status"], "missing")
        self.assertIn("unverified", (output / "report.md").read_text().lower())
        self.assertIn("provenance_status", (output / "task_scores.csv").read_text().splitlines()[0])

    def test_cli_rejects_invalid_shared_settings_and_dataset_flags_with_config(self):
        self.write()
        for settings in ('null', '[]', '{}', '{"deployment":""}',
                         '{"deployment":"x","deployment":"y"}', '{"deployment":"x","tokens":1e999}'):
            with self.subTest(settings=settings), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                output = self.root / "invalid-report"
                self.assertEqual(main(["--dataset", str(self.dataset), "--grader-settings", settings,
                                       "--output", str(output)]), 1)
                self.assertFalse(output.exists())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(["--config", str(self.fixture.path), "--rubrics", str(self.dataset / "rubrics"),
                  "--output", str(self.root / "invalid-report")])
        self.assertEqual(error.exception.code, 2)

    def test_duplicate_ids_do_not_silently_count_twice(self):
        self.records.append(dict(self.records[0]))
        with self.assertRaisesRegex(ExamError, "Duplicate sample_id"):
            self.load()

    def test_different_settings_and_models_are_distinct_groups(self):
        self.add_sample("EXAM_A", "images", [1, 0, 1],
                        config={"model": "solver-a", "use_coding": False, "image_generation": True})
        self.add_sample("EXAM_A", "coding", [1, 0, 1],
                        config={"model": "solver-a", "use_coding": True})
        self.add_sample("EXAM_A", "model-b", [1, 0, 1], model="solver-b",
                        config={"model": "solver-b", "use_coding": False})
        loaded = self.load()
        self.assertEqual(len({row["solver_group"] for row in loaded["samples"]}), 4)

    def test_mismatched_model_metadata_is_rejected(self):
        self.records[0]["config"]["model"] = "different-model"
        with self.assertRaisesRegex(ExamError, "model differs from config.model"):
            self.load()

    def test_score_from_wrong_exam_is_rejected(self):
        self.add_exam("EXAM_B", "chem2023")
        sidecar = self.dataset / "scores/.provenance/one.json"
        value = read_json(sidecar)
        value["fingerprint"]["exam_id"] = "EXAM_B"
        write_json(sidecar, value)
        with self.assertRaisesRegex(ExamError, "source exam differs"):
            self.load()

    def test_combined_solution_source_needs_explicit_generation_flag(self):
        path = self.dataset / "rubrics/EXAM_A/bundle/provenance.json"
        provenance = read_json(path)
        provenance["sources"]["exam"]["original_filename"] = "chem2022_solution.pdf"
        for flag in (None, False, True):
            with self.subTest(exam_has_solutions=flag):
                provenance["generation"] = {} if flag is None else {"exam_has_solutions": flag}
                write_json(path, provenance)
                if flag is True:
                    self.assertEqual(self.load()["coverage"][0]["status"], "complete")
                else:
                    with self.assertRaisesRegex(ExamError, "source exam differs"):
                        self.load()

    def test_combined_source_alias_preserves_rubric_version_disambiguation(self):
        self.add_exam("EXAM_B", "chem2022_solution")
        path = self.dataset / "rubrics/EXAM_B/bundle/provenance.json"
        provenance = read_json(path)
        provenance["generation"]["exam_has_solutions"] = True
        write_json(path, provenance)
        self.assertEqual(self.load()["coverage"][0]["exam_id"], "EXAM_A")
        (self.dataset / "scores/.provenance/one.json").unlink()
        with self.assertRaisesRegex(ExamError, "multiple rubric bundles match"):
            self.load()

    def test_portable_answer_hash_is_checked(self):
        (self.dataset / "pdfs/one.pdf").write_bytes(b"Different answer")
        sample = self.load()["coverage"][0]
        self.assertEqual(sample["status"], "invalid")
        self.assertIn("dataset submission: SHA256 mismatch", sample["error"])

    def test_missing_portable_answer_and_broken_sidecar_are_invalid(self):
        (self.dataset / "pdfs/one.pdf").unlink()
        self.assertEqual(self.load()["coverage"][0]["status"], "invalid")
        (self.dataset / "scores/.provenance/one.json").write_text("{broken json")
        self.assertEqual(self.load()["coverage"][0]["status"], "invalid")

    def test_paths_cannot_escape_dataset(self):
        self.records[0]["solution_pdf"] = "../elsewhere.pdf"
        with self.assertRaisesRegex(ExamError, "must remain inside"):
            self.load()

    def test_cli_uses_existing_six_outputs_and_preserves_manifest_provenance(self):
        self.write()
        output = self.root / "report"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = main(["--dataset", str(self.dataset), "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual({p.name for p in output.iterdir()},
                         {"task_categories.json", "task_scores.csv", "exam_scores.csv",
                          "summary.csv", "provenance.json", "report.md"})
        provenance = read_json(output / "provenance.json")
        self.assertEqual(provenance["dataset_path"], str(self.dataset))
        self.assertIsNone(provenance["config_path"])
        self.assertFalse((self.dataset / "evaluation.config.json").exists())


if __name__ == "__main__":
    unittest.main()
