"""Author a small synthetic experiment and evaluate its solution samples."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .cli import main as evaluate
from .tests.fixtures import ExperimentFixture


def main(argv=None):
    parser = argparse.ArgumentParser(description="Create an entirely synthetic two-exam evaluation demo.")
    parser.add_argument("--output", required=True, type=Path, help="New workspace for fixture inputs and report")
    args = parser.parse_args(argv)
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        fixture = ExperimentFixture(args.output)
        fixture.add_exam("SYNTHETIC_A")
        fixture.add_exam("SYNTHETIC_B", maxima=(15, 5, 20))
        fixture.add_sample("SYNTHETIC_A", "single-a-1", [1.5, .5, 2], solver_model="synthetic-solver")
        fixture.add_sample("SYNTHETIC_A", "single-a-2", [.75, .25, 1], solver_model="synthetic-solver")
        fixture.add_sample("SYNTHETIC_B", "single-b-1", [0, 0, 0], solver_model="synthetic-solver")
        fixture.add_sample("SYNTHETIC_A", "split-a-1", [1.5, .5, 2], solver_model="synthetic-solver",
                        strategy="split-by-task")
        fixture.add_sample("SYNTHETIC_B", "split-b-1", [7.5, 2.5, 10], solver_model="synthetic-solver",
                        strategy="split-by-task")
        config_path = fixture.write()
        print("SYNTHETIC demo: all labels and scores are authored fixtures, not model measurements.")
        print("Expected corpus means: single-shot 37.50%; split-by-task 75.00%.")
        return evaluate(["--config", str(config_path), "--output", str(args.output / "report")])
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
