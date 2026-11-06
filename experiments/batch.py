"""Call the existing tools in the order listed in a batch configuration."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=("rubrics", "check", "score", "evaluate"))
parser.add_argument("--config", type=Path, required=True, help="Experiment's batch.config.json")
parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
args = parser.parse_args()
commands = json.loads(args.config.read_text(encoding="utf-8"))[args.stage]

for arguments in commands:
    command = [sys.executable, "-B", *arguments]
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1])
        if result.returncode:
            raise SystemExit(result.returncode)
