"""Reuse the repository's offline contracts without importing model clients."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from command_line_scoring.exam_common import (
    Config, ExamError, exact_sum, load_config, number, numeric, sha256,
    strict_loads, text, validate_result,
)

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "rubric-generation/rubricgen/taxonomy.py"
_spec = importlib.util.spec_from_file_location("dslab_evaluation_taxonomy", TAXONOMY_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load repository taxonomy: {TAXONOMY_PATH}")
_taxonomy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_taxonomy)
TAGS = _taxonomy.TAGS
TOPICS = _taxonomy.TOPICS
summarize_tasks = _taxonomy.summarize_tasks


def canonical_json(value: object) -> str:
    """Stable representation for settings and grouping fingerprints."""
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def object_hash(value: object) -> str:
    return sha256(canonical_json(value).encode("ascii"))
