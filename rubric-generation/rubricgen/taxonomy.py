"""Capability labels and task-level summaries for exam rubrics.

Tags are independent, overlapping requirements. ``None`` (or a missing tag)
means the requirement has not been determined, not that it is absent. A task
is a lettered exam subpart; scoring criteria never enter the denominator.
"""

from decimal import Decimal
import math


TAGS: dict[str, str] = {
    "requires_image_input": (
        "Essential information must be interpreted visually, such as a molecular "
        "structure, diagram, graph or image-only data; decorative images do not count."
    ),
    "requires_image_output": (
        "The answer must include a drawing, molecular structure, graph or other "
        "visual representation; ordinary text and written equations do not count."
    ),
    "requires_calculations": (
        "Requires numerical arithmetic or quantitative mathematical evaluation; "
        "symbolic chemical equation balancing alone does not count."
    ),
    "requires_table_interpretation": (
        "Requires reading or comparing values or relationships in a table."
    ),
    "requires_equation_balancing": (
        "Requires choosing stoichiometric coefficients to balance atoms or charge."
    ),
    "requires_chemical_equations": (
        "Requires writing or interpreting a chemical reaction or equilibrium equation."
    ),
    "requires_explanation": (
        "Requires a conceptual explanation, justification or qualitative comparison."
    ),
    "requires_cross_task_context": (
        "Requires a result, argument or answer from another exam subpart; shared "
        "introductory data alone do not count."
    ),
    "requires_unit_conversion": (
        "Requires conversion between units, scales or concentration representations."
    ),
    "requires_nomenclature": (
        "Requires applying chemical naming rules or converting between names and "
        "chemical representations, rather than merely recalling a concept's name."
    ),
    "requires_structure_from_name": (
        "Requires constructing a chemical structure from a supplied chemical name."
    ),
    "requires_name_from_structure": (
        "Requires producing a chemical name from a supplied structural representation."
    ),
    "requires_reaction_mechanism": (
        "Requires explaining or drawing elementary reaction steps, intermediates "
        "or electron movement."
    ),
    "requires_stereochemistry": (
        "Requires spatial stereochemical reasoning, stereoisomer relationships "
        "or assignment of stereochemical descriptors."
    ),
}


TOPICS: dict[str, str] = {
    "precipitation_titration": "Precipitation reactions used in quantitative titration.",
    "complexometric_titration": "Metal-complex formation used in quantitative titration.",
    "solubility_equilibria": "Solubility products, precipitation and dissolution equilibria.",
    "acid_base_equilibria": "Protolysis, pH, buffers and acid-base equilibria.",
    "qualitative_ion_detection": "Identification of ions using qualitative tests.",
    "redox": "Oxidation, reduction and redox reaction balancing.",
    "electrochemistry": "Electrodes, electrolysis and galvanic cells.",
    "stoichiometry": "Quantitative relationships between chemical amounts.",
    "chemical_nomenclature": "Chemical names and naming conventions.",
    "structure_drawing": "Chemical structural representations and drawings.",
    "reaction_mechanisms": "Elementary chemical reaction steps and intermediates.",
    "stereochemistry": "Spatial arrangements and stereochemical relationships.",
    "spectroscopy": "Interpretation of spectra and spectroscopic measurements.",
    "thermodynamics": "Energy, free energy, entropy and temperature-dependent equilibria.",
    "kinetics": "Reaction rates, rate laws and kinetic mechanisms.",
    "organic_reactions": "Transformations and reactivity of organic compounds.",
    "biochemistry": "Biomolecules, enzyme function, metabolism and biochemical pathways.",
    "molecular_biology": "DNA, RNA, gene expression, inheritance and molecular genetic methods.",
    "cell_biology": "Cell structures, membranes, transport, signaling and the cell cycle.",
    "microbiology": "Microorganisms, microbial growth, interactions and control.",
    "biotechnology": "Biological engineering, bioprocesses and the practical use of cells or biomolecules.",
    "physiology": "Functions and regulation of tissues, organs and biological systems.",
    "pharmacology": "Drug actions, dose-response relationships and drug disposition in organisms.",
    "experimental_design": "Experimental controls, sampling, measurement strategies and reproducibility.",
    "data_analysis": "Interpretation of experimental data, statistical methods, uncertainty and model fitting.",
}


def _number(value: Decimal) -> int | float:
    """Keep exact integral totals and return JSON-compatible fractional totals."""
    if value == value.to_integral_value():
        return int(value)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Point totals must remain finite JSON numbers")
    return result


def _fraction(numerator: int | Decimal, denominator: int | Decimal) -> float | None:
    return float(numerator / denominator) if denominator else None


def summarize_tasks(tasks: list[dict]) -> dict:
    """Summarize overlapping labels over exam subparts, never rubric criteria.

    Every fraction is in the range 0..1, not a percentage. ``all_tasks`` uses
    every task, including unknown labels; ``known_tasks`` uses only explicitly
    true or false labels. Point fractions use the analogous point totals.
    An empty denominator yields ``None``. A task contributes its entire point
    allocation to each applicable label, so totals across labels may exceed the
    exam total. Missing tags are unknown; omitted topics contribute no label.

    Raises ValueError for duplicate task IDs, invalid points, non-boolean tag
    values, unknown label keys or duplicate topic labels. It does not approve
    tags or verify subject-matter accuracy: the summary is only as reliable as its input.
    """
    if not isinstance(tasks, list):
        raise ValueError("tasks must be a list")

    zero = Decimal(0)
    tag_totals = {
        tag: {
            "true_count": 0,
            "false_count": 0,
            "unknown_count": 0,
            "true_points": zero,
            "false_points": zero,
            "unknown_points": zero,
        }
        for tag in TAGS
    }
    topic_totals = {
        topic: {"task_count": 0, "points": zero} for topic in TOPICS
    }
    seen_ids: set[str] = set()
    total_points = zero

    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError("Each task must be an object")
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Each task requires a nonempty task_id")
        if task_id in seen_ids:
            raise ValueError(f"Duplicate task_id: {task_id}")
        seen_ids.add(task_id)
        raw_points = task.get("max_points")
        if type(raw_points) not in (int, float):
            raise ValueError(f"{task_id}: max_points must be a finite nonnegative number")
        points = Decimal(str(raw_points))
        if not points.is_finite() or points < 0:
            raise ValueError(f"{task_id}: max_points must be a finite nonnegative number")
        total_points += points

        tags = task.get("tags", {})
        if not isinstance(tags, dict):
            raise ValueError(f"{task_id}: tags must be an object")
        unknown_tags = set(tags) - set(TAGS)
        if unknown_tags:
            raise ValueError(f"{task_id}: unknown tag keys: {sorted(unknown_tags, key=str)}")
        for tag in TAGS:
            value = tags.get(tag)
            if value is not None and type(value) is not bool:
                raise ValueError(f"{task_id}: {tag} must be true, false or null")
            state = "unknown" if value is None else "true" if value else "false"
            tag_totals[tag][f"{state}_count"] += 1
            tag_totals[tag][f"{state}_points"] += points

        topics = task.get("topics", [])
        if not isinstance(topics, list) or any(not isinstance(t, str) for t in topics):
            raise ValueError(f"{task_id}: topics must be a list of registered topic names")
        if len(topics) != len(set(topics)):
            raise ValueError(f"{task_id}: duplicate topic labels")
        unknown_topics = set(topics) - set(TOPICS)
        if unknown_topics:
            raise ValueError(f"{task_id}: unknown topics: {sorted(unknown_topics)}")
        for topic in topics:
            topic_totals[topic]["task_count"] += 1
            topic_totals[topic]["points"] += points

    total_tasks = len(tasks)
    for row in tag_totals.values():
        row["known_count"] = row["true_count"] + row["false_count"]
        row["known_points"] = row["true_points"] + row["false_points"]
        row["true_fraction_all_tasks"] = _fraction(row["true_count"], total_tasks)
        row["true_fraction_known_tasks"] = _fraction(row["true_count"], row["known_count"])
        row["true_points_fraction_all_points"] = _fraction(row["true_points"], total_points)
        row["true_points_fraction_known_points"] = _fraction(row["true_points"], row["known_points"])
        for key in ("true_points", "false_points", "unknown_points", "known_points"):
            row[key] = _number(row[key])

    for row in topic_totals.values():
        row["task_fraction_all_tasks"] = _fraction(row["task_count"], total_tasks)
        row["points_fraction_all_points"] = _fraction(row["points"], total_points)
        row["points"] = _number(row["points"])

    return {
        "schema_version": 1,
        "unit_of_analysis": "exam_subpart",
        "total_tasks": total_tasks,
        "total_points": _number(total_points),
        "multilabel": True,
        "tags": tag_totals,
        "topics": topic_totals,
    }
