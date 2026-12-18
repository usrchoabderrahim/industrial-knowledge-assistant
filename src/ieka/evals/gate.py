"""The CI gate: today's scores may not fall below the committed ones.

The baseline is a JSON file in the repository, so lowering a score is a visible change in a pull
request, never a silent one. It also records how many questions it was measured on: scores from
two different golden sets are not comparable.
"""

import json
from pathlib import Path

DEFAULT_BASELINE = Path("evals/baseline.json")
TOLERANCE = 0.005
"""Scores are deterministic, so this only absorbs rounding, not a lost question (1/32 = 0.03)."""


def read_baseline(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_baseline(path: Path, scores: dict[str, dict[str, float]], questions: int) -> None:
    """Keeps the modes of the file that were not measured this time."""
    data = read_baseline(path)
    if data.get("questions") != questions:
        data = {"questions": questions, "modes": {}}
    for mode, metrics in scores.items():
        data["modes"][mode] = {name: round(value, 4) for name, value in metrics.items()}
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def compare(baseline: dict, scores: dict[str, dict[str, float]], questions: int) -> list[str]:
    """What is wrong, one line each. Empty means the gate passes. A mode without a baseline fails:
    a gate that compares with nothing must not look green."""
    if baseline.get("questions") != questions:
        return [
            f"the baseline was measured on {baseline.get('questions')} questions, this run on "
            f"{questions}: rewrite it with --write-baseline"
        ]
    problems = []
    for mode, metrics in scores.items():
        expected = baseline.get("modes", {}).get(mode)
        if expected is None:
            problems.append(f"{mode}: no baseline")
            continue
        for name, floor in expected.items():
            value = metrics.get(name, 0.0)
            if value < floor - TOLERANCE:
                problems.append(f"{mode} {name}: {value:.4f} is below {floor:.4f}")
    return problems
