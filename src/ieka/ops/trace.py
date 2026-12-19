"""One line per answered question, in a JSON Lines file, and the totals over that file.

The line holds the question, the timings and the usage. It does not hold the answer or the
passages: those come from the documents and can be produced again.
"""

import json
import math
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from ieka.contracts import Answer

DEFAULT_TRACES = Path("data/traces.jsonl")
_lock = threading.Lock()


def append_trace(path: Path, question: str, answer: Answer) -> None:
    """A full disk or a read-only folder must not lose an answer already paid for, so the caller
    decides what to do with an OSError."""
    if answer.trace is None:
        return
    line = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "question": question,
        "refusal": answer.refusal,
        "seconds": round(answer.trace.seconds, 3),
        **asdict(answer.trace),
    }
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")


@dataclass(frozen=True)
class Stats:
    questions: int
    refusals: int
    p50_seconds: float
    p95_seconds: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    unpriced: int
    """Questions left out of the cost, because their model has no known price."""


def percentile(values: Sequence[float], share: float) -> float:
    """Nearest rank: the smallest value that at least `share` of the values do not exceed."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(math.ceil(share * len(ordered)), 1) - 1]


def read_stats(path: Path) -> Stats:
    if not path.is_file():
        raise FileNotFoundError(f"no traces at {path}: ask a question first")
    with path.open(encoding="utf-8") as file:
        try:
            lines = [json.loads(line) for line in file if line.strip()]
            seconds = [float(line["seconds"]) for line in lines]
            return Stats(
                questions=len(lines),
                refusals=sum(line["refusal"] is not None for line in lines),
                p50_seconds=percentile(seconds, 0.5),
                p95_seconds=percentile(seconds, 0.95),
                input_tokens=sum(line["input_tokens"] for line in lines),
                output_tokens=sum(line["output_tokens"] for line in lines),
                cost_usd=sum(line["cost_usd"] or 0.0 for line in lines),
                unpriced=sum(line["cost_usd"] is None for line in lines),
            )
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path}: not a trace file ({error})") from error
