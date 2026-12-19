import json

import pytest

from ieka.agent.agent import Agent
from ieka.cli import main
from ieka.contracts import Chunk, Completion, SearchHit
from ieka.ops.pricing import cost_usd
from ieka.ops.trace import append_trace, percentile, read_stats

PUMP = Chunk("a1", "pumps.pdf", "Pumps", 5, 5, "Cavitation hurts.")


class Model:
    def __init__(self, model, *replies):
        self.model, self.replies = model, list(replies)

    def complete(self, system, user):
        return Completion(self.replies.pop(0), self.model, 1000, 100)


def ask(tmp_path, model="claude-opus-5-5", answer='{"answer": "A [D1]", "citations": ["D1"]}'):
    provider = Model(model, '{"documents": true, "sql": null}', answer)
    agent = Agent(provider, lambda q, k: [SearchHit(PUMP, 1.0)], tmp_path / "none.db")
    return agent.ask("why?")


def test_cost_uses_the_price_of_the_model_that_served():
    completions = [Completion("", "claude-opus-5-5", 1_000_000, 100_000)]
    assert cost_usd(completions) == pytest.approx(4.0 + 2.0)
    assert cost_usd([*completions, Completion("", "unknown-model", 1, 1)]) is None


def test_an_answer_carries_what_it_took(tmp_path):
    trace = ask(tmp_path).trace

    assert [step.name for step in trace.steps] == ["route", "fetch", "answer"]
    assert trace.tools == ("search",)
    assert (trace.input_tokens, trace.output_tokens) == (2000, 200)
    assert trace.cost_usd == pytest.approx((2000 * 4 + 200 * 20) / 1_000_000)
    assert trace.models == ("claude-opus-5-5",)
    assert trace.seconds >= 0


def test_a_refusal_without_evidence_has_no_answer_step(tmp_path):
    provider = Model("claude-opus-5-5", '{"documents": true, "sql": null}')
    trace = Agent(provider, lambda q, k: [], tmp_path / "none.db").ask("?").trace

    assert [step.name for step in trace.steps] == ["route", "fetch"]
    assert trace.input_tokens == 1000


def test_traces_add_up_without_keeping_the_passages(tmp_path, capsys):
    path = tmp_path / "logs" / "traces.jsonl"
    append_trace(path, "why?", ask(tmp_path))
    append_trace(path, "who?", ask(tmp_path, answer='{"answer": null}'))
    append_trace(path, "how?", ask(tmp_path, model="local"))

    stats = read_stats(path)
    assert (stats.questions, stats.refusals, stats.unpriced) == (3, 1, 1)
    assert stats.input_tokens == 6000
    assert stats.cost_usd == pytest.approx(2 * 0.012)
    text = path.read_text(encoding="utf-8")
    assert "Cavitation" not in text
    assert json.loads(text.splitlines()[0])["question"] == "why?"

    assert main(["stats", "--traces", str(path)]) == 0
    assert "3 questions, 1 refused" in capsys.readouterr().out


@pytest.mark.parametrize(("share", "expected"), [(0.5, 2.0), (0.95, 4.0), (0.0, 1.0)])
def test_percentile_is_the_nearest_rank(share, expected):
    assert percentile([4.0, 1.0, 3.0, 2.0], share) == expected


def test_stats_without_a_file_or_with_a_broken_one_fails_cleanly(tmp_path, capsys):
    assert main(["stats", "--traces", str(tmp_path / "none.jsonl")]) == 1
    (tmp_path / "bad.jsonl").write_text("{}\n")
    assert main(["stats", "--traces", str(tmp_path / "bad.jsonl")]) == 1
    assert "not a trace file" in capsys.readouterr().err
