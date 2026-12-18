"""What a request cost, from the tokens the provider reported.

The prices are Anthropic's list prices in US dollars per million tokens (input, output), as of
December 2026. They change: check them before relying on a total. Discounts (caching, batches)
are not used by this project, so they are not modelled.
"""

from collections.abc import Sequence

from ieka.contracts import Completion

PRICES = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.1, 0.5),
}
"""claude-haiku-5-5 costs more above 100,000 input tokens; a question here is far below that."""


def cost_usd(completions: Sequence[Completion]) -> float | None:
    """None if any request was served by a model without a known price."""
    total = 0.0
    for completion in completions:
        if completion.model not in PRICES:
            return None
        input_price, output_price = PRICES[completion.model]
        total += completion.input_tokens * input_price + completion.output_tokens * output_price
    return total / 1_000_000
