"""The Anthropic adapter behind `contracts.LlmProvider`. The only code that knows the SDK."""

from ieka.contracts import Completion, ProviderError

DEFAULT_MODEL = "claude-opus-5-5"
MAX_TOKENS = 4096
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = frozenset({"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"})
"""Models whose safety classifiers can decline a request. For these the API is asked to re-run a
declined request on a fallback model, chosen by the API from the category of the refusal."""


class AnthropicProvider:
    def __init__(self, model: str = DEFAULT_MODEL, client: object | None = None) -> None:
        self.model = model
        self.errors: tuple[type[Exception], ...] = ()
        if client is None:
            try:
                import anthropic
            except ImportError as error:
                raise ImportError(
                    'the Anthropic provider needs the SDK: pip install -e ".[llm]"'
                ) from error
            client = anthropic.Anthropic()
            # Without a key the SDK raises a TypeError, when the first request is made.
            self.errors = (anthropic.AnthropicError, TypeError)
        self.client = client

    def complete(self, system: str, user: str) -> Completion:
        request = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            # Reading evidence and writing a short cited answer: little reasoning is needed.
            "output_config": {"effort": "low"},
        }
        try:
            if self.model in FALLBACK_MODELS:
                response = self.client.beta.messages.create(  # type: ignore[attr-defined]
                    **request, betas=[FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = self.client.messages.create(**request)  # type: ignore[attr-defined]
        except self.errors as error:
            raise ProviderError(f"the Anthropic API call failed: {error}") from error
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) or "unspecified"
            raise ProviderError(f"the model declined the request (category: {category})")
        return Completion(
            text="".join(block.text for block in response.content if block.type == "text"),
            # The model that answered: with a fallback it is not the one that was asked.
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
