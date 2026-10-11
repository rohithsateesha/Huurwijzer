import anthropic

from app.llm.base import LLMError

# Upper limit for the length of one answer. Generous on purpose: if an answer
# hits this limit it gets cut off mid-sentence.
MAX_ANSWER_TOKENS: int = 16_000


class AnthropicClient:
    """Talks to Claude through the official `anthropic` SDK."""

    def __init__(self, api_key: str, model: str) -> None:
        # Note: the SDK retries failed requests (rate limits, server errors) twice by itself.
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_ANSWER_TOKENS,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )

        if response.stop_reason == "refusal":
            raise LLMError("Claude declined to answer this request.")

        # The answer is a list of "content blocks". Besides text there can be
        # other kinds (like thinking), so we keep only the text blocks.
        text_parts: list[str] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
        return "".join(text_parts)
