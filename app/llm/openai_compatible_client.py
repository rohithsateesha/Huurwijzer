from openai import OpenAI


class OpenAICompatibleClient:
    """Talks to any API that uses OpenAI's request format, through the official `openai` SDK.

    Used for OpenAI itself (base_url=None, the SDK's default address)
    and for Grok (base_url="https://api.x.ai/v1"), because xAI copied OpenAI's format.
    """

    def __init__(self, api_key: str, model: str, base_url: str | None = None) -> None:
        # Note: the SDK retries failed requests (rate limits, server errors) twice by itself.
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        # The API can return several alternative answers ("choices"); we ask for one.
        answer = response.choices[0].message.content
        return answer or ""
