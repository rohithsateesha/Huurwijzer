"""The contract every LLM provider class follows.

The rest of the app only uses `LLMClient`, never a specific provider.
To add a provider: write a class with a `generate` method, then add it to factory.py.
"""

from typing import Protocol


class LLMClient(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Send one request to the model and return its text answer.

        system_prompt: standing instructions (how to behave, what rules to follow).
        user_prompt:   the actual request (e.g. the question plus the retrieved chunks).
        """
        ...


class LLMError(Exception):
    """The model was reached but didn't give a usable answer."""
