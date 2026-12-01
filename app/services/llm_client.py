"""
LLM Client — Phi-4 via Azure AI Foundry (OpenAI-compatible endpoint).
"""

import json
import logging
from typing import Optional

from app.config import AZURE_CHAT_ENDPOINT, AZURE_CHAT_API_KEY, AZURE_CHAT_DEPLOYMENT

logger = logging.getLogger(__name__)


class LLMClient:

    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                base_url=AZURE_CHAT_ENDPOINT,
                api_key=AZURE_CHAT_API_KEY,
            )
        return self._client

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> str:
        import asyncio

        client = self._get_client()

        def _call():
            response = client.chat.completions.create(
                model=AZURE_CHAT_DEPLOYMENT,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _call)

    async def generate_json(self, system_prompt, user_prompt, temperature=0.7, max_tokens=2000) -> dict:
        raw = await self.generate(system_prompt, user_prompt, temperature, max_tokens)

        # Try direct parse
        try:
            return json.loads(raw, strict=False)        # ← add strict=False
        except json.JSONDecodeError:
            pass

        # Try ```json ... ``` block
        if "```json" in raw:
            start = raw.index("```json") + 7
            end = raw.index("```", start)
            return json.loads(raw[start:end].strip(), strict=False)   # ← add strict=False

        # Try ``` ... ``` block
        if "```" in raw:
            start = raw.index("```") + 3
            end = raw.index("```", start)
            return json.loads(raw[start:end].strip(), strict=False)   # ← add strict=False

        # Last resort: find first { or [
        for i, char in enumerate(raw):
            if char in "{[":
                depth = 0
                close = "}" if char == "{" else "]"
                opener = char
                for j in range(i, len(raw)):
                    if raw[j] == opener:
                        depth += 1
                    elif raw[j] == close:
                        depth -= 1
                    if depth == 0:
                        return json.loads(raw[i:j + 1], strict=False)  # ← add strict=False
                break

        raise ValueError(f"Could not parse JSON from LLM response: {raw[:200]}")

# ── Singleton ─────────────────────────────────────────────
_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client