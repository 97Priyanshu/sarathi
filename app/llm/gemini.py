"""Gemini LLM client for streaming and non-streaming answer generation."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

from google import genai
from google.genai import types

from app.core.config import get_settings
from app.llm.prompt import SYSTEM_PROMPT, build_user_prompt
from app.retrieval.vector import RetrievedChunk


class GeminiLLM:
    """Async Gemini client configured with LLM_MODEL and Sarathi system rules."""

    def __init__(
        self,
        client: genai.Client | None = None,
        model: str | None = None,
        temperature: float = 0.2,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.LLM_MODEL
        self.temperature = temperature
        self._client = client or genai.Client(api_key=settings.GEMINI_API_KEY)

    async def stream_answer(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> AsyncIterator[str]:
        """Stream answer tokens from Gemini for the given question and retrieved chunks."""
        user_prompt = build_user_prompt(question, chunks)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.temperature,
        )
        stream = await self._client.aio.models.generate_content_stream(
            model=self.model,
            contents=user_prompt,
            config=config,
        )
        async for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield text

    async def generate_answer(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> str:
        """Collect streamed tokens into a complete answer string."""
        parts: list[str] = []
        async for token in self.stream_answer(question, chunks):
            parts.append(token)
        return "".join(parts)
