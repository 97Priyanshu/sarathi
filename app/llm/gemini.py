"""Gemini LLM client for streaming and non-streaming answer generation."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from google import genai
from google.genai import types

from app.core.config import get_settings
from app.llm.prompt import SYSTEM_PROMPT, build_user_prompt
from app.retrieval.vector import RetrievedChunk


@dataclass(frozen=True)
class TokenUsage:
    """Token counts returned by Gemini usage_metadata."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class GeneratedAnswer:
    """Non-streaming answer text and token usage."""

    text: str
    usage: TokenUsage


def extract_token_usage(response: object) -> TokenUsage:
    """Extract input, output, and total token counts from a Gemini response."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=getattr(usage, "prompt_token_count", None),
        output_tokens=getattr(usage, "candidates_token_count", None),
        total_tokens=getattr(usage, "total_token_count", None),
    )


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
        self.last_usage: TokenUsage = TokenUsage()

    async def stream_answer(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> AsyncIterator[str]:
        """Stream answer tokens from Gemini for the given question and retrieved chunks."""
        self.last_usage = TokenUsage()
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
            if getattr(chunk, "usage_metadata", None) is not None:
                self.last_usage = extract_token_usage(chunk)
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

    async def generate_answer_with_usage(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        """Generate a complete answer non-streaming and return text + token usage."""
        user_prompt = build_user_prompt(question, chunks)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.temperature,
        )
        response = await self._client.aio.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=config,
        )
        text = getattr(response, "text", None) or ""
        return GeneratedAnswer(text=text, usage=extract_token_usage(response))
