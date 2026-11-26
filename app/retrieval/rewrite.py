"""Conversation-aware query rewriting and cross-script variant generation."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.llm.gemini import extract_token_usage

logger = logging.getLogger(__name__)

RewriteMode = Literal["off", "auto", "always"]

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

# Pronouns / anaphora / vague follow-up markers that indicate a query needs context.
_FOLLOWUP_PATTERNS = re.compile(
    r"(?i)(?:"
    r"\b(?:it|its|that|this|they|them|their|those|these|same|above)\b"
    r"|\b(?:isme|ismein|usme|usmein|iska|iski|iske|uska|uski|uske|usse|unhe|unke|unko|inme|unme|yeh|woh|vo|ye)\b"
    r"|इसमें|उसमें|इसका|इसकी|इसके|उसका|उसकी|उसके|उससे|उन्हें|उनके|उनको|इनमें|उनमें|यह|वह|ये|वे"
    r")"
)


class HistoryTurn(BaseModel):
    """A single conversation turn passed from the client or eval dataset."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


@dataclass(frozen=True)
class RewriteResult:
    """Result of query rewriting with optional Devanagari and English variants."""

    standalone_question: str
    variants: list[str]
    used_llm: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    def all_queries(self) -> list[str]:
        """Return deduplicated non-empty queries: standalone_question followed by variants."""
        seen: set[str] = set()
        queries: list[str] = []
        for candidate in [self.standalone_question, *self.variants]:
            cleaned = candidate.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                queries.append(cleaned)
        return queries


def needs_rewrite(
    question: str,
    history: Sequence[HistoryTurn] | None = None,
    mode: RewriteMode | None = None,
) -> bool:
    """Determine whether Gemini query rewriting should run."""
    active_mode: str = mode if mode is not None else get_settings().REWRITE
    if active_mode == "off":
        return False
    if active_mode == "always":
        return True
    if active_mode != "auto":
        raise ValueError(f"Unsupported REWRITE mode: {active_mode!r}")

    if not question.strip():
        return False
    if history:
        return True
    return bool(_FOLLOWUP_PATTERNS.search(question))


def _build_rewrite_prompt(
    question: str,
    history: Sequence[HistoryTurn] | None,
) -> str:
    history_lines: list[str] = []
    if history:
        for turn in history[-6:]:
            label = "User" if turn.role == "user" else "Assistant"
            history_lines.append(f"{label}: {turn.content.strip()}")
    history_block = "\n".join(history_lines) if history_lines else "(none)"

    return (
        "You are a search query rewriter for an Indian government schemes RAG system "
        "(Hindi, English, and Hinglish).\n"
        "Given the conversation history and the latest user question:\n"
        "1. Resolve any pronouns or vague references (like 'isme', 'uska', 'iski', 'that', 'it') "
        "using the conversation history so `standalone_question` is completely self-contained and "
        "explicitly names the scheme or topic.\n"
        "2. Keep `standalone_question` in the same language/style as the user's latest question.\n"
        "3. Produce `variants` as a 2-element list: [hindi_devanagari_version, english_version].\n"
        "   - Both variants must express the full standalone question.\n"
        "   - Scheme names MUST be transliterated into Devanagari in the Hindi variant "
        "(e.g., 'लाड़ली बहना योजना', 'पीएम किसान सम्मान निधि') and into English/Latin script "
        "in the English variant (e.g., 'Ladli Behna Yojana', 'PM Kisan Samman Nidhi').\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        '{"standalone_question": "...", '
        '"variants": ["<hindi_devanagari_version>", "<english_version>"]}\n\n'
        f"Conversation history:\n{history_block}\n\n"
        f"Latest question: {question}"
    )


def _parse_rewrite_response(raw_text: str, fallback_question: str) -> RewriteResult:
    """Parse and validate strict JSON output from Gemini."""
    cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
    parsed: Any = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Rewrite response JSON must be an object")

    standalone_raw = parsed.get("standalone_question")
    variants_raw = parsed.get("variants")

    if not isinstance(standalone_raw, str) or not standalone_raw.strip():
        raise ValueError("Rewrite response missing non-empty 'standalone_question'")
    if not isinstance(variants_raw, list):
        raise ValueError("Rewrite response missing 'variants' list")

    variants: list[str] = []
    for item in variants_raw:
        if isinstance(item, str) and item.strip():
            variants.append(item.strip())

    if len(variants) < 2:
        raise ValueError("Rewrite response 'variants' must contain Hindi and English versions")

    return RewriteResult(
        standalone_question=standalone_raw.strip() or fallback_question,
        variants=variants[:2],
        used_llm=True,
    )


class QueryRewriter:
    """One-call Gemini query rewriter producing a standalone question and cross-script variants."""

    def __init__(
        self,
        client: genai.Client | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.LLM_MODEL
        self.temperature = temperature
        self._client = client or genai.Client(api_key=settings.GEMINI_API_KEY)

    async def rewrite(
        self,
        question: str,
        history: Sequence[HistoryTurn] | None = None,
        *,
        mode: RewriteMode | None = None,
    ) -> RewriteResult:
        """Rewrite question into standalone form + [Hindi Devanagari, English] variants."""
        cleaned = question.strip()
        if not cleaned or not needs_rewrite(cleaned, history=history, mode=mode):
            return RewriteResult(
                standalone_question=cleaned or question,
                variants=[],
                used_llm=False,
            )

        prompt = _build_rewrite_prompt(cleaned, history)
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            response_mime_type="application/json",
        )

        try:
            response = await self._client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            raw_text = getattr(response, "text", None) or ""
            usage = extract_token_usage(response)
            parsed_res = _parse_rewrite_response(raw_text, cleaned)
            return replace(
                parsed_res,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
            )
        except Exception as exc:
            logger.warning("Query rewrite failed (%s); falling back to original question", exc)
            return RewriteResult(standalone_question=cleaned, variants=[], used_llm=False)
