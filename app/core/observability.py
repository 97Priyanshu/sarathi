"""Observability helpers for token aggregation and request cost estimation."""

from __future__ import annotations

from typing import Any

from app.core.config import Settings, get_settings


def estimate_cost_usd(
    input_tokens: int | None,
    output_tokens: int | None,
    settings: Settings | None = None,
) -> float | None:
    """Estimate USD cost for a request from token counts and configured 1M-token prices."""
    if input_tokens is None and output_tokens is None:
        return None
    cfg = settings or get_settings()
    in_tok = max(0, input_tokens or 0)
    out_tok = max(0, output_tokens or 0)
    cost = (
        in_tok * cfg.LLM_INPUT_PRICE_PER_1M_USD + out_tok * cfg.LLM_OUTPUT_PRICE_PER_1M_USD
    ) / 1_000_000.0
    return round(cost, 8)


def _stage_dict(
    input_tokens: int | None,
    output_tokens: int | None,
    total_tokens: int | None,
) -> dict[str, int | None] | None:
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    computed_total = (
        total_tokens
        if total_tokens is not None
        else ((input_tokens or 0) + (output_tokens or 0))
    )
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": computed_total,
    }


def build_token_counts(
    *,
    llm_tokens: tuple[int | None, int | None, int | None] = (None, None, None),
    rewrite_tokens: tuple[int | None, int | None, int | None] = (None, None, None),
    rerank_tokens: tuple[int | None, int | None, int | None] = (None, None, None),
) -> dict[str, Any]:
    """Aggregate per-stage token usage into a JSON-serializable summary dict."""
    stages: dict[str, dict[str, int | None]] = {}
    for name, triple in (
        ("llm", llm_tokens),
        ("rewrite", rewrite_tokens),
        ("rerank", rerank_tokens),
    ):
        entry = _stage_dict(*triple)
        if entry is not None:
            stages[name] = entry

    if not stages:
        return {}

    total_in = sum(s["input_tokens"] or 0 for s in stages.values())
    total_out = sum(s["output_tokens"] or 0 for s in stages.values())
    total_all = sum(s["total_tokens"] or 0 for s in stages.values())
    return {
        "input_tokens": total_in,
        "output_tokens": total_out,
        "total_tokens": total_all,
        **stages,
    }
