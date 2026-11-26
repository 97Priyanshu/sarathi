"""Unit tests for token aggregation and cost estimation helpers."""

from app.core.config import Settings
from app.core.observability import build_token_counts, estimate_cost_usd


def test_estimate_cost_usd_calculates_from_config_prices() -> None:
    """estimate_cost_usd computes cost from 1M-token input and output prices."""
    settings = Settings(
        DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/db",
        LLM_INPUT_PRICE_PER_1M_USD=0.10,
        LLM_OUTPUT_PRICE_PER_1M_USD=0.40,
    )
    cost = estimate_cost_usd(1_000_000, 500_000, settings=settings)
    assert cost == 0.30


def test_estimate_cost_usd_returns_none_when_tokens_missing() -> None:
    """estimate_cost_usd returns None when both input and output tokens are None."""
    settings = Settings(DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/db")
    assert estimate_cost_usd(None, None, settings=settings) is None


def test_build_token_counts_aggregates_stages() -> None:
    """build_token_counts sums input, output, and total tokens across active stages."""
    counts = build_token_counts(
        llm_tokens=(300, 100, 400),
        rewrite_tokens=(80, 20, 100),
        rerank_tokens=(None, None, None),
    )
    assert counts["input_tokens"] == 380
    assert counts["output_tokens"] == 120
    assert counts["total_tokens"] == 500
    assert counts["llm"] == {"input_tokens": 300, "output_tokens": 100, "total_tokens": 400}
    assert counts["rewrite"] == {"input_tokens": 80, "output_tokens": 20, "total_tokens": 100}
    assert "rerank" not in counts


def test_build_token_counts_empty_when_no_stage_reports_tokens() -> None:
    """build_token_counts returns an empty dict when no stage has token counts."""
    assert build_token_counts() == {}
