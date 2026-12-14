"""Unit tests for event-driven backtest execution and circuit breaker Pydantic schemas."""

import pytest
from pydantic import ValidationError

from core.backtest_schema import (
    BacktestAuditReport,
    BacktestRunConfig,
    DrawdownCircuitBreakerSpec,
    LiquidityExecutionSpec,
    SlippageModelKind,
    estimate_effective_slippage_bps,
)


def test_backtest_run_config_and_circuit_breaker_validation() -> None:
    cfg = BacktestRunConfig(
        run_id="bt-btc-eth-2026-12-14",
        symbols=["BTC/USDT", "ETH/USDT"],
        timeframe="1h",
        initial_equity_quote=25_000.0,
    )
    assert cfg.enforce_no_lookahead is True
    assert cfg.circuit_breaker.max_total_drawdown_pct == 15.0

    with pytest.raises(ValidationError):
        DrawdownCircuitBreakerSpec(max_daily_loss_pct=20.0, max_total_drawdown_pct=10.0)

    with pytest.raises(ValidationError):
        BacktestRunConfig(
            run_id="bt-invalid-tf",
            symbols=["BTC/USDT"],
            timeframe="3m",
        )


def test_slippage_estimation_and_audit_report() -> None:
    fixed_spec = LiquidityExecutionSpec(
        slippage_model=SlippageModelKind.FIXED_BPS,
        base_slippage_bps=4.5,
    )
    assert estimate_effective_slippage_bps(fixed_spec, 1_000.0, 500_000.0) == 4.5

    impact_spec = LiquidityExecutionSpec(
        slippage_model=SlippageModelKind.ORDERBOOK_IMPACT,
        base_slippage_bps=4.0,
        impact_coefficient=0.5,
    )
    est = estimate_effective_slippage_bps(impact_spec, 10_000.0, 250_000.0)
    assert est == pytest.approx(14.0, abs=1e-4)

    report = BacktestAuditReport(
        run_id="bt-btc-eth-2026-12-14",
        total_return_pct=12.4,
        sharpe_ratio=1.85,
        sortino_ratio=2.42,
        max_drawdown_pct=6.1,
        total_fees_quote=42.5,
        total_slippage_quote=18.2,
        circuit_breaker_tripped=False,
        trade_count=34,
    )
    assert report.trade_count == 34
