"""Boundary condition and invariant tests for event-driven backtest engine and slippage."""

import math
import pytest

from core.backtest_engine import OhlcvBar, TargetExposureSignal, simulate_backtest_run
from core.backtest_schema import (
    BacktestRunConfig,
    DrawdownCircuitBreakerSpec,
    LiquidityExecutionSpec,
    SlippageModelKind,
    estimate_effective_slippage_bps,
)


def _bars(closes: list[float], volume_quote: float = 500_000.0) -> list[OhlcvBar]:
    out: list[OhlcvBar] = []
    prev = closes[0]
    for i, c in enumerate(closes):
        out.append(
            OhlcvBar(
                timestamp_utc=f"2026-12-18T{i:02d}:00:00Z",
                open=prev,
                high=max(prev, c) * 1.01,
                low=min(prev, c) * 0.99,
                close=c,
                volume_quote=volume_quote,
            )
        )
        prev = c
    return out


def test_no_lookahead_ignores_terminal_bar_signal_and_caps_leverage() -> None:
    cfg = BacktestRunConfig(
        run_id="bt-boundary-01",
        symbols=["ETH/USDT"],
        timeframe="1h",
        initial_equity_quote=10_000.0,
        warmup_bars=0,
        circuit_breaker=DrawdownCircuitBreakerSpec(
            max_daily_loss_pct=10.0,
            max_total_drawdown_pct=20.0,
            max_position_leverage=1.5,
        ),
    )
    bars = _bars([100.0, 100.0, 100.0])
    # Signal on final bar index=2 has no future bar to fill on under no-lookahead execution
    report = simulate_backtest_run(
        cfg,
        bars,
        [TargetExposureSignal(bar_index=2, target_exposure=1.0)],
    )
    assert report.trade_count == 0
    assert report.total_return_pct == 0.0

    # Leverage above max_position_leverage is clamped safely without exceeding bounds
    clamped_report = simulate_backtest_run(
        cfg,
        _bars([100.0, 105.0, 110.0]),
        [TargetExposureSignal(bar_index=0, target_exposure=8.0, is_maker=True)],
    )
    assert clamped_report.trade_count == 1
    assert clamped_report.total_return_pct > 0.0


def test_backtest_rejects_short_bars_and_out_of_bounds_signals() -> None:
    cfg = BacktestRunConfig(run_id="bt-invalid-01", symbols=["BTC/USDT"], warmup_bars=0)
    single_bar = _bars([100.0])

    with pytest.raises(ValueError, match="at least 2"):
        simulate_backtest_run(cfg, single_bar, [])

    two_bars = _bars([100.0, 101.0])
    with pytest.raises(ValueError, match="out of bounds"):
        simulate_backtest_run(cfg, two_bars, [TargetExposureSignal(bar_index=2, target_exposure=1.0)])


def test_slippage_model_monotonicity_and_validation() -> None:
    impact_spec = LiquidityExecutionSpec(
        slippage_model=SlippageModelKind.ORDERBOOK_IMPACT,
        base_slippage_bps=3.0,
        impact_coefficient=0.5,
    )
    small_slip = estimate_effective_slippage_bps(impact_spec, 1_000.0, 1_000_000.0)
    large_slip = estimate_effective_slippage_bps(impact_spec, 50_000.0, 1_000_000.0)
    assert large_slip > small_slip > 3.0

    fixed_spec = LiquidityExecutionSpec(slippage_model=SlippageModelKind.FIXED_BPS, base_slippage_bps=6.5)
    assert estimate_effective_slippage_bps(fixed_spec, 50_000.0, 1_000_000.0) == 6.5

    with pytest.raises(ValueError, match="order_notional_quote"):
        estimate_effective_slippage_bps(impact_spec, -10.0, 1000.0)

    with pytest.raises(ValueError, match="bar_volume_quote"):
        estimate_effective_slippage_bps(impact_spec, 100.0, 0.0)

    with pytest.raises(ValueError, match="bar_volume_quote"):
        estimate_effective_slippage_bps(impact_spec, 100.0, math.nan)
