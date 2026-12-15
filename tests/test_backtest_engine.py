"""Unit tests for the event-driven backtest engine, slippage accounting, and circuit breakers."""

import pytest

from core.backtest_engine import OhlcvBar, TargetExposureSignal, simulate_backtest_run
from core.backtest_schema import (
    BacktestRunConfig,
    DrawdownCircuitBreakerSpec,
    LiquidityExecutionSpec,
    SlippageModelKind,
)


def _make_bars(closes: list[float], volume_quote: float = 1_000_000.0) -> list[OhlcvBar]:
    bars: list[OhlcvBar] = []
    prev_close = closes[0]
    for idx, close in enumerate(closes):
        bars.append(
            OhlcvBar(
                timestamp_utc=f"2026-12-15T{idx:02d}:00:00Z",
                open=prev_close,
                high=max(prev_close, close) * 1.01,
                low=min(prev_close, close) * 0.99,
                close=close,
                volume_quote=volume_quote,
            )
        )
        prev_close = close
    return bars


def test_event_driven_backtest_profitable_uptrend_with_fees_and_slippage() -> None:
    cfg = BacktestRunConfig(
        run_id="bt-uptrend-01",
        symbols=["BTC/USDT"],
        timeframe="1h",
        initial_equity_quote=10_000.0,
        warmup_bars=0,
        execution=LiquidityExecutionSpec(
            slippage_model=SlippageModelKind.ORDERBOOK_IMPACT,
            taker_fee_bps=10.0,
            base_slippage_bps=4.0,
            impact_coefficient=0.2,
        ),
    )
    bars = _make_bars([100.0, 102.0, 105.0, 108.0, 112.0])
    signals = [
        TargetExposureSignal(bar_index=0, target_exposure=1.0),
        TargetExposureSignal(bar_index=3, target_exposure=0.0),
    ]

    report = simulate_backtest_run(cfg, bars, signals)
    assert report.total_return_pct > 5.0
    assert report.total_fees_quote > 0.0
    assert report.total_slippage_quote > 0.0
    assert report.circuit_breaker_tripped is False
    assert report.trade_count == 2


def test_drawdown_circuit_breaker_trips_and_flattens_position() -> None:
    cfg = BacktestRunConfig(
        run_id="bt-crash-01",
        symbols=["ETH/USDT"],
        timeframe="1h",
        initial_equity_quote=10_000.0,
        warmup_bars=0,
        circuit_breaker=DrawdownCircuitBreakerSpec(
            max_daily_loss_pct=5.0,
            max_total_drawdown_pct=10.0,
            cooldown_bars_after_trip=3,
        ),
    )
    bars = _make_bars([100.0, 101.0, 91.0, 80.0, 75.0])
    signals = [
        TargetExposureSignal(bar_index=0, target_exposure=1.0),
        TargetExposureSignal(bar_index=3, target_exposure=1.0),
    ]

    report = simulate_backtest_run(cfg, bars, signals)
    assert report.circuit_breaker_tripped is True
    assert report.max_drawdown_pct >= 5.0
    # Entry + forced flatten at bar 2
    assert report.trade_count == 2

    with pytest.raises(ValueError):
        simulate_backtest_run(cfg, bars[:1], [])
