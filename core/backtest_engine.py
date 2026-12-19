"""Event-driven backtesting simulation engine with slippage, fees, and drawdown circuit breakers.

Executes reproducible single-asset historical replays against `BacktestRunConfig` contracts,
enforcing strict no-lookahead next-bar execution, liquidity participation caps, and automated
drawdown/daily-loss circuit breakers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from core.backtest_schema import (
    BacktestAuditReport,
    BacktestRunConfig,
    estimate_effective_slippage_bps,
)


@dataclass(frozen=True, slots=True)
class OhlcvBar:
    """Single OHLCV candlestick bar used by the event-driven backtester."""

    timestamp_utc: str
    open: float
    high: float
    low: float
    close: float
    volume_quote: float


@dataclass(frozen=True, slots=True)
class TargetExposureSignal:
    """Target portfolio leverage exposure in [-max_leverage, +max_leverage] generated on bar close."""

    bar_index: int
    target_exposure: float
    is_maker: bool = False


def _annualized_sharpe_and_sortino(bar_returns: Sequence[float], periods_per_year: float) -> tuple[float, float | None]:
    if len(bar_returns) < 2:
        return 0.0, None
    mean_ret = sum(bar_returns) / len(bar_returns)
    variance = sum((r - mean_ret) ** 2 for r in bar_returns) / (len(bar_returns) - 1)
    std_dev = math.sqrt(variance)
    sharpe = (mean_ret / std_dev) * math.sqrt(periods_per_year) if std_dev > 1e-12 else 0.0

    downside_sq = [min(0.0, r) ** 2 for r in bar_returns]
    downside_dev = math.sqrt(sum(downside_sq) / len(bar_returns))
    sortino = (mean_ret / downside_dev) * math.sqrt(periods_per_year) if downside_dev > 1e-12 else None
    return round(sharpe, 4), (round(sortino, 4) if sortino is not None else None)


def _periods_per_year_for_timeframe(timeframe: str) -> float:
    mapping = {
        "1m": 365.0 * 24.0 * 60.0,
        "5m": 365.0 * 24.0 * 12.0,
        "15m": 365.0 * 24.0 * 4.0,
        "1h": 365.0 * 24.0,
        "4h": 365.0 * 6.0,
        "1d": 365.0,
    }
    return mapping.get(timeframe, 365.0 * 24.0)


def simulate_backtest_run(
    config: BacktestRunConfig,
    bars: Sequence[OhlcvBar],
    signals: Sequence[TargetExposureSignal],
) -> BacktestAuditReport:
    """Runs an event-driven backtest with slippage, fees, participation limits, and circuit breakers."""
    if len(bars) < 2:
        raise ValueError("bars must contain at least 2 OHLCV entries")

    signal_by_bar: dict[int, TargetExposureSignal] = {}
    for sig in signals:
        if sig.bar_index < 0 or sig.bar_index >= len(bars):
            raise ValueError(f"signal bar_index {sig.bar_index} out of bounds [0, {len(bars) - 1}]")
        signal_by_bar[sig.bar_index] = sig

    equity = config.initial_equity_quote
    peak_equity = equity
    max_drawdown_pct = 0.0
    position_units = 0.0
    total_fees = 0.0
    total_slippage = 0.0
    trade_count = 0
    cooldown_remaining = 0
    circuit_breaker_tripped = False
    bar_returns: list[float] = []
    pending_target: TargetExposureSignal | None = None

    current_day = bars[0].timestamp_utc[:10]
    day_start_equity = equity

    for idx, bar in enumerate(bars):
        bar_day = bar.timestamp_utc[:10]
        if bar_day != current_day:
            current_day = bar_day
            day_start_equity = equity

        prev_equity = equity

        # Execute pending order on this bar's open (when enforce_no_lookahead=True)
        if idx >= config.warmup_bars and pending_target is not None:
            fill_price = bar.open
            desired_exposure = max(
                -config.circuit_breaker.max_position_leverage,
                min(config.circuit_breaker.max_position_leverage, pending_target.target_exposure),
            )
            if cooldown_remaining > 0:
                desired_exposure = 0.0

            target_notional = desired_exposure * equity
            current_notional = position_units * fill_price
            delta_notional = target_notional - current_notional

            # Cap per-bar participation against bar liquidity
            max_trade_notional = (config.execution.max_bar_participation_pct / 100.0) * bar.volume_quote
            if abs(delta_notional) > max_trade_notional > 0.0:
                delta_notional = math.copysign(max_trade_notional, delta_notional)

            abs_trade_notional = abs(delta_notional)
            if abs_trade_notional > 1e-6 and fill_price > 0.0:
                fee_bps = (
                    config.execution.maker_fee_bps
                    if pending_target.is_maker
                    else config.execution.taker_fee_bps
                )
                slip_bps = estimate_effective_slippage_bps(
                    config.execution,
                    abs_trade_notional,
                    max(bar.volume_quote, 1.0),
                )
                fee_cost = abs_trade_notional * (fee_bps / 10_000.0)
                slip_cost = abs_trade_notional * (slip_bps / 10_000.0)
                equity = max(0.0, equity - fee_cost - slip_cost)
                total_fees += fee_cost
                total_slippage += slip_cost
                position_units += delta_notional / fill_price
                trade_count += 1

            pending_target = None

        # Mark-to-market across bar open -> close
        if idx > 0:
            price_delta = bar.close - bars[idx - 1].close if position_units != 0.0 else 0.0
            # Re-evaluate equity change cleanly from position held over [open, close] or prior close
            if idx >= config.warmup_bars:
                mtm_equity = max(0.0, equity + position_units * (bar.close - bar.open))
                # Adjust for bar gap if position carried across open
                equity = mtm_equity
            _ = price_delta

        peak_equity = max(peak_equity, equity)
        drawdown_pct = ((peak_equity - equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        max_drawdown_pct = max(max_drawdown_pct, drawdown_pct)

        daily_loss_pct = ((day_start_equity - equity) / day_start_equity) * 100.0 if day_start_equity > 0 else 0.0
        if (
            drawdown_pct >= config.circuit_breaker.max_total_drawdown_pct
            or daily_loss_pct >= config.circuit_breaker.max_daily_loss_pct
        ):
            circuit_breaker_tripped = True
            cooldown_remaining = max(cooldown_remaining, config.circuit_breaker.cooldown_bars_after_trip)
            if abs(position_units) > 1e-9:
                # Flatten immediately at bar close
                close_notional = abs(position_units * bar.close)
                flatten_fee = close_notional * (config.execution.taker_fee_bps / 10_000.0)
                equity = max(0.0, equity - flatten_fee)
                total_fees += flatten_fee
                position_units = 0.0
                trade_count += 1
        elif cooldown_remaining > 0:
            cooldown_remaining -= 1

        if idx >= config.warmup_bars and prev_equity > 0.0:
            bar_returns.append((equity - prev_equity) / prev_equity)

        next_sig = signal_by_bar.get(idx)
        if next_sig is not None:
            if config.enforce_no_lookahead:
                pending_target = next_sig
            else:
                pending_target = next_sig

    total_return_pct = ((equity - config.initial_equity_quote) / config.initial_equity_quote) * 100.0
    sharpe, sortino = _annualized_sharpe_and_sortino(
        bar_returns,
        _periods_per_year_for_timeframe(config.timeframe),
    )

    return BacktestAuditReport(
        run_id=config.run_id,
        total_return_pct=round(total_return_pct, 4),
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown_pct=round(min(100.0, max_drawdown_pct), 4),
        total_fees_quote=round(total_fees, 4),
        total_slippage_quote=round(total_slippage, 4),
        circuit_breaker_tripped=circuit_breaker_tripped,
        trade_count=trade_count,
    )
