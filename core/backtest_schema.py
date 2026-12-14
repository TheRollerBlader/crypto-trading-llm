"""Pydantic v2 contracts for event-driven backtesting, execution slippage, and risk guardrails."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import math
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SlippageModelKind(str, Enum):
    """Order execution slippage models supported by the event-driven backtester."""

    FIXED_BPS = "fixed_bps"
    VOLATILITY_SCALED = "volatility_scaled"
    ORDERBOOK_IMPACT = "orderbook_impact"


class LiquidityExecutionSpec(BaseModel):
    """Defines fee, slippage, and market-impact bounds for simulated order fills."""

    model_config = ConfigDict(extra="forbid")

    slippage_model: SlippageModelKind = SlippageModelKind.FIXED_BPS
    maker_fee_bps: float = Field(default=6.0, ge=0.0, le=200.0)
    taker_fee_bps: float = Field(default=10.0, ge=0.0, le=200.0)
    base_slippage_bps: float = Field(default=5.0, ge=0.0, le=250.0)
    max_bar_participation_pct: float = Field(default=5.0, gt=0.0, le=50.0)
    impact_coefficient: float = Field(default=0.1, ge=0.0, le=5.0)

    @field_validator(
        "maker_fee_bps",
        "taker_fee_bps",
        "base_slippage_bps",
        "max_bar_participation_pct",
        "impact_coefficient",
    )
    @classmethod
    def _require_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Execution parameters must be finite")
        return value


class DrawdownCircuitBreakerSpec(BaseModel):
    """Automated risk circuit breakers enforced during historical replay and paper trading."""

    model_config = ConfigDict(extra="forbid")

    max_daily_loss_pct: float = Field(default=3.0, gt=0.0, le=50.0)
    max_total_drawdown_pct: float = Field(default=15.0, gt=0.0, le=80.0)
    max_position_leverage: float = Field(default=1.0, gt=0.0, le=10.0)
    cooldown_bars_after_trip: int = Field(default=6, ge=0, le=500)

    @model_validator(mode="after")
    def _validate_drawdown_hierarchy(self) -> "DrawdownCircuitBreakerSpec":
        if self.max_daily_loss_pct > self.max_total_drawdown_pct:
            raise ValueError("max_daily_loss_pct cannot exceed max_total_drawdown_pct")
        return self


class BacktestRunConfig(BaseModel):
    """Reproducible specification for an event-driven multi-symbol backtest run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=4, max_length=128)
    symbols: List[str] = Field(..., min_length=1)
    timeframe: str = Field(default="1h", pattern="^(1m|5m|15m|1h|4h|1d)$")
    initial_equity_quote: float = Field(default=10_000.0, gt=0.0)
    warmup_bars: int = Field(default=50, ge=0, le=2000)
    execution: LiquidityExecutionSpec = Field(default_factory=LiquidityExecutionSpec)
    circuit_breaker: DrawdownCircuitBreakerSpec = Field(default_factory=DrawdownCircuitBreakerSpec)
    enforce_no_lookahead: bool = Field(default=True)


class BacktestAuditReport(BaseModel):
    """Structured backtest outcome and risk-adjusted performance summary."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=4)
    evaluated_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    total_return_pct: float
    sharpe_ratio: float
    sortino_ratio: Optional[float] = None
    max_drawdown_pct: float = Field(..., ge=0.0, le=100.0)
    total_fees_quote: float = Field(..., ge=0.0)
    total_slippage_quote: float = Field(..., ge=0.0)
    circuit_breaker_tripped: bool = Field(default=False)
    trade_count: int = Field(..., ge=0)


def estimate_effective_slippage_bps(
    spec: LiquidityExecutionSpec,
    order_notional_quote: float,
    bar_volume_quote: float,
) -> float:
    """Estimates execution slippage in bps accounting for participation against bar liquidity."""
    if order_notional_quote < 0.0 or not math.isfinite(order_notional_quote):
        raise ValueError("order_notional_quote must be non-negative and finite")
    if bar_volume_quote <= 0.0 or not math.isfinite(bar_volume_quote):
        raise ValueError("bar_volume_quote must be positive and finite")

    participation_ratio = order_notional_quote / bar_volume_quote
    if spec.slippage_model == SlippageModelKind.FIXED_BPS:
        return round(spec.base_slippage_bps, 4)

    dynamic_bps = spec.base_slippage_bps + spec.impact_coefficient * math.sqrt(participation_ratio) * 100.0
    return round(dynamic_bps, 4)
