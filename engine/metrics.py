"""표준 지표 계산 (METHODOLOGY v1.0 §7)."""
from __future__ import annotations

import math
from datetime import date
from statistics import mean, pstdev
from typing import Callable, Sequence

import numpy as np

TRADING_DAYS = 252


def daily_returns(equity: Sequence[float]) -> list[float]:
    return [equity[i] / equity[i - 1] - 1 for i in range(1, len(equity)) if equity[i - 1] > 0]


def total_return(equity: Sequence[float]) -> float:
    return equity[-1] / equity[0] - 1 if len(equity) > 1 and equity[0] > 0 else 0.0


def cagr(equity: Sequence[float], dates: Sequence[date]) -> float:
    if len(equity) < 2 or equity[0] <= 0:
        return 0.0
    days = (dates[-1] - dates[0]).days
    if days <= 0:
        return 0.0
    return (equity[-1] / equity[0]) ** (365.25 / days) - 1


def max_drawdown(equity: Sequence[float]) -> dict:
    peak = equity[0]
    peak_idx = 0
    worst = 0.0
    worst_peak = 0
    worst_trough = 0
    for i, value in enumerate(equity):
        if value > peak:
            peak = value
            peak_idx = i
        dd = value / peak - 1
        if dd < worst:
            worst = dd
            worst_peak = peak_idx
            worst_trough = i
    return {"mdd": worst, "peak_index": worst_peak, "trough_index": worst_trough}


def longest_recovery(equity: Sequence[float], dates: Sequence[date]) -> dict:
    """고점 → 회복까지 걸린 최장 달력일수. 미회복 구간은 ongoing_days로 따로 보고."""
    peak = equity[0]
    peak_date = dates[0]
    longest = 0
    ongoing = 0
    for value, day in zip(equity, dates):
        if value >= peak:
            elapsed = (day - peak_date).days
            if elapsed > longest:
                longest = elapsed
            peak = value
            peak_date = day
            ongoing = 0
        else:
            ongoing = (day - peak_date).days
    return {"max_recovery_days": longest, "ongoing_days": ongoing, "unrecovered": ongoing > 0}


def volatility(returns: Sequence[float], periods: int = TRADING_DAYS) -> float:
    if len(returns) < 2:
        return 0.0
    return pstdev(returns) * math.sqrt(periods)


def _excess(returns: Sequence[float], rf_annual: float, rf_daily: Sequence[float] | None) -> list[float]:
    if rf_daily is not None:
        if len(rf_daily) != len(returns):
            raise ValueError("rf_daily length must match returns")
        return [r - rf for r, rf in zip(returns, rf_daily)]
    rf = (1 + rf_annual) ** (1 / TRADING_DAYS) - 1
    return [r - rf for r in returns]


def sharpe(
    returns: Sequence[float],
    rf_annual: float = 0.0,
    periods: int = TRADING_DAYS,
    rf_daily: Sequence[float] | None = None,
) -> float:
    if len(returns) < 2:
        return 0.0
    excess = _excess(returns, rf_annual, rf_daily)
    sd = pstdev(excess)
    if sd == 0:
        return 0.0
    return mean(excess) / sd * math.sqrt(periods)


def sortino(
    returns: Sequence[float],
    rf_annual: float = 0.0,
    periods: int = TRADING_DAYS,
    rf_daily: Sequence[float] | None = None,
) -> float:
    if len(returns) < 2:
        return 0.0
    excess = _excess(returns, rf_annual, rf_daily)
    downside = [min(0.0, r) for r in excess]
    dd = math.sqrt(sum(x * x for x in downside) / len(downside))
    if dd == 0:
        return 0.0
    return mean(excess) / dd * math.sqrt(periods)


def calmar(strategy_cagr: float, mdd: float) -> float:
    return strategy_cagr / abs(mdd) if mdd else 0.0


def alpha_simple(strategy_cagr: float, benchmark_cagr: float) -> float:
    return strategy_cagr - benchmark_cagr


def capm_alpha(returns: Sequence[float], benchmark_returns: Sequence[float], periods: int = TRADING_DAYS) -> float:
    n = min(len(returns), len(benchmark_returns))
    if n < 2:
        return 0.0
    r = np.asarray(returns[-n:], dtype=float)
    b = np.asarray(benchmark_returns[-n:], dtype=float)
    var = float(np.var(b, ddof=1))
    if var == 0:
        return 0.0
    beta = float(np.cov(r, b, ddof=1)[0, 1] / var)
    alpha_daily = float(np.mean(r) - beta * np.mean(b))
    return alpha_daily * periods


def win_rate(pnls: Sequence[float]) -> float:
    if not pnls:
        return 0.0
    return sum(1 for p in pnls if p > 0) / len(pnls)


def payoff_ratio(pnls: Sequence[float]) -> float:
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    if not wins or not losses:
        return 0.0
    return mean(wins) / abs(mean(losses))


def profit_factor(pnls: Sequence[float]) -> float:
    gains = sum(p for p in pnls if p > 0)
    losses = abs(sum(p for p in pnls if p < 0))
    return gains / losses if losses else 0.0


def average_cash_weight(daily: Sequence[dict]) -> float:
    if not daily:
        return 0.0
    return mean(d["cash_weight"] for d in daily)


def turnover(total_buy: float, total_sell: float, average_equity: float, years: float) -> float:
    if average_equity <= 0 or years <= 0:
        return 0.0
    return (total_buy + total_sell) / (2 * average_equity) / years


def trades_per_year(n_closed_trades: int, years: float) -> float:
    return n_closed_trades / years if years > 0 else 0.0


def bootstrap_ci(
    returns: Sequence[float],
    statistic: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    block: int = 20,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """순환 블록 부트스트랩(Circular Block Bootstrap) 신뢰구간(§6.5)."""
    r = np.asarray(returns, dtype=float)
    if len(r) < block:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(len(r) / block)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, len(r), size=n_blocks)
        parts = [np.take(r, np.arange(s, s + block), mode="wrap") for s in starts]
        sample = np.concatenate(parts)[: len(r)]
        stats[i] = statistic(sample)
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def dynamic_block_length(avg_holding_days: float, minimum: int = 20) -> int:
    """블록 길이 = max(20거래일, 평균 보유거래일 × 2) (§6.5)."""
    return max(minimum, int(math.ceil(avg_holding_days * 2)))


def cagr_from_returns(returns: np.ndarray, periods: int = TRADING_DAYS) -> float:
    if len(returns) == 0:
        return 0.0
    growth = float(np.prod(1 + returns))
    if growth <= 0:
        return -1.0
    years = len(returns) / periods
    return growth ** (1 / years) - 1


def summarize(equity: Sequence[float], dates: Sequence[date], benchmark_equity: Sequence[float] | None = None) -> dict:
    """일별 자산·날짜만으로 §7의 핵심 지표를 계산한다."""
    rets = daily_returns(equity)
    out = {
        "total_return": total_return(equity),
        "cagr": cagr(equity, dates),
        "volatility": volatility(rets),
        "sharpe": sharpe(rets),
        "sortino": sortino(rets),
        "mdd": max_drawdown(equity)["mdd"],
        "longest_recovery": longest_recovery(equity, dates),
        "calmar": calmar(cagr(equity, dates), max_drawdown(equity)["mdd"]),
    }
    if benchmark_equity and len(benchmark_equity) == len(equity):
        bench_rets = daily_returns(benchmark_equity)
        out["alpha_vs_benchmark"] = alpha_simple(out["cagr"], cagr(benchmark_equity, dates))
        out["capm_alpha"] = capm_alpha(rets, bench_rets)
        out["benchmark_cagr"] = cagr(benchmark_equity, dates)
    return out
