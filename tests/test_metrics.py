from datetime import date, timedelta

import pytest

from engine import metrics


def days(n, start=date(2026, 1, 1)):
    return [start + timedelta(days=i) for i in range(n)]


def test_total_return_and_cagr_one_year():
    equity = [1_000.0, 1_100.0]
    d = [date(2025, 1, 1), date(2026, 1, 1)]
    assert metrics.total_return(equity) == pytest.approx(0.10)
    assert metrics.cagr(equity, d) == pytest.approx(0.10, abs=0.001)


def test_max_drawdown_and_recovery():
    equity = [100, 120, 60, 120]
    dd = metrics.max_drawdown(equity)
    assert dd["mdd"] == pytest.approx(-0.5)
    assert dd["peak_index"] == 1
    assert dd["trough_index"] == 2

    rec = metrics.longest_recovery(equity, days(4))
    assert rec["max_recovery_days"] == 2
    assert rec["unrecovered"] is False


def test_unrecovered_drawdown_reported():
    equity = [100, 120, 90, 100]
    rec = metrics.longest_recovery(equity, days(4))
    assert rec["unrecovered"] is True
    assert rec["ongoing_days"] == 2


def test_volatility_and_sharpe_zero_variance():
    assert metrics.sharpe([0.01] * 50) == 0.0
    assert metrics.volatility([0.01] * 50) == 0.0


def test_sortino_uses_total_n_denominator():
    rets = [0.01, -0.02, 0.03]
    rf = 0.0
    excess = rets
    downside = [min(0.0, r) for r in excess]
    dd = (sum(x * x for x in downside) / len(rets)) ** 0.5
    expected = (sum(rets) / len(rets)) / dd * (252 ** 0.5)
    assert metrics.sortino(rets) == pytest.approx(expected)


def test_win_rate_payoff_profit_factor():
    pnls = [100, -50, 200, -100]
    assert metrics.win_rate(pnls) == 0.5
    assert metrics.payoff_ratio(pnls) == pytest.approx(2.0)
    assert metrics.profit_factor(pnls) == pytest.approx(2.0)


def test_turnover_and_trades_per_year():
    assert metrics.turnover(1_000, 1_000, 10_000, 2) == pytest.approx(0.05)
    assert metrics.trades_per_year(12, 3) == 4


def test_bootstrap_ci_is_ordered():
    returns = [0.001, -0.002, 0.003, -0.001, 0.002] * 40
    lo, hi = metrics.bootstrap_ci(returns, metrics.cagr_from_returns, n_boot=200, block=20, seed=7)
    assert lo < hi


def test_dynamic_block_length():
    assert metrics.dynamic_block_length(5) == 20
    assert metrics.dynamic_block_length(15) == 30


def test_summarize_with_benchmark():
    equity = [1_000, 1_100, 1_050, 1_200]
    bench = [1_000, 1_020, 1_010, 1_030]
    d = [date(2026, 1, 1) + timedelta(days=i) for i in range(4)]
    out = metrics.summarize(equity, d, bench)
    assert out["benchmark_cagr"] > 0
    assert out["alpha_vs_benchmark"] > 0
    assert "capm_alpha" in out
