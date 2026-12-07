"""EXP-2026-005 — 유니버스 교체·선택 규칙 단위 테스트."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments" / "EXP-2026-005-dual-momentum-10y"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy_dual_momentum_10y import (  # noqa: E402
    DualMomentumConfig,
    DualMomentumPIT,
    month_end_dates,
    moment_12m,
    total_return_index,
)


def _tr(values, start="2018-01-01", end="2020-01-31"):
    idx = pd.date_range(start, end, periods=len(values)).date
    return pd.Series(values, index=idx, dtype=float)


def test_total_return_index_applies_split_and_dividend():
    closes = pd.Series([100.0, 50.0, 52.0], index=[date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 4)])
    tr = total_return_index(closes, {date(2020, 1, 3): 2.0}, {})
    assert tr.iloc[1] == pytest.approx(100.0)      # 2:1 분할은 총수익 불변
    assert tr.iloc[2] == pytest.approx(104.0)      # 52 × 1주 → +4%
    tr2 = total_return_index(closes.iloc[[0, 2]], {date(2020, 1, 3): 2.0}, {date(2020, 1, 3): 10.0})
    assert tr2.iloc[0] == 100.0


def test_moment_12m_uses_last_trading_day_before_365_days():
    idx = [date(2019, 1, 2), date(2020, 1, 1), date(2020, 1, 2), date(2020, 12, 30)]
    tr = pd.Series([100.0, 110.0, 120.0, 150.0], index=idx)
    # 2020-12-30 기준 365일 전 = 2019-12-31 → 그 이전 최근 거래일 2019-01-02(100)
    assert moment_12m(tr, date(2020, 12, 30)) == pytest.approx(0.5)
    assert moment_12m(tr, date(2019, 6, 1)) is None


def test_month_end_dates_picks_last_trading_day():
    cal = [date(2020, 1, 30), date(2020, 1, 31), date(2020, 2, 3), date(2020, 2, 28)]
    assert month_end_dates(cal, date(2020, 1, 1), date(2020, 2, 29)) == [date(2020, 1, 31), date(2020, 2, 28)]


class _Pos:
    def __init__(self, qty=800):
        self.quantity = qty


class _State:
    def __init__(self, day, closes, equity=100_000_000.0, cash=20_000_000.0):
        self.date = day
        self.closes = closes
        self.equity = equity
        self.cash = cash
        self.positions = {t: _Pos(0) for t in closes}


def test_select_respects_absolute_filter_and_top_n():
    cfg = DualMomentumConfig(top_n=2, hurdle=0.0, use_absolute=True)
    strat = DualMomentumPIT(cfg, ["A", "B", "C"], set(), {}, {})
    assert strat.select({"A": 0.3, "B": -0.1, "C": 0.1}) == ["A", "C"]
    assert strat.select({"A": -0.1, "B": -0.2}) == []
    cfg2 = DualMomentumConfig(top_n=2, use_absolute=False)
    strat2 = DualMomentumPIT(cfg2, ["A", "B", "C"], set(), {}, {})
    assert strat2.select({"A": 0.3, "B": -0.1, "C": 0.1}) == ["A", "C"]
    assert strat2.select({"A": -0.1, "B": -0.2, "C": -0.3}) == ["A", "B"]


def test_pool_for_signal_is_used_at_signal_date():
    day = date(2020, 1, 31)
    tr = {"A": _tr([100, 120]), "B": _tr([100, 110]), "C": _tr([100, 300])}
    cfg = DualMomentumConfig(top_n=1)
    strat = DualMomentumPIT(cfg, ["A", "B", "C"], {day}, tr, {day: ["A", "B"]})
    state = _State(day, {"A": 1000.0, "B": 1000.0, "C": 1000.0})
    strat.decide(state)
    # C는 풀에 없으므로 12개월 수익률 200%여도 선택되지 않는다
    assert strat.target == ["A"]
    assert strat.pool_used_by_signal[day] == ["A", "B"]
