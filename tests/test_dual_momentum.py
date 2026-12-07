"""EXP-2026-004 듀얼 모멘텀 전략 단위 테스트."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments" / "EXP-2026-004-dual-momentum"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from strategy_dual_momentum import (  # noqa: E402
    DualMomentum,
    DualMomentumConfig,
    moment_12m,
    month_end_dates,
    total_return_index,
)


def _series(pairs):
    return pd.Series([p for _, p in pairs], index=[d for d, _ in pairs], dtype=float)


def test_split_day_keeps_total_return_continuous():
    closes = _series([(date(2022, 6, 24), 40000), (date(2022, 6, 27), 10000)])
    tr = total_return_index(closes, {date(2022, 6, 27): 4.0}, {})
    assert abs(tr.iloc[1] - tr.iloc[0]) < 1e-9


def test_dividend_day_keeps_total_return_continuous():
    closes = _series([(date(2021, 12, 28), 40000), (date(2021, 12, 29), 39000)])
    tr = total_return_index(closes, {}, {date(2021, 12, 29): 1000.0})
    assert abs(tr.iloc[1] - tr.iloc[0]) < 1e-9


def test_moment_12m_uses_last_trading_day_on_or_before_365_days():
    d0 = date(2020, 11, 30)
    d1 = date(2021, 11, 30)
    tr = _series([(d0, 100.0), (date(2021, 3, 2), 120.0), (d1, 150.0)])
    # 2020-11-30은 2021-11-30 - 365일(2020-11-30)에 정확히 존재 → 기준점
    assert abs(moment_12m(tr, d1) - 0.5) < 1e-12


def test_moment_12m_has_no_lookahead():
    base = [(date(2020, 11, 30), 100.0), (date(2021, 11, 30), 150.0)]
    a = _series(base)
    b = _series(base + [(date(2021, 12, 1), 10.0), (date(2022, 1, 3), 5.0)])
    assert abs(moment_12m(a, date(2021, 11, 30)) - moment_12m(b, date(2021, 11, 30))) < 1e-12


def test_month_end_dates_picks_last_trading_day():
    cal = [date(2021, 11, 29), date(2021, 11, 30), date(2021, 12, 1), date(2021, 12, 30),
           date(2021, 12, 31), date(2022, 1, 3)]
    ends = month_end_dates(cal, date(2021, 11, 29), date(2022, 1, 31))
    assert ends == [date(2021, 11, 30), date(2021, 12, 31), date(2022, 1, 3)]


def test_select_applies_relative_then_absolute_filter():
    cfg = DualMomentumConfig(top_n=2, hurdle=0.0, use_absolute=True)
    strat = DualMomentum(cfg, ["A", "B", "C", "D"], set(), {})
    picked = strat.select({"A": 0.5, "B": -0.1, "C": 0.2, "D": -0.3})
    assert picked == ["A", "C"]

    cfg2 = DualMomentumConfig(top_n=3, hurdle=0.0, use_absolute=True)
    strat2 = DualMomentum(cfg2, ["A", "B", "C", "D"], set(), {})
    # 상위 3(A,C,B) 중 B는 음수라 탈락, 슬롯은 현금 → 2종목만
    assert strat2.select({"A": 0.5, "B": -0.1, "C": 0.2, "D": -0.3}) == ["A", "C"]


def test_select_without_absolute_filter_takes_top_n():
    cfg = DualMomentumConfig(top_n=2, hurdle=0.0, use_absolute=False)
    strat = DualMomentum(cfg, ["B", "A", "C"], set(), {})
    assert strat.select({"A": 0.5, "B": -0.1, "C": 0.2}) == ["A", "C"]


def test_select_tie_break_is_deterministic_by_ticker():
    cfg = DualMomentumConfig(top_n=2, hurdle=0.0, use_absolute=True)
    strat = DualMomentum(cfg, ["000002", "000001", "000003"], set(), {})
    assert strat.select({"000003": 0.1, "000002": 0.1, "000001": 0.1}) == ["000001", "000002"]


def test_hurdle_blocks_weak_names():
    cfg = DualMomentumConfig(top_n=5, hurdle=0.03, use_absolute=True)
    strat = DualMomentum(cfg, ["A", "B"], set(), {})
    assert strat.select({"A": 0.02, "B": 0.05}) == ["B"]
