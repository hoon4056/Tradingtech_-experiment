"""EXP-2026-006 IBS 되돌림 — 신호·청산·슬롯·슬리피지 스케줄 단위 테스트."""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments" / "EXP-2026-006-ibs-mean-reversion"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP_DIR))

from engine.execution import Bar, ExecutionContext, Order, Position  # noqa: E402
from engine.portfolio import PortfolioEngine, TickerOrder  # noqa: E402
from strategy_ibs import IBSConfig, IBSReversionStrategy, build_ibs_features, features_by_date  # noqa: E402


def _days(n: int, start: date = date(2024, 1, 2)) -> list[date]:
    return [start + timedelta(days=i) for i in range(n)]


def _state(day: date, positions: dict, cash: float = 100_000_000.0, equity: float = 100_000_000.0,
           closes: dict | None = None):
    return SimpleNamespace(date=day, cash=cash, equity=equity, positions=positions,
                           closes=closes or {})


def _features(tickers: list[str], dates: list[date], ibs_map: dict, sma_map: dict | None = None,
              close: float = 10_000.0) -> dict:
    out = {}
    for t in tickers:
        out[t] = {
            "ibs": {d: ibs_map.get((t, d), np.nan) for d in dates},
            "sma_ok": {d: (sma_map.get((t, d), True) if sma_map else True) for d in dates},
            "close": {d: close for d in dates},
        }
    return out


# --------------------------------------------------------------------- features
def test_ibs_formula_and_zero_range_excluded():
    days = _days(3)
    raw = pd.DataFrame({
        "date": days,
        "open": [100.0, 100.0, 100.0],
        "high": [110.0, 100.0, 110.0],
        "low": [90.0, 100.0, 90.0],
        "close": [92.0, 100.0, 109.0],
        "volume": [1000.0, 1000.0, 0.0],
        "value": [9.2e7, 1.0e8, 0.0],
    })
    f = build_ibs_features(raw)
    assert f.loc[0, "ibs"] == pytest.approx(0.1)
    assert np.isnan(f.loc[1, "ibs"])  # 고가 == 저가
    assert np.isnan(f.loc[2, "ibs"])  # 거래량 0(정지)


def test_sma200_uses_split_adjusted_close():
    # 202거래일: 1~150일차 100, 151일차 2:1 분할(종가 50, ratio 2) → 조정종가 100, 이후 50.
    n = 205
    days = _days(n)
    closes = np.array([100.0] * 150 + [50.0] * (n - 150))
    high = closes * 1.01
    low = closes * 0.99
    raw = pd.DataFrame({"date": days, "open": closes, "high": high, "low": low, "close": closes,
                        "volume": 1000.0, "value": closes * 1000})
    actions = {days[150]: 2.0}
    f = build_ibs_features(raw, actions)
    # 분할일 조정종가 = 전일 그대로 100 (연속)
    assert f.loc[150, "adj_close"] == pytest.approx(100.0)
    # 150일차까지 SMA200은 아직 200개 미만 → NaN, 200일차부터 값 존재
    assert np.isnan(f.loc[198, "sma200"])
    assert not np.isnan(f.loc[199, "sma200"])
    # 200일차 조정종가 50 < 조정 SMA200(~87.5) → sma_ok False
    assert f.loc[200, "sma_ok"] == False  # noqa: E712
    # 조정하지 않았다면 50이 SMA200(~87) 아래로 보였겠지만, 분할 직후엔 조정계열이 100으로 이어진다
    assert f.loc[150, "adj_close"] == pytest.approx(f.loc[149, "adj_close"])


# --------------------------------------------------------------------- strategy
def _strategy(n_days: int = 12, n_slots: int = 2, entry=0.2, exit_=0.8, max_hold=5,
              use_sma=True, tickers=("A", "B", "C"), ibs_map=None, sma_map=None, pool=None,
              start: date = date(2024, 1, 2)):
    days = _days(n_days, start=start)
    feats = _features(list(tickers), days, ibs_map or {}, sma_map=sma_map)
    year = days[0].year
    pools = {}
    for d in days:
        pools[d.year] = list(pool or tickers)
    cfg = IBSConfig(n_slots=n_slots, entry_ibs=entry, exit_ibs=exit_, max_hold_days=max_hold, use_sma200=use_sma)
    strat = IBSReversionStrategy(cfg, list(tickers), days, pools, feats)
    return strat, days, feats


def test_entry_requires_ibs_and_sma200():
    strat, days, _ = _strategy(ibs_map={("A", None): 0.1})
    # 신호: day1 A IBS 0.15 & SMA ok → BUY, day1 B IBS 0.1 but SMA false → 제외
    strat.features["A"]["ibs"][days[1]] = 0.15
    strat.features["B"]["ibs"][days[1]] = 0.10
    strat.features["B"]["sma_ok"][days[1]] = False
    pos = {t: Position() for t in ("A", "B", "C")}
    orders = strat.decide(_state(days[1], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    buys = [o for o in orders if o.order.side == "BUY"]
    assert [o.ticker for o in buys] == ["A"]
    assert buys[0].order.order_type == "MOO" and buys[0].order.validity == "DAY"
    assert buys[0].order.budget == pytest.approx(50_000_000.0)  # equity 1억 / 2슬롯


def test_entry_skipped_without_sma_filter_variant():
    strat, days, _ = _strategy(use_sma=False)
    strat.features["B"]["ibs"][days[1]] = 0.10
    strat.features["B"]["sma_ok"][days[1]] = False
    pos = {t: Position() for t in ("A", "B", "C")}
    orders = strat.decide(_state(days[1], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    assert [o.ticker for o in orders if o.order.side == "BUY"] == ["B"]


def test_lowest_ibs_priority_when_signals_exceed_slots():
    strat, days, _ = _strategy(n_slots=2)
    strat.features["A"]["ibs"][days[1]] = 0.15
    strat.features["B"]["ibs"][days[1]] = 0.05
    strat.features["C"]["ibs"][days[1]] = 0.10
    pos = {t: Position() for t in ("A", "B", "C")}
    orders = strat.decide(_state(days[1], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    assert [o.ticker for o in orders] == ["B", "C"]  # IBS 낮은 순
    assert strat.entry_signals_unselected == 1


def test_tie_break_by_ticker_code():
    strat, days, _ = _strategy(n_slots=1)
    strat.features["A"]["ibs"][days[1]] = 0.10
    strat.features["B"]["ibs"][days[1]] = 0.10
    pos = {t: Position() for t in ("A", "B", "C")}
    orders = strat.decide(_state(days[1], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    assert [o.ticker for o in orders] == ["A"]


def test_time_exit_counts_entry_fill_day_as_day_one():
    strat, days, _ = _strategy(n_slots=2, max_hold=5)
    pos = {t: Position() for t in ("A", "B", "C")}
    pos["A"].apply_buy(100, 10000)
    strat.positions_ref = pos
    strat.on_fill({"ticker": "A", "side": "BUY", "date": days[1]})
    strat._positions = pos
    # day1~day4(1~4일차)는 청산 주문 없음
    for k in range(1, 5):
        orders = strat.decide(_state(days[k], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
        assert all(o.order.side != "SELL" for o in orders)
    # day5 종가(5일차) → 다음 날 시가 매도 주문
    orders = strat.decide(_state(days[5], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    sells = [o for o in orders if o.order.side == "SELL"]
    assert [o.ticker for o in sells] == ["A"] and sells[0].order.reason == "EXIT_TIME"
    assert sells[0].order.created_on == days[5] and sells[0].order.qty_pct == 1.0


def test_ibs_exit_signal_and_carry_after_unfilled_sell():
    strat, days, _ = _strategy(n_slots=2, max_hold=5)
    pos = {t: Position() for t in ("A", "B", "C")}
    pos["A"].apply_buy(100, 10000)
    strat._positions = pos
    strat.on_fill({"ticker": "A", "side": "BUY", "date": days[1]})
    strat._positions = pos
    strat.features["A"]["ibs"][days[2]] = 0.85
    orders = strat.decide(_state(days[2], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    sells = [o for o in orders if o.order.side == "SELL"]
    assert sells and sells[0].order.reason == "EXIT_IBS"
    # 다음 날에도 팔리지 않았으면 IBS 조건이 사라져도 재발주(이월)
    strat.features["A"]["ibs"][days[3]] = 0.50
    orders = strat.decide(_state(days[3], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    sells = [o for o in orders if o.order.side == "SELL"]
    assert sells and sells[0].order.reason == "EXIT_CARRY"


def test_same_day_sell_frees_slot_but_ticker_not_rebought():
    strat, days, _ = _strategy(n_slots=1, max_hold=5)
    pos = {t: Position() for t in ("A", "B", "C")}
    pos["A"].apply_buy(100, 10000)
    strat._positions = pos
    strat.on_fill({"ticker": "A", "side": "BUY", "date": days[1]})
    strat._positions = pos
    strat.features["A"]["ibs"][days[2]] = 0.85   # A 매도 신호
    strat.features["B"]["ibs"][days[2]] = 0.10   # B 진입 신호
    strat.features["A"]["ibs"][days[2]] = 0.85
    orders = strat.decide(_state(days[2], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    assert [(o.ticker, o.order.side) for o in orders] == [("A", "SELL"), ("B", "BUY")]


def test_held_ticker_is_not_added_again():
    strat, days, _ = _strategy(n_slots=2)
    pos = {t: Position() for t in ("A", "B", "C")}
    pos["A"].apply_buy(100, 10000)
    strat._positions = pos
    strat.on_fill({"ticker": "A", "side": "BUY", "date": days[1]})
    strat._positions = pos
    strat.features["A"]["ibs"][days[2]] = 0.05
    orders = strat.decide(_state(days[2], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    assert all(o.ticker != "A" for o in orders)


def test_high_price_lot_rule_skips_order():
    strat, days, _ = _strategy(n_slots=10)
    strat.features["A"]["ibs"][days[1]] = 0.05
    pos = {t: Position() for t in ("A", "B", "C")}
    # 배정액 = 1억/10 = 1,000만. 1주 가격 1,000만 → 1,000만 < 1,000만×1.05 → 건너뜀
    orders = strat.decide(_state(days[1], pos, closes={"A": 10_000_000, "B": 10000, "C": 10000}))
    assert orders == [] and strat.entry_skipped_lot == 1


def test_pool_uses_signal_day_year():
    strat, days, _ = _strategy(start=date(2024, 12, 30))
    # 12/30·12/31(2024년) 신호는 2024년 풀, 1/1(2025년) 신호부터 2025년 풀
    strat.pool_by_year = {2024: ["A"], 2025: ["B", "C"]}
    pos = {t: Position() for t in ("A", "B", "C")}
    strat.features["B"]["ibs"][days[0]] = 0.05
    strat.features["A"]["ibs"][days[0]] = 0.05
    orders = strat.decide(_state(days[0], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    assert [o.ticker for o in orders] == ["A"]
    assert strat.pool_used_by_day[days[0]] == ["A"]
    # 12/31(day1) 신호도 아직 2024년 풀
    strat.features["B"]["ibs"][days[1]] = 0.05
    orders = strat.decide(_state(days[1], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    assert all(o.ticker != "B" for o in orders)
    assert strat.pool_used_by_day[days[1]] == ["A"]
    # 1/1(day2, 2025년) 신호부터 2025년 풀
    strat.features["B"]["ibs"][days[2]] = 0.05
    orders = strat.decide(_state(days[2], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    assert [o.ticker for o in orders] == ["B"]
    assert strat.pool_used_by_day[days[2]] == ["B", "C"]


def test_exit_carry_expires_after_five_trading_days_and_returns_to_normal_rules():
    strat, days, _ = _strategy(n_days=16, n_slots=2, max_hold=10)
    pos = {t: Position() for t in ("A", "B", "C")}
    pos["A"].apply_buy(100, 10000)
    strat._positions = pos
    strat.on_fill({"ticker": "A", "side": "BUY", "date": days[1]})
    strat._positions = pos
    strat.features["A"]["ibs"][days[2]] = 0.85
    orders = strat.decide(_state(days[2], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    assert [o.order.reason for o in orders if o.order.side == "SELL"] == ["EXIT_IBS"]
    # 미체결이 이어지면 day3~day7(이월 1~5거래일) 재발주
    for k in range(3, 8):
        orders = strat.decide(_state(days[k], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
        sells = [o for o in orders if o.order.side == "SELL"]
        assert sells and sells[0].order.reason == "EXIT_CARRY", k
    # day8: 이월 6거래일 → 취소(MISSED), IBS도 시간청산(10일)도 아님 → 재발주 없음
    orders = strat.decide(_state(days[8], pos, closes={"A": 10000, "B": 10000, "C": 10000}))
    assert all(o.order.side != "SELL" for o in orders)
    assert strat.exit_carry_expired == 1


# --------------------------------------------------------------------- engine schedule
class _OneBuy:
    def __init__(self, day: date, ticker: str):
        self.day, self.ticker, self.done = day, ticker, False

    def decide(self, state):
        if state.date == self.day and not self.done:
            self.done = True
            return [TickerOrder(self.ticker, Order("BUY", 10**9, "MOO", reason="ENTRY_TEST",
                                                   validity="DAY", budget=100_000.0))]
        return []


def _engine_fill_price(schedule):
    d1, d2 = date(2024, 1, 2), date(2024, 1, 3)
    bars = {"A": [Bar(d1, 10000, 10100, 9900, 10000, 1000, prev_close=10000),
                  Bar(d2, 10000, 10100, 9900, 10000, 1000, prev_close=10000)]}
    ctx = {"A": ExecutionContext(market="KOSPI", instrument="STOCK", slippage_rate=0.0005)}
    eng = PortfolioEngine(bars, calendar=[d1, d2], cash=1_000_000.0, ctx=ctx,
                          slippage_schedule=schedule)
    res = eng.run(_OneBuy(d1, "A"))
    return res.fills[0]["price"]


def test_per_day_slippage_schedule_changes_fill_price():
    d2 = date(2024, 1, 3)
    base = _engine_fill_price(None)
    high = _engine_fill_price({"A": {d2: 0.0015}})  # D 등급 0.15%
    assert base == 10010   # 0.05% → 10005, 호가 10원 올림 = 10010
    assert high == 10020   # 0.15% → 10015, 호가 10원 올림 = 10020


# --------------------------------------------------------------------- data snapshot
def test_universe_six_years_and_30_picks():
    pools = json.loads((EXP_DIR / "data" / "universe_pit_mcap.json").read_text(encoding="utf-8"))
    chosen = [p for p in pools if 2021 <= p["year"] <= 2026]
    assert [p["year"] for p in chosen] == list(range(2021, 2027))
    for p in chosen:
        assert len(p["picks"]) == 30
        assert sum(1 for x in p["picks"] if x["market"] == "KOSPI") == 20
        assert sum(1 for x in p["picks"] if x["market"] == "KOSDAQ") == 10
