"""EXP-2026-008 터틀 55/20 돈치안 돌파 — 지표·채널·선택·청산·엔진 통합 단위 테스트."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP_DIR = Path(__file__).resolve().parents[1] / "experiments" / "EXP-2026-008-turtle-55-20"
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.execution import Bar, ExecutionContext  # noqa: E402
from engine.portfolio import PortfolioEngine  # noqa: E402
from strategy_turtle import (  # noqa: E402
    TurtleConfig,
    TurtleDonchianPIT,
    build_features,
    split_adjusted_series,
)


def _calendar(n: int, start: date = date(2023, 1, 2)) -> list[date]:
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _raw(cal: list[date], close: list[float], high: list[float] | None = None,
         low: list[float] | None = None, volume: list[float] | None = None) -> pd.DataFrame:
    close = list(map(float, close))
    high = list(map(float, high if high is not None else [c * 1.01 for c in close]))
    low = list(map(float, low if low is not None else [c * 0.99 for c in close]))
    volume = list(map(float, volume if volume is not None else [100_000.0] * len(close)))
    return pd.DataFrame({
        "date": cal, "open": close, "high": high, "low": low, "close": close,
        "volume": volume, "value": [c * v for c, v in zip(close, volume)],
    })


# ------------------------------------------------------------------ 지표
def test_split_adjusted_series_is_continuous_across_split():
    cal = _calendar(5)
    raw = pd.DataFrame({
        "date": cal, "open": [100, 100, 50, 50, 55], "high": [102, 102, 51, 52, 56],
        "low": [98, 98, 49, 49, 54], "close": [100, 100, 50, 50, 55],
        "volume": [1000] * 5, "value": [100_000] * 5,
    }).set_index("date")
    px_c, px_h, px_l, atr = split_adjusted_series(raw, {cal[2]: 2.0}, atr_period=2)
    # 분할일(가격 0.5배·수량 2배)에 가격지수는 연속: 100 → 100 → 100 → 100 → 110
    assert px_c.iloc[0] == pytest.approx(100.0)
    assert px_c.iloc[2] == pytest.approx(100.0)
    assert px_c.iloc[3] == pytest.approx(100.0)
    assert px_c.iloc[4] == pytest.approx(110.0)
    # 고가·저가도 같은 조정계수로 스케일
    assert px_h.iloc[2] == pytest.approx(102.0)
    assert px_l.iloc[2] == pytest.approx(98.0)
    assert np.isfinite(atr.iloc[1]) and atr.iloc[1] > 0
    assert np.isnan(atr.iloc[0])  # 2일 워밍업 전


def test_features_use_prior_window_excluding_today_and_require_full_window():
    cal = _calendar(60)
    close = [100.0] * 56 + [120.0, 100.0, 100.0, 100.0]
    high = [101.0] * 56 + [125.0, 101.0, 101.0, 101.0]
    low = [99.0] * 56 + [95.0, 99.0, 99.0, 99.0]
    raw = _raw(cal, close, high, low)
    cfg = TurtleConfig(fast=55, slow=20)
    f = build_features(raw, {}, cal, cfg)
    # 인덱스 54까지는 55일 창이 안 찬다 → NaN
    assert np.isnan(f["entry_high"][54]) and np.isnan(f["exit_low"][19])
    assert np.isfinite(f["entry_high"][55])
    # 인덱스 55의 채널은 [0..54]의 고가 최대 = 101 (당일 125 미포함)
    assert f["entry_high"][55] == pytest.approx(101.0)
    assert f["exit_low"][55] == pytest.approx(99.0)
    # 인덱스 56의 채널은 [1..55] → 당일 125(인덱스 56)는 제외, 이전 최고 101
    assert f["entry_high"][56] == pytest.approx(101.0)
    # 인덱스 57의 채널은 [2..56] → 125가 들어온다
    assert f["entry_high"][57] == pytest.approx(125.0)
    # 종가 100은 채널 125 미만이라 돌파 아님 (돌파: 인덱스 56 종가 120 > 101)


def test_halt_count_in_prior_window_blocks_entry_at_5_days():
    cal = _calendar(60)
    close = [100.0] * 55 + [110.0] * 5
    vol = [100_000.0] * 60
    # 창 [0..54] 안에 5일 거래정지 → 인덱스 55의 halt=5 → 진입 금지
    for i in range(10, 15):
        vol[i] = 0.0
    f = build_features(_raw(cal, close, volume=vol), {}, cal, TurtleConfig())
    assert f["halt"][55] == pytest.approx(5.0)
    # 4일만 정지면 허용
    vol2 = list(vol)
    vol2[14] = 100_000.0
    f2 = build_features(_raw(cal, close, volume=vol2), {}, cal, TurtleConfig())
    assert f2["halt"][55] == pytest.approx(4.0)


# ------------------------------------------------------------------ 전략 선택·청산
class _Pos:
    def __init__(self, q: int):
        self.quantity = q


class _State:
    def __init__(self, day, closes, positions, equity=100_000_000.0, cash=100_000_000.0):
        self.date = day
        self.closes = closes
        self.positions = positions
        self.equity = equity
        self.cash = cash


def _feat(n: int, pc: float, eh: float, el: float, atr: float = 1.0,
          halt: float = 0.0, volume: float = 100_000.0, value: float = 1e9):
    return {
        "px_close": np.full(n, pc, dtype=float),
        "entry_high": np.full(n, eh, dtype=float),
        "exit_low": np.full(n, el, dtype=float),
        "atr": np.full(n, atr, dtype=float),
        "halt": np.full(n, halt, dtype=float),
        "volume": np.full(n, volume, dtype=float),
        "value": np.full(n, value, dtype=float),
    }


def _setup(features: dict, top_n: int = 10, atr_mult: float | None = 2.0, calendar_n: int = 5):
    cal = _calendar(calendar_n)
    tickers = list(features)
    day = cal[1]
    strat = TurtleDonchianPIT(
        TurtleConfig(top_n=top_n, atr_mult=atr_mult), tickers, cal,
        {cal[2].year: tickers, cal[0].year: tickers}, features)
    closes = {t: 1000.0 for t in tickers}
    positions = {t: _Pos(0) for t in tickers}
    return cal, day, strat, closes, positions


def test_entry_breakout_order_budget_and_strength():
    # A: 종가 110 > 채널 100 (+10%) / B: 105 > 100 (+5%) / C: 100 = 100 (돌파 아님)
    feats = {"A": _feat(5, 110.0, 100.0, 90.0), "B": _feat(5, 105.0, 100.0, 90.0),
             "C": _feat(5, 100.0, 100.0, 90.0)}
    cal, day, strat, closes, positions = _setup(feats, top_n=10)
    closes.update({"A": 11_000.0, "B": 10_500.0, "C": 10_000.0})
    orders = strat.decide(_State(day, closes, positions))
    by = {o.ticker: o.order for o in orders}
    assert set(by) == {"A", "B"} and all(o.side == "BUY" for o in by.values())
    # 예산 = min(총자산/10, 현금/2 × 0.995) = min(1천만, 4,975만) = 1천만
    assert by["A"].budget == pytest.approx(10_000_000.0)
    assert by["B"].budget == pytest.approx(10_000_000.0)
    # 돌파강도 내림차순: A(0.10) → B(0.05)
    entries = strat.signals_by_day[day]["entries"]
    assert [e["ticker"] for e in entries] == ["A", "B"]
    assert entries[0]["strength"] == pytest.approx(0.10)


def test_slot_cap_and_tiebreak_by_value_then_ticker():
    feats = {
        "A": _feat(5, 110.0, 100.0, 90.0, value=5e9),
        "B": _feat(5, 110.0, 100.0, 90.0, value=9e9),
        "C": _feat(5, 110.0, 100.0, 90.0, value=9e9),
    }
    cal, day, strat, closes, positions = _setup(feats, top_n=1)
    closes.update({"A": 1100.0, "B": 1100.0, "C": 1100.0})
    orders = strat.decide(_State(day, closes, positions))
    # 돌파강도 동률 → T일 거래대금 내림차순(B·C 9e9) → 종목코드 오름차순(B)
    assert [o.ticker for o in orders] == ["B"]
    assert strat.signals_by_day[day]["free_slots"] == 1


def test_held_ticker_is_not_bought_again_and_slots_count():
    feats = {"A": _feat(5, 110.0, 100.0, 90.0), "B": _feat(5, 105.0, 100.0, 90.0),
             "C": _feat(5, 104.0, 100.0, 90.0)}
    cal, day, strat, closes, positions = _setup(feats, top_n=2)
    positions["A"] = _Pos(10)  # A 이미 보유 → 추가 매수(피라미딩) 없음
    closes.update({"A": 11_000.0, "B": 10_500.0, "C": 10_400.0})
    orders = strat.decide(_State(day, closes, positions, equity=100_000_000.0, cash=100_000_000.0))
    assert [o.ticker for o in orders] == ["B"]  # 빈 슬롯 1개 → 돌파강도 2위 B


def test_exit_on_20day_low_and_stop_and_pool_drop():
    # 보유 A: 20일 저가(90) 아래 종가 89 → EXIT_LOW
    feats = {"A": _feat(5, 89.0, 100.0, 90.0), "B": _feat(5, 100.0, 100.0, 90.0),
             "C": _feat(5, 100.0, 100.0, 90.0)}
    cal, day, strat, closes, positions = _setup(feats)
    positions["A"] = _Pos(10)
    closes.update({"A": 890.0, "B": 1000.0, "C": 1000.0})
    orders = strat.decide(_State(day, closes, positions, equity=100_000_000.0, cash=0.0))
    assert [(o.ticker, o.order.side) for o in orders] == [("A", "SELL")]
    assert orders[0].order.reason == "EXIT_LOW"

    # 2N 손절: 진입가 1000, N=10 → 손절가 980, 종가 980 이하 → EXIT_STOP
    feats2 = {"A": _feat(5, 95.0, 100.0, 90.0, atr=10.0)}
    cal, day, strat, closes, positions = _setup(feats2)
    positions["A"] = _Pos(10)
    closes["A"] = 980.0
    strat.on_fill({"ticker": "A", "side": "BUY", "price": 1000.0})  # pending_n 없음 → stop 미설정
    strat.pending_n["A"] = 10.0
    strat.on_fill({"ticker": "A", "side": "BUY", "price": 1000.0})
    assert strat.stop_price["A"] == pytest.approx(980.0)
    orders = strat.decide(_State(day, closes, positions, equity=100_000_000.0, cash=0.0))
    assert orders[0].order.reason == "EXIT_STOP"

    # 풀 탈락: 내년 풀에 A가 없으면 EXIT_POOL_DROP
    cal2 = [date(2023, 12, 28), date(2023, 12, 29), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
    feats3 = {"A": _feat(5, 100.0, 90.0, 80.0), "B": _feat(5, 100.0, 100.0, 90.0)}
    strat3 = TurtleDonchianPIT(TurtleConfig(top_n=2), ["A", "B"], cal2,
                               {2023: ["A", "B"], 2024: ["B"]},
                               {"A": feats3["A"], "B": feats3["B"]})
    pos = {"A": _Pos(10), "B": _Pos(0)}
    orders = strat3.decide(_State(cal2[1], {"A": 1000.0, "B": 1000.0}, pos,
                                  equity=100_000_000.0, cash=0.0))
    assert orders[0].order.reason == "EXIT_POOL_DROP"


def test_pending_exit_is_reissued_until_filled_and_ticker_not_rebought():
    feats = {"A": _feat(5, 89.0, 100.0, 90.0), "B": _feat(5, 105.0, 100.0, 90.0)}
    cal, day, strat, closes, positions = _setup(feats, top_n=2)
    positions["A"] = _Pos(10)
    closes.update({"A": 890.0, "B": 1050.0})
    state = _State(day, closes, positions, equity=100_000_000.0, cash=0.0)
    o1 = strat.decide(state)
    assert [(o.ticker, o.order.reason) for o in o1] == [("A", "EXIT_LOW"), ("B", "ENTRY_TURTLE")]
    # A 매도가 미체결된 채 다음 날에도 보유 중 → EXIT_CARRY로 재발주
    state2 = _State(cal[2], closes, positions, equity=100_000_000.0, cash=0.0)
    o2 = strat.decide(state2)
    assert any(o.ticker == "A" and o.order.reason == "EXIT_CARRY" for o in o2)
    # A가 청산된 뒤에는 상태 정리
    positions["A"] = _Pos(0)
    o3 = strat.decide(_State(cal[3], closes, positions, equity=100_000_000.0, cash=0.0))
    assert all(o.ticker != "A" for o in o3)


def test_pending_n_survives_until_fill_for_suspension_carry():
    feats = {"A": _feat(5, 110.0, 100.0, 90.0, atr=10.0)}
    cal, day, strat, closes, positions = _setup(feats, top_n=1)
    closes["A"] = 1100.0
    strat.decide(_State(day, closes, positions))
    # 신호일 종가 기준 N 환산: ATR 10 × 원주가 1100 / 가격지수 110 = 100 → pending_n=100
    assert strat.pending_n["A"] == pytest.approx(100.0)
    # 아직 체결되지 않은 채 다음 날 decide가 돌아도 pending_n이 남아야 한다(거래정지 이월 대비)
    strat.decide(_State(cal[2], closes, positions))
    assert strat.pending_n["A"] == pytest.approx(100.0)
    # 체결되면 그 시점에 2N 손절가를 확정한다: 1200 − 2×100 = 1000
    strat.on_fill({"ticker": "A", "side": "BUY", "price": 1200.0})
    assert strat.stop_price["A"] == pytest.approx(1000.0)
    assert "A" not in strat.pending_n


def test_adjust_corp_flag_scales_stop_and_pending_n_on_split_day():
    cal = _calendar(5)
    feats = {"A": _feat(5, 100.0, 100.0, 90.0)}
    strat = TurtleDonchianPIT(TurtleConfig(top_n=1, adjust_corp=True), ["A"], cal,
                              {cal[0].year: ["A"]}, feats,
                              corp_ratios={"A": {cal[1]: 2.0}})
    strat.stop_price["A"] = 1200.0
    strat.pending_n["A"] = 100.0
    orders = strat.decide(_State(cal[1], {"A": 1000.0}, {"A": _Pos(10)}, equity=10_000_000.0))
    assert strat.stop_price["A"] == pytest.approx(600.0)  # 2:1 분할 → 손절가도 반토막
    assert strat.pending_n["A"] == pytest.approx(50.0)
    # 손절가 600 < 종가 1000 → 손절 사유가 아니다
    assert all(o.order.reason != "EXIT_STOP" for o in orders)


def test_entry_skip_lot_no_reallocation():
    feats = {"A": _feat(5, 110.0, 100.0, 90.0), "B": _feat(5, 105.0, 100.0, 90.0)}
    cal, day, strat, closes, positions = _setup(feats, top_n=10)
    closes.update({"A": 30_000_000.0, "B": 10_000.0})  # A 1주 3천만 > 슬롯 1천만×1.05
    orders = strat.decide(_State(day, closes, positions, equity=100_000_000.0, cash=100_000_000.0))
    assert [o.ticker for o in orders] == ["B"]
    assert strat.entry_skipped_slot == 1
    assert orders[0].order.budget == pytest.approx(10_000_000.0)


# ------------------------------------------------------------------ 엔진 통합
def test_engine_integration_entry_next_open_and_exit_low():
    cal = _calendar(62, date(2023, 1, 2))
    # 55일 박스(고가 101·저가 99·종가 100) → 55일째(인덱스 55) 종가 110으로 돌파
    close = [100.0] * 55 + [110.0, 110.0, 110.0, 110.0, 88.0, 88.0, 88.0]
    high = [101.0] * 55 + [111.0, 111.0, 111.0, 111.0, 111.0, 89.0, 89.0]
    low = [99.0] * 55 + [109.0, 109.0, 109.0, 109.0, 87.0, 87.0, 87.0]
    raw = _raw(cal, close, high, low)
    cfg = TurtleConfig(top_n=1, atr_mult=None)  # 20일 저가 청산 경로 검증(2N 손절 별도 검증)
    f = build_features(raw, {}, cal, cfg)
    bars, prev = [], None
    for i, d in enumerate(cal):
        p = close[i]
        bars.append(Bar(d, p, high[i], low[i], p, 5_000_000.0, prev_close=prev))
        prev = p
    day_sig = cal[55]
    strat = TurtleDonchianPIT(cfg, ["A"], cal, {2023: ["A"], 2024: ["A"]}, {"A": f})
    ctx = {"A": ExecutionContext(market="KOSPI", instrument="STOCK", slippage_rate=0.0005)}
    engine = PortfolioEngine({"A": bars}, cal, cash=1_000_000.0, ctx=ctx, mode="cash_pool")
    result = engine.run(strat)
    fills = [(x["date"], x["side"], x["reason"], x["price"]) for x in result.fills]
    buys = [x for x in fills if x[1] == "BUY"]
    sells = [x for x in fills if x[1] == "SELL"]
    # 돌파일(인덱스 55) 다음 거래일 시가 매수
    assert len(buys) == 1 and buys[0][0] == cal[56] and buys[0][2] == "ENTRY_TURTLE"
    assert buys[0][3] >= 110  # 슬리피지 가산
    # 인덱스 59 종가 88 < 직전 20일 저가(99) → 다음 거래일 시가 매도
    assert len(sells) == 1 and sells[0][0] == cal[60]
    assert sells[0][2] == "EXIT_LOW" and sells[0][3] <= 88
    assert all(d["cash"] >= -1e-6 for d in result.daily)
    for d in result.daily:
        assert abs(d["equity"] - (d["cash"] + d["market_value"])) < 1.0
