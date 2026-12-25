"""EXP-2026-009 댄 쟁거식 하락 추세선 돌파 + 절반 익절(Exit A/B) — 피벗·추세선·신호·청산·엔진 통합 단위 테스트."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP_DIR = Path(__file__).resolve().parents[1] / "experiments" / "EXP-2026-009-zanger-trendline-ab"
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.execution import Bar, ExecutionContext  # noqa: E402
from engine.portfolio import PortfolioEngine  # noqa: E402
from strategy_zanger import (  # noqa: E402
    ZangerConfig,
    ZangerTrendlinePIT,
    build_features,
    pivot_flags,
    split_adjusted_series,
    trendline_arrays,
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
    px_c, px_h, px_l = split_adjusted_series(raw, {cal[2]: 2.0})
    assert px_c.iloc[0] == pytest.approx(100.0)
    assert px_c.iloc[2] == pytest.approx(100.0)
    assert px_c.iloc[4] == pytest.approx(110.0)
    assert px_h.iloc[2] == pytest.approx(102.0)
    assert px_l.iloc[2] == pytest.approx(98.0)


def test_pivot_flags_require_strict_left_and_ge_right():
    arr = np.array([1, 2, 3, 5, 3, 2, 1, 2, 3, 5, 3, 2, 1.0])
    f = pivot_flags(arr, 3, high=True)
    assert f[3] and f[9]
    # 우측 창 끝에 같은 값이 있어도(동일 고점) 피벗으로 인정: >= (좌측은 >)
    arr2 = np.array([1, 2, 3, 5, 3, 5, 2, 1, 1, 1, 1, 1, 1.0])
    f2 = pivot_flags(arr2, 3, high=True)
    assert f2[3] and not f2[5]
    # 좌측과 같은 값이면(평평한 봉) 피벗 아님: >
    arr3 = np.array([1, 2, 5, 5, 3, 2, 1, 0, 1, 2, 1, 0, 0.0])
    f3 = pivot_flags(arr3, 3, high=True)
    assert not f3[2] and not f3[3]


def test_trendline_uses_only_confirmed_pivots_and_has_no_lookahead():
    # 두 고점: p1=5 (h=200), p2=15 (h=180) → 하락선 기울기 (180−200)/10 = −2/봉
    n = 40
    px_h = np.full(n, 100.0)
    px_c = np.full(n, 100.0)
    px_l = np.full(n, 90.0)
    px_h[5] = 200.0
    px_h[15] = 180.0
    for i, h in enumerate(px_h):
        px_c[i] = h - 5.0
    dcur, dprev, up = trendline_arrays(px_c, px_h, px_l, 3)
    # p2=15는 18봉(=15+3) 종가에 확정 → 진입선은 T−1일까지 확정된 피벗만 쓰므로 18봉에는 아직 없다
    assert np.isnan(dcur[17]) and np.isnan(dcur[18])
    # 19봉(18봉까지 확정): L(19) = 180 + (−2)×(19−15) = 172, L(18) = 174 (18봉에는 없던 선으로 교차를 만들지 않음)
    assert dcur[19] == pytest.approx(172.0)
    assert dprev[19] == pytest.approx(174.0)
    assert dcur[20] == pytest.approx(170.0)
    # 상승 추세선은 없음(저점이 평평)
    assert np.all(np.isnan(up))
    # 룩어헤드 검사: 18~40봉의 미래를 바꿔도 18봉까지의 하락선은 그대로
    px_h2 = px_h.copy()
    px_h2[30] = 999.0
    dcur2, _, _ = trendline_arrays(px_c, px_h2, px_l, 3)
    assert np.allclose(dcur[:21], dcur2[:21], equal_nan=True)


def test_rising_trendline_from_pivot_lows():
    n = 30
    px_l = np.full(n, 100.0)
    px_c = np.full(n, 110.0)
    px_h = np.full(n, 120.0)
    px_l[4] = 80.0
    px_l[10] = 90.0   # 상승(90>80), 기울기 (90−80)/6
    _, _, up = trendline_arrays(px_c, px_h, px_l, 3)
    assert np.isnan(up[12])           # 10+3=13봉에 확정
    assert up[13] == pytest.approx(90.0 + (10.0 / 6.0) * 3)
    assert up[16] == pytest.approx(90.0 + (10.0 / 6.0) * 6)


def test_build_features_entry_breakout_volume_and_hist_gate():
    n = 60
    cal = _calendar(n)
    # 피벗 고점 10봉(200)·20봉(180) → 23봉 확정. L(42) = 180 − 2×(42−20) = 136
    close = [100.0] * n
    high = [105.0] * n
    low = [95.0] * n
    high[10], close[10] = 200.0, 150.0
    high[20], close[20] = 180.0, 150.0
    for i in range(21, 42):
        close[i], high[i], low[i] = 120.0, 125.0, 115.0
    close[42], high[42], low[42] = 140.0, 145.0, 135.0  # 종가 140 > 선 136, 전일 120 ≤ 선 138
    vol = [100_000.0] * n
    vol[42] = 200_000.0
    raw = _raw(cal, close, high, low, vol)
    f = build_features(raw, {}, cal, ZangerConfig())
    assert bool(f["hist_ok"][42])
    cfg = ZangerConfig(top_n=10)
    strat = ZangerTrendlinePIT(cfg, ["A"], cal, {2023: ["A"], 2024: ["A"]}, {"A": f})
    sig = strat._entry_signal("A", 42)
    assert sig is not None
    assert sig[0] == pytest.approx(140.0 / 136.0 - 1.0)
    # 거래량이 1.5배 미만이면 신호 없음
    vol2 = list(vol)
    vol2[42] = 149_000.0
    f2 = build_features(_raw(cal, close, high, low, vol2), {}, cal, ZangerConfig())
    strat2 = ZangerTrendlinePIT(cfg, ["A"], cal, {2023: ["A"], 2024: ["A"]}, {"A": f2})
    assert strat2._entry_signal("A", 42) is None
    # 전일 종가가 이미 선 위였으면(연속 상회) '돌파' 신호가 아니다
    close3 = list(close)
    close3[41] = 139.0
    f3 = build_features(_raw(cal, close3, high, low, vol), {}, cal, ZangerConfig())
    strat3 = ZangerTrendlinePIT(cfg, ["A"], cal, {2023: ["A"], 2024: ["A"]}, {"A": f3})
    assert strat3._entry_signal("A", 42) is None
    # 이력 40거래일 미만이면 적격 아님
    f4 = build_features(raw, {}, cal, ZangerConfig())
    assert not bool(f4["hist_ok"][30])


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


_N = 45
_DAY = 41   # 테스트 신호일 인덱스(hist_ok 40거래일 워밍업 충족)


def _feat(pc: float = 1000.0, down_cur=np.nan, down_prev=np.nan, up_cur=np.nan,
          vol: float = 100_000.0, v20: float = 100_000.0, hist_ok: bool = True,
          value: float = 1e9, raw_close: float | None = None, n: int = _N):
    px_close = np.full(n, pc, dtype=float)
    if np.isfinite(down_prev) and _DAY >= 1:
        px_close[_DAY - 1] = min(px_close[_DAY - 1], float(down_prev))  # 전일 종가는 선 아래
    return {
        "px_close": px_close,
        "raw_close": np.full(n, raw_close if raw_close is not None else pc, dtype=float),
        "down_cur": np.full(n, down_cur, dtype=float),
        "down_prev": np.full(n, down_prev, dtype=float),
        "up_cur": np.full(n, up_cur, dtype=float),
        "vol20": np.full(n, v20, dtype=float),
        "hist_ok": np.full(n, hist_ok, dtype=bool),
        "volume": np.full(n, vol, dtype=float),
        "value": np.full(n, value, dtype=float),
    }


def _setup(features: dict, top_n: int = 10, variant: str = "A", stop: float | None = 0.08,
           target: float | None = None, calendar_n: int = _N):
    cal = _calendar(calendar_n)
    tickers = list(features)
    day = cal[_DAY]
    cfg = ZangerConfig(top_n=top_n, variant=variant, stop_pct=stop,
                       target_pct=target if variant == "B" else None)
    strat = ZangerTrendlinePIT(cfg, tickers, cal,
                               {cal[2].year: tickers, cal[0].year: tickers}, features)
    closes = {t: 1000.0 for t in tickers}
    positions = {t: _Pos(0) for t in tickers}
    return cal, day, strat, closes, positions


def test_entry_breakout_budget_and_strength_order():
    feats = {
        "A": _feat(110.0, down_cur=100.0, down_prev=101.0, vol=200_000.0),
        "B": _feat(105.0, down_cur=100.0, down_prev=101.0, vol=200_000.0),
        "C": _feat(100.0, down_cur=100.0, down_prev=101.0, vol=200_000.0),  # 돌파 아님
    }
    cal, day, strat, closes, positions = _setup(feats, top_n=10)
    closes.update({"A": 11_000.0, "B": 10_500.0, "C": 10_000.0})
    orders = strat.decide(_State(day, closes, positions))
    by = {o.ticker: o.order for o in orders}
    assert set(by) == {"A", "B"} and all(o.side == "BUY" for o in by.values())
    assert by["A"].budget == pytest.approx(10_000_000.0)
    entries = strat.signals_by_day[day]["entries"]
    assert [e["ticker"] for e in entries] == ["A", "B"]
    assert entries[0]["strength"] == pytest.approx(0.10)


def test_slot_cap_tiebreak_strength_value_ticker():
    feats = {
        "A": _feat(110.0, down_cur=100.0, down_prev=101.0, vol=200_000.0, value=5e9),
        "B": _feat(110.0, down_cur=100.0, down_prev=101.0, vol=200_000.0, value=9e9),
        "C": _feat(110.0, down_cur=100.0, down_prev=101.0, vol=200_000.0, value=9e9),
    }
    cal, day, strat, closes, positions = _setup(feats, top_n=1)
    closes.update({t: 1100.0 for t in feats})
    orders = strat.decide(_State(day, closes, positions))
    assert [o.ticker for o in orders] == ["B"]
    assert strat.signals_by_day[day]["free_slots"] == 1


def test_held_not_rebought_and_entry_skip_lot():
    feats = {
        "A": _feat(110.0, down_cur=100.0, down_prev=101.0, vol=200_000.0),
        "B": _feat(105.0, down_cur=100.0, down_prev=101.0, vol=200_000.0),
        "BIG": _feat(130.0, down_cur=100.0, down_prev=101.0, vol=200_000.0),
    }
    cal, day, strat, closes, positions = _setup(feats, top_n=3)
    positions["A"] = _Pos(10)
    closes.update({"A": 11_000.0, "B": 10_500.0, "BIG": 40_000_000.0})  # 슬롯 33.3M < 40M×1.05
    orders = strat.decide(_State(day, closes, positions, equity=100_000_000.0, cash=100_000_000.0))
    assert [o.ticker for o in orders] == ["B"]   # A 보유 중 재매수 금지, BIG은 고가주 스킵
    assert strat.entry_skipped_slot == 1


def test_exit_stop_trend_pool_drop_priority():
    # 1) −8% 손절: 진입 ref 1000 → 종가 920 (R=−8%)
    feats = {"A": _feat(920.0, up_cur=900.0)}  # 추세선(900) 위지만 손절이 먼저
    cal, day, strat, closes, positions = _setup(feats)
    positions["A"] = _Pos(10)
    strat.entry_ref["A"] = 1000.0
    closes["A"] = 920.0
    orders = strat.decide(_State(day, closes, positions, cash=0.0))
    assert orders[0].order.reason == "EXIT_STOP" and orders[0].order.side == "SELL"
    assert orders[0].order.qty_pct == 1.0

    # 2) 손절 밖, 상승 추세선 이탈 → EXIT_TREND
    feats2 = {"A": _feat(1000.0, up_cur=1005.0)}
    cal, day, strat, closes, positions = _setup(feats2)
    positions["A"] = _Pos(10)
    strat.entry_ref["A"] = 1000.0
    closes["A"] = 1000.0
    orders = strat.decide(_State(day, closes, positions, cash=0.0))
    assert orders[0].order.reason == "EXIT_TREND" and orders[0].order.qty_pct == 1.0

    # 3) 풀 탈락: 다음 해 풀에 A가 없으면 EXIT_POOL_DROP (같은 날 익절 조건보다 우선)
    cal2 = [date(2023, 12, 28), date(2023, 12, 29), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
    feats3 = {"A": _feat(1500.0, up_cur=900.0), "B": _feat(100.0)}
    strat3 = ZangerTrendlinePIT(ZangerConfig(top_n=2, variant="B", target_pct=0.058),
                                ["A", "B"], cal2, {2023: ["A", "B"], 2024: ["B"]},
                                {"A": feats3["A"], "B": feats3["B"]})
    pos = {"A": _Pos(10), "B": _Pos(0)}
    strat3.entry_ref["A"] = 1000.0
    orders = strat3.decide(_State(cal2[1], {"A": 1500.0, "B": 1000.0}, pos, cash=0.0))
    assert orders[0].order.reason == "EXIT_POOL_DROP"


def test_exit_b_half_target_once_then_trendline_exit_of_remainder():
    feats = {"A": _feat(1059.0, up_cur=900.0)}
    cal, day, strat, closes, positions = _setup(feats, variant="B", target=0.058)
    positions["A"] = _Pos(11)
    strat.entry_ref["A"] = 1000.0  # R = +5.9% ≥ +5.8%
    closes["A"] = 1059.0
    orders = strat.decide(_State(day, closes, positions, cash=0.0))
    assert orders[0].order.reason == "EXIT_HALF" and orders[0].order.qty_pct == 0.5
    # 절반 매도가 체결되면 half_sold → 같은 조건에서 다시 절반 매도 주문을 내지 않는다
    nxt = _DAY + 1
    strat.on_fill({"ticker": "A", "side": "SELL", "price": 1059.0, "reason": "EXIT_HALF", "date": cal[nxt]})
    assert "A" in strat.half_sold
    orders2 = strat.decide(_State(cal[nxt], closes, positions, cash=0.0))
    assert all(o.order.reason != "EXIT_HALF" for o in orders2)
    # 잔여분은 추세선 이탈로 전량 청산
    feats["A"]["up_cur"][nxt] = 1100.0
    orders3 = strat.decide(_State(cal[nxt], closes, positions, cash=0.0))
    assert [(o.ticker, o.order.reason, o.order.qty_pct) for o in orders3] == [("A", "EXIT_TREND", 1.0)]
    # Exit A 변형은 목표 달성만으로 팔지 않는다
    feats_a = {"A": _feat(1059.0, up_cur=900.0)}
    cal, day, strat_a, closes_a, positions_a = _setup(feats_a, variant="A", target=0.058)
    positions_a["A"] = _Pos(11)
    strat_a.entry_ref["A"] = 1000.0
    closes_a["A"] = 1059.0
    assert strat_a.decide(_State(day, closes_a, positions_a, cash=0.0)) == []


def test_entry_ref_scales_with_split_adjusted_index_on_fill():
    feats = {"A": _feat(100.0, raw_close=50.0)}
    cal, day, strat, closes, positions = _setup(feats)
    strat.on_fill({"ticker": "A", "side": "BUY", "price": 51.0, "date": cal[_DAY]})
    # 체결가 51 × (가격지수 100 / 원주가 50) = 102
    assert strat.entry_ref["A"] == pytest.approx(102.0)


def test_pending_exit_reissued_as_carry():
    feats = {"A": _feat(1000.0, up_cur=1005.0)}
    cal, day, strat, closes, positions = _setup(feats, top_n=1)
    positions["A"] = _Pos(10)
    strat.entry_ref["A"] = 1000.0
    strat.decide(_State(day, closes, positions, cash=0.0))
    o2 = strat.decide(_State(cal[_DAY + 1], closes, positions, cash=0.0))
    assert any(o.ticker == "A" and o.order.reason == "EXIT_CARRY" for o in o2)


# ------------------------------------------------------------------ 엔진 통합
def test_engine_integration_entry_half_exit_and_cash_never_negative():
    n = 60
    cal = _calendar(n, date(2023, 1, 2))
    close = [100.0] * n
    high = [105.0] * n
    low = [95.0] * n
    # 피벗 고점: 10봉 200 / 20봉 180 → 23봉 확정, L(t)=180−2(t−20)
    high[10], close[10] = 200.0, 150.0
    high[20], close[20] = 180.0, 150.0
    for i in range(21, 42):
        close[i], high[i], low[i] = 120.0, 125.0, 115.0
    # 42봉: L(42)=136 → 종가 140으로 돌파 + 거래량 2.5배. 43봉 시가 매수
    close[42], high[42], low[42] = 140.0, 145.0, 135.0
    for i in range(43, 47):
        close[i], high[i], low[i] = 140.0, 145.0, 135.0
    # 47~52봉: 종가 170 (R=+21% → 절반 익절 신호 47봉, 48봉 시가 체결)
    # 피벗 저점 44봉 110 / 48봉 130 → 51봉 확정, 상승선 130+5(t−48). 53봉 선 155 > 종가 145 → 추세선 이탈
    for i in range(47, 53):
        close[i], high[i], low[i] = 170.0, 175.0, 165.0
    low[44] = 110.0
    low[48] = 130.0
    close[53], high[53], low[53] = 145.0, 150.0, 140.0
    for i in range(54, n):
        close[i], high[i], low[i] = 145.0, 150.0, 140.0
    vol = [100_000.0] * n
    vol[42] = 250_000.0
    raw = _raw(cal, close, high, low, vol)
    f = build_features(raw, {}, cal, ZangerConfig(pivot_k=3))
    bars, prev = [], None
    for i, d in enumerate(cal):
        bars.append(Bar(d, close[i], high[i], low[i], close[i], 5_000_000.0, prev_close=prev))
        prev = close[i]
    strat = ZangerTrendlinePIT(ZangerConfig(top_n=1, variant="B", target_pct=0.058, stop_pct=0.08),
                               ["A"], cal, {2023: ["A"], 2024: ["A"]}, {"A": f})
    ctx = {"A": ExecutionContext(market="KOSPI", instrument="STOCK", slippage_rate=0.0005)}
    engine = PortfolioEngine({"A": bars}, cal, cash=100_000_000.0, ctx=ctx, mode="cash_pool")
    result = engine.run(strat)
    fills = [(x["date"], x["side"], x["reason"], x["quantity"], x["price"]) for x in result.fills]
    buys = [x for x in fills if x[1] == "BUY"]
    assert len(buys) == 1 and buys[0][0] == cal[43] and buys[0][2] == "ENTRY_ZANGER"
    sells = [x for x in fills if x[1] == "SELL"]
    half = [x for x in sells if x[2] == "EXIT_HALF"]
    trend = [x for x in sells if x[2] == "EXIT_TREND"]
    assert len(half) == 1 and half[0][0] == cal[48]
    assert half[0][3] == int(buys[0][3] * 0.5)
    assert len(trend) == 1 and trend[0][0] == cal[54]
    assert trend[0][3] == buys[0][3] - half[0][3]
    assert all(d["cash"] >= -1e-6 for d in result.daily)
    for d in result.daily:
        assert abs(d["equity"] - (d["cash"] + d["market_value"])) < 1.0
