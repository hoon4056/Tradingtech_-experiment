"""EXP-2026-011 52주 신고가 근접도 모멘텀(11호) — 근접도·적격·랭킹·리밸런싱·절대필터·엔진 통합 단위 테스트."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP_DIR = Path(__file__).resolve().parents[1] / "experiments" / "EXP-2026-011-52w-high-momentum"
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.execution import Bar, ExecutionContext  # noqa: E402
from engine.portfolio import PortfolioEngine  # noqa: E402
from strategy_highmomentum import (  # noqa: E402
    HighMomentumConfig,
    HighMomentumPIT,
    build_features,
    split_adjusted_series,
    technical_halt_mask,
)


def _calendar(n: int, start: date = date(2023, 1, 2)) -> list[date]:
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _raw(cal: list[date], close: list[float], volume: list[float] | None = None,
         high: list[float] | None = None) -> pd.DataFrame:
    close = list(map(float, close))
    volume = list(map(float, volume if volume is not None else [100_000.0] * len(close)))
    high = list(map(float, high)) if high is not None else [c * 1.01 for c in close]
    return pd.DataFrame({
        "date": cal, "open": close, "high": high,
        "low": [c * 0.99 for c in close], "close": close, "volume": volume,
        "value": [c * v for c, v in zip(close, volume)],
    })


def _feat(score: float, ret: float = 0.10, n: int = 400,
          px: float = 1000.0, volume: float = 100_000.0, value: float = 1e9) -> dict[str, np.ndarray]:
    d = {
        "px_close": np.full(n, px), "px_high": np.full(n, px * 1.01),
        "raw_close": np.full(n, px), "volume": np.full(n, volume),
        "value": np.full(n, value), "traded": np.full(n, True),
    }
    for w in (252, 126):
        d[f"nth_{w}"] = np.full(n, np.nan)
        d[f"nth_high_{w}"] = np.full(n, np.nan)
        d[f"ret_{w}"] = np.full(n, np.nan)
    d["nth_252"] = np.full(n, score)
    d["nth_high_252"] = np.full(n, score)
    d["ret_252"] = np.full(n, ret)
    return d


class _Pos:
    def __init__(self, q: int):
        self.quantity = q
        self.average_price = 0.0


class _State:
    def __init__(self, day, closes, positions, equity=100_000_000.0, cash=100_000_000.0):
        self.date = day
        self.closes = closes
        self.positions = positions
        self.equity = equity
        self.cash = cash


# ------------------------------------------------------------------ 지표
def test_split_adjusted_series_continuous_across_split():
    cal = _calendar(5)
    raw = pd.DataFrame({
        "date": cal, "open": [100, 100, 50, 50, 55], "high": [102, 102, 51, 52, 56],
        "low": [98, 98, 49, 49, 54], "close": [100, 100, 50, 50, 55],
        "volume": [1000] * 5, "value": [100_000] * 5,
    }).set_index("date")
    px_c, px_h, _ = split_adjusted_series(raw, {cal[2]: 2.0})
    assert px_c.iloc[0] == pytest.approx(100.0)
    assert px_c.iloc[2] == pytest.approx(100.0)
    assert px_c.iloc[4] == pytest.approx(110.0)
    assert px_h.iloc[4] == pytest.approx(112.0)


def test_build_features_nth_matches_manual_and_requires_full_window():
    n = 300
    cal = _calendar(n)
    rng = np.random.default_rng(7)
    ret = rng.normal(0.0, 0.01, n)
    close = 1000.0 * np.cumprod(1 + np.concatenate([[0.0], ret[1:]]))
    w = 126
    f = build_features(_raw(cal, close), {}, cal)
    manual_close = close[w] / np.max(close[1: w + 1])
    manual_high = close[w] / np.max(close[1: w + 1] * 1.01)
    assert f["nth_126"][w] == pytest.approx(manual_close)
    assert f["nth_high_126"][w] == pytest.approx(manual_high)
    assert f["nth_high_126"][w] < f["nth_126"][w]   # 일중 고가 최고가가 더 크므로 근접도는 더 낮다
    assert np.isfinite(f["nth_126"][w - 1]) and not np.isfinite(f["nth_126"][w - 2])
    assert not np.isfinite(f["nth_252"][w])
    assert f["ret_126"][w] == pytest.approx(close[w] / close[0] - 1.0)
    assert not np.isfinite(f["nth_252"][250]) and np.isfinite(f["nth_252"][251])


def test_suspension_day_in_window_makes_nth_nan_and_t_day_suspension_too():
    n = 300
    cal = _calendar(n)
    close = [1000.0 for _ in range(n)]
    vol = [100_000.0] * n
    vol[150] = 0.0   # 거래정지일 (직전 종가 유지)
    f = build_features(_raw(cal, close, vol), {}, cal)
    w = 126
    # 창 [i-125, i]가 정지일 150을 포함하면(150 <= i <= 275) nth_126 NaN
    assert np.isfinite(f["nth_126"][149])
    assert not np.isfinite(f["nth_126"][150])
    assert not np.isfinite(f["nth_126"][220])
    assert not np.isfinite(f["nth_126"][275])
    assert np.isfinite(f["nth_126"][276])
    # T일 자체가 거래정지여도 NaN
    vol2 = [100_000.0] * n
    vol2[200] = 0.0
    f2 = build_features(_raw(cal, close, vol2), {}, cal)
    assert not np.isfinite(f2["nth_126"][200])


def test_technical_halt_mask_short_run_before_action_and_long_run_not_masked():
    cal = _calendar(300)
    vol = np.full(300, 1000.0)
    # A: 권리락일 cal[120] 직전 3거래일 정지 → 기술적 정지
    vol_a = vol.copy()
    vol_a[117:120] = 0.0
    m = technical_halt_mask(vol_a, cal, [cal[120]])
    assert m[117:120].all() and m.sum() == 3
    # B: 같은 자리지만 31거래일 정지 → 장기 정지로 마스크 안 함
    vol_b = vol.copy()
    vol_b[89:120] = 0.0
    assert technical_halt_mask(vol_b, cal, [cal[120]]).sum() == 0
    # C: 권리락일과 떨어진 정지 → 마스크 안 함
    vol_c = vol.copy()
    vol_c[60:63] = 0.0
    assert technical_halt_mask(vol_c, cal, [cal[120]]).sum() == 0


def test_build_features_tech_halt_counts_as_observed_but_normal_halt_does_not():
    n = 300
    cal = _calendar(n)
    close = [1000.0 + 5.0 * k for k in range(n)]
    vol = [100_000.0] * n
    vol[150] = 0.0
    tech = np.zeros(n, dtype=bool)
    tech[150] = True
    f_ok = build_features(_raw(cal, close, vol), {}, cal, tech_halt=tech)
    f_no = build_features(_raw(cal, close, vol), {}, cal)
    w = 126
    # i=200 창 [75..200]에 정지일 150 포함: 기술적 정지면 관측으로 인정 → 유한, 아니면 NaN
    assert np.isfinite(f_ok["nth_126"][200])
    assert not np.isfinite(f_no["nth_126"][200])
    # T일 자체가 정지(tech 여부 불문)면 traded=False → score는? tech면 관측으로 인정되나
    # _score는 nth 유한하면 통과하므로 여기서는 f_ok만 평가 (T일 거래 조건은 별도)
    assert np.isfinite(f_ok["nth_126"][150])


def test_nth_is_one_when_price_at_new_high():
    n = 300
    cal = _calendar(n)
    close = [1000.0 + 10.0 * k for k in range(n)]   # 매일 신고가
    f = build_features(_raw(cal, close), {}, cal)
    assert f["nth_252"][260] == pytest.approx(1.0)
    assert f["nth_high_252"][260] < 1.0  # 종가 < 당일 고가(1.01배)이므로 장중 고가 기준은 1 미만


# ------------------------------------------------------------------ 랭킹·주문
def _setup(feats: dict, top_n: int = 10, window: int = 252, high_source: str = "close",
           abs_mom: bool = False, rebalance: str = "swap", n: int = 400):
    cal = _calendar(n)
    tickers = list(feats)
    # 4월의 마지막 거래일(다음 거래일이 5월)을 신호일로 잡는다.
    sig_i = next(i for i in range(100, n - 1)
                 if cal[i + 1].month != cal[i].month and cal[i].month == 4)
    pools = {cal[0].year: tickers, cal[0].year + 1: tickers}
    cfg = HighMomentumConfig(top_n=top_n, window=window, high_source=high_source,
                             abs_mom=abs_mom, rebalance=rebalance)
    strat = HighMomentumPIT(cfg, tickers, cal, pools, feats)
    return cal, sig_i, strat


def test_ranking_highest_nth_chosen_with_tie_break_on_code():
    feats = {
        "A": _feat(0.80), "B": _feat(0.95), "C": _feat(0.70), "D": _feat(0.95),
    }
    cal, i, strat = _setup(feats, top_n=2)
    ranked = strat._rank(["A", "B", "C", "D"], i)
    assert [t for t, _ in ranked] == ["B", "D", "A", "C"]   # 높은 근접도 우선, 동률은 코드 오름차순
    closes = {t: 10_000.0 for t in feats}
    positions = {t: _Pos(0) for t in feats}
    orders = strat.decide(_State(cal[i], closes, positions))
    assert {o.ticker for o in orders} == {"B", "D"}
    assert all(o.order.side == "BUY" and o.order.reason == "ENTRY_HIGH" for o in orders)
    # per = min(1e8/2, 1e8/2*0.995) = 4,975만 원
    assert all(o.order.budget == pytest.approx(49_750_000.0) for o in orders)


def test_tie_break_prefers_higher_trading_value_then_code():
    # 신고가 경신으로 모두 근접도 1.0인 달: T일 거래대금 내림차순 → 종목코드 오름차순
    feats = {"A": _feat(1.0, value=5e8), "B": _feat(1.0, value=2e9), "C": _feat(1.0, value=5e8)}
    cal, i, strat = _setup(feats, top_n=3)
    assert [t for t, _ in strat._rank(["A", "B", "C"], i)] == ["B", "A", "C"]


def test_non_month_end_day_issues_no_orders():
    feats = {"A": _feat(0.9), "B": _feat(0.8)}
    cal, i, strat = _setup(feats, top_n=1)
    mid = i - 5
    assert cal[mid + 1].month == cal[mid].month
    closes = {t: 10_000.0 for t in feats}
    positions = {t: _Pos(0) for t in feats}
    assert strat.decide(_State(cal[mid], closes, positions)) == []


def test_rebalance_sells_non_target_and_never_rebuys_held():
    feats = {"A": _feat(0.90), "B": _feat(0.95), "C": _feat(0.70), "D": _feat(0.40)}
    cal, i, strat = _setup(feats, top_n=2)
    closes = {"A": 10_000.0, "B": 10_000.0, "C": 10_000.0, "D": 10_000.0}
    # A·C 보유(목표는 B·A) → C 전량 매도, B 신규 매수, A 는 비중 재조정 없음
    positions = {"A": _Pos(100), "B": _Pos(0), "C": _Pos(50), "D": _Pos(0)}
    cash = 1_000_000.0
    equity = cash + 150 * 10_000.0
    orders = strat.decide(_State(cal[i], closes, positions, equity=equity, cash=cash))
    by = {o.ticker: o.order for o in orders}
    assert set(by) == {"B", "C"}
    assert by["C"].side == "SELL" and by["C"].reason == "EXIT_REBAL" and by["C"].qty_pct == 1.0
    assert by["B"].side == "BUY" and by["B"].reason == "ENTRY_HIGH"
    assert "A" not in by  # 보유 중 목표 종목은 재매수·비중 조정 없음(교체만)
    expected = min(equity / 2, (cash + 50 * 10_000.0 * 0.995) * 0.995)
    assert by["B"].budget == pytest.approx(expected)


def test_pool_drop_reason_priority():
    feats = {"A": _feat(0.90), "B": _feat(0.95), "C": _feat(0.30)}
    cal = _calendar(400)
    tickers = list(feats)
    sig_i = next(i for i in range(100, 399) if cal[i + 1].month != cal[i].month and cal[i].month == 4)
    pools = {cal[0].year: tickers, cal[0].year + 1: ["A", "B"]}   # C는 새해 풀에서 탈락
    strat = HighMomentumPIT(HighMomentumConfig(top_n=2), tickers, cal, pools, feats)
    closes = {t: 10_000.0 for t in feats}
    positions = {"A": _Pos(0), "B": _Pos(0), "C": _Pos(10)}
    orders = strat.decide(_State(cal[sig_i], closes, positions, equity=1e8, cash=99_900_000.0))
    c_order = [o.order for o in orders if o.ticker == "C"][0]
    assert c_order.reason == "EXIT_POOL_DROP"


def test_pending_exit_is_reissued_daily_until_filled():
    feats = {"A": _feat(0.90), "B": _feat(0.95), "C": _feat(0.30)}
    cal, i, strat = _setup(feats, top_n=2)
    closes = {"A": 10_000.0, "B": 10_000.0, "C": 10_000.0}
    positions = {"A": _Pos(10), "B": _Pos(0), "C": _Pos(10)}
    o1 = strat.decide(_State(cal[i], closes, positions))
    assert any(o.ticker == "C" and o.order.reason == "EXIT_REBAL" for o in o1)
    nxt = i + 1
    assert cal[nxt].month != cal[i].month and cal[nxt + 1].month == cal[nxt].month
    o2 = strat.decide(_State(cal[nxt], closes, positions))
    assert [o.order.reason for o in o2 if o.ticker == "C"] == ["EXIT_PENDING"]
    positions["C"] = _Pos(0)
    o3 = strat.decide(_State(cal[nxt + 1], closes, positions))
    assert o3 == []


def test_entry_skip_lot_when_budget_below_one_share():
    feats = {"A": _feat(0.95, px=30_000_000.0), "B": _feat(0.80, px=10_000.0)}
    cal, i, strat = _setup(feats, top_n=10)
    closes = {"A": 30_000_000.0, "B": 10_000.0}
    positions = {"A": _Pos(0), "B": _Pos(0)}
    orders = strat.decide(_State(cal[i], closes, positions, equity=1e8, cash=1e8))
    assert {o.ticker for o in orders} == {"B"}
    assert any(r["reason"] == "ENTRY_SKIP_LOT" and r["ticker"] == "A" for r in strat.order_log)


def test_abs_mom_filter_excludes_negative_12m_and_fills_next_rank():
    feats = {
        "A": _feat(0.99, ret=-0.25),   # 근접도 1위지만 12개월 수익률 음수 → 제외
        "B": _feat(0.90, ret=0.10),
        "C": _feat(0.80, ret=0.05),
    }
    cal, i, strat = _setup(feats, top_n=2, abs_mom=True)
    ranked = strat._rank(["A", "B", "C"], i)
    assert [t for t, _ in ranked] == ["B", "C"]
    closes = {t: 10_000.0 for t in feats}
    positions = {t: _Pos(0) for t in feats}
    orders = strat.decide(_State(cal[i], closes, positions))
    assert {o.ticker for o in orders} == {"B", "C"}
    assert all(o.order.reason == "ENTRY_HIGH" for o in orders)


def test_abs_mom_sells_held_name_whose_filter_fails():
    feats = {
        "A": _feat(0.99, ret=-0.01),   # 보유 중이었지만 필터 미달 → 목표 이탈
        "B": _feat(0.90, ret=0.10),
    }
    cal, i, strat = _setup(feats, top_n=1, abs_mom=True)
    closes = {t: 10_000.0 for t in feats}
    positions = {"A": _Pos(10), "B": _Pos(0)}
    orders = strat.decide(_State(cal[i], closes, positions, equity=1e8, cash=99_900_000.0))
    by = {o.ticker: o.order for o in orders}
    assert by["A"].side == "SELL" and by["A"].reason == "EXIT_REBAL"
    assert by["B"].side == "BUY" and by["B"].reason == "ENTRY_HIGH"


def test_equal_rebalance_trims_winners_and_adds_losers():
    feats = {"A": _feat(0.95), "B": _feat(0.90), "C": _feat(0.30)}
    cal, i, strat = _setup(feats, top_n=2, rebalance="equal")
    closes = {"A": 20_000.0, "B": 10_000.0, "C": 10_000.0}
    # A 6,000주(1.2억)·B 2,000주(0.2억), 현금 0 → 총자산 1.4억, 슬롯 0.7억
    positions = {"A": _Pos(6000), "B": _Pos(2000), "C": _Pos(0)}
    orders = strat.decide(_State(cal[i], closes, positions, equity=1.4e8, cash=0.0))
    by = {o.ticker: o.order for o in orders}
    assert by["A"].side == "SELL" and by["A"].reason == "REBAL_TRIM"
    assert by["A"].quantity == int((1.2e8 - 0.7e8) / 20_000.0)   # 2500주
    assert by["B"].side == "BUY" and by["B"].reason == "REBAL_ADD"
    assert by["B"].budget == pytest.approx(0.5e8 * 0.995 * 0.995)


# ------------------------------------------------------------------ 엔진 통합
def test_engine_integration_buys_at_next_open_and_rebalances():
    cal = _calendar(150, date(2023, 1, 2))
    n = len(cal)
    # A: 꾸준히 상승(신고가 근처), B: 하락, C: 완만 상승
    a = [1000.0 * (1.004 ** k) for k in range(n)]
    b = [1000.0 * (0.996 ** k) for k in range(n)]
    c = [1000.0 * (1.001 ** k) for k in range(n)]
    closes = {"A": a, "B": b, "C": c}
    raws = {t: _raw(cal, closes[t]) for t in closes}
    feats = {t: build_features(raws[t], {}, cal) for t in closes}
    tickers = list(closes)
    pools = {2023: tickers, 2024: tickers}
    cfg = HighMomentumConfig(top_n=2, window=126)
    strat = HighMomentumPIT(cfg, tickers, cal, pools, feats)
    bars = {t: [Bar(d, closes[t][k], closes[t][k] * 1.01, closes[t][k] * 0.99, closes[t][k],
                    100_000.0, prev_close=(closes[t][k - 1] if k else None))
                for k, d in enumerate(cal)] for t in tickers}
    ctx = {t: ExecutionContext(market="KOSPI", instrument="STOCK", slippage_rate=0.0005) for t in tickers}
    eng = PortfolioEngine(bars, cal, cash=100_000_000.0, ctx=ctx)
    res = eng.run(strat)
    assert len(res.fills) > 0
    first = res.fills[0]
    day_i = cal.index(first["date"])
    assert cal[day_i - 1].month != first["date"].month
    assert first["signal_date"] == cal[day_i - 1]
    assert first["side"] == "BUY"
    assert all(f["reason"] in {"ENTRY_HIGH", "EXIT_REBAL", "EXIT_POOL_DROP", "EXIT_PENDING",
                               "REBAL_TRIM", "REBAL_ADD"} for f in res.fills)
    d = pd.DataFrame(res.daily)
    assert (d["cash"] >= -1e-6).all()
    assert (d["equity"] - (d["cash"] + d["market_value"])).abs().max() < 1.0
    buys = [f["ticker"] for f in res.fills if f["side"] == "BUY" and f["signal_date"] == first["signal_date"]]
    assert set(buys) == {"A", "C"}   # 하락 추세 B는 근접도 최하위로 탈락
