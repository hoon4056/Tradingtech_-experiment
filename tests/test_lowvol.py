"""EXP-2026-010 저변동성 이상현상(10호) — 변동성·베타·적격·랭킹·리밸런싱·엔진 통합 단위 테스트."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP_DIR = Path(__file__).resolve().parents[1] / "experiments" / "EXP-2026-010-low-volatility"
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.execution import Bar, ExecutionContext  # noqa: E402
from engine.portfolio import PortfolioEngine  # noqa: E402
from strategy_lowvol import (  # noqa: E402
    LowVolConfig,
    LowVolPIT,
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


def _raw(cal: list[date], close: list[float], volume: list[float] | None = None) -> pd.DataFrame:
    close = list(map(float, close))
    volume = list(map(float, volume if volume is not None else [100_000.0] * len(close)))
    return pd.DataFrame({
        "date": cal, "open": close, "high": [c * 1.01 for c in close],
        "low": [c * 0.99 for c in close], "close": close, "volume": volume,
        "value": [c * v for c, v in zip(close, volume)],
    })


def _feat(score: float, window: int = 252, measure: str = "vol", n: int = 400,
          px: float = 1000.0, volume: float = 100_000.0) -> dict[str, np.ndarray]:
    d = {
        "px_close": np.full(n, px), "raw_close": np.full(n, px),
        "volume": np.full(n, volume), "value": np.full(n, 1e9),
        "traded": np.full(n, True),
    }
    for w in (252, 126, 60):
        d[f"vol_{w}"] = np.full(n, np.nan)
        d[f"beta_{w}"] = np.full(n, np.nan)
    key = f"beta_{window}" if measure == "beta" else f"vol_{window}"
    d[key] = np.full(n, score)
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
    px_c, _, _ = split_adjusted_series(raw, {cal[2]: 2.0})
    assert px_c.iloc[0] == pytest.approx(100.0)
    assert px_c.iloc[2] == pytest.approx(100.0)
    assert px_c.iloc[4] == pytest.approx(110.0)


def test_build_features_vol60_matches_manual_std_and_needs_full_window():
    n = 100
    cal = _calendar(n)
    rng = np.random.default_rng(7)
    ret = rng.normal(0.0, 0.01, n)
    close = 1000.0 * np.cumprod(1 + np.concatenate([[0.0], ret[1:]]))
    mk = {"KOSPI": np.zeros(n), "KOSDAQ": np.zeros(n)}
    f = build_features(_raw(cal, close), {}, cal, mk, "KOSPI")
    w = 60
    manual = np.std(close[1:w + 1] / close[0:w] - 1.0, ddof=1) * np.sqrt(252.0)
    assert f["vol_60"][w] == pytest.approx(manual)
    assert not np.isfinite(f["vol_60"][w - 1])
    assert not np.isfinite(f["vol_252"][w])


def test_suspension_day_in_window_makes_score_nan_and_t_day_suspension_too():
    n = 140
    cal = _calendar(n)
    close = [1000.0 for _ in range(n)]
    vol = [100_000.0] * n
    vol[70] = 0.0   # 거래정지일 (직전 종가 유지)
    mk = {"KOSPI": np.zeros(n), "KOSDAQ": np.zeros(n)}
    f = build_features(_raw(cal, close, vol), {}, cal, mk, "KOSPI")
    # 창 [i-60, i]가 정지일 70을 포함하면(70 <= i <= 130) vol_60 NaN → '0% 수익' 왜곡 차단
    assert np.isfinite(f["vol_60"][69])
    assert not np.isfinite(f["vol_60"][70])
    assert not np.isfinite(f["vol_60"][99])
    assert not np.isfinite(f["vol_60"][130])
    assert np.isfinite(f["vol_60"][131])


def test_build_features_beta_matches_ols_slope():
    n = 80
    cal = _calendar(n)
    rng = np.random.default_rng(11)
    m = rng.normal(0.0, 0.01, n)
    r = 1.8 * m + rng.normal(0.0, 0.002, n)
    close = 1000.0 * np.cumprod(1 + np.concatenate([[0.0], r[1:]]))
    mk = {"KOSPI": m, "KOSDAQ": np.zeros(n)}
    f = build_features(_raw(cal, close), {}, cal, mk, "KOSPI")
    rr = close[1:61] / close[0:60] - 1.0
    mm = m[1:61]
    expected = np.cov(rr, mm, ddof=1)[0, 1] / np.var(mm, ddof=1)
    assert f["beta_60"][60] == pytest.approx(expected)


# ------------------------------------------------------------------ 랭킹·주문
def _setup(feats: dict, top_n: int = 10, window: int = 252, measure: str = "vol",
           rebalance: str = "swap", n: int = 400):
    cal = _calendar(n)
    tickers = list(feats)
    # 4월의 마지막 거래일(다음 거래일이 5월)을 신호일로 잡는다.
    sig_i = next(i for i in range(100, n - 1)
                 if cal[i + 1].month != cal[i].month and cal[i].month == 4)
    pools = {cal[0].year: tickers, cal[0].year + 1: tickers}
    cfg = LowVolConfig(top_n=top_n, window=window, measure=measure, rebalance=rebalance)
    strat = LowVolPIT(cfg, tickers, cal, pools, feats)
    return cal, sig_i, strat


def test_ranking_lowest_vol_chosen_with_tie_break_on_code():
    feats = {
        "A": _feat(0.20), "B": _feat(0.10), "C": _feat(0.30), "D": _feat(0.10),
    }
    cal, i, strat = _setup(feats, top_n=2)
    ranked = strat._rank(["A", "B", "C", "D"], i)
    assert [t for t, _ in ranked] == ["B", "D", "A", "C"]
    closes = {t: 10_000.0 for t in feats}
    positions = {t: _Pos(0) for t in feats}
    orders = strat.decide(_State(cal[i], closes, positions))
    assert {o.ticker for o in orders} == {"B", "D"}
    assert all(o.order.side == "BUY" and o.order.reason == "ENTRY_VOL" for o in orders)
    # per = min(1e8/2, 1e8/2*0.995) = 4,975만 원
    assert all(o.order.budget == pytest.approx(49_750_000.0) for o in orders)


def test_non_month_end_day_issues_no_orders():
    feats = {"A": _feat(0.1), "B": _feat(0.2)}
    cal, i, strat = _setup(feats, top_n=1)
    mid = i - 5
    assert cal[mid + 1].month == cal[mid].month
    closes = {t: 10_000.0 for t in feats}
    positions = {t: _Pos(0) for t in feats}
    assert strat.decide(_State(cal[mid], closes, positions)) == []


def test_rebalance_sells_non_target_and_never_rebuys_held():
    feats = {"A": _feat(0.1), "B": _feat(0.2), "C": _feat(0.3), "D": _feat(0.4)}
    cal, i, strat = _setup(feats, top_n=2)
    closes = {"A": 10_000.0, "B": 10_000.0, "C": 10_000.0, "D": 10_000.0}
    # A·C 보유(목표는 A·B) → C 전량 매도, B 신규 매수, A 는 비중 재조정 없음
    positions = {"A": _Pos(100), "B": _Pos(0), "C": _Pos(50), "D": _Pos(0)}
    cash = 1_000_000.0
    equity = cash + 150 * 10_000.0
    orders = strat.decide(_State(cal[i], closes, positions, equity=equity, cash=cash))
    by = {o.ticker: o.order for o in orders}
    assert set(by) == {"B", "C"}
    assert by["C"].side == "SELL" and by["C"].reason == "EXIT_REBAL" and by["C"].qty_pct == 1.0
    assert by["B"].side == "BUY" and by["B"].reason == "ENTRY_VOL"
    assert "A" not in by  # 보유 중 목표 종목은 재매수·비중 조정 없음(교체만)
    # per = min(equity/2, (cash + 50*10000*0.995)/1*0.995)
    expected = min(equity / 2, (cash + 50 * 10_000.0 * 0.995) * 0.995)
    assert by["B"].budget == pytest.approx(expected)


def test_pool_drop_reason_priority():
    feats = {"A": _feat(0.1), "B": _feat(0.2), "C": _feat(0.3)}
    cal = _calendar(400)
    tickers = list(feats)
    sig_i = next(i for i in range(100, 399) if cal[i + 1].month != cal[i].month and cal[i].month == 4)
    pools = {cal[0].year: tickers, cal[0].year + 1: ["A", "B"]}   # C는 새해 풀에서 탈락
    strat = LowVolPIT(LowVolConfig(top_n=2), tickers, cal, pools, feats)
    closes = {t: 10_000.0 for t in feats}
    positions = {"A": _Pos(0), "B": _Pos(0), "C": _Pos(10)}
    orders = strat.decide(_State(cal[sig_i], closes, positions, equity=1e8, cash=99_900_000.0))
    c_order = [o.order for o in orders if o.ticker == "C"][0]
    assert c_order.reason == "EXIT_POOL_DROP"


def test_pending_exit_is_reissued_daily_until_filled():
    feats = {"A": _feat(0.1), "B": _feat(0.2), "C": _feat(0.3)}
    cal, i, strat = _setup(feats, top_n=2)
    closes = {"A": 10_000.0, "B": 10_000.0, "C": 10_000.0}
    positions = {"A": _Pos(10), "B": _Pos(0), "C": _Pos(10)}
    o1 = strat.decide(_State(cal[i], closes, positions))
    assert any(o.ticker == "C" and o.order.reason == "EXIT_REBAL" for o in o1)
    # 다음 날(비리밸런스)에도 C가 아직 보유 중이면 EXIT_PENDING 재발주
    nxt = i + 1
    assert cal[nxt].month != cal[i].month and cal[nxt + 1].month == cal[nxt].month
    o2 = strat.decide(_State(cal[nxt], closes, positions))
    assert [o.order.reason for o in o2 if o.ticker == "C"] == ["EXIT_PENDING"]
    # 체결돼 수량이 0이 되면 더 이상 내지 않는다
    positions["C"] = _Pos(0)
    o3 = strat.decide(_State(cal[nxt + 1], closes, positions))
    assert o3 == []


def test_entry_skip_lot_when_budget_below_one_share():
    feats = {"A": _feat(0.1, px=30_000_000.0), "B": _feat(0.2, px=10_000.0)}
    cal, i, strat = _setup(feats, top_n=10)
    closes = {"A": 30_000_000.0, "B": 10_000.0}
    positions = {"A": _Pos(0), "B": _Pos(0)}
    orders = strat.decide(_State(cal[i], closes, positions, equity=1e8, cash=1e8))
    # 슬롯 1,000만 원 < 고가주 3,000만 원×1.05 → A는 ENTRY_SKIP_LOT
    assert {o.ticker for o in orders} == {"B"}
    assert any(r["reason"] == "ENTRY_SKIP_LOT" and r["ticker"] == "A" for r in strat.order_log)


def test_equal_rebalance_trims_winners_and_adds_losers():
    feats = {"A": _feat(0.1), "B": _feat(0.2), "C": _feat(0.3)}
    cal, i, strat = _setup(feats, top_n=2, rebalance="equal")
    closes = {"A": 20_000.0, "B": 10_000.0, "C": 10_000.0}
    # A 6,000주(1.2억)·B 2,000주(0.2억), 현금 0 → 총자산 1.4억, 슬롯 0.7억
    positions = {"A": _Pos(6000), "B": _Pos(2000), "C": _Pos(0)}
    orders = strat.decide(_State(cal[i], closes, positions, equity=1.4e8, cash=0.0))
    by = {o.ticker: o.order for o in orders}
    assert by["A"].side == "SELL" and by["A"].reason == "REBAL_TRIM"
    assert by["A"].quantity == int((1.2e8 - 0.7e8) / 20_000.0)   # 2500주
    assert by["B"].side == "BUY" and by["B"].reason == "REBAL_ADD"
    # 부족분 5,000만 원을 매도 예상대금×0.995 안에서 0.995 배율로 배정
    assert by["B"].budget == pytest.approx(0.5e8 * 0.995 * 0.995)


# ------------------------------------------------------------------ 엔진 통합
def test_engine_integration_buys_at_next_open_and_rebalances():
    cal = _calendar(150, date(2023, 1, 2))
    n = len(cal)
    rng = np.random.default_rng(3)
    # A: 저변동(±0.2%), B: 고변동(±3%), C: 중간(±1%)
    def series(sig):
        r = rng.normal(0.0, sig, n)
        return 1000.0 * np.cumprod(1 + np.concatenate([[0.0], r[1:]]))
    closes = {"A": series(0.002), "B": series(0.03), "C": series(0.01)}
    raws = {t: _raw(cal, closes[t]) for t in closes}
    mk = {"KOSPI": np.zeros(n), "KOSDAQ": np.zeros(n)}
    feats = {t: build_features(raws[t], {}, cal, mk, "KOSPI") for t in closes}
    tickers = list(closes)
    pools = {2023: tickers, 2024: tickers}
    cfg = LowVolConfig(top_n=2, window=60)
    strat = LowVolPIT(cfg, tickers, cal, pools, feats)
    bars = {t: [Bar(d, closes[t][k], closes[t][k] * 1.01, closes[t][k] * 0.99, closes[t][k],
                    100_000.0, prev_close=(closes[t][k - 1] if k else None))
                for k, d in enumerate(cal)] for t in tickers}
    ctx = {t: ExecutionContext(market="KOSPI", instrument="STOCK", slippage_rate=0.0005) for t in tickers}
    eng = PortfolioEngine(bars, cal, cash=100_000_000.0, ctx=ctx)
    res = eng.run(strat)
    assert len(res.fills) > 0
    # 첫 체결은 신호일 다음 거래일(익월 첫 거래일) 시가
    first = res.fills[0]
    day_i = cal.index(first["date"])
    assert cal[day_i - 1].month != first["date"].month
    assert first["signal_date"] == cal[day_i - 1]
    assert first["side"] == "BUY"
    assert all(f["reason"] in {"ENTRY_VOL", "EXIT_REBAL", "EXIT_POOL_DROP", "EXIT_PENDING",
                               "REBAL_TRIM", "REBAL_ADD"} for f in res.fills)
    # 현금 음수 0, 잔고 정합
    d = pd.DataFrame(res.daily)
    assert (d["cash"] >= -1e-6).all()
    assert (d["equity"] - (d["cash"] + d["market_value"])).abs().max() < 1.0
    # 첫 달 매수 종목은 최저변동 A·C (B 최고변동 탈락)
    buys = [f["ticker"] for f in res.fills if f["side"] == "BUY" and f["signal_date"] == first["signal_date"]]
    assert set(buys) == {"A", "C"}
