"""EXP-2026-007 월말·월초 수급 효과(Turn of the Month) — 창 달력·주문·이월·고가주 단위 테스트."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments" / "EXP-2026-007-turn-of-the-month"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP_DIR))

from engine.execution import Bar, ExecutionContext, Position  # noqa: E402
from engine.portfolio import PortfolioEngine  # noqa: E402
from strategy_tom import TOMConfig, TOMStrategy, build_windows  # noqa: E402


def _weekdays(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


CAL = _weekdays(date(2023, 11, 1), date(2024, 3, 29))
MONTHS: dict[tuple[int, int], list[date]] = {}
for _d in CAL:
    MONTHS.setdefault((_d.year, _d.month), []).append(_d)


def _state(day: date, positions: dict, cash: float = 100_000_000.0, equity: float = 100_000_000.0,
           closes: dict | None = None):
    return SimpleNamespace(date=day, cash=cash, equity=equity, positions=positions,
                           closes=closes or {})


def _strategy(kind: str = "primary", shift: int = 0, tickers=("A", "B"), n_stocks: int = 2,
              pools: dict | None = None, start: date = date(2023, 11, 1), end: date = date(2024, 3, 29)):
    windows = build_windows(CAL, kind=kind, shift=shift, start=start, end=end)
    pools = pools or {2023: ["A", "B"], 2024: ["A", "B"]}
    cfg = TOMConfig(kind=kind, shift=shift, n_stocks=n_stocks)
    strat = TOMStrategy(cfg, list(tickers), CAL, pools, windows)
    return strat, windows


# ------------------------------------------------------------------ windows
def test_primary_window_definition_dec_2023():
    wins = build_windows(CAL, kind="primary", start=date(2023, 11, 1), end=date(2024, 3, 29))
    w = [x for x in wins if x["label"] == "2023-12"][0]
    dec = MONTHS[(2023, 12)]
    jan = MONTHS[(2024, 1)]
    assert w["entry"] == dec[-1]                 # −1일: 12월 마지막 거래일 시가 매수
    assert w["buy_signal"] == dec[-2]             # −2일 종가 신호
    assert w["sell_signal"] == jan[2]             # +3일 종가 신호
    assert w["exit"] == jan[3]                    # +4일 시가 매도
    assert (w["exit"] - w["entry"]).days >= 4
    assert w["pool_year"] == 2023                 # 풀 연도 = 매수 체결일이 속한 해


def test_window_variants_definitions():
    wins = {k: build_windows(CAL, kind=k, start=date(2023, 11, 1), end=date(2024, 3, 29))
            for k in ("academic2", "first3", "placebo_mid")}
    dec = MONTHS[(2023, 12)]
    jan = MONTHS[(2024, 1)]
    w1 = [x for x in wins["academic2"] if x["label"] == "2023-12"][0]
    assert (w1["entry"], w1["sell_signal"], w1["exit"]) == (dec[-1], jan[0], jan[1])
    w2 = [x for x in wins["first3"] if x["label"] == "2023-12"][0]
    assert (w2["buy_signal"], w2["entry"], w2["sell_signal"], w2["exit"]) == (dec[-1], jan[0], jan[2], jan[3])
    w3 = [x for x in wins["placebo_mid"] if x["label"] == "2023-12"][0]
    assert (w3["buy_signal"], w3["entry"], w3["sell_signal"], w3["exit"]) == (
        dec[8], dec[9], dec[12], dec[13])


def test_shift_zero_equals_primary_and_shift_holds_same_four_sessions():
    p = {x["label"]: x for x in build_windows(CAL, kind="primary", start=date(2023, 11, 1), end=date(2024, 3, 29))}
    s0 = {x["label"]: x for x in build_windows(CAL, kind="shift", shift=0, start=date(2023, 11, 1), end=date(2024, 3, 29))}
    assert {k: {**v, "kind": "x"} for k, v in p.items()} == {k: {**v, "kind": "x"} for k, v in s0.items()}
    s3 = {x["label"]: x for x in build_windows(CAL, kind="shift", shift=3, start=date(2023, 11, 1), end=date(2024, 3, 29))}
    cal_idx = {d: i for i, d in enumerate(CAL)}
    for label, w in p.items():
        if label not in s3:
            continue
        ws = s3[label]
        assert cal_idx[ws["entry"]] - cal_idx[w["entry"]] == 3
        # primary와 같은 4거래일 간격(진입 → 진입+4 시가 청산)
        assert cal_idx[ws["exit"]] - cal_idx[ws["entry"]] == cal_idx[w["exit"]] - cal_idx[w["entry"]] == 4
        assert cal_idx[ws["sell_signal"]] - cal_idx[ws["entry"]] == 3


def test_window_filter_requires_entry_and_exit_inside_period():
    all_w = build_windows(CAL, kind="primary")
    # 기간 종료가 청산일보다 앞이면 그 창은 제외된다.
    last = all_w[-2]
    cut = last["exit"] - timedelta(days=1)
    kept = build_windows(CAL, kind="primary", start=date(2023, 11, 1), end=cut)
    assert all(x["exit"] <= cut for x in kept)
    assert last["label"] not in {x["label"] for x in kept}


@pytest.mark.skipif(not (EXP_DIR / "data" / "index5" / "KOSPI.csv").exists(),
                    reason="데이터 스냅샷 없음(원본 CSV는 Git에 올리지 않음)")
def test_real_calendar_window_counts():
    cal = [d.date() for d in pd.read_csv(EXP_DIR / "data" / "index5" / "KOSPI.csv", parse_dates=["date"])["date"]]
    is_w = build_windows(cal, "primary", start=date(2021, 12, 1), end=date(2025, 11, 30))
    oos_w = build_windows(cal, "primary", start=date(2025, 12, 1), end=date(2026, 11, 30))
    full_w = build_windows(cal, "primary", start=date(2021, 12, 1), end=date(2026, 11, 30))
    assert (len(is_w), len(oos_w), len(full_w)) == (47, 11, 59)
    assert is_w[0]["entry"] == date(2021, 12, 30) and is_w[0]["exit"] == date(2022, 1, 6)
    assert is_w[-1]["entry"] == date(2025, 10, 31) and is_w[-1]["exit"] == date(2025, 11, 6)
    assert oos_w[0]["entry"] == date(2025, 12, 30) and oos_w[0]["exit"] == date(2026, 1, 7)
    assert oos_w[-1]["entry"] == date(2026, 10, 30) and oos_w[-1]["exit"] == date(2026, 11, 5)
    # FULL은 IS·OOS 경계를 지나는 2025-11 창(진입 2025-11-28 → 청산 2025-12-04)을 포함한다.
    assert any(x["label"] == "2025-11" for x in full_w)
    assert not any(x["label"] == "2025-11" for x in is_w + oos_w)


# ------------------------------------------------------------------ strategy
def test_buy_all_pool_stocks_equal_weight_on_signal_day():
    strat, wins = _strategy()
    w = [x for x in wins if x["label"] == "2023-12"][0]
    pos = {t: Position() for t in ("A", "B")}
    orders = strat.decide(_state(w["buy_signal"], pos, closes={"A": 10_000, "B": 20_000}))
    buys = [o for o in orders if o.order.side == "BUY"]
    assert [o.ticker for o in buys] == ["A", "B"]
    per = 100_000_000 / 2 * 0.995
    for o in buys:
        assert o.order.order_type == "MOO" and o.order.validity == "DAY"
        assert o.order.budget == pytest.approx(per)
        assert o.order.min_lot_value == pytest.approx(per)
        assert o.order.created_on == w["buy_signal"]
    assert strat.entry_attempts == 2 and strat.entry_skipped_lot == 0


def test_no_orders_on_non_signal_days():
    strat, wins = _strategy()
    w = [x for x in wins if x["label"] == "2023-12"][0]
    pos = {t: Position() for t in ("A", "B")}
    day = w["buy_signal"] - timedelta(days=1)
    assert day in CAL
    assert strat.decide(_state(day, pos, closes={"A": 10_000, "B": 20_000})) == []


def test_high_price_skip_no_reallocation():
    strat, wins = _strategy()
    w = [x for x in wins if x["label"] == "2023-12"][0]
    pos = {t: Position() for t in ("A", "B")}
    # per = 49.75M < B 60M×1.05 → B 스킵, A 배정액은 그대로 49.75M(재배분 없음)
    orders = strat.decide(_state(w["buy_signal"], pos, closes={"A": 10_000, "B": 60_000_000}))
    buys = [o for o in orders if o.order.side == "BUY"]
    assert [o.ticker for o in buys] == ["A"]
    assert buys[0].order.budget == pytest.approx(49_750_000.0)
    assert strat.entry_skipped_lot == 1
    assert strat.signals_by_day[w["buy_signal"]]["skipped"] == ["B"]


def test_sell_signal_issues_full_exit_and_sets_pending():
    strat, wins = _strategy()
    w = [x for x in wins if x["label"] == "2023-12"][0]
    pos = {"A": Position(100, 10_000.0), "B": Position(50, 20_000.0)}
    strat._positions = pos
    orders = strat.decide(_state(w["sell_signal"], pos, cash=0.0, equity=0.0,
                                 closes={"A": 10_000, "B": 20_000}))
    sells = [o for o in orders if o.order.side == "SELL"]
    assert sorted(o.ticker for o in sells) == ["A", "B"]
    for o in sells:
        assert o.order.order_type == "MOO" and o.order.validity == "DAY"
        assert o.order.qty_pct == 1.0 and o.order.reason == "EXIT_TOM"
    assert strat.exit_orders == 2
    assert set(strat.exit_requested) == {"A", "B"}


def test_exit_pending_reissues_daily_and_alerts_after_five_days_until_filled():
    strat, wins = _strategy()
    w = [x for x in wins if x["label"] == "2023-12"][0]
    pos = {"A": Position(100, 10_000.0), "B": Position()}
    strat._positions = pos
    # 매도 신호일 → 1차 매도 주문
    strat.decide(_state(w["sell_signal"], pos, closes={"A": 10_000, "B": 20_000}))
    assert strat.exit_requested["A"] == w["sell_signal"]
    # 청산일(매도 미체결 가정)부터 매일 종가에 EXIT_CARRY 재발주
    idx0 = CAL.index(w["sell_signal"])
    carry_days = []
    for k in range(1, 8):
        day = CAL[idx0 + k]
        orders = strat.decide(_state(day, pos, cash=0.0, equity=0.0, closes={"A": 10_000, "B": 20_000}))
        sells = [o for o in orders if o.order.side == "SELL"]
        assert len(sells) == 1 and sells[0].order.reason == "EXIT_CARRY"
        carry_days.append(k)
    assert strat.exit_carry_orders == 7
    # idx0+1..5 은 5거래일 이내(경보 없음), idx0+6..7 은 5거래일 초과(경보 2일)
    assert strat.exit_carry_alert_days == 2
    # 체결되면(포지션 0 + on_fill) 다음 날부터 재발주 없음
    pos["A"].quantity = 0
    strat.on_fill({"ticker": "A", "side": "SELL", "date": CAL[idx0 + 7]})
    assert "A" not in strat.exit_requested
    day = CAL[idx0 + 8]
    assert strat.decide(_state(day, pos, cash=0.0, equity=0.0, closes={"A": 10_000})) == []


def test_held_stock_excluded_from_next_buy_without_reallocation():
    strat, wins = _strategy()
    w = [x for x in wins if x["label"] == "2023-12"][0]
    # A가 청산 이월로 아직 보유 중인 상태에서 다음 창 매수 신호일이 왔다고 가정
    nxt = [x for x in wins if x["label"] == "2024-01"][0]
    pos = {"A": Position(100, 10_000.0), "B": Position()}
    strat._positions = pos
    orders = strat.decide(_state(nxt["buy_signal"], pos, cash=50_000_000.0, equity=60_000_000.0,
                                 closes={"A": 10_000, "B": 20_000}))
    buys = [o for o in orders if o.order.side == "BUY"]
    assert [o.ticker for o in buys] == ["B"]
    # per = min(총자산/2, 현금/2×0.995) = min(30M, 24.875M)
    assert buys[0].order.budget == pytest.approx(24_875_000.0)
    sig = strat.signals_by_day[nxt["buy_signal"]]
    assert "A" not in sig["candidates"]


# ------------------------------------------------------------------ integration
def _bars(tickers, cal, price_map):
    bars = {}
    for t in tickers:
        rows = []
        prev = None
        for d in cal:
            px = price_map[t](d)
            rows.append(Bar(d, px, px * 1.02, px * 0.98, px, 10_000_000.0, prev_close=prev or px))
            prev = px
        bars[t] = rows
    return bars


def test_engine_roundtrip_reconciles_and_trades_only_in_windows():
    cal = _weekdays(date(2024, 11, 1), date(2025, 2, 28))
    start, end = date(2024, 11, 1), date(2025, 2, 28)
    windows = build_windows(cal, "primary", start=start, end=end)
    assert len(windows) == 3  # 2024-11, 2024-12, 2025-01 창(2025-02 창은 청산일이 기간 밖)
    tickers = ["A", "B"]
    prices = {"A": lambda d: 10_000.0, "B": lambda d: 20_000.0}
    bars = _bars(tickers, cal, prices)
    ctx = {t: ExecutionContext(market="KOSPI", instrument="STOCK", slippage_rate=0.0005)
           for t in tickers}
    engine = PortfolioEngine(bars, calendar=cal, cash=100_000_000.0, ctx=ctx, mode="cash_pool")
    strat = TOMStrategy(TOMConfig(n_stocks=2), tickers, cal, {2024: ["A", "B"], 2025: ["A", "B"]}, windows)
    res = engine.run(strat)
    daily = pd.DataFrame(res.daily)
    assert (daily["cash"] >= -1e-6).all()
    assert (daily["equity"] - (daily["cash"] + daily["market_value"])).abs().max() < 1.0
    buys = [f for f in res.fills if f["side"] == "BUY"]
    sells = [f for f in res.fills if f["side"] == "SELL"]
    assert len(buys) == 6 and len(sells) == 6  # 3창 × 2종목
    buy_days = {f["date"] for f in buys}
    sell_days = {f["date"] for f in sells}
    assert buy_days == {w["entry"] for w in windows}
    assert sell_days == {w["exit"] for w in windows}
    # 창 밖 일자에는 보유 0(현금 100%)
    held_days = daily[daily["open_positions"] > 0]["date"].tolist()
    allowed = set()
    for w in windows:
        i0, i1 = cal.index(w["entry"]), cal.index(w["exit"])
        allowed.update(cal[i0:i1])
    assert set(held_days) <= allowed
    # 첫 창: 매수 시가 + 슬리피지 올림(10,000→10,010; 20,000→20,010), 매도 시가 − 슬리피지 내림
    assert buys[0]["price"] in (10_010, 20_010)
    assert sells[0]["price"] in (9_990, 19_990)
    assert buys[0]["slippage_cost"] > 0 and sells[0]["slippage_cost"] > 0
    assert all(f["tax"] >= 0 for f in sells)
    assert daily["equity"].iloc[-1] < 100_000_000.0  # 왕복 비용만큼 감소(가격 불변)
