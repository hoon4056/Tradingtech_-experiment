"""포트폴리오 엔진(공용 현금풀·칸막이) 단위 테스트."""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from engine.corporate_actions import CorporateAction
from engine.execution import Bar, ExecutionContext, Order
from engine.portfolio import PortfolioEngine, TickerOrder

D0 = date(2022, 1, 3)
DAYS = [D0 + timedelta(days=i) for i in range(6)]
CTX = ExecutionContext(market="KOSPI", instrument="STOCK", slippage_rate=0.0)


def bars(prices: list[tuple[float, float, float, float]], ticker: str = "A", start: int = 0) -> list[Bar]:
    """(open, high, low, close) 목록을 Bar 시퀀스로. 앞의 start일은 건너뛴다."""
    out = []
    prev = None
    for i, (o, h, l, c) in enumerate(prices):
        out.append(Bar(DAYS[start + i], o, h, l, c, 100_000.0, prev_close=prev))
        prev = c
    return out


class Scripted:
    """미리 정한 (일자 인덱스 → 주문 목록)을 내는 전략."""

    def __init__(self, script: dict[int, list[TickerOrder]]):
        self.script = script

    def decide(self, state):
        return self.script.get(state.index, [])


def buy(ticker: str, budget: float, reason: str = "ENTRY_1", validity: str = "DAY") -> TickerOrder:
    return TickerOrder(ticker, Order("BUY", 10**9, "MOO", budget=budget, reason=reason, validity=validity))


def test_shared_pool_lets_one_ticker_fund_another():
    """A에서 익절한 현금이 B의 추매를 가능하게 한다(공용풀)."""
    a = bars([(100, 101, 99, 100), (100, 130, 100, 128), (128, 130, 127, 129), (129, 130, 128, 129),
              (129, 130, 128, 129), (129, 130, 128, 129)], "A")
    b = bars([(100, 101, 99, 100), (95, 96, 90, 91), (91, 92, 90, 91), (91, 92, 90, 91),
              (91, 92, 90, 91), (91, 92, 90, 91)], "B")
    script = {
        0: [buy("A", 300.0), buy("B", 300.0)],
        1: [TickerOrder("A", Order("SELL", 10**9, "LIMIT", limit_price=125, reason="TP_25", validity="DAY", qty_pct=1.0))],
        2: [buy("B", 300.0, reason="ADD_15")],
    }
    engine = PortfolioEngine({"A": a, "B": b}, DAYS, cash=600.0,
                             ctx={"A": CTX, "B": CTX}, mode="cash_pool")
    result = engine.run(Scripted(script))
    fills = [(f["date"], f["ticker"], f["side"], f["quantity"]) for f in result.fills]
    # A 매수(2주) → B 매수(3주) → A 매도 → B 추매
    assert ("A", "BUY") in [(f[1], f[2]) for f in fills]
    assert sum(1 for f in fills if f[1] == "B" and f[2] == "BUY") == 2, fills
    assert all(d["cash"] >= -1e-6 for d in result.daily)


def test_segmented_wallets_do_not_share():
    """같은 시나리오에서 칸막이 모드는 B가 A의 익절 현금을 쓰지 못한다."""
    a = bars([(100, 101, 99, 100), (100, 130, 100, 128), (128, 130, 127, 129), (129, 130, 128, 129),
              (129, 130, 128, 129), (129, 130, 128, 129)], "A")
    b = bars([(100, 101, 99, 100), (95, 96, 90, 91), (91, 92, 90, 91), (91, 92, 90, 91),
              (91, 92, 90, 91), (91, 92, 90, 91)], "B")
    script = {
        0: [buy("A", 300.0), buy("B", 300.0)],
        1: [TickerOrder("A", Order("SELL", 10**9, "LIMIT", limit_price=125, reason="TP_25", validity="DAY", qty_pct=1.0))],
        2: [buy("B", 300.0, reason="ADD_15")],
    }
    engine = PortfolioEngine({"A": a, "B": b}, DAYS, cash=0.0,
                             ctx={"A": CTX, "B": CTX}, mode="segmented",
                             wallets={"A": 300.0, "B": 300.0})
    result = engine.run(Scripted(script))
    b_buys = [f for f in result.fills if f["ticker"] == "B" and f["side"] == "BUY"]
    assert len(b_buys) == 1, b_buys  # B는 자기 지갑이 비어 추매 불가
    assert result.daily[-1]["cash"] > 0  # A 지갑에 현금이 남아 있어도 B는 못 쓴다


def test_sell_proceeds_available_before_buy_same_day():
    """같은 날 매도가 매수보다 먼저 처리되어 현금이 회전한다."""
    a = bars([(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 99, 100),
              (100, 101, 99, 100), (100, 101, 99, 100)], "A")
    b = bars([(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 99, 100),
              (100, 101, 99, 100), (100, 101, 99, 100)], "B")
    # 자본 500: 첫날 A 500 매수(5주)로 현금 0. 둘째 날 A 전량 매도 + B 500 매수.
    script = {
        0: [buy("A", 500.0)],
        1: [TickerOrder("A", Order("SELL", 10**9, "MOO", reason="TP_100", validity="DAY", qty_pct=1.0)),
            buy("B", 400.0)],
    }
    engine = PortfolioEngine({"A": a, "B": b}, DAYS, cash=500.0, ctx={"A": CTX, "B": CTX})
    result = engine.run(Scripted(script))
    b_buys = [f for f in result.fills if f["ticker"] == "B" and f["side"] == "BUY"]
    assert b_buys and b_buys[0]["date"] == DAYS[2]
    assert result.daily[1]["cash"] < 150.0  # 둘째 날 마감 시점 현금은 거의 0
    assert all(d["cash"] >= -1e-6 for d in result.daily)


def test_day_order_expires_gtc_carries():
    a = bars([(100, 101, 99, 100)] * 6, "A")
    script = {
        0: [TickerOrder("A", Order("BUY", 1, "LIMIT", limit_price=90, reason="ADD_15", validity="DAY")),
            TickerOrder("A", Order("BUY", 1, "LIMIT", limit_price=90, reason="ADD_25", validity="GTC"))],
    }
    engine = PortfolioEngine({"A": a}, DAYS, cash=1000.0, ctx={"A": CTX})
    result = engine.run(Scripted(script))
    assert len(result.expired) == 1 and result.expired[0]["order"].reason == "ADD_15"
    assert len(result.fills) == 0


def test_split_adjusts_quantity_and_average_price():
    a = bars([(10_000, 10_100, 9_900, 10_000), (9_900, 10_000, 9_800, 9_900), (2_500, 2_600, 2_400, 2_500),
              (2_500, 2_600, 2_400, 2_550), (2_550, 2_600, 2_500, 2_550), (2_550, 2_600, 2_500, 2_550)], "A")
    action = CorporateAction(date=DAYS[2], ticker="A", type="SPLIT", ratio=4.0, source="test")
    script = {0: [buy("A", 100_000.0)]}
    engine = PortfolioEngine({"A": a}, DAYS, cash=100_000.0, ctx={"A": CTX}, corporate_actions=[action])
    result = engine.run(Scripted(script))
    qty_before = [r for r in result.daily_by_asset if r["date"] == DAYS[1]][0]["quantity"]
    qty_after = [r for r in result.daily_by_asset if r["date"] == DAYS[2]][0]["quantity"]
    assert qty_after == qty_before * 4
    assert result.daily[-1]["cash"] >= -1e-6


def test_dividend_pays_after_ex_date_with_tax():
    a = bars([(10_000, 10_100, 9_900, 10_000)] * 6, "A")
    action = CorporateAction(date=DAYS[2], ticker="A", type="DIVIDEND", cash_per_share=500,
                             payment_date=DAYS[4], source="test")
    script = {0: [buy("A", 100_000.0)]}
    engine = PortfolioEngine({"A": a}, DAYS, cash=100_000.0, ctx={"A": CTX}, corporate_actions=[action])
    result = engine.run(Scripted(script))
    divs = [c for c in result.cash_flows if c["type"] == "DIVIDEND"]
    assert len(divs) == 1 and divs[0]["date"] == DAYS[4]
    qty = [r for r in result.daily_by_asset if r["date"] == DAYS[1]][0]["quantity"]
    assert divs[0]["amount"] == int(qty * 500 * (1 - 0.154))


def test_buy_fill_defers_sell_on_same_bar():
    """같은 봉에서 매수와 매도가 모두 체결 가능하면 매수만 체결되고 매도는 다음 봉으로."""
    a = bars([(100, 101, 99, 100), (100, 130, 90, 120), (120, 125, 118, 121), (121, 122, 120, 121),
              (121, 122, 120, 121), (121, 122, 120, 121)], "A")
    script = {
        0: [buy("A", 300.0)],
        1: [buy("A", 200.0, reason="ADD_15"),
            TickerOrder("A", Order("SELL", 10**9, "LIMIT", limit_price=110, reason="TP_25", validity="DAY", qty_pct=0.5))],
    }
    engine = PortfolioEngine({"A": a}, DAYS, cash=10_000.0, ctx={"A": CTX})
    result = engine.run(Scripted(script))
    day1 = [f for f in result.fills if f["date"] == DAYS[1]]
    assert [f["side"] for f in day1] == ["BUY"]
    assert any(f["side"] == "SELL" and f["date"] == DAYS[2] for f in result.fills)


def test_priority_add_before_entry_when_cash_short():
    """현금이 모자라면 추가 매수(ADD)가 신규 진입(ENTRY)보다 먼저 체결된다."""
    a = bars([(100, 101, 99, 100)] * 6, "A")
    b = bars([(100, 101, 99, 100)] * 6, "B")
    c = bars([(100, 101, 99, 100)] * 6, "C")
    script = {
        0: [buy("A", 1000.0)],
        1: [buy("C", 1000.0, reason="ENTRY_1"), buy("B", 1000.0, reason="ADD_15")],
    }
    engine = PortfolioEngine({"A": a, "B": b, "C": c}, DAYS, cash=2000.0, ctx={"A": CTX, "B": CTX, "C": CTX})
    result = engine.run(Scripted(script))
    day2 = [f for f in result.fills if f["date"] == DAYS[2] and f["side"] == "BUY"]
    assert day2 and day2[0]["ticker"] == "B", day2
    c_qty = sum(f["quantity"] for f in result.fills if f["ticker"] == "C" and f["side"] == "BUY")
    b_qty = sum(f["quantity"] for f in result.fills if f["ticker"] == "B" and f["side"] == "BUY")
    assert c_qty < b_qty  # 추가 매수가 먼저 현금을 가져가 신규 진입은 잔여 현금만 쓴다


def test_liquidity_cap_limits_quantity():
    a = bars([(1000, 1010, 990, 1000)] * 6, "A")
    script = {0: [TickerOrder("A", Order("BUY", 100, "MOO", reason="ENTRY_1", validity="DAY"))]}
    caps = {"A": {d: 3 for d in DAYS}}
    engine = PortfolioEngine({"A": a}, DAYS, cash=100_000.0, ctx={"A": CTX}, liquidity_caps=caps)
    result = engine.run(Scripted(script))
    assert result.fills[0]["quantity"] == 3
    assert result.liquidity_notes and result.liquidity_notes[0]["reason"] == "LIQUIDITY_CAPPED"


def test_equity_reconciles_and_cash_non_negative():
    a = bars([(1000, 1050, 950, 1000), (1000, 1100, 900, 1050), (1050, 1100, 1000, 1010),
              (1010, 1020, 900, 950), (950, 980, 900, 970), (970, 1000, 950, 990)], "A")
    b = bars([(500, 520, 480, 500), (500, 510, 470, 480), (480, 500, 460, 470),
              (470, 490, 450, 460), (460, 470, 440, 450), (450, 470, 440, 460)], "B")
    script = {
        0: [buy("A", 50_000.0), buy("B", 50_000.0)],
        2: [TickerOrder("A", Order("SELL", 1, "LIMIT", limit_price=1_090, reason="TP_25", validity="DAY", qty_pct=0.5))],
    }
    engine = PortfolioEngine({"A": a, "B": b}, DAYS, cash=100_000.0, ctx={"A": CTX, "B": CTX})
    result = engine.run(Scripted(script))
    for row in result.daily:
        assert row["cash"] >= -1e-6
        assert abs(row["equity"] - (row["cash"] + row["market_value"])) < 1e-6



def test_delisting_cash_out_uses_cash_per_share():
    """합병 청산(cash_per_share>0)은 그 가격으로 전량 현금화한다."""
    from datetime import date

    from engine.corporate_actions import CorporateAction
    from engine.execution import Bar, ExecutionContext, Order
    from engine.portfolio import PortfolioEngine, TickerOrder

    d0, d1, d2 = date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)

    class Holder:
        def decide(self, state):
            if state.index == 0:
                return [TickerOrder("AAA", Order("BUY", 10, "MOO", validity="DAY", budget=100_000))]
            return []

    bars = {
        "AAA": [Bar(d0, 1000, 1000, 1000, 1000, 100_000),
                Bar(d1, 1000, 1000, 1000, 1000, 100_000),
                Bar(d2, 900, 900, 900, 900, 0.0, suspended=True)],
    }
    actions = [CorporateAction(date=d2, ticker="AAA", type="DELISTING", cash_per_share=900)]
    eng = PortfolioEngine(bars, calendar=[d0, d1, d2], cash=100_000,
                          ctx={"AAA": ExecutionContext(market="KOSPI", instrument="STOCK")},
                          corporate_actions=actions)
    result = eng.run(Holder())
    fills = [f for f in result.fills if f["side"] == "BUY"]
    assert fills, "매수 체결이 있어야 한다"
    qty = fills[0]["quantity"]
    kinds = {c["type"]: c["amount"] for c in result.cash_flows}
    assert kinds.get("DELISTING_CASH_OUT", 0) == qty * 900
    assert result.daily[-1]["market_value"] == 0.0
