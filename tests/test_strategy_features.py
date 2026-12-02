"""전략 실행 확장 기능 테스트: 예산 주문·부분매도·DAY 유효기간·동일봉 왕복 금지·권리락."""

from datetime import date

import pytest

from engine.execution import Bar, ExecutionContext, Order, Position
from engine.runner import BacktestEngine


def bars_flat():
    return [
        Bar(date(2026, 3, 2), 10_000, 10_100, 9_900, 10_000, 1_000_000, prev_close=10_000),
        Bar(date(2026, 3, 3), 10_000, 10_100, 9_900, 10_000, 1_000_000, prev_close=10_000),
        Bar(date(2026, 3, 4), 10_000, 10_100, 9_900, 10_000, 1_000_000, prev_close=10_000),
        Bar(date(2026, 3, 5), 10_000, 10_100, 9_900, 10_000, 1_000_000, prev_close=10_000),
    ]


class OneOrder:
    def __init__(self, order, at_index=0):
        self.order = order
        self.at_index = at_index

    def decide(self, state, history):
        if state.index == self.at_index:
            return [self.order]
        return []


def test_budget_caps_quantity_at_fill_price():
    # 100만 원 예산, 시가 10,000원(+수수료) → 99주
    engine = BacktestEngine(bars_flat(), cash=10_000_000, ctx=ExecutionContext(slippage_rate=0.0))
    result = engine.run(OneOrder(Order("BUY", 10_000, "MOO", reason="B", budget=1_000_000)))
    assert result.fills[0].quantity == 99
    assert result.fills[0].gross_amount == 990_000


def test_total_sell_pct_liquidates_everything():
    class BuyThenPctSell:
        def decide(self, state, history):
            if state.index == 0:
                return [Order("BUY", 100, "MOO", reason="B")]
            if state.index == 1:
                return [Order("SELL", 0, "MOO", reason="S", qty_pct=1.0)]
            return []

    engine = BacktestEngine(bars_flat(), cash=10_000_000, ctx=ExecutionContext(slippage_rate=0.0))
    result = engine.run(BuyThenPctSell())
    assert [f.quantity for f in result.fills] == [100, 100]
    assert result.daily[-1]["position_qty"] == 0


def test_partial_sell_pct_uses_position_at_fill_time():
    class Ladder:
        def decide(self, state, history):
            if state.index == 0:
                return [Order("BUY", 100, "MOO", reason="B")]
            if state.index == 1:
                return [
                    Order("SELL", 0, "LIMIT", limit_price=9_500, reason="S1", qty_pct=0.10),
                    Order("SELL", 0, "LIMIT", limit_price=9_400, reason="S2", qty_pct=0.20),
                ]
            return []

    bars = [
        Bar(date(2026, 3, 2), 10_000, 10_100, 9_900, 10_000, 1_000_000, prev_close=10_000),
        Bar(date(2026, 3, 3), 10_000, 10_050, 9_950, 10_000, 1_000_000, prev_close=10_000),
        # 한 봉에서 두 매도 레벨을 모두 관통: 10% of 100 = 10, 20% of 90 = 18
        Bar(date(2026, 3, 4), 9_800, 9_900, 9_300, 9_400, 1_000_000, prev_close=10_000),
    ]
    engine = BacktestEngine(bars, cash=10_000_000, ctx=ExecutionContext(slippage_rate=0.0))
    result = engine.run(Ladder())
    sells = [f.quantity for f in result.fills if f.side == "SELL"]
    assert sells == [10, 18]
    assert result.daily[-1]["position_qty"] == 72


def test_day_validity_expires_unfilled_order():
    engine = BacktestEngine(bars_flat(), cash=10_000_000, ctx=ExecutionContext(slippage_rate=0.0))
    result = engine.run(
        OneOrder(Order("BUY", 10, "LIMIT", limit_price=9_000, reason="L", validity="DAY"))
    )
    assert result.fills == []
    assert len(result.expired) == 1
    assert result.expired[0]["reason"] == "DAY_EXPIRED"


def test_gtc_limit_carries_over_up_to_five_days():
    bars = bars_flat() + [
        Bar(date(2026, 3, 6), 10_000, 10_100, 9_900, 10_000, 1_000_000, prev_close=10_000),
        Bar(date(2026, 3, 9), 10_000, 10_100, 9_900, 10_000, 1_000_000, prev_close=10_000),
    ]
    engine = BacktestEngine(bars, cash=10_000_000, ctx=ExecutionContext(slippage_rate=0.0))
    result = engine.run(OneOrder(Order("BUY", 10, "LIMIT", limit_price=9_000, reason="L")))
    assert any(m["reason"] == "CARRY_EXPIRED" for m in result.missed)


def test_sell_deferred_when_buy_fills_same_bar():
    class RoundTrip:
        def decide(self, state, history):
            if state.index == 0:
                return [Order("BUY", 100, "MOO", reason="B")]
            if state.index == 1:
                return [
                    Order("SELL", 100, "LIMIT", limit_price=10_500, reason="S"),
                    Order("BUY", 50, "LIMIT", limit_price=9_500, reason="B2"),
                ]
            return []

    bars = [
        Bar(date(2026, 3, 2), 10_000, 10_100, 9_900, 10_000, 1_000_000, prev_close=10_000),
        Bar(date(2026, 3, 3), 10_000, 10_100, 9_900, 10_000, 1_000_000, prev_close=10_000),
        # 상·하한 폭이 넓은 봉: 매도(+5%)와 매수(-5%)가 같은 봉에서 조건 충족
        Bar(date(2026, 3, 4), 10_000, 10_800, 9_200, 10_000, 1_000_000, prev_close=10_000),
    ]
    engine = BacktestEngine(bars, cash=10_000_000, ctx=ExecutionContext(slippage_rate=0.0))
    result = engine.run(RoundTrip())
    sides = [f.side for f in result.fills]
    # §3.3: 불리한 쬝(매수)을 먼저 체결하고 매도(이익 실현)는 다음 봉으로 이연한다.
    assert sides == ["BUY", "BUY"]
    assert result.daily[-1]["position_qty"] == 150
