from datetime import date

import pytest

from engine.execution import Bar, ExecutionContext, Order
from engine.runner import BacktestEngine


class BuyThenSell:
    def decide(self, state, history):
        if state.index == 0:
            return [Order("BUY", 10, "MOO", reason="ENTRY")]
        if state.index == 2:
            return [Order("SELL", 10, "MOO", reason="EXIT")]
        return []


def make_bars():
    return [
        Bar(date(2026, 1, 5), 10_000, 10_100, 9_900, 10_000, 1_000_000, prev_close=10_000),
        Bar(date(2026, 1, 6), 11_000, 11_100, 10_900, 11_000, 1_000_000, prev_close=10_000),
        Bar(date(2026, 1, 7), 12_000, 12_100, 11_900, 12_000, 1_000_000, prev_close=11_000),
        Bar(date(2026, 1, 8), 12_000, 12_100, 11_900, 12_000, 1_000_000, prev_close=12_000),
    ]


def test_orders_execute_next_open_and_accounting_reconciles():
    engine = BacktestEngine(make_bars(), cash=10_000_000, ctx=ExecutionContext(slippage_rate=0.0005))
    result = engine.run(BuyThenSell())

    assert [f.side for f in result.fills] == ["BUY", "SELL"]
    assert result.fills[0].date == date(2026, 1, 6)
    assert result.fills[0].price == 11_010
    assert result.fills[1].date == date(2026, 1, 8)
    assert result.fills[1].price == 11_990

    last = result.daily[-1]
    assert last["equity"] == pytest.approx(last["cash"] + last["market_value"])
    assert last["position_qty"] == 0
    assert last["cash"] > 10_000_000  # 11,000 → 12,000 상승분이 비용을 초과


def test_no_lookahead_signal_on_close_executes_next_day():
    engine = BacktestEngine(make_bars(), cash=10_000_000, ctx=ExecutionContext(slippage_rate=0.0))
    result = engine.run(BuyThenSell())
    # 1/5 종가 신호 → 1/6 시가 체결. 1/5 자산은 현금 그대로여야 한다.
    assert result.daily[0]["equity"] == 10_000_000
    assert result.daily[0]["position_qty"] == 0


def test_cash_never_negative_and_equity_reconciles_daily():
    engine = BacktestEngine(make_bars(), cash=100_000, ctx=ExecutionContext(slippage_rate=0.0005))
    result = engine.run(BuyThenSell())
    for row in result.daily:
        assert row["cash"] >= 0
        assert row["equity"] == pytest.approx(row["cash"] + row["market_value"])
        assert row["equity"] >= 0
