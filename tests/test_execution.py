from datetime import date

from engine import config
from engine.execution import (
    Bar,
    ExecutionContext,
    Order,
    Position,
    fill_at_close,
    fill_limit_touch,
    fill_market_open,
)

D = date(2026, 1, 2)
CTX = ExecutionContext(slippage_rate=0.0005)


def bar(open_, high, low, close, prev_close=10_000, volume=1_000_000, **kwargs):
    return Bar(D, open_, high, low, close, volume, prev_close=prev_close, **kwargs)


def test_market_buy_next_open_with_slippage_and_commission():
    result = fill_market_open(Order("BUY", 10), bar(10_000, 10_500, 9_800, 10_200), 10_000_000, Position(), CTX)
    assert result.status == "FILLED"
    fill = result.fill
    assert fill.price == 10_010  # 10,005 → 호가 10원 올림
    assert fill.gross_amount == 100_100
    assert fill.commission == 15
    assert fill.net_cash_flow == -(100_100 + 15)
    assert fill.slippage_cost == 100  # 10원 × 10주


def test_gap_open_is_respected():
    result = fill_market_open(Order("BUY", 1), bar(12_000, 12_100, 11_900, 12_000), 10_000_000, Position(), CTX)
    assert result.fill.price == 12_010


def test_limit_up_locked_blocks_buy():
    result = fill_market_open(
        Order("BUY", 10),
        bar(13_000, 13_000, 13_000, 13_000, volume=10),
        10_000_000,
        Position(),
        CTX,
    )
    assert result.status == "REJECTED_LIMIT_UP"


def test_limit_down_locked_blocks_sell():
    pos = Position(quantity=10, average_price=10_000)
    result = fill_market_open(
        Order("SELL", 10),
        bar(7_000, 7_000, 7_000, 7_000, volume=10),
        1_000_000,
        pos,
        CTX,
    )
    assert result.status == "REJECTED_LIMIT_DOWN"


def test_limit_buy_fills_on_penetration_only():
    # low == limit 은 단순 터치로 보고 미체결
    touched = fill_limit_touch(
        Order("BUY", 10, "LIMIT", limit_price=9_500),
        bar(9_900, 10_000, 9_500, 9_800),
        10_000_000,
        Position(),
        CTX,
    )
    assert touched.status == "PENDING"

    penetrated = fill_limit_touch(
        Order("BUY", 10, "LIMIT", limit_price=9_500),
        bar(9_900, 10_000, 9_400, 9_800),
        10_000_000,
        Position(),
        CTX,
    )
    assert penetrated.status == "FILLED"
    assert penetrated.fill.price == 9_500


def test_limit_sell_fills_on_penetration_only():
    pos = Position(quantity=10, average_price=9_000)
    touched = fill_limit_touch(
        Order("SELL", 10, "LIMIT", limit_price=10_500),
        bar(10_000, 10_500, 9_900, 10_200),
        1_000_000,
        pos,
        CTX,
    )
    assert touched.status == "PENDING"

    penetrated = fill_limit_touch(
        Order("SELL", 10, "LIMIT", limit_price=10_500),
        bar(10_000, 10_600, 9_900, 10_200),
        1_000_000,
        pos,
        CTX,
    )
    assert penetrated.status == "FILLED"
    assert penetrated.fill.price == 10_500


def test_single_price_auction_day_defers_limit_orders():
    result = fill_limit_touch(
        Order("BUY", 10, "LIMIT", limit_price=9_500),
        bar(9_900, 10_000, 9_400, 9_800, single_price_auction=True),
        10_000_000,
        Position(),
        CTX,
    )
    assert result.status == "PENDING"


def test_cash_constraint_shrinks_to_integer_shares():
    result = fill_market_open(
        Order("BUY", 100),
        bar(30_000, 30_500, 29_500, 30_000, prev_close=30_000),
        1_000_000,
        Position(),
        CTX,
    )
    assert result.status == "FILLED"
    assert result.fill.quantity == 33
    assert result.fill.price == 30_050
    assert result.note.startswith("qty reduced")


def test_sell_applies_tax_by_trade_date():
    pos = Position(quantity=10, average_price=10_000)
    result = fill_market_open(Order("SELL", 10), bar(11_000, 11_100, 10_900, 11_000), 0, pos, CTX)
    fill = result.fill
    assert fill.price == 10_990
    assert fill.gross_amount == 109_900
    assert fill.commission == 16
    assert fill.tax == 218  # 거래세 54 + 농특세 164 (각각 원 미만 절사)
    assert fill.net_cash_flow == 109_900 - 16 - 218


def test_high_priced_stock_lot_rule():
    ctx = ExecutionContext(slippage_rate=0.0, min_lot_value=1_000_000)
    result = fill_market_open(
        Order("BUY", 1),
        bar(1_000_000, 1_000_000, 1_000_000, 1_000_000, prev_close=1_000_000),
        10_000_000,
        Position(),
        ctx,
    )
    assert result.status == "SKIPPED_LOT_TOO_SMALL"


def test_close_fill_for_explicit_moc_rule():
    result = fill_at_close(Order("SELL", 10, "MOC"), bar(11_000, 11_100, 10_900, 11_000), 0, Position(10, 10_000), CTX)
    assert result.status == "FILLED"
    assert result.fill.price == config.round_to_tick(11_000 * 0.9995, 10, "down")
