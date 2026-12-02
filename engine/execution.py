"""체결 모형 (METHODOLOGY v1.0 §3).

- 시장가 성격 주문(MOO)은 다음 거래일 시가 체결
- 장중 지정가는 '보수적 관통' 원칙: low < L(매수), high > L(매도)일 때만 체결
- 상·하한가 잠김, 거래정지, 현금 부족, 1주 정수·고가주 규칙 반영
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

from . import config, costs

Side = Literal["BUY", "SELL"]
OrderType = Literal["MOO", "LIMIT", "MOC"]
FillStatus = Literal[
    "FILLED",
    "PENDING",
    "REJECTED_SUSPENDED",
    "REJECTED_LIMIT_UP",
    "REJECTED_LIMIT_DOWN",
    "REJECTED_NO_CASH",
    "REJECTED_NO_POSITION",
    "REJECTED_BAD_ORDER",
    "SKIPPED_LOT_TOO_SMALL",
]


@dataclass(frozen=True)
class Bar:
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float
    prev_close: float | None = None
    suspended: bool = False
    single_price_auction: bool = False  # 단기과열·저유동성 단일가매매 지정일


@dataclass
class Order:
    side: Side
    quantity: int
    order_type: OrderType = "MOO"
    limit_price: int | None = None
    reason: str = ""
    created_on: date | None = None


@dataclass
class Fill:
    date: date
    side: Side
    quantity: int
    price: int
    gross_amount: int
    commission: int
    tax: int
    slippage_cost: int
    net_cash_flow: int
    reason: str


@dataclass
class FillResult:
    status: FillStatus
    fill: Fill | None = None
    requested_quantity: int = 0
    note: str = ""


@dataclass
class ExecutionContext:
    market: config.Market = "KOSPI"
    instrument: config.Instrument = "STOCK"
    slippage_rate: float = config.DEFAULT_SLIPPAGE_RATE
    commission_rate: float = config.COMMISSION_RATE
    min_lot_value: float = 0.0  # 고가주 규칙: 1회 배정액(원)


@dataclass
class Position:
    quantity: int = 0
    average_price: float = 0.0

    def apply_buy(self, qty: int, price: float) -> None:
        total_cost = self.average_price * self.quantity + price * qty
        self.quantity += qty
        self.average_price = total_cost / self.quantity if self.quantity else 0.0

    def apply_sell(self, qty: int) -> None:
        self.quantity -= qty
        if self.quantity <= 0:
            self.quantity = 0
            self.average_price = 0.0


def _bands(bar: Bar, ctx: ExecutionContext) -> tuple[int, int]:
    prev = bar.prev_close if bar.prev_close is not None else bar.open
    tick = config.tick_size(prev, ctx.market, bar.date, ctx.instrument)
    return config.price_limits(prev, tick)


def _is_locked(bar: Bar, price: int) -> bool:
    return bar.high == bar.low == bar.close == price


def _lot_too_small(order: Order, price: int, ctx: ExecutionContext) -> bool:
    return ctx.min_lot_value > 0 and ctx.min_lot_value < price * 1.05


def fill_market_open(
    order: Order,
    bar: Bar,
    cash: float,
    position: Position,
    ctx: ExecutionContext = ExecutionContext(),
) -> FillResult:
    """시가 체결(§3.2)."""
    qty = max(0, int(order.quantity))
    if qty == 0:
        return FillResult("REJECTED_BAD_ORDER", requested_quantity=qty)
    if bar.suspended or bar.volume <= 0:
        return FillResult("REJECTED_SUSPENDED", requested_quantity=qty)

    lower, upper = _bands(bar, ctx)
    base = bar.open
    tick = config.tick_size(base, ctx.market, bar.date, ctx.instrument)

    if order.side == "BUY":
        if base >= upper or _is_locked(bar, upper):
            return FillResult("REJECTED_LIMIT_UP", requested_quantity=qty)
        if _lot_too_small(order, int(base), ctx):
            return FillResult("SKIPPED_LOT_TOO_SMALL", requested_quantity=qty)
    else:
        if base <= lower or _is_locked(bar, lower):
            return FillResult("REJECTED_LIMIT_DOWN", requested_quantity=qty)

    price = config.apply_slippage(base, order.side, ctx.slippage_rate, tick, lower, upper)

    if order.side == "BUY":
        affordable = costs.max_buyable_quantity(cash, price, ctx.commission_rate)
        if affordable <= 0:
            return FillResult("REJECTED_NO_CASH", requested_quantity=qty)
        qty = min(qty, affordable)
        cost = costs.buy_cost(price * qty, ctx.commission_rate)
        fill = Fill(
            date=bar.date,
            side="BUY",
            quantity=qty,
            price=price,
            gross_amount=cost.gross_amount,
            commission=cost.commission,
            tax=0,
            slippage_cost=max(0, price - base) * qty,
            net_cash_flow=-cost.total,
            reason=order.reason,
        )
        note = "" if qty == order.quantity else f"qty reduced {order.quantity}->{qty} by cash"
        return FillResult("FILLED", fill, requested_quantity=order.quantity, note=note)

    if position.quantity <= 0:
        return FillResult("REJECTED_NO_POSITION", requested_quantity=qty)
    qty = min(qty, position.quantity)
    cost = costs.sell_cost(bar.date, price * qty, ctx.market, ctx.instrument, ctx.commission_rate)
    fill = Fill(
        date=bar.date,
        side="SELL",
        quantity=qty,
        price=price,
        gross_amount=cost.gross_amount,
        commission=cost.commission,
        tax=cost.tax,
        slippage_cost=max(0, base - price) * qty,
        net_cash_flow=cost.total,
        reason=order.reason,
    )
    note = "" if qty == order.quantity else f"qty reduced {order.quantity}->{qty} by position"
    return FillResult("FILLED", fill, requested_quantity=order.quantity, note=note)


def fill_limit_touch(
    order: Order,
    bar: Bar,
    cash: float,
    position: Position,
    ctx: ExecutionContext = ExecutionContext(),
) -> FillResult:
    """장중 지정가 '보수적 관통' 체결(§3.3).

    매수: open <= L → 시가+슬리피지(≤L), low < L → L 체결, low >= L → 미체결
    매도: open >= L → 시가-슬리피지(≥L), high > L → L 체결, high <= L → 미체결
    """
    if order.limit_price is None:
        return FillResult("REJECTED_BAD_ORDER", requested_quantity=order.quantity)
    qty = max(0, int(order.quantity))
    if qty == 0:
        return FillResult("REJECTED_BAD_ORDER", requested_quantity=qty)
    if bar.suspended or bar.volume <= 0:
        return FillResult("REJECTED_SUSPENDED", requested_quantity=qty)
    if bar.single_price_auction:
        return FillResult("PENDING", requested_quantity=qty, note="single-price auction day")

    lower, upper = _bands(bar, ctx)
    limit = int(order.limit_price)
    if not (lower <= limit <= upper):
        return FillResult("PENDING", requested_quantity=qty, note="limit outside daily band")

    tick = config.tick_size(limit, ctx.market, bar.date, ctx.instrument)

    if order.side == "BUY":
        if bar.open <= limit:
            price = min(limit, config.apply_slippage(bar.open, "BUY", ctx.slippage_rate, tick, lower, upper))
        elif bar.low < limit:
            price = config.round_to_tick(limit, tick, "nearest")
        else:
            return FillResult("PENDING", requested_quantity=qty)
        if _lot_too_small(order, price, ctx):
            return FillResult("SKIPPED_LOT_TOO_SMALL", requested_quantity=qty)
        if price <= lower and _is_locked(bar, lower):
            return FillResult("REJECTED_LIMIT_DOWN", requested_quantity=qty)

        affordable = costs.max_buyable_quantity(cash, price, ctx.commission_rate)
        if affordable <= 0:
            return FillResult("REJECTED_NO_CASH", requested_quantity=qty)
        qty = min(qty, affordable)
        cost = costs.buy_cost(price * qty, ctx.commission_rate)
        fill = Fill(bar.date, "BUY", qty, price, cost.gross_amount, cost.commission, 0,
                    max(0, price - min(bar.open, limit)) * qty, -cost.total, order.reason)
        return FillResult("FILLED", fill, requested_quantity=order.quantity)

    if bar.open >= limit:
        price = max(limit, config.apply_slippage(bar.open, "SELL", ctx.slippage_rate, tick, lower, upper))
    elif bar.high > limit:
        price = config.round_to_tick(limit, tick, "nearest")
    else:
        return FillResult("PENDING", requested_quantity=qty)
    if price >= upper and _is_locked(bar, upper):
        return FillResult("REJECTED_LIMIT_UP", requested_quantity=qty)

    if position.quantity <= 0:
        return FillResult("REJECTED_NO_POSITION", requested_quantity=qty)
    qty = min(qty, position.quantity)
    cost = costs.sell_cost(bar.date, price * qty, ctx.market, ctx.instrument, ctx.commission_rate)
    fill = Fill(bar.date, "SELL", qty, price, cost.gross_amount, cost.commission, cost.tax,
                max(0, max(bar.open, limit) - price) * qty, cost.total, order.reason)
    return FillResult("FILLED", fill, requested_quantity=order.quantity)


def fill_at_close(
    order: Order,
    bar: Bar,
    cash: float,
    position: Position,
    ctx: ExecutionContext = ExecutionContext(),
) -> FillResult:
    """종가 체결 예외(§3.4). 원전이 종가 체결을 명시한 경우에만 쓴다."""
    qty = max(0, int(order.quantity))
    if qty == 0:
        return FillResult("REJECTED_BAD_ORDER", requested_quantity=qty)
    if bar.suspended or bar.volume <= 0:
        return FillResult("REJECTED_SUSPENDED", requested_quantity=qty)
    lower, upper = _bands(bar, ctx)
    base = bar.close
    tick = config.tick_size(base, ctx.market, bar.date, ctx.instrument)
    if order.side == "BUY" and (base >= upper or _is_locked(bar, upper)):
        return FillResult("REJECTED_LIMIT_UP", requested_quantity=qty)
    if order.side == "SELL" and (base <= lower or _is_locked(bar, lower)):
        return FillResult("REJECTED_LIMIT_DOWN", requested_quantity=qty)
    price = config.apply_slippage(base, order.side, ctx.slippage_rate, tick, lower, upper)
    if order.side == "BUY":
        affordable = costs.max_buyable_quantity(cash, price, ctx.commission_rate)
        if affordable <= 0:
            return FillResult("REJECTED_NO_CASH", requested_quantity=qty)
        qty = min(qty, affordable)
        cost = costs.buy_cost(price * qty, ctx.commission_rate)
        fill = Fill(bar.date, "BUY", qty, price, cost.gross_amount, cost.commission, 0,
                    max(0, price - base) * qty, -cost.total, order.reason)
        return FillResult("FILLED", fill, requested_quantity=order.quantity)
    if position.quantity <= 0:
        return FillResult("REJECTED_NO_POSITION", requested_quantity=qty)
    qty = min(qty, position.quantity)
    cost = costs.sell_cost(bar.date, price * qty, ctx.market, ctx.instrument, ctx.commission_rate)
    fill = Fill(bar.date, "SELL", qty, price, cost.gross_amount, cost.commission, cost.tax,
                max(0, base - price) * qty, cost.total, order.reason)
    return FillResult("FILLED", fill, requested_quantity=order.quantity)
