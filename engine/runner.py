"""일봉 백테스트 루프 (METHODOLOGY v1.0 §3, §2.2–2.3).

전략은 T일 종가 확정 후 `decide()`로 주문을 내고, 엔진은 T+1일 시가(또는 지정가
관통, MOC는 T+1 종가)에 체결한다. 미체결 지정가는 최대 5거래일 이월한다.
기업행위(분할·무상증자·감자)와 배당(권리 확정→지급일 현금)도 처리한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from typing import Protocol, Sequence

from . import config
from .corporate_actions import (
    CorporateAction,
    apply_share_action,
    default_payment_date,
    dividend_cash,
)
from .execution import (
    Bar,
    ExecutionContext,
    Fill,
    Order,
    Position,
    fill_at_close,
    fill_limit_touch,
    fill_market_open,
)

MAX_CARRY_DAYS = 5


@dataclass
class PendingOrder:
    order: Order
    days_pending: int = 0


@dataclass
class DayState:
    date: date
    cash: float
    position: Position
    equity: float
    close: float
    index: int


class Strategy(Protocol):
    def decide(self, state: DayState, history: Sequence[Bar]) -> list[Order]:
        """T일 종가 확정 후 다음 거래일 주문을 반환한다."""


@dataclass
class BacktestResult:
    daily: list[dict] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    missed: list[dict] = field(default_factory=list)
    expired: list[dict] = field(default_factory=list)
    cash_flows: list[dict] = field(default_factory=list)


def _resolve_quantity(order: Order, position: Position) -> Order:
    """체결 직전 수량 확정: 부분 매도(qty_pct)를 현재 보유 수량 기준으로 계산한다."""
    if order.qty_pct is None or order.side != "SELL":
        return order
    held = max(0, int(position.quantity))
    if held <= 0:
        return replace(order, quantity=0)
    if order.qty_pct >= 1.0:
        qty = held
    else:
        qty = int(held * order.qty_pct)
    return replace(order, quantity=qty)


class BacktestEngine:
    def __init__(
        self,
        bars: Sequence[Bar],
        cash: float,
        ctx: ExecutionContext | None = None,
        max_carry_days: int = MAX_CARRY_DAYS,
        corporate_actions: Sequence[CorporateAction] | None = None,
        dividend_tax_rate: float = config.DIVIDEND_TAX_RATE,
    ):
        if not bars:
            raise ValueError("bars is empty")
        self.bars = list(bars)
        self.initial_cash = float(cash)
        self.cash = float(cash)
        self.position = Position()
        self.ctx = ctx or ExecutionContext()
        self.max_carry_days = max_carry_days
        self.actions = list(corporate_actions or [])
        self.dividend_tax_rate = dividend_tax_rate
        self._scheduled_dividends: list[tuple[date, dict]] = []

    def _apply_actions(self, bar: Bar, result: BacktestResult) -> None:
        for action in self.actions:
            if action.date != bar.date:
                continue
            if action.type in {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"}:
                adj = apply_share_action(self.position.quantity, action, bar.open)
                if adj.applied and self.position.quantity:
                    self.position.quantity = adj.new_quantity
                    if self.position.average_price:
                        self.position.average_price /= action.ratio
                    self.cash += adj.cash_from_fraction
                    result.cash_flows.append(
                        {
                            "date": bar.date,
                            "type": "SPLIT_CASH",
                            "amount": adj.cash_from_fraction,
                            "tax_withheld": 0,
                            "note": f"{action.type} ratio={action.ratio}",
                        }
                    )
            elif action.type == "DIVIDEND":
                # 배당락일 직전 종가 보유분에 대한 권리. 지급일(없으면 +30영업일)에 세후 현금.
                qty = self.position.quantity
                if qty <= 0:
                    continue
                payment = action.payment_date or default_payment_date(bar.date)
                cash = dividend_cash(qty, action, self.dividend_tax_rate)
                self._scheduled_dividends.append((payment, cash))
            elif action.type == "DELISTING":
                if self.position.quantity:
                    self.cash += self.position.quantity * (bar.close * 0.10)
                    result.cash_flows.append(
                        {
                            "date": bar.date,
                            "type": "DELISTING_WRITE_OFF",
                            "amount": int(self.position.quantity * bar.close * 0.10),
                            "tax_withheld": 0,
                            "note": "잔량 -90% 상각 후 청산",
                        }
                    )
                    self.position = Position()

    def _pay_dividends(self, day: date, result: BacktestResult) -> None:
        remaining = []
        for payment_date, cash in self._scheduled_dividends:
            if payment_date <= day:
                self.cash += cash["net"]
                result.cash_flows.append(
                    {
                        "date": payment_date,
                        "type": "DIVIDEND",
                        "amount": cash["net"],
                        "tax_withheld": cash["tax"],
                        "note": "배당 지급(세후)",
                    }
                )
            else:
                remaining.append((payment_date, cash))
        self._scheduled_dividends = remaining

    def run(self, strategy: Strategy) -> BacktestResult:
        result = BacktestResult()
        pending: list[PendingOrder] = []
        history: list[Bar] = []

        for i, bar in enumerate(self.bars):
            self._apply_actions(bar, result)
            self._pay_dividends(bar.date, result)

            # §3.3 같은 봉 왕복 금지: 전략에 불리한 쪽(매수=불리한 가격)을 먼저 처리하고,
            # 매수가 체결된 봉에서는 매도(이익 실현)를 다음 봉으로 이연한다.
            ordered = sorted(pending, key=lambda p: 0 if p.order.side == "BUY" else 1)
            still_pending: list[PendingOrder] = []
            buy_filled = False
            for item in ordered:
                order = _resolve_quantity(item.order, self.position)
                if order.quantity <= 0:
                    result.missed.append({"date": bar.date, "reason": "SKIPPED_ZERO_QTY", "order": item.order})
                    continue
                if order.side == "SELL" and buy_filled:
                    still_pending.append(item)
                    continue
                if order.order_type == "LIMIT":
                    outcome = fill_limit_touch(order, bar, self.cash, self.position, self.ctx)
                elif order.order_type == "MOC":
                    outcome = fill_at_close(order, bar, self.cash, self.position, self.ctx)
                else:
                    outcome = fill_market_open(order, bar, self.cash, self.position, self.ctx)

                if outcome.status == "FILLED" and outcome.fill:
                    fill = outcome.fill
                    self.cash += fill.net_cash_flow
                    if fill.side == "BUY":
                        self.position.apply_buy(fill.quantity, fill.price)
                        buy_filled = True
                    else:
                        self.position.apply_sell(fill.quantity)
                    result.fills.append(fill)
                    hook = getattr(strategy, "on_fill", None)
                    if hook is not None:
                        hook(fill)
                elif outcome.status == "PENDING":
                    item.days_pending += 1
                    if item.order.validity == "GTC" and item.days_pending >= self.max_carry_days:
                        result.missed.append({"date": bar.date, "reason": "CARRY_EXPIRED", "order": item.order})
                    else:
                        still_pending.append(item)
                elif outcome.status == "SKIPPED_LOT_TOO_SMALL":
                    result.missed.append({"date": bar.date, "reason": outcome.status, "order": item.order})
                else:
                    result.missed.append({"date": bar.date, "reason": outcome.status, "order": item.order})
            # DAY 주문은 이 거래일에 체결되지 않으면 만료된다(전략이 다음날 재산정해 다시 낸다).
            remaining: list[PendingOrder] = []
            for item in still_pending:
                if item.order.validity == "DAY":
                    result.expired.append({"date": bar.date, "reason": "DAY_EXPIRED", "order": item.order})
                else:
                    remaining.append(item)
            pending = remaining

            equity = self.cash + self.position.quantity * bar.close
            state = DayState(
                date=bar.date,
                cash=self.cash,
                position=self.position,
                equity=equity,
                close=bar.close,
                index=i,
            )
            result.daily.append(
                {
                    "date": bar.date,
                    "cash": self.cash,
                    "market_value": self.position.quantity * bar.close,
                    "equity": equity,
                    "position_qty": self.position.quantity,
                    "close_price": bar.close,
                    "cash_weight": self.cash / equity if equity else 0.0,
                }
            )

            history.append(bar)
            for order in strategy.decide(state, history):
                if order.created_on is None:
                    order.created_on = bar.date
                pending.append(PendingOrder(order=order))

        return result
