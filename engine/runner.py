"""일봉 백테스트 루프 (METHODOLOGY v1.0 §3, §2.2–2.3).

전략은 T일 종가 확정 후 `decide()`로 주문을 내고, 엔진은 T+1일 시가(또는 지정가
관통, MOC는 T+1 종가)에 체결한다. 미체결 지정가는 최대 5거래일 이월한다.
기업행위(분할·무상증자·감자)와 배당(권리 확정→지급일 현금)도 처리한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
    cash_flows: list[dict] = field(default_factory=list)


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

            # 같은 봉에서 매수·매도 지정가가 동시에 대기하면 매도만 체결하고 매수는 이연한다(§3.3).
            has_sell_limit = any(
                p.order.side == "SELL" and p.order.order_type == "LIMIT" for p in pending
            )

            still_pending: list[PendingOrder] = []
            for item in pending:
                if item.order.order_type == "LIMIT":
                    if item.order.side == "BUY" and has_sell_limit:
                        still_pending.append(item)
                        continue
                    outcome = fill_limit_touch(item.order, bar, self.cash, self.position, self.ctx)
                elif item.order.order_type == "MOC":
                    outcome = fill_at_close(item.order, bar, self.cash, self.position, self.ctx)
                else:
                    outcome = fill_market_open(item.order, bar, self.cash, self.position, self.ctx)

                if outcome.status == "FILLED" and outcome.fill:
                    fill = outcome.fill
                    self.cash += fill.net_cash_flow
                    if fill.side == "BUY":
                        self.position.apply_buy(fill.quantity, fill.price)
                    else:
                        self.position.apply_sell(fill.quantity)
                    result.fills.append(fill)
                elif outcome.status == "PENDING":
                    item.days_pending += 1
                    if item.days_pending >= self.max_carry_days:
                        result.missed.append({"date": bar.date, "reason": "CARRY_EXPIRED", "order": item.order})
                    else:
                        still_pending.append(item)
                elif outcome.status == "SKIPPED_LOT_TOO_SMALL":
                    result.missed.append({"date": bar.date, "reason": outcome.status, "order": item.order})
                else:
                    result.missed.append({"date": bar.date, "reason": outcome.status, "order": item.order})
            pending = still_pending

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
