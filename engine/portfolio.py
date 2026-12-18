"""포트폴리오(다종목·공용 현금풀) 백테스트 엔진 (METHODOLOGY v1.0 §3, §2.2–2.3).

1호(EXP-2026-001)의 `engine/runner.py`는 종목 하나에 시드 하나를 붙이는 단일 종목 엔진이다.
이 모듈은 같은 체결·비용·기업행위 규칙을 **여러 종목이 하나의 계좌를 나눠 쓰는 구조**로 확장한다.

두 가지 운용 모드를 지원한다.

- `cash_pool` (공용 현금풀): 계좌 전체가 하나의 현금통. 한 종목의 익절로 회수된 현금이
  다른 종목의 추가 매수·신규 진입에 그대로 쓰인다.
- `segmented` (종목별 칸막이): 종목마다 정해진 현금 지갑을 따로 준다. 1호와 같은 구조이며,
  대조군(공용풀의 효과만 분리 측정)으로만 쓴다.

체결 규칙은 1호 엔진과 동일한 `engine.execution` 함수를 그대로 재사용한다.
- 시장가(MOO)는 다음 거래일 시가, 지정가(LIMIT)는 보수적 관통, 종가(MOC)는 예외적으로.
- 같은 봉에서 매수와 매도가 동시에 충족되면 매수(불리한 쪽)를 먼저 체결하고 매도는 다음 봉으로 이연.
- DAY 주문은 체결되지 않으면 그날 만료, GTC는 최대 5거래일 이월.

현금이 모자랄 때의 처리 순서(사전 규칙, spec 5장):
  ① 매도(현금 회수) → ② 추가 매수(ADD) → ③ 신규 진입(ENTRY) → 그다음 종목코드 오름차순.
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
    fill_stop_range,
)

MAX_CARRY_DAYS = 5
BUY_PRIORITY = {"ADD": 1, "ENTRY": 2}


@dataclass
class TickerOrder:
    """종목이 붙은 주문. 엔진은 이 단위로 주문을 받는다."""

    ticker: str
    order: Order


@dataclass
class PortfolioDayState:
    date: date
    index: int
    cash: float
    equity: float
    positions: dict[str, Position]
    closes: dict[str, float]
    wallets: dict[str, float]
    open_positions: int
    ranges: dict[str, float] = field(default_factory=dict)


class PortfolioStrategy(Protocol):
    def decide(self, state: PortfolioDayState) -> Sequence[TickerOrder]:
        """T일 종가 확정 후 다음 거래일 주문을 반환한다."""


@dataclass
class _Pending:
    ticker: str
    order: Order
    days_pending: int = 0


@dataclass
class PortfolioResult:
    daily: list[dict] = field(default_factory=list)
    daily_by_asset: list[dict] = field(default_factory=list)
    fills: list[dict] = field(default_factory=list)
    missed: list[dict] = field(default_factory=list)
    expired: list[dict] = field(default_factory=list)
    cash_flows: list[dict] = field(default_factory=list)
    liquidity_notes: list[dict] = field(default_factory=list)
    suspended_carry: int = 0


def _resolve_quantity(order: Order, position: Position) -> Order:
    """부분 매도(qty_pct)를 체결 직전 보유 수량 기준으로 확정한다."""
    if order.qty_pct is None or order.side != "SELL":
        return order
    held = max(0, int(position.quantity))
    if held <= 0:
        return Order(**{**order.__dict__, "quantity": 0})
    qty = held if order.qty_pct >= 1.0 else int(held * order.qty_pct)
    return Order(**{**order.__dict__, "quantity": qty})


def _priority(item: _Pending) -> tuple[int, int, str]:
    order = item.order
    if order.side == "SELL":
        return (0, 0, item.ticker)
    return (1, BUY_PRIORITY.get(order.reason.split("_")[0], 3), item.ticker)


class PortfolioEngine:
    def __init__(
        self,
        bars: dict[str, Sequence[Bar]],
        calendar: Sequence[date],
        cash: float,
        ctx: dict[str, ExecutionContext] | None = None,
        mode: str = "cash_pool",
        wallets: dict[str, float] | None = None,
        corporate_actions: Sequence[CorporateAction] | None = None,
        dividend_tax_rate: float = config.DIVIDEND_TAX_RATE,
        max_carry_days: int = MAX_CARRY_DAYS,
        liquidity_caps: dict[str, dict[date, int]] | None = None,
        slippage_schedule: dict[str, dict[date, float]] | None = None,
    ):
        if not bars:
            raise ValueError("bars is empty")
        if not calendar:
            raise ValueError("calendar is empty")
        if mode not in {"cash_pool", "segmented"}:
            raise ValueError(f"unknown mode: {mode}")
        self.calendar = list(calendar)
        self.bars = {t: list(b) for t, b in bars.items()}
        self.index = {t: {b.date: b for b in self.bars[t]} for t in self.bars}
        self.prev_close: dict[str, float] = {}
        self.last_bar: dict[str, Bar] = {}
        self.mode = mode
        self.initial_cash = float(cash)
        self.cash = float(cash)
        self.wallets = dict(wallets or {t: 0.0 for t in self.bars}) if mode == "segmented" else {}
        if mode == "segmented":
            self.initial_cash = float(sum(self.wallets.values()))
        self.ctx = ctx or {}
        self._default_ctx = ExecutionContext()
        self.actions: dict[str, list[CorporateAction]] = {t: [] for t in self.bars}
        for action in corporate_actions or []:
            self.actions.setdefault(action.ticker, []).append(action)
        for ticker in self.actions:
            self.actions[ticker].sort(key=lambda a: a.date)
        self.dividend_tax_rate = dividend_tax_rate
        self.max_carry_days = max_carry_days
        self.liquidity_caps = liquidity_caps or {}
        # 날짜별 슬리피지(예: EXP-2026-006 IBS 되돌림의 직전 20거래일 중위 거래대금 등급).
        # None이면 기존처럼 종목별 고정 ctx.slippage_rate를 쓴다(기존 실험 불변).
        self.slippage_schedule = slippage_schedule or {}
        self.positions: dict[str, Position] = {t: Position() for t in self.bars}
        self._scheduled_dividends: list[tuple[date, str, dict]] = []

    # ------------------------------------------------------------------ helpers
    def context_for(self, ticker: str, day: date | None = None) -> ExecutionContext:
        ctx = self.ctx.get(ticker, self._default_ctx)
        if day is not None:
            rate = self.slippage_schedule.get(ticker, {}).get(day)
            if rate is not None and rate != ctx.slippage_rate:
                ctx = ExecutionContext(
                    market=ctx.market, instrument=ctx.instrument, slippage_rate=rate,
                    commission_rate=ctx.commission_rate, min_lot_value=ctx.min_lot_value,
                )
        return ctx

    def _wallet(self, ticker: str) -> float:
        return self.cash if self.mode == "cash_pool" else self.wallets.get(ticker, 0.0)

    def _credit(self, ticker: str, amount: float) -> None:
        if self.mode == "cash_pool":
            self.cash += amount
        else:
            self.wallets[ticker] = self.wallets.get(ticker, 0.0) + amount

    def _debit(self, ticker: str, amount: float) -> None:
        self._credit(ticker, -amount)

    def _bar(self, ticker: str, day: date) -> Bar | None:
        bar = self.index[ticker].get(day)
        if bar is not None:
            self.prev_close[ticker] = bar.close
            return bar
        last = self.prev_close.get(ticker)
        if last is None:
            return None
        return Bar(day, last, last, last, last, 0.0, prev_close=last, suspended=True)

    def _stop_prev_bar(self, ticker: str, bar: Bar) -> Bar | None:
        """스톱 트리거 계산용 직전 봉. 체결 당일이 권리락일이면 직전 봉 고저를 그 비율로 조정한다.

        액면분할·무상증자 등으로 가격 단위가 바뀌는 날, 조정 없이 전일 변동폭을 쓰면
        목표가가 실제 가격대에서 수십 배 어긋난다(예: 5:1 분할 전일 변동폭 40,000원을
        분할 후 시가 25,000원에 더하면 목표가 45,000원). 방법론 §2.2에 따라 지표는
        수정주가 기준으로 계산한다.
        """
        prev = self.last_bar.get(ticker)
        if prev is None:
            return None
        for action in self.actions.get(ticker, []):
            if action.date != bar.date:
                continue
            if action.type in {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"} \
                    and action.ratio and action.ratio > 0:
                r = action.ratio
                return Bar(prev.date, prev.open / r, prev.high / r, prev.low / r, prev.close / r,
                           prev.volume, prev_close=(prev.prev_close / r if prev.prev_close else None),
                           suspended=prev.suspended)
        return prev

    def _apply_actions(self, ticker: str, bar: Bar, result: PortfolioResult) -> None:
        for action in self.actions.get(ticker, []):
            if action.date != bar.date:
                continue
            position = self.positions[ticker]
            if action.type in {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"}:
                adj = apply_share_action(position.quantity, action, bar.open)
                if adj.applied and position.quantity:
                    position.quantity = adj.new_quantity
                    if position.average_price:
                        position.average_price /= action.ratio
                    if adj.cash_from_fraction:
                        self._credit(ticker, adj.cash_from_fraction)
                        result.cash_flows.append(
                            {
                                "date": bar.date,
                                "ticker": ticker,
                                "type": "SPLIT_CASH",
                                "amount": adj.cash_from_fraction,
                                "tax_withheld": 0,
                                "note": f"{action.type} ratio={action.ratio}",
                            }
                        )
            elif action.type == "DIVIDEND":
                qty = position.quantity
                if qty <= 0:
                    continue
                payment = action.payment_date or default_payment_date(bar.date)
                cash = dividend_cash(qty, action, self.dividend_tax_rate)
                if cash["net"] > 0:
                    self._scheduled_dividends.append((payment, ticker, cash))
            elif action.type == "DELISTING":
                if position.quantity:
                    # cash_per_share > 0이면 그 가격으로 현금 청산(합병·지주전환 등 가치 이전),
                    # 0이면 방법론 §2.5의 -90% 상각(잔량 10% 회수)을 적용한다.
                    per_share = action.cash_per_share if action.cash_per_share > 0 else bar.close * 0.10
                    proceeds = int(position.quantity * per_share)
                    self._credit(ticker, proceeds)
                    result.cash_flows.append(
                        {
                            "date": bar.date,
                            "ticker": ticker,
                            "type": "DELISTING_WRITE_OFF" if per_share < bar.close * 0.5 else "DELISTING_CASH_OUT",
                            "amount": proceeds,
                            "tax_withheld": 0,
                            "note": "합병·지주전환 청산" if per_share >= bar.close * 0.5 else "잔량 -90% 상각 후 청산",
                        }
                    )
                    self.positions[ticker] = Position()

    def _pay_dividends(self, day: date, result: PortfolioResult) -> None:
        remaining = []
        for payment_date, ticker, cash in self._scheduled_dividends:
            if payment_date <= day:
                self._credit(ticker, cash["net"])
                result.cash_flows.append(
                    {
                        "date": payment_date,
                        "ticker": ticker,
                        "type": "DIVIDEND",
                        "amount": cash["net"],
                        "tax_withheld": cash["tax"],
                        "note": "배당 지급(세후)",
                    }
                )
            else:
                remaining.append((payment_date, ticker, cash))
        self._scheduled_dividends = remaining

    def _cap_quantity(self, ticker: str, order: Order, day: date, result: PortfolioResult,
                      price: float | None = None) -> Order:
        """§3.5 유동성 한도(직전 20거래일 중위 거래량 1%).

        수량 주문은 수량을, 예산 주문은 예산을 한도에 맞춰 줄인다(부분 체결로 기록).
        """
        cap = self.liquidity_caps.get(ticker, {}).get(day)
        if cap is None:
            return order
        if order.budget is not None:
            if price and order.budget > cap * price:
                result.liquidity_notes.append(
                    {"date": day, "ticker": ticker, "reason": "LIQUIDITY_BUDGET_CAPPED",
                     "budget": order.budget, "capped_budget": cap * price}
                )
                return Order(**{**order.__dict__, "budget": cap * price})
            return order
        if order.quantity <= cap:
            return order
        result.liquidity_notes.append(
            {"date": day, "ticker": ticker, "reason": "LIQUIDITY_CAPPED",
             "requested": order.quantity, "capped": cap}
        )
        return Order(**{**order.__dict__, "quantity": max(0, cap)})

    # ---------------------------------------------------------------------- run
    def run(self, strategy: PortfolioStrategy) -> PortfolioResult:
        result = PortfolioResult()
        pending: list[_Pending] = []

        for i, day in enumerate(self.calendar):
            bars = {t: self._bar(t, day) for t in self.bars}
            for ticker, bar in bars.items():
                if bar is not None:
                    self._apply_actions(ticker, bar, result)
            self._pay_dividends(day, result)

            ordered = sorted(pending, key=_priority)
            still: list[_Pending] = []
            buy_filled: set[str] = set()
            for item in ordered:
                bar = bars.get(item.ticker)
                position = self.positions[item.ticker]
                if bar is None:
                    still.append(item)
                    continue
                if bar.suspended:
                    # 거래정지: 체결 불가, 이월(DAY 만료도 유예). 이월 일수는 세지 않는다.
                    result.suspended_carry += 1
                    still.append(item)
                    continue
                order = self._cap_quantity(item.ticker, _resolve_quantity(item.order, position), day, result,
                                           price=bar.open)
                if order.quantity <= 0:
                    result.missed.append(
                        {"date": day, "ticker": item.ticker, "reason": "SKIPPED_ZERO_QTY", "order": item.order}
                    )
                    continue
                if order.side == "SELL" and item.ticker in buy_filled:
                    still.append(item)
                    continue
                ctx = self.context_for(item.ticker, day)
                available = self._wallet(item.ticker)
                if order.order_type == "LIMIT":
                    outcome = fill_limit_touch(order, bar, available, position, ctx)
                elif order.order_type == "MOC":
                    outcome = fill_at_close(order, bar, available, position, ctx)
                elif order.order_type == "STOP":
                    outcome = fill_stop_range(order, bar, self._stop_prev_bar(item.ticker, bar),
                                              available, position, ctx)
                else:
                    outcome = fill_market_open(order, bar, available, position, ctx)

                if outcome.status == "FILLED" and outcome.fill:
                    fill = outcome.fill
                    self._credit(item.ticker, fill.net_cash_flow)
                    if fill.side == "BUY":
                        position.apply_buy(fill.quantity, fill.price)
                        buy_filled.add(item.ticker)
                    else:
                        position.apply_sell(fill.quantity)
                    result.fills.append(                        {
                            "date": fill.date,
                            "ticker": item.ticker,
                            "side": fill.side,
                            "quantity": fill.quantity,
                            "price": fill.price,
                            "gross_amount": fill.gross_amount,
                            "commission": fill.commission,
                            "tax": fill.tax,
                            "slippage_cost": fill.slippage_cost,
                            "net_cash_flow": fill.net_cash_flow,
                            "reason": fill.reason,
                            "signal_date": item.order.created_on,
                            "order_type": item.order.order_type,
                            "order_price": item.order.limit_price or "",
                        }
                    )
                    buy_record = result.fills[-1] if fill.side == "BUY" else None
                    if fill.side == "BUY" and order.exit_at_close and position.quantity > 0:
                        # 원전형(당일 종가 청산): 매수 체결 직후 같은 봉 종가에 전량 매도한다.
                        exit_order = Order("SELL", position.quantity, "MOC", reason="EXIT_CLOSE",
                                           validity="DAY")
                        ex = fill_at_close(exit_order, bar, self._wallet(item.ticker), position, ctx)
                        if ex.status == "FILLED" and ex.fill:
                            self._credit(item.ticker, ex.fill.net_cash_flow)
                            position.apply_sell(ex.fill.quantity)
                            result.fills.append(
                                {
                                    "date": ex.fill.date,
                                    "ticker": item.ticker,
                                    "side": "SELL",
                                    "quantity": ex.fill.quantity,
                                    "price": ex.fill.price,
                                    "gross_amount": ex.fill.gross_amount,
                                    "commission": ex.fill.commission,
                                    "tax": ex.fill.tax,
                                    "slippage_cost": ex.fill.slippage_cost,
                                    "net_cash_flow": ex.fill.net_cash_flow,
                                    "reason": ex.fill.reason,
                                    "signal_date": item.order.created_on,
                                    "order_type": "MOC",
                                    "order_price": "",
                                }
                            )
                    hook = getattr(strategy, "on_fill", None)
                    if hook is not None:
                        hook(buy_record if buy_record is not None else result.fills[-1])
                elif outcome.status == "PENDING":
                    item.days_pending += 1
                    if item.order.validity == "GTC" and item.days_pending >= self.max_carry_days:
                        result.missed.append(
                            {
                                "date": day,
                                "ticker": item.ticker,
                                "reason": "CARRY_EXPIRED",
                                "order": item.order,
                            }
                        )
                    else:
                        still.append(item)
                else:
                    result.missed.append(
                        {"date": day, "ticker": item.ticker, "reason": outcome.status, "order": item.order}
                    )

            remaining: list[_Pending] = []
            for item in still:
                if item.order.validity == "DAY":
                    result.expired.append(
                        {"date": day, "ticker": item.ticker, "reason": "DAY_EXPIRED", "order": item.order}
                    )
                else:
                    remaining.append(item)
            pending = remaining

            closes = {t: (bars[t].close if bars[t] is not None else self.prev_close.get(t, 0.0)) for t in self.bars}
            market_value = sum(self.positions[t].quantity * closes[t] for t in self.bars)
            cash_total = self.cash if self.mode == "cash_pool" else sum(self.wallets.values())
            equity = cash_total + market_value
            open_positions = sum(1 for t in self.bars if self.positions[t].quantity > 0)
            result.daily.append(
                {
                    "date": day,
                    "cash": cash_total,
                    "market_value": market_value,
                    "equity": equity,
                    "position_qty": sum(self.positions[t].quantity for t in self.bars),
                    "cash_weight": cash_total / equity if equity else 0.0,
                    "open_positions": open_positions,
                }
            )
            for ticker in self.bars:
                position = self.positions[ticker]
                value = position.quantity * closes[ticker]
                result.daily_by_asset.append(
                    {
                        "date": day,
                        "ticker": ticker,
                        "quantity": position.quantity,
                        "close": closes[ticker],
                        "average_price": position.average_price,
                        "market_value": value,
                        "weight": value / equity if equity else 0.0,
                    }
                )

            state = PortfolioDayState(
                date=day,
                index=i,
                cash=cash_total,
                equity=equity,
                positions=self.positions,
                closes=closes,
                wallets=dict(self.wallets),
                open_positions=open_positions,
                ranges={t: (bars[t].high - bars[t].low) if bars[t] is not None else 0.0
                        for t in self.bars},
            )
            for item in strategy.decide(state):
                order = item.order
                if order.created_on is None:
                    order.created_on = day
                pending.append(_Pending(ticker=item.ticker, order=order))

            for ticker, bar in bars.items():
                if bar is not None:
                    self.last_bar[ticker] = bar

        return result
