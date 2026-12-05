"""EXP-2026-003 래리 윌리엄스 변동성 돌파 — 공용 현금풀·30종목 구현.

원전 규칙
---------
전일 변동폭 ``R = High_{t-1} - Low_{t-1}``, 당일 매수 목표가 ``Target_t = Open_t + K × R``
(K=0.5 원형). 목표가를 돌파하면 매수하고 청산한다.

구현 규칙(3호 spec 4장)
------------------------
- 신호는 T일 종가 확정 후 T+1일용 매수 스톱 주문으로 낸다. 주문 가격은 T+1 시가가
  확정된 뒤 ``Open + K × R_T``로 계산되므로 룩어헤드가 없다(엔진의 ``fill_stop_range``).
- 청산은 기본(next_open)이 진입일 다음 거래일 시가 전량(MOO). 원전형(same_close)은
  매수 체결 직후 같은 봉 종가에 전량 매도한다(엔진 ``exit_at_close``).
- 종목당 예산 = 신호일 총자산 × 1/N(슬롯). 동시 보유 상한 N.
- 같은 날 여러 종목이 신호를 내면 각각 슬롯 예산으로 주문하고, 현금이 모자라면 엔진의
  우선순위(매도 → 매수, 동순위 종목코드 오름차순)와 부분 체결로 해소한다.
- 변동폭이 0인 날(직전 봉 거래정지)은 신호를 내지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from engine.execution import Order
from engine.portfolio import PortfolioDayState, TickerOrder


@dataclass
class BreakoutConfig:
    seed: float = 100_000_000.0
    n_slots: int = 30
    k: float = 0.5
    max_positions: int = 30
    exit_mode: str = "next_open"  # next_open | same_close
    allocation: str = "equal_split"  # equal_split | slot
    markets: dict[str, str] = field(default_factory=dict)


@dataclass
class TickerState:
    entries: int = 0
    exits: int = 0
    last_entry_day: date | None = None


class WilliamsBreakout:
    """변동성 돌파 다종목 전략. 하루 1회, 종목별 최대 1포지션."""

    def __init__(self, cfg: BreakoutConfig, tickers: list[str], signal_start: date):
        self.cfg = cfg
        self.tickers = list(tickers)
        self.signal_start = signal_start
        self.state = {t: TickerState() for t in self.tickers}
        self.order_log: list[dict] = []
        self.entry_attempts = 0
        self.entry_skipped_slot = 0
        self.entry_skipped_maxpos = 0
        self.entry_skipped_range = 0
        self.signals_issued_by_day: dict[date, int] = {}

    # ------------------------------------------------------------------ hooks
    def on_fill(self, fill: dict) -> None:
        st = self.state[fill["ticker"]]
        if fill["side"] == "BUY":
            st.entries += 1
            st.last_entry_day = fill["date"]
        else:
            st.exits += 1

    # ----------------------------------------------------------------- decide
    def decide(self, state: PortfolioDayState) -> list[TickerOrder]:
        cfg = self.cfg
        orders: list[TickerOrder] = []

        # 1) 보유분 청산: next_open이면 다음 거래일 시가에 전량 매도 주문을 낸다.
        for ticker in self.tickers:
            position = state.positions[ticker]
            if position.quantity <= 0:
                continue
            if cfg.exit_mode == "next_open":
                orders.append(TickerOrder(ticker, self._issue(ticker, state.date, "EXIT_OPEN", Order(
                    "SELL", 10**9, "MOO", reason="EXIT_OPEN", validity="DAY", qty_pct=1.0,
                ))))

        # 2) 신규 진입 후보: 미보유 + 직전 봉 변동폭 > 0
        candidates: list[str] = []
        for ticker in self.tickers:
            if state.positions[ticker].quantity > 0:
                continue
            if state.ranges.get(ticker, 0.0) <= 0:
                self.entry_skipped_range += 1
                continue
            candidates.append(ticker)

        if not candidates:
            return orders
        if state.open_positions >= cfg.max_positions:
            self.entry_skipped_maxpos += len(candidates)
            return orders

        slot = state.equity / cfg.n_slots
        if cfg.allocation == "equal_split":
            # 당일 신호 종목 수로 가용현금을 균등 분할(슬롯 상한). 주문 전 현금 점검이 아니라
            # 사전 선언된 배분 규칙이며, 체결은 엔진이 현금 한도 안에서 처리한다.
            per = min(slot, state.cash / max(1, len(candidates)) * 0.995)
        else:
            per = slot
        price_floor = state.closes
        for ticker in candidates:
            price = price_floor.get(ticker, 0.0)
            if price <= 0:
                continue
            if per < price * 1.05:
                self.entry_skipped_slot += 1
                continue
            self.entry_attempts += 1
            orders.append(TickerOrder(ticker, self._issue(ticker, state.date, "ENTRY_BO", Order(
                "BUY", 10**9, "STOP", reason="ENTRY_BO", validity="DAY",
                budget=per, min_lot_value=per, range_factor=cfg.k,
                exit_at_close=(cfg.exit_mode == "same_close"),
            ))))
        self.signals_issued_by_day[state.date] = len(candidates)
        return orders

    # --------------------------------------------------------------- internal
    def _issue(self, ticker: str, day: date, tag: str, order: Order) -> Order:
        order.created_on = day
        self.order_log.append(
            {
                "signal_date": day,
                "ticker": ticker,
                "tag": tag,
                "side": order.side,
                "type": order.order_type,
                "budget": order.budget,
                "qty_pct": order.qty_pct,
            }
        )
        return order


class BuyAndHoldPortfolio:
    """동일 종목 균등 B&H: 첫 거래일 시가 매수, 마지막 거래일 종가 청산(2호와 동일)."""

    def __init__(self, tickers: list[str], seed: float, last_signal_date: date):
        self.tickers = list(tickers)
        self.slot = seed / len(tickers)
        self.last_signal_date = last_signal_date
        self.entered = False
        self.exited = False

    def decide(self, state: PortfolioDayState) -> list[TickerOrder]:
        orders: list[TickerOrder] = []
        if not self.entered and state.index == 0:
            self.entered = True
            for ticker in self.tickers:
                orders.append(TickerOrder(ticker, Order(
                    "BUY", 10**9, "MOO", budget=self.slot, reason="BH_ENTRY", validity="DAY",
                    min_lot_value=self.slot,
                )))
        elif self.entered and not self.exited and state.date >= self.last_signal_date:
            self.exited = True
            for ticker in self.tickers:
                if state.positions[ticker].quantity > 0:
                    orders.append(TickerOrder(ticker, Order(
                        "SELL", 10**9, "MOC", reason="BH_EXIT", validity="DAY", qty_pct=1.0,
                    )))
        return orders
