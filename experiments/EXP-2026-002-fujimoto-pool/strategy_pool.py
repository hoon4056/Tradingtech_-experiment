"""EXP-2026-002 후지모토 분할매매 — 공용 현금풀(포트폴리오) 구현.

1호(EXP-2026-001)의 종목별 래더를 **계좌 하나·현금풀 하나**로 옮긴다.
원전 규칙(藤本茂 SNS 캡처)은 1호 spec 1장과 동일하고, 1호에서 확정한 해석
(기준가=보유 평균단가, 매도 비중=매도 시점 잔여 수량 기준)도 그대로 승계한다.
바뀐 것은 **자금 구조**뿐이다(2호 spec 3~5장).

- 슬롯(slot) = 진입 신호일의 계좌 총자산 × 1/N (N=30). 진입 65%, 추매 10%·25%.
- 한 종목의 익절로 회수된 현금은 풀로 돌아가 다른 종목의 추매·재진입에 쓰인다.
- 재진입: 전량 청산 후 5거래일 쿨다운(1호 변형 EXP-2026-001R과 동일 파라미터).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from engine import config
from engine.execution import Order
from engine.portfolio import PortfolioDayState, TickerOrder


def floor_tick(price: float, market: str, day: date) -> int:
    tick = config.tick_size(price, market, day, "STOCK")
    return config.round_to_tick(price, tick, "down")


def ceil_tick(price: float, market: str, day: date) -> int:
    tick = config.tick_size(price, market, day, "STOCK")
    return config.round_to_tick(price, tick, "up")


@dataclass
class PoolConfig:
    seed: float = 100_000_000.0
    n_slots: int = 30
    entry_pct: float = 0.65
    add_levels: tuple[tuple[float, float], ...] = ((-0.15, 0.10), (-0.25, 0.25))
    take_levels: tuple[tuple[float, float], ...] = (
        (0.25, 0.10), (0.35, 0.20), (0.45, 0.30), (0.60, 0.40), (1.00, 1.00)
    )
    reentry: bool = True
    cooldown_bars: int = 5
    max_positions: int = 30
    slot_source: str = "equity"  # equity: 진입 시점 총자산의 1/N, fixed: 시드의 1/N
    markets: dict[str, str] = field(default_factory=dict)


@dataclass
class TickerState:
    cycle_open: bool = False
    entry_signal_day: date | None = None
    entry_day: date | None = None
    slot: float = 0.0
    pending_slot: float = 0.0
    used_add: set[str] = field(default_factory=set)
    used_take: set[str] = field(default_factory=set)
    cooldown_until: int = -1
    last_entry_issued_index: int = -2
    entries: int = 0
    last_sell_day: date | None = None
    cycles: list[dict] = field(default_factory=list)
    buy_amount: float = 0.0
    sell_amount: float = 0.0


class FujimotoPool:
    def __init__(self, cfg: PoolConfig, tickers: list[str], entry_signal_date: date):
        self.cfg = cfg
        self.tickers = list(tickers)
        self.entry_signal_date = entry_signal_date
        self.state = {t: TickerState() for t in self.tickers}
        self.order_log: list[dict] = []
        self.same_bar_dual_days = 0
        self.decide_days = 0
        self.entry_attempts = 0
        self.entry_skipped_cash = 0
        self.add_skipped_lot = 0
        self.add_skipped_cash = 0
        self.entry_skipped_lot = 0

    # ------------------------------------------------------------------ hooks
    def on_fill(self, fill: dict) -> None:
        st = self.state[fill["ticker"]]
        tag = fill["reason"]
        if tag == "ENTRY_1":
            if not st.cycle_open:
                st.cycle_open = True
                st.entry_day = fill["date"]
                st.slot = st.pending_slot
                st.used_add = set()
                st.used_take = set()
                st.entries += 1
                st.buy_amount = 0.0
                st.sell_amount = 0.0
            st.buy_amount += -fill["net_cash_flow"]
        elif tag.startswith("ADD"):
            st.used_add.add(tag)
            st.buy_amount += -fill["net_cash_flow"]
        elif tag.startswith("TP"):
            st.used_take.add(tag)
            st.sell_amount += fill["net_cash_flow"]
        if fill["side"] == "SELL":
            st.last_sell_day = fill["date"]

    # ----------------------------------------------------------------- decide
    def decide(self, state: PortfolioDayState) -> list[TickerOrder]:
        cfg = self.cfg
        self.decide_days += 1
        orders: list[TickerOrder] = []

        for ticker in self.tickers:
            st = self.state[ticker]
            position = state.positions[ticker]
            qty = position.quantity
            market = cfg.markets.get(ticker, "KOSPI")

            # 1) 전량 청산 감지 → 사이클 종료, 쿨다운 시작
            if st.cycle_open and qty == 0:
                st.cycles.append(
                    {
                        "entry_signal_day": st.entry_signal_day,
                        "entry_day": st.entry_day,
                        "exit_day": st.last_sell_day,
                        "slot": st.slot,
                        "buy_amount": st.buy_amount,
                        "sell_amount": st.sell_amount,
                    }
                )
                st.cycle_open = False
                st.cooldown_until = state.index + cfg.cooldown_bars
                if not cfg.reentry:
                    st.last_entry_issued_index = 10**9

            # 2) 신규 진입(최초 1회 + 재진입)
            if not st.cycle_open and qty == 0 and state.date >= self.entry_signal_date:
                if state.index >= st.cooldown_until and state.open_positions < cfg.max_positions:
                    if st.last_entry_issued_index != state.index:
                        slot = (state.equity if cfg.slot_source == "equity" else cfg.seed) / cfg.n_slots
                        budget = slot * cfg.entry_pct
                        price = state.closes.get(ticker, 0.0)
                        avail = self._available(state, ticker)
                        if price > 0 and budget < price * 1.05:
                            # 고가주: 1주도 못 사는 예산이면 주문을 내지 않는다(§3.7, 사이클 내 재검토)
                            self.entry_skipped_lot += 1
                            continue
                        if avail < budget * 1.01:
                            self.entry_skipped_cash += 1
                            continue
                        st.pending_slot = slot
                        st.entry_signal_day = state.date
                        st.last_entry_issued_index = state.index
                        self.entry_attempts += 1
                        orders.append(
                            TickerOrder(ticker, self._issue(ticker, state.date, "ENTRY_1", Order(
                                "BUY", 10**9, "MOO", budget=budget, reason="ENTRY_1",
                                validity="DAY", min_lot_value=budget,
                            )))
                        )

            # 3) 보유 중: 추매·분할 익절
            if st.cycle_open and qty > 0:
                avg = position.average_price
                for thr, pct in cfg.add_levels:
                    tag = f"ADD_{int(abs(thr) * 100)}"
                    if tag in st.used_add:
                        continue
                    limit = floor_tick(avg * (1 + thr), market, state.date)
                    if limit <= 0:
                        continue
                    budget = st.slot * pct
                    if budget < limit * 1.05:
                        self.add_skipped_lot += 1
                        continue
                    # 추매는 조건주문이므로 현금이 없어도 발행한다(체결 시 우선순위·부분 체결로 해소).
                    orders.append(
                        TickerOrder(ticker, self._issue(ticker, state.date, tag, Order(
                            "BUY", 10**9, "LIMIT", limit_price=limit, reason=tag,
                            validity="DAY", budget=budget, min_lot_value=budget,
                        )))
                    )
                for thr, pct in cfg.take_levels:
                    tag = f"TP_{int(round(thr * 100))}"
                    if tag in st.used_take:
                        continue
                    if pct < 1.0 and int(qty * pct) <= 0:
                        continue
                    limit = ceil_tick(avg * (1 + thr), market, state.date)
                    orders.append(
                        TickerOrder(ticker, self._issue(ticker, state.date, tag, Order(
                            "SELL", 1, "LIMIT", limit_price=limit, reason=tag,
                            validity="DAY", qty_pct=pct,
                        )))
                    )
        return orders

    # --------------------------------------------------------------- internal
    def _available(self, state: PortfolioDayState, ticker: str) -> float:
        return state.wallets.get(ticker, state.cash) if state.wallets else state.cash

    def _issue(self, ticker: str, day: date, tag: str, order: Order) -> Order:
        order.created_on = day
        self.order_log.append(
            {
                "signal_date": day,
                "ticker": ticker,
                "tag": tag,
                "side": order.side,
                "type": order.order_type,
                "limit_price": order.limit_price,
                "qty_pct": order.qty_pct,
                "budget": order.budget,
            }
        )
        return order


class BuyAndHoldPortfolio:
    """동일 종목 균등 보유 벤치마크: 첫 거래일 시가에 슬롯 100% 매수, 마지막 종가 청산."""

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
                orders.append(
                    TickerOrder(ticker, Order(
                        "BUY", 10**9, "MOO", budget=self.slot, reason="BH_ENTRY", validity="DAY",
                        min_lot_value=self.slot,
                    ))
                )
        elif self.entered and not self.exited and state.date >= self.last_signal_date:
            self.exited = True
            for ticker in self.tickers:
                if state.positions[ticker].quantity > 0:
                    orders.append(
                        TickerOrder(ticker, Order(
                            "SELL", 10**9, "MOC", reason="BH_EXIT", validity="DAY", qty_pct=1.0,
                        ))
                    )
        return orders
