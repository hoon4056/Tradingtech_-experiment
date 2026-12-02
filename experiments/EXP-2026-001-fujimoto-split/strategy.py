"""EXP-2026-001 후지모토 시게루 분할 매수·매도 전략 구현.

원전(인스타그램 캡처, 90세 일본 트레이더 후지모토 시게루):
  하락 시: -5% 관망, -15% 시 10% 추매, -25% 시 25% 추매
  상승 시: +5~15% 보유, +25% 시 10% 매도, +35% 시 20% 매도,
           +45% 시 30% 매도, +60% 시 40% 매도, +100% 시 전량 매도

기계화(spec.md 4장):
  - 등락률 기준점: 보유 평균단가
  - 매도 비중: 매도 시점 잔여 수량 기준
  - 초기 진입: 기간 첫 거래일 시가, 시드의 65%
  - 추가 매수 레벨은 사이클당 1회, 매도 레벨도 사이클당 1회
  - 지정가는 T일 종가에서 산출해 T+1일 하루만 유효(DAY), 미체결 시 다음날 재산출
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from engine import config
from engine.execution import Bar, Order


def floor_tick(price: float, market: str, day: date) -> int:
    tick = config.tick_size(price, market, day, "STOCK")
    return config.round_to_tick(price, tick, "down")


def ceil_tick(price: float, market: str, day: date) -> int:
    tick = config.tick_size(price, market, day, "STOCK")
    return config.round_to_tick(price, tick, "up")


@dataclass
class LadderConfig:
    seed: float = 10_000_000.0
    entry_pct: float = 0.65
    add_levels: tuple[tuple[float, float], ...] = ((-0.15, 0.10), (-0.25, 0.25))
    take_levels: tuple[tuple[float, float], ...] = (
        (0.25, 0.10), (0.35, 0.20), (0.45, 0.30), (0.60, 0.40), (1.00, 1.00)
    )
    reentry: bool = False
    cooldown_bars: int = 5
    market: str = "KOSPI"


@dataclass
class CycleRecord:
    entry_date: date | None = None
    exit_date: date | None = None
    buy_amount: float = 0.0
    sell_amount: float = 0.0


class FujimotoSplit:
    """분할 매수·매도 사이클 1회(또는 재진입 시 반복) 전략."""

    def __init__(self, cfg: LadderConfig, entry_signal_date: date):
        self.cfg = cfg
        self.entry_signal_date = entry_signal_date
        self.cycle_open = False
        self.finished = False
        self.used_add: set[str] = set()
        self.used_take: set[str] = set()
        self.cycle_no = 0
        self.cooldown_until_index: int | None = None
        self.last_state_date: date | None = None
        self.last_orders: dict[str, Order] = {}
        self.order_log: list[dict] = []
        self.cycles: list[dict] = []
        self.current = CycleRecord()
        self.same_bar_dual_days = 0
        self.decide_days = 0

    # ------------------------------------------------------------------ hooks
    def on_fill(self, fill) -> None:
        tag = fill.reason
        self.last_fill_date = fill.date
        if tag == "ENTRY_1":
            if not self.cycle_open:
                self.cycle_open = True
                self.cycle_no += 1
                self.used_add = set()
                self.used_take = set()
                self.current = CycleRecord(entry_date=fill.date)
            self.current.buy_amount += fill.net_cash_flow * -1
        elif tag.startswith("ADD"):
            self.used_add.add(tag)
            self.current.buy_amount += fill.net_cash_flow * -1
        elif tag.startswith("TP"):
            self.used_take.add(tag)
            self.current.sell_amount += fill.net_cash_flow

    # ---------------------------------------------------------------- decide
    def decide(self, state, history: list[Bar]) -> list[Order]:
        cfg = self.cfg
        self.last_state_date = state.date
        prev_orders = self.last_orders
        self.last_orders = {}
        self.decide_days += 1

        # 민감도 지표: 오늘 봉에서 매수·매도 레벨이 동시에 충족되었는가(§3.3 5% 규칙)
        bar = history[-1] if history else None
        if bar is not None and prev_orders:
            buys = [o.limit_price for o in prev_orders.values() if o.side == "BUY" and o.limit_price]
            sells = [o.limit_price for o in prev_orders.values() if o.side == "SELL" and o.limit_price]
            if buys and sells and bar.low < max(buys) and bar.high > min(sells):
                self.same_bar_dual_days += 1
        orders: list[Order] = []

        # 1) 보유 종료 감지(전량 매도 후)
        if self.cycle_open and state.position.quantity == 0:
            self.cycle_open = False
            self.current.exit_date = self.last_fill_date
            self.cycles.append(self.current.__dict__.copy())
            if cfg.reentry:
                self.cooldown_until_index = state.index + cfg.cooldown_bars
            else:
                self.finished = True

        # 2) 진입(최초 1회, 재진입 변형은 쿨다운 후)
        if not self.cycle_open and not self.finished:
            if state.date >= self.entry_signal_date:
                if self.cooldown_until_index is None or state.index >= self.cooldown_until_index:
                    orders.append(self._issue("ENTRY_1", Order(
                        "BUY", 10**9, "MOO",
                        budget=cfg.seed * cfg.entry_pct,
                        reason="ENTRY_1",
                        validity="DAY",
                        min_lot_value=cfg.seed * cfg.entry_pct,
                    )))

        if self.cycle_open and state.position.quantity > 0:
            avg = state.position.average_price
            held = state.position.quantity
            # 3) 추가 매수: 평균단가 기준 -15% 10%, -25% 25% (레벨당 1회)
            for thr, pct in cfg.add_levels:
                tag = f"ADD_{int(abs(thr) * 100)}"
                if tag in self.used_add:
                    continue
                limit = floor_tick(avg * (1 + thr), cfg.market, state.date)
                if limit <= 0:
                    continue
                orders.append(self._issue(tag, Order(
                    "BUY", 10**9, "LIMIT", limit_price=limit,
                    reason=tag, validity="DAY", budget=cfg.seed * pct,
                    min_lot_value=cfg.seed * pct,
                )))
            # 4) 분할 매도: 평균단가 기준 +25%/+35%/+45%/+60%/+100% (레벨당 1회)
            for thr, pct in cfg.take_levels:
                tag = f"TP_{int(round(thr * 100))}"
                if tag in self.used_take:
                    continue
                if pct < 1.0 and int(held * pct) <= 0:
                    continue
                limit = ceil_tick(avg * (1 + thr), cfg.market, state.date)
                orders.append(self._issue(tag, Order(
                    "SELL", 1, "LIMIT", limit_price=limit,
                    reason=tag, validity="DAY", qty_pct=pct,
                )))
        return orders

    # -------------------------------------------------------------- internal
    last_fill_date: date | None = None

    def _issue(self, tag: str, order: Order) -> Order:
        order.created_on = self.last_state_date
        self.last_orders[tag] = order
        self.order_log.append({
            "signal_date": self.last_state_date,
            "tag": tag,
            "side": order.side,
            "type": order.order_type,
            "limit_price": order.limit_price,
            "qty_pct": order.qty_pct,
            "budget": order.budget,
        })
        return order


class BuyAndHold:
    """동일 종목 단순보유 벤치마크: 첫 거래일 시가 100% 매수 후 마지막 종가까지 보유."""

    def __init__(self, seed: float, entry_signal_date: date):
        self.seed = seed
        self.entry_signal_date = entry_signal_date
        self.done = False

    def decide(self, state, history):
        if self.done or state.date < self.entry_signal_date:
            return []
        if state.position.quantity > 0:
            self.done = True
            return []
        return [Order("BUY", 10**9, "MOO", budget=self.seed, reason="BH_ENTRY", validity="DAY")]
