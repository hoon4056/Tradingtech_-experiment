"""EXP-2026-005 게리 안토니오 듀얼 모멘텀 — 10년 확장(연 1회 PIT 유니버스) 구현.

4호(EXP-2026-004)의 규칙을 그대로 쓰되, 후보 유니버스가 **매년 1월에 PIT로 교체**된다.
1~3호·4호와 같은 저울(공용 현금풀·월말 신호·익월 시가 체결·비용 전액)을 유지한다.

달라진 점(설계 변경, spec §0.2에 근거)
-------------------------------------
- 유니버스: 4호는 2021년 거래대금 상위 30종목 고정. 5호는 **매년 12월 말 PIT 재선정**
  (직전 6개월 일평균 거래대금 상위 KOSPI 20·KOSDAQ 10, 데이터 게이트 적용).
  신호일의 유니버스는 **체결일(익월 첫 거래일)이 속한 해의 풀**이다 — 12월 말 신호는
  같은 날 재선정된 새해 풀을 그대로 쓴다.
- 기법 규칙(12개월 상대 모멘텀 + 절대 모멘텀 + 월 1회 교체)은 4호와 동일하다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from engine.execution import Order
from engine.portfolio import PortfolioDayState, TickerOrder

LOOKBACK_DAYS = 365


@dataclass
class DualMomentumConfig:
    seed: float = 100_000_000.0
    top_n: int = 5
    hurdle: float = 0.0
    use_absolute: bool = True
    markets: dict[str, str] = field(default_factory=dict)


def total_return_index(closes: pd.Series, splits: dict[date, float],
                       dividends: dict[date, float]) -> pd.Series:
    """원주가 종가 + 분할·배당 원장 → 총수익 지수(지표 전용). 4호와 동일한 정의."""
    idx = list(closes.index)
    tr = [0.0] * len(idx)
    for i, day in enumerate(idx):
        price = float(closes.iloc[i])
        if i == 0:
            tr[i] = 100.0
            continue
        prev_price = float(closes.iloc[i - 1])
        ratio = splits.get(day, 1.0)
        cash = dividends.get(day, 0.0)
        if prev_price <= 0:
            tr[i] = tr[i - 1]
            continue
        tr[i] = tr[i - 1] * (price * ratio + cash) / prev_price
    return pd.Series(tr, index=closes.index, dtype=float)


def month_end_dates(calendar: list[date], start: date, end: date) -> list[date]:
    out: list[date] = []
    for i, day in enumerate(calendar):
        if day < start or day > end:
            continue
        nxt = calendar[i + 1] if i + 1 < len(calendar) else None
        if nxt is None or (nxt.year, nxt.month) != (day.year, day.month):
            out.append(day)
    return out


def moment_12m(tr: pd.Series, as_of: date) -> float | None:
    if as_of not in tr.index:
        return None
    ref_limit = as_of - timedelta(days=LOOKBACK_DAYS)
    prior = tr.index[tr.index <= ref_limit]
    if len(prior) == 0:
        return None
    base = float(tr.loc[prior[-1]])
    if base <= 0:
        return None
    return float(tr.loc[as_of]) / base - 1.0


@dataclass
class TickerState:
    entries: int = 0
    exits: int = 0
    entry_done_for: date | None = None


class DualMomentumPIT:
    """월 1회 듀얼 모멘텀 회전 + 연 1회 PIT 유니버스 교체. 공용 현금풀."""

    def __init__(self, cfg: DualMomentumConfig, all_tickers: list[str], signal_dates: set[date],
                 tr_index: dict[str, pd.Series], pool_for_signal: dict[date, list[str]]):
        self.cfg = cfg
        self.all_tickers = list(all_tickers)
        self.signal_dates = set(signal_dates)
        self.tr = tr_index
        self.pool_for_signal = pool_for_signal
        self.state = {t: TickerState() for t in self.all_tickers}
        self.target: list[str] = []
        self.scores: dict[date, dict[str, float]] = {}
        self.order_log: list[dict] = []
        self.signals_issued_by_day: dict[date, list[str]] = {}
        self.pool_used_by_signal: dict[date, list[str]] = {}
        self.entry_attempts = 0
        self.entry_skipped_slot = 0

    # ------------------------------------------------------------------ hooks
    def on_fill(self, fill: dict) -> None:
        st = self.state[fill["ticker"]]
        if fill["side"] == "BUY":
            st.entries += 1
            st.entry_done_for = fill["signal_date"]
        else:
            st.exits += 1

    # ----------------------------------------------------------------- score
    def score_day(self, day: date, pool: list[str]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for ticker in pool:
            s = moment_12m(self.tr[ticker], day)
            if s is not None:
                scores[ticker] = s
        return scores

    def select(self, scores: dict[str, float]) -> list[str]:
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        picked: list[str] = []
        for ticker, s in ranked:
            if self.cfg.use_absolute and s <= self.cfg.hurdle:
                continue
            picked.append(ticker)
            if len(picked) >= self.cfg.top_n:
                break
        return picked

    # ----------------------------------------------------------------- decide
    def decide(self, state: PortfolioDayState) -> list[TickerOrder]:
        cfg = self.cfg
        orders: list[TickerOrder] = []
        day = state.date

        if day in self.signal_dates:
            pool = self.pool_for_signal.get(day, [])
            scores = self.score_day(day, pool)
            self.scores[day] = scores
            self.pool_used_by_signal[day] = pool
            self.target = self.select(scores)
            self.signals_issued_by_day[day] = list(self.target)
            for ticker in self.all_tickers:
                self.state[ticker].entry_done_for = None

        if not self.target:
            return self._exit_all(state, day)

        held = {t for t in self.all_tickers if state.positions[t].quantity > 0}
        to_sell = sorted(held - set(self.target))
        to_buy = [t for t in self.target if t not in held and self.state[t].entry_done_for is None]

        for ticker in to_sell:
            orders.append(TickerOrder(ticker, self._issue(day, ticker, "EXIT_ROTATION", Order(
                "SELL", 10**9, "MOO", reason="EXIT_ROTATION", validity="DAY", qty_pct=1.0))))

        if not to_buy:
            return orders

        slot = state.equity / cfg.top_n
        planned_cash = state.cash
        for ticker in to_sell:
            planned_cash += state.positions[ticker].quantity * state.closes.get(ticker, 0.0) * 0.995
        per = min(slot, planned_cash / len(to_buy) * 0.995)
        for ticker in to_buy:
            price = state.closes.get(ticker, 0.0)
            if price <= 0 or per < price * 1.05:
                self.entry_skipped_slot += 1
                continue
            self.entry_attempts += 1
            orders.append(TickerOrder(ticker, self._issue(day, ticker, "ENTRY_MOMENTUM", Order(
                "BUY", 10**9, "MOO", reason="ENTRY_MOMENTUM", validity="DAY", budget=per,
                min_lot_value=per))))
        return orders

    # --------------------------------------------------------------- internal
    def _exit_all(self, state: PortfolioDayState, day: date) -> list[TickerOrder]:
        orders = []
        for ticker in self.all_tickers:
            if state.positions[ticker].quantity > 0:
                orders.append(TickerOrder(ticker, self._issue(day, ticker, "EXIT_ABSOLUTE", Order(
                    "SELL", 10**9, "MOO", reason="EXIT_ABSOLUTE", validity="DAY", qty_pct=1.0))))
        return orders

    def _issue(self, day: date, ticker: str, tag: str, order: Order) -> Order:
        order.created_on = day
        self.order_log.append({"signal_date": day, "ticker": ticker, "tag": tag,
                               "side": order.side, "type": order.order_type, "budget": order.budget})
        return order


class PoolEqualWeight:
    """동일 유니버스 B&H: 매년 첫 거래일에 그 해 풀을 균등 매수(연 1회 교체).

    듀얼 모멘텀의 비교 대상은 '같은 후보를 모멘텀 없이 똑같이 들고 있었다면'이다.
    풀이 매년 바뀌므로 연초에 전량 청산하고 새 풀을 균등하게 다시 담는다(비용 동일 적용).
    """

    def __init__(self, pool_by_year: dict[int, list[str]], rebalance_days: set[date], first_day: date,
                 top_n: int | None = None):
        self.pool_by_year = pool_by_year
        self.rebalance_days = set(rebalance_days)
        self.first_day = first_day
        self.top_n = top_n
        self.done: set[date] = set()

    def decide(self, state: PortfolioDayState) -> list[TickerOrder]:
        day = state.date
        if day != self.first_day and day not in self.rebalance_days:
            return []
        if day in self.done:
            return []
        self.done.add(day)
        pool = list(self.pool_by_year.get(day.year, []))
        if self.top_n:
            pool = pool[: self.top_n]
        if not pool:
            return []
        orders: list[TickerOrder] = []
        for t, pos in state.positions.items():
            if pos.quantity > 0:
                orders.append(TickerOrder(t, Order("SELL", 10**9, "MOO", reason="BH_REBAL_EXIT",
                                                  validity="DAY", qty_pct=1.0)))
        per = state.equity / len(pool) * 0.995
        for t in pool:
            price = state.closes.get(t, 0.0)
            if price <= 0 or per < price:
                continue
            orders.append(TickerOrder(t, Order("BUY", 10**9, "MOO", reason="BH_ENTRY", validity="DAY",
                                              budget=per, min_lot_value=per)))
        return orders
