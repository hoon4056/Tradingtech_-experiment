"""EXP-2026-004 게리 안토니오 듀얼 모멘텀 — 다종목·공용 현금풀 구현.

원전 규칙 (Gary Antonacci, *Dual Momentum Investing*, 2014 — GEM)
------------------------------------------------------------------
1. 상대 모멘텀: 후보 자산 중 최근 12개월 수익률이 가장 높은 자산을 고른다.
2. 절대 모멘텀: 그 승자의 12개월 수익률이 무위험(단기국채) 수익률보다 높을 때만
   그 자산을 보유하고, 아니면 방어자산(채권·현금)으로 대피한다.
3. 월 1회(월말) 리밸런싱한다. 원전은 단일 자산 100%.

한국 현물주식 30종목으로 옮긴 확정 규칙(4호 spec §1.1)
-----------------------------------------------------
- 상대 모멘텀: 30종목을 12개월 총수익률로 줄 세워 **상위 N종목**(1차 N=5)을 고른다.
- 절대 모멘텀: 각 후보의 12개월 총수익률이 기준선(1차 0%)을 넘을 때만 편입한다.
  기준선을 못 넘은 칸은 현금(이자 0%)으로 남긴다 — 원전의 "채권 대피"를 현금 대피로 옮긴 것.
- 매매: 월말 T일 종가 신호 → T+1일 시가(MOO). 편출 종목 전량 매도, 신규 편입 종목에
  총자산의 1/N 예산(현금이 모자라면 신규 종목 수로 비례 축소). 기존 보유 비중은
  조정하지 않는다(원전 GEM의 '교체' 방식이지 등비중 재조정이 아니다).
- 신호는 T일 종가까지만 쓴다. 모멘텀 지표는 원주가 + 분할·배당 원장으로 만든
  총수익 지수(지표용)로 계산하고, 체결·평가는 원주가로 한다(방법론 §2.2).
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
    hurdle: float = 0.0          # 절대 모멘텀 기준선(12개월 수익률)
    use_absolute: bool = True
    markets: dict[str, str] = field(default_factory=dict)


def total_return_index(closes: pd.Series, splits: dict[date, float],
                       dividends: dict[date, float]) -> pd.Series:
    """원주가 종가 + 분할·배당 원장 → 총수익 지수(지표 전용).

    ``TR_t = TR_{t-1} × (close_t × split_ratio_t + dividend_t) / close_{t-1}``

    분할일에는 주식 수가 ratio배가 되므로 종가에 ratio를 곱해 이어 붙이고, 배당락일에는
    주당 배당(세전)을 더한다. 둘 다 ex-date에 이미 시장가격에 반영된 정보이므로
    T일 종가까지의 값만 쓴다(룩어헤드 없음).
    """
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
    """기간 안 각 달의 마지막 거래일 목록."""
    out: list[date] = []
    for i, day in enumerate(calendar):
        if day < start or day > end:
            continue
        nxt = calendar[i + 1] if i + 1 < len(calendar) else None
        if nxt is None or (nxt.year, nxt.month) != (day.year, day.month):
            out.append(day)
    return out


def moment_12m(tr: pd.Series, as_of: date) -> float | None:
    """as_of 종가 기준 12개월 총수익률. 365일 전 이전 최근 거래일 종가와 비교한다."""
    if as_of not in tr.index:
        return None
    ref_limit = as_of - timedelta(days=LOOKBACK_DAYS)
    prior = tr.index[tr.index <= ref_limit]
    if len(prior) == 0:
        return None
    ref = prior[-1]
    base = float(tr.loc[ref])
    if base <= 0:
        return None
    return float(tr.loc[as_of]) / base - 1.0


@dataclass
class TickerState:
    entries: int = 0
    exits: int = 0
    entry_done_for: date | None = None   # 이번 리밸런싱 사이클에서 매수 체결 완료


class DualMomentum:
    """월 1회 듀얼 모멘텀 회전. 종목별 1포지션, 공용 현금풀."""

    def __init__(self, cfg: DualMomentumConfig, tickers: list[str], signal_dates: set[date],
                 tr_index: dict[str, pd.Series]):
        self.cfg = cfg
        self.tickers = list(tickers)
        self.signal_dates = set(signal_dates)
        self.tr = tr_index
        self.state = {t: TickerState() for t in self.tickers}
        self.target: list[str] = []
        self.scores: dict[date, dict[str, float]] = {}
        self.order_log: list[dict] = []
        self.signals_issued_by_day: dict[date, list[str]] = {}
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
    def score_day(self, day: date) -> dict[str, float]:
        scores: dict[str, float] = {}
        for ticker in self.tickers:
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
            scores = self.score_day(day)
            self.scores[day] = scores
            self.target = self.select(scores)
            self.signals_issued_by_day[day] = list(self.target)
            for ticker in self.tickers:
                self.state[ticker].entry_done_for = None

        if not self.target:
            return self._exit_all(state)

        held = {t for t in self.tickers if state.positions[t].quantity > 0}
        to_sell = sorted(held - set(self.target))
        to_buy = [t for t in self.target if t not in held
                  and self.state[t].entry_done_for is None]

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
    def _exit_all(self, state: PortfolioDayState) -> list[TickerOrder]:
        orders = []
        for ticker in self.tickers:
            if state.positions[ticker].quantity > 0:
                orders.append(TickerOrder(ticker, self._issue(state.date, ticker, "EXIT_ABSOLUTE",
                                                              Order("SELL", 10**9, "MOO",
                                                                    reason="EXIT_ABSOLUTE",
                                                                    validity="DAY", qty_pct=1.0))))
        return orders

    def _issue(self, day: date, ticker: str, tag: str, order: Order) -> Order:
        order.created_on = day
        self.order_log.append({"signal_date": day, "ticker": ticker, "tag": tag,
                               "side": order.side, "type": order.order_type,
                               "budget": order.budget})
        return order


class BuyAndHoldPortfolio:
    """동일 종목 균등 B&H: 첫 거래일 시가 매수, 마지막 거래일 종가 청산(2·3호와 동일)."""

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
