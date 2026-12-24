"""EXP-2026-008 터틀 추세추종(돈치안 55/20, System 2) — 신호·주문 구현.

원전: Richard Dennis·William Eckhardt의 터틀 규칙(Turtle Rules, 1983; Curtis Faith, *Way of the Turtle*,
2007의 System 2 공개 규칙). 핵심은 **전고점 돌파(55거래일 고가)에 매수, 단기 저점 이탈(20거래일
저가)과 2N 손절에 청산**하는 시계열 추세추종이다.

실험실 이식(가정은 spec.md §2·§3에 동결):
- 신호: 분할·무상·감자만 반영한 **가격지수(현금배당 미반영, 차트 기준)**로 계산한다.
  · 진입: T일 종가 > 직전 55거래일(T-55~T-1) **장중 고가**의 최고값 → T+1일 시가(MOO) 매수.
  · 청산(가격): T일 종가 < 직전 20거래일(T-20~T-1) **장중 저가**의 최저값 → T+1일 시가 전량 매도.
  · 청산(2N 손절): T일 원주가 종가 ≤ 진입 체결가 − 2×N (N = 진입 신호일의 Wilder 20일 ATR,
    원주가 환산, 진입 체결가 기준 고정) → T+1일 시가 전량 매도.
- 유니버스: 5-1호와 같은 연 1회 PIT 시가총액 상위 30(KOSPI 20·KOSDAQ 10). 매일의 신호는
  **다음 거래일이 속한 해의 풀**을 대상으로 한다(5-1호 규칙 승계). 연말 신호에서 새해 풀에
  없는 보유 종목은 다음 거래일(새해 첫 거래일) 시가에 전량 매도(EXIT_POOL_DROP).
- 슬롯 N=10, 공용 현금풀. 1종목 1슬롯, 추가 매수(피라미딩)·보유 중 비중 조정 없음.
  잔여 슬롯보다 동시 돌파 종목이 많으면 **돌파강도(종가 ÷ 직전 55일 고가 − 1) 내림차순 →
  T일 거래대금 내림차순 → 종목코드 오름차순**으로 배정한다.
- 진입 예산: per = min(총자산/N, (현금 + 당일 매도 발행 종목 평가액×0.995)/신규종목수 × 0.995).
- 적격: 직전 55거래일 창에 55개 관측이 모두 있고(신규 상장 55거래일 미만 제외), 그 창의
  거래정지일(volume=0)이 5거래일 미만이며, T일 거래정지가 아니어야 한다.
- 미체결: 진입 DAY 주문이 시가·현금 제약으로 미체결이면 끝(재발주 없음 — 다음 날의 종가가
  채널 위이면 그날 다시 신호가 난다). 청산은 EXIT_PENDING으로 체결될 때까지 매일 재발주.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from engine.execution import Order
from engine.portfolio import PortfolioDayState, TickerOrder

HALT_LIMIT = 5


@dataclass
class TurtleConfig:
    seed: float = 100_000_000.0
    fast: int = 55
    slow: int = 20
    top_n: int = 10
    atr_mult: float | None = 2.0   # 2N 손절. None이면 미적용(민감도용)
    atr_period: int = 20
    channel: str = "hl"            # "hl" 장중 고가/저가 | "close" 종가
    halt_limit: int = HALT_LIMIT
    # 사후 진단 전용(primary=False): 분할·감자 권리락일에 2N 손절가·미체결 N을 비율로 조정.
    # 동결 spec A3는 '진입 체결가 기준 고정'이라 primary는 False로 그대로 둔다.
    adjust_corp: bool = False


# ------------------------------------------------------------------ 지표 생성
def split_adjusted_series(raw: pd.DataFrame, splits: dict[date, float],
                          atr_period: int = 20) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """원주가 OHLCV → 분할조정 가격지수(종가·고가·저가)와 Wilder ATR. 지표 전용(배당 미반영).

    raw: date(날짜형 인덱스)를 가진 원주가 표 — open, high, low, close, volume.
    거래정지 행(volume<=0)은 종가=직전 종가, 고가·저가=종가로 본다.
    """
    idx = list(raw.index)
    closes = raw["close"].astype(float).to_numpy()
    highs = raw["high"].astype(float).to_numpy()
    lows = raw["low"].astype(float).to_numpy()
    n = len(idx)
    px_c = np.full(n, np.nan)
    if n == 0:
        e = pd.Series(dtype=float)
        return e, e, e, e
    px_c[0] = 100.0
    for i in range(1, n):
        prev = closes[i - 1]
        if prev <= 0:
            px_c[i] = px_c[i - 1]
            continue
        day_key = idx[i].date() if isinstance(idx[i], pd.Timestamp) else idx[i]
        ratio = float(splits.get(day_key, 1.0))
        px_c[i] = px_c[i - 1] * (closes[i] * ratio) / prev
    factor = px_c / closes
    px_h = np.where(highs > 0, highs * factor, px_c)
    px_l = np.where(lows > 0, lows * factor, px_c)
    px_h = np.maximum(px_h, px_c)
    px_l = np.minimum(px_l, px_c)

    # True Range와 Wilder ATR(초기 atr_period일 단순평균 후 1/period 평활)
    tr = np.zeros(n)
    tr[0] = px_h[0] - px_l[0]
    for i in range(1, n):
        tr[i] = max(px_h[i] - px_l[i], abs(px_h[i] - px_c[i - 1]), abs(px_l[i] - px_c[i - 1]))
    atr = np.full(n, np.nan)
    if n >= atr_period:
        atr[atr_period - 1] = float(np.mean(tr[:atr_period]))
        for i in range(atr_period, n):
            atr[i] = (atr[i - 1] * (atr_period - 1) + tr[i]) / atr_period

    idx_out = pd.Index([d.date() if isinstance(d, pd.Timestamp) else d for d in idx])
    return (pd.Series(px_c, index=idx_out), pd.Series(px_h, index=idx_out),
            pd.Series(px_l, index=idx_out), pd.Series(atr, index=idx_out))


def build_features(raw: pd.DataFrame, splits: dict[date, float], calendar: list[date],
                   cfg: TurtleConfig) -> dict[str, np.ndarray]:
    """종목별 신호용 배열을 시장 거래일 달력에 정렬해 반환한다(전부 numpy)."""
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.date
    raw = raw.set_index("date")
    px_c, px_h, px_l, atr = split_adjusted_series(
        raw.rename(columns={c: c.lower() for c in raw.columns}), splits, cfg.atr_period)
    df = pd.DataFrame({
        "px_close": px_c, "px_high": px_h, "px_low": px_l, "atr": atr,
        "volume": raw["volume"].astype(float), "value": raw["value"].astype(float),
    }).reindex(calendar)
    if cfg.channel == "hl":
        eh = df["px_high"].rolling(cfg.fast, min_periods=cfg.fast).max().shift(1)
        el = df["px_low"].rolling(cfg.slow, min_periods=cfg.slow).min().shift(1)
    elif cfg.channel == "close":
        eh = df["px_close"].rolling(cfg.fast, min_periods=cfg.fast).max().shift(1)
        el = df["px_close"].rolling(cfg.slow, min_periods=cfg.slow).min().shift(1)
    else:
        raise ValueError(cfg.channel)
    halted = (df["volume"] <= 0).astype(float).where(df["volume"].notna())
    hc = halted.rolling(cfg.fast, min_periods=cfg.fast).sum().shift(1)
    return {
        "px_close": df["px_close"].to_numpy(dtype=float),
        "entry_high": eh.to_numpy(dtype=float),
        "exit_low": el.to_numpy(dtype=float),
        "atr": df["atr"].to_numpy(dtype=float),
        "halt": hc.to_numpy(dtype=float),
        "volume": df["volume"].to_numpy(dtype=float),
        "value": df["value"].to_numpy(dtype=float),
    }


# ------------------------------------------------------------------ 전략
class TurtleDonchianPIT:
    """일봉 돈치안 돌파 + 2N 손절 + 연 1회 PIT 유니버스 교체. 공용 현금풀."""

    def __init__(self, cfg: TurtleConfig, all_tickers: list[str], calendar: list[date],
                 pool_by_year: dict[int, list[str]], features: dict[str, dict[str, np.ndarray]],
                 corp_ratios: dict[str, dict[date, float]] | None = None):
        self.cfg = cfg
        self.all_tickers = list(all_tickers)
        self.calendar = list(calendar)
        self.cal_pos = {d: i for i, d in enumerate(self.calendar)}
        self.pool_by_year = pool_by_year
        self.feat = features
        self.corp_ratios = corp_ratios or {}
        self.stop_price: dict[str, float] = {}
        self.pending_n: dict[str, float] = {}
        self.exit_pending: set[str] = set()
        self.order_log: list[dict] = []
        self.signals_by_day: dict[date, dict] = {}
        self.entry_attempts = 0
        self.entry_skipped_slot = 0
        self.entries_issued = 0
        self.exits_issued = 0

    # ------------------------------------------------------------------ hooks
    def on_fill(self, fill: dict) -> None:
        t = fill["ticker"]
        if fill["side"] == "BUY":
            n_raw = self.pending_n.pop(t, None)
            if self.cfg.atr_mult is not None and n_raw is not None:
                self.stop_price[t] = float(fill["price"]) - float(self.cfg.atr_mult) * float(n_raw)

    # ----------------------------------------------------------------- helpers
    def _pool_for_next_day(self, i: int) -> list[str]:
        nxt = self.calendar[i + 1]
        return list(self.pool_by_year.get(nxt.year, []))

    def _entry_signal(self, ticker: str, i: int) -> tuple[float, float] | None:
        """(돌파강도, T일 거래대금) 또는 None."""
        f = self.feat[ticker]
        pc = f["px_close"][i]
        eh = f["entry_high"][i]
        vol = f["volume"][i]
        halt = f["halt"][i]
        if not np.isfinite(pc) or not np.isfinite(eh) or eh <= 0:
            return None
        if not np.isfinite(vol) or vol <= 0:
            return None  # T일 거래정지
        if not np.isfinite(halt) or halt >= self.cfg.halt_limit:
            return None  # 창 안 거래정지 5거래일 이상 → 신규 진입 금지
        if pc <= eh:
            return None
        strength = float(pc / eh - 1.0)
        value = float(f["value"][i]) if np.isfinite(f["value"][i]) else 0.0
        return strength, value

    def _exit_reason(self, ticker: str, state: PortfolioDayState, i: int, pool_next: set[str]) -> str | None:
        f = self.feat[ticker]
        pc = f["px_close"][i]
        el = f["exit_low"][i]
        stop = self.stop_price.get(ticker)
        raw_close = float(state.closes.get(ticker, 0.0))
        if stop is not None and raw_close > 0 and raw_close <= stop:
            return "EXIT_STOP"
        if np.isfinite(pc) and np.isfinite(el) and pc < el:
            return "EXIT_LOW"
        if ticker not in pool_next:
            return "EXIT_POOL_DROP"
        return None

    def _issue(self, day: date, ticker: str, reason: str, side: str, **extra) -> Order:
        order = Order(side, 10**9, "MOO", reason=reason, validity="DAY",
                      qty_pct=1.0 if side == "SELL" else None,
                      budget=extra.get("budget"), min_lot_value=extra.get("budget") if side == "BUY" else None)
        order.created_on = day
        row = {"signal_date": day, "ticker": ticker, "reason": reason, "side": side}
        row.update({k: v for k, v in extra.items() if k != "budget"})
        self.order_log.append(row)
        return order

    # ----------------------------------------------------------------- decide
    def decide(self, state: PortfolioDayState) -> list[TickerOrder]:
        cfg = self.cfg
        day = state.date
        i = self.cal_pos.get(day)
        if i is None or i + 1 >= len(self.calendar):
            return []

        held = sorted(t for t in self.all_tickers if state.positions[t].quantity > 0)
        held_set = set(held)
        if self.cfg.adjust_corp:
            # 사후 진단: 권리락일에는 원주가·평균단가가 비율만큼 바뀌므로 고정 손절가·N도 같은 비율로 조정
            for t, ratios in self.corp_ratios.items():
                r = ratios.get(day)
                if not r:
                    continue
                if t in self.stop_price:
                    self.stop_price[t] /= r
                if t in self.pending_n:
                    self.pending_n[t] /= r
        # 이미 청산된 종목의 상태 정리
        for t in list(self.stop_price):
            if t not in held_set:
                self.stop_price.pop(t, None)
        # pending_n은 진입 주문이 살아 있는 동안(거래정지 이월 포함) 유지한다 — on_fill(BUY)에서 소비.
        self.exit_pending &= held_set

        pool_next = self._pool_for_next_day(i)
        pool_next_set = set(pool_next)
        orders: list[TickerOrder] = []
        exit_today: set[str] = set()

        # 1) 청산: 이월(EXIT_PENDING) → 신규 청산 신호
        for t in held:
            if t in self.exit_pending:
                orders.append(TickerOrder(t, self._issue(day, t, "EXIT_CARRY", "SELL")))
                exit_today.add(t)
        for t in held:
            if t in exit_today:
                continue
            reason = self._exit_reason(t, state, i, pool_next_set)
            if reason is not None:
                orders.append(TickerOrder(t, self._issue(day, t, reason, "SELL")))
                self.exit_pending.add(t)
                exit_today.add(t)
                self.exits_issued += 1

        # 2) 진입: 오늘 청산 신호가 난 슬롯을 포함해 빈 슬롯만큼, 다음 거래일 연도 풀에서
        held_after_exit = held_set - exit_today
        free_slots = cfg.top_n - len(held_after_exit)
        candidates: list[tuple[float, float, str]] = []
        if free_slots > 0:
            for t in pool_next:
                if t in held_set:
                    continue  # 보유 중(오늘 청산 예정 포함) 종목은 재매수하지 않는다
                sig = self._entry_signal(t, i)
                if sig is not None:
                    candidates.append((sig[0], sig[1], t))
        candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
        chosen = candidates[: max(0, free_slots)]
        entry_log: list[dict] = []
        if chosen:
            slot = float(state.equity) / cfg.top_n
            planned_cash = float(state.cash)
            for t in exit_today:
                planned_cash += float(state.positions[t].quantity) * float(state.closes.get(t, 0.0)) * 0.995
            per = min(slot, planned_cash / len(chosen) * 0.995)
            for strength, value, t in chosen:
                price = float(state.closes.get(t, 0.0))
                if price <= 0 or per < price * 1.05:
                    self.entry_skipped_slot += 1
                    self.order_log.append({"signal_date": day, "ticker": t, "reason": "ENTRY_SKIP_LOT",
                                           "side": "BUY", "budget": per, "price": price})
                    continue
                f = self.feat[t]
                atr_adj = f["atr"][i]
                pc = f["px_close"][i]
                if cfg.atr_mult is not None and np.isfinite(atr_adj) and np.isfinite(pc) and pc > 0:
                    self.pending_n[t] = float(atr_adj) * price / float(pc)
                self.entry_attempts += 1
                self.entries_issued += 1
                orders.append(TickerOrder(t, self._issue(
                    day, t, "ENTRY_TURTLE", "BUY", budget=per,
                    strength=round(float(strength), 6), value=round(float(value), 0))))
                entry_log.append({"ticker": t, "strength": round(float(strength), 6),
                                  "value": round(float(value), 0), "budget": round(per, 2)})

        self.signals_by_day[day] = {
            "pool_year": self.calendar[i + 1].year,
            "exits": sorted(exit_today),
            "entries": entry_log,
            "candidates": [c[2] for c in candidates],
            "free_slots": int(free_slots),
            "n_held": int(len(held)),
            "cash": round(float(state.cash), 2),
            "equity": round(float(state.equity), 2),
        }
        return orders


class PoolEqualWeight:
    """동일 유니버스 B&H: 매년 첫 거래일에 그 해 풀을 균등 매수(연 1회 교체). 5-1호 승계."""

    def __init__(self, pool_by_year: dict[int, list[str]], rebalance_days: set[date], first_day: date):
        self.pool_by_year = pool_by_year
        self.rebalance_days = set(rebalance_days)
        self.first_day = first_day
        self.done: set[date] = set()

    def decide(self, state: PortfolioDayState) -> list[TickerOrder]:
        day = state.date
        if day != self.first_day and day not in self.rebalance_days:
            return []
        if day in self.done:
            return []
        self.done.add(day)
        pool = list(self.pool_by_year.get(day.year, []))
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


def month_end_dates(calendar: list[date], start: date, end: date) -> list[date]:
    """[start, end] 구간에서 각 달의 마지막 거래일 목록."""
    out: list[date] = []
    for i, day in enumerate(calendar):
        if day < start or day > end:
            continue
        nxt = calendar[i + 1] if i + 1 < len(calendar) else None
        if nxt is None or (nxt.year, nxt.month) != (day.year, day.month):
            out.append(day)
    return out
