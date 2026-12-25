"""EXP-2026-009 댄 쟁거식 하락 추세선 돌파 + 절반 익절(Exit A/B) — 신호·주문 구현.

원전(주장): 댄 쟁거(Dan Zanger)식 돌파 매매. "이전 고점 두 개를 잇는 하락 추세선을 긋고,
종가가 그 선을 넘으면서 거래량이 20일 평균의 1.5배를 넘으면 돌파로 본다. 목표가 +5.8%에서
절반을 팔고, 나머지는 상승 추세가 깨질 때 판다." — 인스타그램 @bullstory1 × @wall__mag 게시물
(2026-12, 캡션·슬라이드 주장 기준).

실험실 이식(가정은 spec.md §2·§3에 동결):
- 가격 계열: 분할·무상·감자만 반영한 가격지수(현금배당 미반영, 8호와 동일). 피벗·추세선·수익률
  판정에만 쓰고, 체결·평가·현금흐름은 원주가 + 기업행위·배당 원장으로 한다.
- 피벗(비미래 참조, causal): i봉 고가가 왼쪽 k봉(i-k~i-1)의 최고보다 **크고**, 오른쪽 k봉
  (i+1~i+k)의 최고 **이상**이면 피벗 고점. 피벗 확정 시점은 i+k봉 종가(그 전에는 모른다).
  피벗 저점은 부등호를 뒤집는다(왼쪽 최저보다 작고, 오른쪽 최저 이하).
- 하락 추세선: T일 종가 시점에 **T−1일까지 확정된** 피벗 고점 중 가장 최근 P2와 그 직전 P1이
  h(P2) < h(P1)일 때 유효. L(T) = h2 + (h2 − h1)·(T − p2)/(p2 − p1).
  (T−1일에는 없던 선으로 '교차'를 만들지 않도록 p2+k ≤ T−1을 요구한다 — 거래량도 분할 보정.)
  진입 신호: close[T] > L(T) 그리고 close[T−1] ≤ L(T−1)(같은 두 피벗으로 T−1 평가)
              그리고 거래량[T] > vol_mult × 평균(거래량[T−20..T−1]) (분할보정 거래량).
  → T+1일 시가(MOO) 매수. 선 소진 규칙 없음(조건을 매일 재평가, 보유 중 재매수 금지, 청산 후 재교차는 재진입 허용).
- 청산(Exit A): 상승 추세선 — T일 종가 시점에 확정된 피벗 저점 중 가장 최근 Q2와 그 직전 Q1이
  l(Q2) > l(Q1)일 때 유효, close[T] < L_low(T)이면 T+1일 시가 전량 매도. 진입 전 피벗도 쓰며,
  유효한 상승 추세선이 없으면 초기 손절만 적용. 손절·추세선 이탈이 같은 날 겹치면 EXIT_STOP으로 기록.
- 청산(Exit B): Exit A와 동일 + T일 종가 R(T) ≥ target_pct(+5.8%)이면 T+1일 시가 보유의
  50%(내림 정수, 0주면 매도 안 함) 매도 — **포지션당 1회**. 잔여분은 Exit A와 같은 규칙·같은 손절 기준.
  같은 날 추세선 이탈이면 전량 청산 우선.
- 초기 손절(A·B 공통): R(T) = px_adj[T]/ref − 1 (ref = 체결가 × px_adj[체결일]/raw_close[체결일])
  ≤ −stop_pct(−8%)이면 T+1일 시가 전량 매도. R 판정은 매수 체결일 종가부터. 부동소수 허용오차 1e-9.
- 유니버스·풀: 8호·5-1호와 동일 연 1회 PIT 시가총액 상위 30(KOSPI 20·KOSDAQ 10). 매일의 신호는
  다음 거래일이 속한 해의 풀을 대상으로 한다. 새해 풀에 없는 보유 종목은 다음 거래일(새해 첫
  거래일) 시가에 전량 매도(EXIT_POOL_DROP).
- 슬롯 N=10, 공용 현금풀, 1종목 1슬롯, 추가 매수(피라미딩)·리밸런싱 없음.
  동시 돌파가 남은 슬롯보다 많으면 (종가/L(T) − 1) 내림차순 → T일 거래대금 내림차순 → 종목코드
  오름차순으로 배정한다.
- 진입 예산: per = min(총자산/N, (현금 + 당일 전량청산 신호 종목 평가액×0.995)/신규종목수×0.995).
  엔진은 매도 주문을 매수보다 먼저 같은 시가에 체결하므로 당일 매도 대금을 배정에 포함한다
  (8호·5-1호 승계, 엔진 현금 제약으로 미수·음수 현금 불가). per < 1주가×1.05이면 ENTRY_SKIP_LOT.
- 적격: 최근 40거래일 관측이 모두 있고 그중 거래일(volume>0)이 30일 이상, T일 거래정지 아님.
- 청산 미체결은 EXIT_PENDING으로 체결될 때까지 매일 MOO 재발주. 절반 익절(EXIT_HALF) 주문은
  DAY(미체결 시 다음 날 조건을 다시 평가해 재발주). 진입 미체결(DAY)은 재발주하지 않는다.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from engine.execution import Order
from engine.portfolio import PortfolioDayState, TickerOrder

HALT_LIMIT = 5
HIST_WINDOW = 40
HIST_MIN_TRADED = 30


@dataclass
class ZangerConfig:
    seed: float = 100_000_000.0
    pivot_k: int = 3                 # 피벗 좌우 k봉
    vol_mult: float = 1.5            # 거래량 > vol_mult × 20일 평균(당일 제외)
    top_n: int = 10
    stop_pct: float | None = 0.08    # 초기 손절 −8% (None이면 미적용, 민감도용)
    target_pct: float | None = None  # Exit B 절반 익절 목표(+5.8%). Exit A는 None
    half_pct: float = 0.5
    variant: str = "A"               # "A" = 상승 추세선 이탈 전량 | "B" = 절반 익절 + 잔여 추세선


# ------------------------------------------------------------------ 지표 생성
def split_adjusted_series(raw: pd.DataFrame, splits: dict[date, float]
                          ) -> tuple[pd.Series, pd.Series, pd.Series]:
    """원주가 OHLCV → 분할조정 가격지수(종가·고가·저가). 지표 전용(배당 미반영)."""
    idx = list(raw.index)
    closes = raw["close"].astype(float).to_numpy()
    highs = raw["high"].astype(float).to_numpy()
    lows = raw["low"].astype(float).to_numpy()
    n = len(idx)
    px_c = np.full(n, np.nan)
    if n == 0:
        e = pd.Series(dtype=float)
        return e, e, e
    px_c[0] = 100.0
    for i in range(1, n):
        prev = closes[i - 1]
        if not np.isfinite(prev) or prev <= 0:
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
    idx_out = pd.Index([d.date() if isinstance(d, pd.Timestamp) else d for d in idx])
    return pd.Series(px_c, index=idx_out), pd.Series(px_h, index=idx_out), pd.Series(px_l, index=idx_out)


def pivot_flags(arr: np.ndarray, k: int, high: bool) -> np.ndarray:
    """피벗 후보 깃발. high=True면 고점(좌측보다 크고 우측 이상), False면 저점(좌측보다 작고 우측 이하)."""
    n = len(arr)
    flags = np.zeros(n, dtype=bool)
    for i in range(k, n - k):
        c = arr[i]
        if not np.isfinite(c):
            continue
        left = arr[i - k:i]
        right = arr[i + 1:i + k + 1]
        if high:
            if c > np.max(left) and c >= np.max(right):
                flags[i] = True
        else:
            if c < np.min(left) and c <= np.min(right):
                flags[i] = True
    return flags


def trendline_arrays(px_c: np.ndarray, px_h: np.ndarray, px_l: np.ndarray, k: int
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """일별 하락 고점 추세선(현재·전일)과 상승 저점 추세선. causal.

    - 하락선(진입): T일 종가에 쓰는 선은 **T−1일까지 확정된** 피벗 고점만으로 만든다(p2+k ≤ T−1).
      그래야 T−1일에는 없던 선으로 '교차'를 만들어 내지 않는다. L(T)·L(T−1)은 같은 두 피벗의 선으로 평가한다.
    - 상승선(청산): T일 종가에 확정된 피벗 저점(p2+k ≤ T)까지 쓴다 — T일 종가 시점에 알 수 있는 정보다.
    반환: (down_cur, down_prev, up_cur) — 유효하지 않으면 NaN.
    """
    n = len(px_c)
    down_cur = np.full(n, np.nan)
    down_prev = np.full(n, np.nan)
    up_cur = np.full(n, np.nan)
    ph = pivot_flags(px_h, k, high=True)
    pl = pivot_flags(px_l, k, high=False)
    conf_h: deque[int] = deque(maxlen=4)
    conf_l: deque[int] = deque(maxlen=4)
    for t in range(n):
        p_prev = t - 1 - k          # T−1일 종가 시점에 막 확정된 피벗
        if p_prev >= 0 and ph[p_prev]:
            conf_h.append(p_prev)
        p_now = t - k               # T일 종가 시점에 막 확정된 피벗
        if p_now >= 0 and pl[p_now]:
            conf_l.append(p_now)
        if len(conf_h) >= 2:
            p1, p2 = conf_h[-2], conf_h[-1]
            h1, h2 = px_h[p1], px_h[p2]
            if np.isfinite(h1) and np.isfinite(h2) and h2 < h1 and p2 > p1 and t > p2:
                slope = (h2 - h1) / (p2 - p1)
                down_cur[t] = h2 + slope * (t - p2)
                down_prev[t] = h2 + slope * (t - 1 - p2)
        if len(conf_l) >= 2:
            q1, q2 = conf_l[-2], conf_l[-1]
            l1, l2 = px_l[q1], px_l[q2]
            if np.isfinite(l1) and np.isfinite(l2) and l2 > l1 and q2 > q1 and t > q2:
                slope = (l2 - l1) / (q2 - q1)
                up_cur[t] = l2 + slope * (t - q2)
    return down_cur, down_prev, up_cur


def build_features(raw: pd.DataFrame, splits: dict[date, float], calendar: list[date],
                   cfg: ZangerConfig) -> dict[str, np.ndarray]:
    """종목별 신호용 배열을 시장 거래일 달력에 정렬해 반환한다(전부 numpy)."""
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.date
    raw = raw.set_index("date")
    raw = raw.rename(columns={c: c.lower() for c in raw.columns})
    px_c, px_h, px_l = split_adjusted_series(raw, splits)
    df = pd.DataFrame({
        "px_close": px_c, "px_high": px_h, "px_low": px_l,
        "raw_close": raw["close"].astype(float),
        "volume": raw["volume"].astype(float), "value": raw["value"].astype(float),
    }).reindex(calendar)
    vol = df["volume"].to_numpy(dtype=float)
    px_c_a = df["px_close"].to_numpy(dtype=float)
    px_h_a = df["px_high"].to_numpy(dtype=float)
    px_l_a = df["px_low"].to_numpy(dtype=float)
    # 분할보정 거래량: 액면분할일의 거래량 급증(예: 2:1 분할 → 수량 2배)을 가격지수 조정계수로 되돌린다.
    raw_c_a = df["raw_close"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = px_c_a / raw_c_a
    f0 = factor[np.isfinite(factor)][0] if np.isfinite(factor).any() else 1.0
    adj_vol = np.where(np.isfinite(factor) & (factor > 0), vol * (f0 / factor), np.nan)
    dcur, dprev, ucur = trendline_arrays(px_c_a, px_h_a, px_l_a, cfg.pivot_k)
    s_vol = pd.Series(adj_vol)
    vol20 = s_vol.rolling(20, min_periods=20).mean().shift(1).to_numpy(dtype=float)
    valid = np.isfinite(px_c_a) & np.isfinite(vol)
    obs = pd.Series(valid.astype(float)).rolling(HIST_WINDOW, min_periods=HIST_WINDOW).sum().to_numpy()
    traded = pd.Series((valid & (vol > 0)).astype(float)) \
        .rolling(HIST_WINDOW, min_periods=HIST_WINDOW).sum().to_numpy()
    hist_ok = (obs >= HIST_WINDOW) & (traded >= HIST_MIN_TRADED) & (vol > 0) & np.isfinite(px_c_a)
    return {
        "px_close": px_c_a,
        "raw_close": raw_c_a,
        "down_cur": dcur,
        "down_prev": dprev,
        "up_cur": ucur,
        "vol20": vol20,
        "hist_ok": hist_ok,
        "volume": adj_vol,
        "value": df["value"].to_numpy(dtype=float),
    }


# ------------------------------------------------------------------ 전략
class ZangerTrendlinePIT:
    """하락 추세선 돌파 + 초기 손절 + 상승 추세선 이탈(Exit A/B). 연 1회 PIT 유니버스. 공용 현금풀."""

    def __init__(self, cfg: ZangerConfig, all_tickers: list[str], calendar: list[date],
                 pool_by_year: dict[int, list[str]], features: dict[str, dict[str, np.ndarray]]):
        self.cfg = cfg
        self.all_tickers = list(all_tickers)
        self.calendar = list(calendar)
        self.cal_pos = {d: i for i, d in enumerate(self.calendar)}
        self.pool_by_year = pool_by_year
        self.feat = features
        self.entry_ref: dict[str, float] = {}
        self.half_sold: set[str] = set()
        self.exit_pending: set[str] = set()
        self.order_log: list[dict] = []
        self.signals_by_day: dict[date, dict] = {}
        self.entry_attempts = 0
        self.entry_skipped_slot = 0
        self.entries_issued = 0
        self.exits_issued = 0
        self.half_orders = 0

    # ------------------------------------------------------------------ hooks
    def on_fill(self, fill: dict) -> None:
        t = fill["ticker"]
        if fill["side"] == "BUY":
            i = self.cal_pos.get(fill["date"])
            ref = float(fill["price"])
            if i is not None:
                px = self.feat[t]["px_close"][i]
                rawc = self.feat[t]["raw_close"][i]
                if np.isfinite(px) and np.isfinite(rawc) and rawc > 0:
                    ref = float(fill["price"]) * float(px) / float(rawc)
            self.entry_ref[t] = ref
            self.half_sold.discard(t)
        elif fill["reason"] == "EXIT_HALF":
            self.half_sold.add(t)

    # ----------------------------------------------------------------- helpers
    def _pool_for_next_day(self, i: int) -> list[str]:
        nxt = self.calendar[i + 1]
        return list(self.pool_by_year.get(nxt.year, []))

    def _entry_signal(self, ticker: str, i: int) -> tuple[float, float] | None:
        """(돌파강도 = 종가/L(T) − 1, T일 거래대금) 또는 None."""
        f = self.feat[ticker]
        pc = f["px_close"][i]
        pc_prev = f["px_close"][i - 1] if i > 0 else np.nan
        if not (np.isfinite(pc) and np.isfinite(pc_prev)):
            return None
        if not bool(f["hist_ok"][i]):
            return None
        lc = f["down_cur"][i]
        lp = f["down_prev"][i]
        if not (np.isfinite(lc) and np.isfinite(lp)) or lc <= 0:
            return None
        vol = f["volume"][i]
        v20 = f["vol20"][i]
        if not (np.isfinite(vol) and vol > 0 and np.isfinite(v20) and v20 > 0):
            return None
        if not (pc > lc and pc_prev <= lp):
            return None
        if not (vol > self.cfg.vol_mult * v20):
            return None
        strength = float(pc / lc - 1.0)
        value = float(f["value"][i]) if np.isfinite(f["value"][i]) else 0.0
        return strength, value

    def _exit_reason(self, ticker: str, i: int, pool_next: set[str]) -> str | None:
        f = self.feat[ticker]
        pc = f["px_close"][i]
        ref = self.entry_ref.get(ticker)
        if ref is not None and np.isfinite(pc) and ref > 0:
            r = float(pc) / ref - 1.0
            if self.cfg.stop_pct is not None and r <= -float(self.cfg.stop_pct) + 1e-9:
                return "EXIT_STOP"
        up = f["up_cur"][i]
        if np.isfinite(pc) and np.isfinite(up) and pc < up:
            return "EXIT_TREND"
        if ticker not in pool_next:
            return "EXIT_POOL_DROP"
        if (self.cfg.variant == "B" and self.cfg.target_pct is not None
                and ticker not in self.half_sold and ref is not None and np.isfinite(pc) and ref > 0):
            if float(pc) / ref - 1.0 >= float(self.cfg.target_pct) - 1e-9:
                return "EXIT_HALF"
        return None

    def _issue(self, day: date, ticker: str, reason: str, side: str, qty_pct: float | None = None,
               **extra) -> Order:
        order = Order(side, 10**9 if side == "SELL" else 10**9, "MOO", reason=reason, validity="DAY",
                      qty_pct=qty_pct,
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
        for t in list(self.entry_ref):
            if t not in held_set:
                self.entry_ref.pop(t, None)
        self.half_sold &= held_set
        self.exit_pending &= held_set

        pool_next = self._pool_for_next_day(i)
        pool_next_set = set(pool_next)
        orders: list[TickerOrder] = []
        exit_today: set[str] = set()

        # 1) 청산: 이월(EXIT_CARRY) → 신규 전량 청산 → 절반 익절(Exit B)
        for t in held:
            if t in self.exit_pending:
                orders.append(TickerOrder(t, self._issue(day, t, "EXIT_CARRY", "SELL", qty_pct=1.0)))
                exit_today.add(t)
        for t in held:
            if t in exit_today:
                continue
            reason = self._exit_reason(t, i, pool_next_set)
            if reason == "EXIT_HALF":
                orders.append(TickerOrder(t, self._issue(day, t, "EXIT_HALF", "SELL", qty_pct=cfg.half_pct)))
                self.half_orders += 1
            elif reason is not None:
                orders.append(TickerOrder(t, self._issue(day, t, reason, "SELL", qty_pct=1.0)))
                self.exit_pending.add(t)
                exit_today.add(t)
                self.exits_issued += 1

        # 2) 진입: 오늘 전량 청산 신호가 난 슬롯을 포함해 빈 슬롯만큼, 다음 거래일 연도 풀에서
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
                self.entry_attempts += 1
                self.entries_issued += 1
                orders.append(TickerOrder(t, self._issue(
                    day, t, "ENTRY_ZANGER", "BUY", budget=per,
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
    """동일 유니버스 B&H: 매년 첫 거래일에 그 해 풀을 균등 매수(연 1회 교체). 5-1호·8호 승계."""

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
