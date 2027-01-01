"""EXP-2026-011 52주 신고가 근접도 모멘텀(George & Hwang 2004, 11호) — 신호·주문 구현.

원전(학술):
- Thomas J. George & Chuan-Yang Hwang (2004), "The 52-Week High and Momentum Investing",
  Journal of Finance, 59(5), 2145–2176.
  핵심: 현재 주가 / 최근 52주 최고가(근접도, nearness to the 52-week high)가 높은 종목
  (신고가 근처·신고가 경신 종목)이 이후에도 강하다. 앵커링(anchoring) 때문에 투자자가
  신고가 부근의 호재를 과소반응한다는 해석. 원전은 52주 최고가 대비 비율로 순위를 매겨
  상위(승자) 포트폴리오를 월 1회 리밸런싱한다.

실험실 이식(가정은 spec.md에 동결):
- 유니버스: 5-1호·8호·9호·10호와 동일한 연 1회 PIT 시가총액 상위 30(KOSPI 20·KOSDAQ 10).
  매 신호일 T의 신호는 **다음 거래일이 속한 해의 풀**을 대상으로 한다(5-1호 승계).
- 신호: 매월 마지막 거래일 T 종가 확정 후, 대상 풀 30종목 중 적격 종목의
  **근접도 NTH(T) = P_T / max(P_{T-W+1..T})** (분할·무상·감자만 반영한 가격지수, 현금배당
  미반영)가 가장 높은 N종목을 선정한다. 1에 가까울수록 52주 신고가(또는 52주 최고가) 근처,
  당일 신고가를 경신하면 1.0이다.
  - primary: W=252거래일(약 1년), 종가 기준 최고가, N=10.
  - 적격: 창의 W거래일 모두 관측이 있고 **원거래량>0**(결측·거래정지 0일)이며 T일 거래.
    거래정지일의 이월 종가가 최고가·현재가를 왜곡하는 것을 차단한다(10호 적격 규칙 승계).
    **기술적 정지 예외(Antigravity F1)**: 기업행위 원장의 권리락일(분할·무상증자·액면병합·
    감자·합병) 직전에 연속으로 발생한 정지 구간이고 그 길이가 30거래일 이하이면, 그 정지일은
    창 관측·거래일수에서 거래정지로 세지 않는다(액면분할 때문에 그 종목이 1년 가까이
    랭킹에서 빠지는 것을 막는다). 그 밖의 정지(조회공시·불성실공시·상장적격성 심사·장기 정지)는
    하나라도 창에 있으면 부적격.
  - 동률(신고가 경신 1.0 등)은 **T일 거래대금 내림차순**, 그래도 같으면 종목코드 오름차순
    (NotebookLM 1차 감사: 1.0 동률을 코드순으로만 깨면 코드 앞자리 편향이 재발).
  - 민감도용: W=126(`nth_126`), 장중 고가 기준 최고가(`nth_high_*`), N=5·15,
    5-1호 절대모멘텀 필터 결합(`ret_*` > 0만 후보 — 5-1호 select와 같은 방식으로
    기준 미달 종목을 건너뛰고 다음 순위로 채운다), 매월 등가중 재조정(`rebalance='equal'`).
- 체결: T+1(익월 첫 거래일) 시가 MOO.
  - 보유 중 새 목표 집합에 없는 종목만 전량 매도(EXIT_REBAL). 다음 해 풀에 없는 종목은
    EXIT_POOL_DROP. 새로 편입되는 종목만 매수(ENTRY_HIGH). 보유 중 종목 비중 재조정 없음
    ('교체만', 5-1호·10호 승계 — 원전의 매월 재조정에서 의도적으로 벗어난 변형임을 공시).
  - 슬롯 N=10, 공용 현금풀, 1종목 1슬롯, 피라미딩 없음.
  - 진입 예산 per = min(총자산/N, (현금 + 당일 전량 청산 신호 종목 평가액×0.995)/신규종목수×0.995).
    per < 1주가×1.05이면 ENTRY_SKIP_LOT(재배분 없음).
  - 진입 미체결(DAY)은 재발주 없음. 청산 미체결은 체결될 때까지 매일 MOO 재발주(EXIT_PENDING).
- 민감도(rebalance='equal', S6): 매월 T 종가 기준 보유 중 목표 종목을 총자산/N(등가중)으로
  맞춘다. 목표가와 1주 이상 차이 나면 초과분 매도(REBAL_TRIM, 수량=내림) 또는 부족분 매수
  (REBAL_ADD, budget=차이). 신규 편입은 총자산/N 예산.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from engine.execution import Order
from engine.portfolio import PortfolioDayState, TickerOrder

WINDOWS = (252, 126)


@dataclass
class HighMomentumConfig:
    seed: float = 100_000_000.0
    top_n: int = 10
    window: int = 252
    high_source: str = "close"   # "close" | "high"
    abs_mom: bool = False        # 5-1호 절대모멘텀 필터(12개월 가격수익률 > 0) 결합
    rebalance: str = "swap"      # "swap"(교체만) | "equal"(매월 등가중 재조정)
    variant: str = "P"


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


def technical_halt_mask(volume: np.ndarray, calendar: list[date], action_dates: list[date],
                        max_days: int = 30) -> np.ndarray:
    """기술적 정지 마스크 — 기업행위 권리락일 직전에 연속된 거래정지 구간(≤ max_days 거래일).

    volume은 거래일 달력에 정렬된 원거래량 배열(미관측=NaN). 권리락일 A 직전 거래일부터
    거래량 0이 연속되면 그 구간을 구하고, 길이가 max_days 이하일 때만 기술적 정지로 표시한다.
    장기 정지(예: 코오롱티슈진 841일, 한화오션 315일)는 길이 조건에서 탈락해 마스크되지 않는다.
    """
    n = len(calendar)
    mask = np.zeros(n, dtype=bool)
    for a in action_dates:
        # a보다 엄격히 이전인 마지막 거래일 인덱스
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if calendar[mid] < a:
                lo = mid + 1
            else:
                hi = mid
        j = lo - 1
        if j < 0:
            continue
        if not (np.isfinite(volume[j]) and volume[j] <= 0):
            continue
        s = j
        while s - 1 >= 0 and np.isfinite(volume[s - 1]) and volume[s - 1] <= 0:
            s -= 1
        if j - s + 1 <= max_days:
            mask[s: j + 1] = True
    return mask


def build_features(raw: pd.DataFrame, splits: dict[date, float], calendar: list[date],
                   tech_halt: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """종목별 신호용 배열을 시장 거래일 달력에 정렬해 반환한다(전부 numpy).

    Returns keys: px_close/px_high (분할조정), raw_close, volume, value, traded,
    nth_252/nth_126 (종가 기준 52주·26주 최고가 대비 근접도),
    nth_high_252/nth_high_126 (장중 고가 기준 최고가 대비 근접도),
    ret_252/ret_126 (W거래일 가격수익률, 절대모멘텀 필터용).
    """
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.date
    raw = raw.set_index("date")
    raw = raw.rename(columns={c: c.lower() for c in raw.columns})
    px_c_s, px_h_s, _ = split_adjusted_series(raw, splits)
    df = pd.DataFrame({
        "px_close": px_c_s,
        "px_high": px_h_s,
        "raw_close": raw["close"].astype(float),
        "volume": raw["volume"].astype(float),
        "value": raw["value"].astype(float) if "value" in raw.columns else np.nan,
    }).reindex(calendar)
    px = df["px_close"].to_numpy(dtype=float)
    ph = df["px_high"].to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float)
    valid = np.isfinite(px) & np.isfinite(vol) & (vol > 0)
    observed = valid.copy()
    if tech_halt is not None:
        observed = observed | (tech_halt & np.isfinite(px))
    out: dict[str, np.ndarray] = {
        "px_close": px,
        "px_high": ph,
        "raw_close": df["raw_close"].to_numpy(dtype=float),
        "volume": vol,
        "value": df["value"].to_numpy(dtype=float),
        "traded": valid,
        "technical_halt": tech_halt if tech_halt is not None else np.zeros(len(calendar), dtype=bool),
    }
    n = len(calendar)
    px_s = pd.Series(px)
    ph_s = pd.Series(ph)
    vf = pd.Series(observed.astype(float))
    for w in WINDOWS:
        cnt_w = vf.rolling(w, min_periods=w).sum().to_numpy() == w          # i-w+1..i 전부 유효
        max_c = px_s.rolling(w, min_periods=w).max().to_numpy()
        max_h = ph_s.rolling(w, min_periods=w).max().to_numpy()
        nth = np.full(n, np.nan)
        nth_h = np.full(n, np.nan)
        ok_c = cnt_w & np.isfinite(max_c) & (max_c > 0)
        ok_h = cnt_w & np.isfinite(max_h) & (max_h > 0)
        nth[ok_c] = px[ok_c] / max_c[ok_c]
        nth_h[ok_h] = px[ok_h] / max_h[ok_h]
        out[f"nth_{w}"] = nth
        out[f"nth_high_{w}"] = nth_h
        # 절대모멘텀 필터: W거래일 수익률(종가 기준, W+1개 종가 전부 유효해야 함)
        cnt_w1 = vf.rolling(w + 1, min_periods=w + 1).sum().to_numpy() == (w + 1)
        prev = px_s.shift(w).to_numpy()
        ret = np.full(n, np.nan)
        ok_r = cnt_w1 & np.isfinite(prev) & (prev > 0)
        ret[ok_r] = px[ok_r] / prev[ok_r] - 1.0
        out[f"ret_{w}"] = ret
    return out


# ------------------------------------------------------------------ 전략
class HighMomentumPIT:
    """52주 신고가 근접도 상위 N종목 월 1회 리밸런싱. 연 1회 PIT 유니버스, 공용 현금풀."""

    def __init__(self, cfg: HighMomentumConfig, all_tickers: list[str], calendar: list[date],
                 pool_by_year: dict[int, list[str]], features: dict[str, dict[str, np.ndarray]]):
        self.cfg = cfg
        self.all_tickers = list(all_tickers)
        self.calendar = list(calendar)
        self.cal_pos = {d: i for i, d in enumerate(self.calendar)}
        self.pool_by_year = pool_by_year
        self.feat = features
        self.exit_pending: set[str] = set()
        self.order_log: list[dict] = []
        self.signals_by_day: dict[date, dict] = {}
        self.entries_issued = 0
        self.exits_issued = 0
        self.entry_skipped_slot = 0
        self.entry_attempts = 0
        self.abs_filtered = 0
        self.cutoff_tie_months = 0

    # ----------------------------------------------------------------- helpers
    def _is_rebalance_day(self, i: int) -> bool:
        """T가 그 달의 마지막 거래일인가(다음 거래일이 다음 달)."""
        if i + 1 >= len(self.calendar):
            return False
        nxt = self.calendar[i + 1]
        return (nxt.year, nxt.month) != (self.calendar[i].year, self.calendar[i].month)

    def _score(self, ticker: str, i: int) -> float | None:
        f = self.feat[ticker]
        if not bool(f["traded"][i]):
            return None          # T일 거래정지
        key = (f"nth_high_{self.cfg.window}" if self.cfg.high_source == "high"
               else f"nth_{self.cfg.window}")
        s = float(f[key][i])
        if not np.isfinite(s):
            return None
        if self.cfg.abs_mom:
            r = float(f[f"ret_{self.cfg.window}"][i])
            if not np.isfinite(r) or r <= 0.0:
                return None
        return s

    def _rank(self, pool: list[str], i: int) -> list[tuple[str, float]]:
        cfg = self.cfg
        scored = []
        for t in pool:
            s = self._score(t, i)
            if s is not None:
                f = self.feat[t]
                v = float(f["value"][i])
                if not np.isfinite(v):
                    v = 0.0
                r = float(f[f"ret_{cfg.window}"][i])
                if not np.isfinite(r):
                    r = -np.inf
                scored.append((t, s, v, r))
        # 근접도(소수 9자리 반올림) 내림차순 → T일 거래대금 내림차순(NotebookLM)
        # → 252일 가격수익률 내림차순(Antigravity) → 종목코드 오름차순
        scored.sort(key=lambda x: (-round(x[1], 9), -x[2], -round(x[3], 9), x[0]))
        return [(t, s) for t, s, _, _ in scored]

    def _issue(self, day: date, ticker: str, reason: str, side: str, qty_pct: float | None = None,
               quantity: int | None = None, **extra) -> Order:
        qty = quantity if quantity is not None else 10**9
        order = Order(side, qty, "MOO", reason=reason, validity="DAY", qty_pct=qty_pct,
                      budget=extra.get("budget"),
                      min_lot_value=extra.get("budget") if side == "BUY" else None)
        order.created_on = day
        row = {"signal_date": day, "ticker": ticker, "reason": reason, "side": side}
        row.update({k: v for k, v in extra.items() if k != "budget"})
        if extra.get("budget") is not None:
            row["budget"] = round(float(extra["budget"]), 2)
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
        self.exit_pending &= held_set

        orders: list[TickerOrder] = []
        exit_today: set[str] = set()

        if not self._is_rebalance_day(i):
            # 월중: 이월 청산(EXIT_PENDING)만 매일 재발주한다.
            for t in held:
                if t in self.exit_pending:
                    orders.append(TickerOrder(t, self._issue(day, t, "EXIT_PENDING", "SELL", qty_pct=1.0)))
            self.signals_by_day[day] = {
                "pool_year": self.calendar[i + 1].year, "exits": [], "entries": [],
                "candidates": [], "free_slots": 0, "n_held": len(held),
                "pool_size": 0, "n_eligible": 0, "target": [],
                "cash": round(float(state.cash), 2), "equity": round(float(state.equity), 2),
            }
            return orders

        pool_next = list(self.pool_by_year.get(self.calendar[i + 1].year, []))
        pool_next_set = set(pool_next)
        ranked = self._rank(pool_next, i)
        if cfg.abs_mom:
            n_scored = sum(1 for t in pool_next if np.isfinite(float(self.feat[t][f"nth_{cfg.window}"][i])))
            self.abs_filtered = n_scored - len(ranked)
        target_pairs = ranked[: cfg.top_n]
        target = [t for t, _ in target_pairs]
        target_set = set(target)
        cutoff_tie = (len(ranked) > cfg.top_n
                      and round(ranked[cfg.top_n - 1][1], 9) == round(ranked[cfg.top_n][1], 9))
        if cutoff_tie:
            self.cutoff_tie_months += 1

        # 1) 청산: 이월 청산 재발주 → 목표 집합 이탈 전량 매도
        for t in held:
            if t in self.exit_pending:
                orders.append(TickerOrder(t, self._issue(day, t, "EXIT_PENDING", "SELL", qty_pct=1.0)))
                exit_today.add(t)
        for t in held:
            if t in exit_today or t in target_set:
                continue
            reason = "EXIT_POOL_DROP" if t not in pool_next_set else "EXIT_REBAL"
            orders.append(TickerOrder(t, self._issue(day, t, reason, "SELL", qty_pct=1.0)))
            self.exit_pending.add(t)
            exit_today.add(t)
            self.exits_issued += 1

        held_after = held_set - exit_today
        new_names = [t for t in target if t not in held_after]
        kept = [t for t in target if t in held_after]

        # 처분 예상 대금(전량 청산 + 등가중 조정 시 초과분)
        est_proceeds = sum(float(state.positions[t].quantity) * float(state.closes.get(t, 0.0))
                           for t in exit_today)
        trim_orders: list[tuple[str, int, float]] = []
        add_orders: list[tuple[str, float]] = []
        if cfg.rebalance == "equal":
            slot_value = float(state.equity) / cfg.top_n
            for t in kept:
                cur_val = float(state.positions[t].quantity) * float(state.closes.get(t, 0.0))
                diff = slot_value - cur_val
                price = float(state.closes.get(t, 0.0))
                if price <= 0:
                    continue
                if diff < 0:
                    qty = int(min(float(state.positions[t].quantity), (cur_val - slot_value) / price))
                    if qty >= 1:
                        trim_orders.append((t, qty, qty * price))
                        est_proceeds += qty * price
                elif diff > price:
                    add_orders.append((t, diff))

        # 2) 매수 예산: 총자산/N 슬롯 상한 + (현금 + 처분 예상 대금×0.995) 안에서 배분
        n_new = len(new_names)
        n_buy = n_new + len(add_orders)
        plan_cash = float(state.cash) + est_proceeds * 0.995
        entry_log: list[dict] = []
        entry_orders: list[tuple[str, float, float]] = []      # (ticker, budget, score)
        score_by_t = {t: s for t, s in ranked}
        if n_buy > 0:
            slot = float(state.equity) / cfg.top_n
            if cfg.rebalance == "equal":
                desired = [slot for _ in new_names] + [d for _, d in add_orders]
            else:
                per = min(slot, plan_cash / n_buy * 0.995)
                desired = [per] * n_buy
            need = sum(desired)
            scale = min(1.0, plan_cash * 0.995 / need) if need > 0 else 1.0
            budgets = [d * scale for d in desired]
            for k, t in enumerate(new_names):
                entry_orders.append((t, budgets[k], score_by_t.get(t, float("nan"))))
            for k, (t, _) in enumerate(add_orders):
                entry_orders.append((t, budgets[n_new + k], score_by_t.get(t, float("nan"))))

        for t, qty, _ in trim_orders:
            orders.append(TickerOrder(t, self._issue(day, t, "REBAL_TRIM", "SELL", quantity=qty)))

        for t, budget, score in entry_orders:
            price = float(state.closes.get(t, 0.0))
            is_new = t not in held_after
            reason = "ENTRY_HIGH" if is_new else "REBAL_ADD"
            if is_new and (price <= 0 or budget < price * 1.05):
                self.entry_skipped_slot += 1
                self.order_log.append({"signal_date": day, "ticker": t, "reason": "ENTRY_SKIP_LOT",
                                       "side": "BUY", "budget": round(budget, 2), "price": price})
                continue
            if budget <= 0:
                continue
            if is_new:
                self.entry_attempts += 1
                self.entries_issued += 1
            orders.append(TickerOrder(t, self._issue(
                day, t, reason, "BUY", budget=budget,
                score=round(float(score), 6) if np.isfinite(score) else None)))
            entry_log.append({"ticker": t, "reason": reason,
                              "score": round(float(score), 6) if np.isfinite(score) else None,
                              "budget": round(budget, 2)})

        self.signals_by_day[day] = {
            "pool_year": self.calendar[i + 1].year,
            "exits": sorted(exit_today),
            "entries": entry_log,
            "candidates": [t for t, _ in ranked],
            "target": target,
            "target_scores": [round(s, 6) for _, s in target_pairs],
            "cutoff_tie": bool(cutoff_tie),
            "free_slots": int(cfg.top_n - len(held_after)),
            "n_held": int(len(held)),
            "pool_size": len(pool_next),
            "n_eligible": len(ranked),
            "cash": round(float(state.cash), 2),
            "equity": round(float(state.equity), 2),
        }
        return orders


class PoolEqualWeight:
    """동일 유니버스 B&H: 매년 첫 거래일에 그 해 풀을 균등 매수(연 1회 교체). 5-1·8·9·10호 승계."""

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
