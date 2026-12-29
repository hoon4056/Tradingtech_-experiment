"""EXP-2026-010 저변동성 이상현상(Low Volatility Anomaly, 10호) — 신호·주문 구현.

원전(학술):
- Ang, Hodrick, Xing & Zhang (2006), "The Cross-Section of Volatility and Expected Returns",
  Journal of Finance — 고유변동성이 큰 종목의 기대수익이 낮다.
- Baker, Bradley & Wurgler (2011), "Benchmarks as Limits to Arbitrage: Understanding the
  Low-Volatility Anomaly", Financial Analysts Journal — 저변동성 종목군이 위험조정 수익이 높다.
- Clarke, de Silva & Thorley (2006), "Minimum-Variance Portfolios in the U.S. Equity Market".

실험실 이식(가정은 spec.md §2·§3에 동결):
- 유니버스: 5-1호·8호·9호와 동일한 연 1회 PIT 시가총액 상위 30(KOSPI 20·KOSDAQ 10).
  매 신호일 T의 신호는 **다음 거래일이 속한 해의 풀**을 대상으로 한다(5-1호 승계).
- 신호: 매월 마지막 거래일 T 종가 확정 후, 대상 풀 30종목 중 **직전 W거래일(W+1개 종가 →
  W개 일수익률)** 일수익률의 표본표준편차(ddof=1, 연율화 √252)가 가장 낮은 N종목을 선정한다.
  - 지표 계열: 분할·무상·감자만 반영한 가격지수(현금배당 미반영). 체결·평가는 원주가.
  - 적격: 창의 W+1 거래일 모두 관측이 있고 **매일 거래일(volume>0)**이어야 한다(결측·거래정지일이
    하나라도 있으면 그 달 랭킹에서 제외 — 정지일 0% 수익이 변동성을 낮추는 착시 차단).
  - 동률은 종목코드 오름차순.
  - 민감도용 베타(measure='beta')는 같은 창에서 종목별 시장지수(KOSPI 종목 KOSPI, KOSDAQ 종목
    KOSDAQ — 방법론 §5.3) 일수익률에 대한 OLS 기울기 cov/var. 낮을수록 선호.
- 체결: T+1(익월 첫 거래일) 시가 MOO.
  - 보유 중 새 목표 집합에 없는 종목만 전량 매도(EXIT_REBAL). 다음 해 풀에 없는 종목은
    EXIT_POOL_DROP. 새로 편입되는 종목만 매수(ENTRY_VOL). 보유 중 종목 비중 재조정 없음
    ('교체만', 5-1호 승계 — 원전의 매월 재조정에서 의도적으로 벗어난 변형임을 spec에 공시).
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

WINDOWS = (252, 126, 60)


@dataclass
class LowVolConfig:
    seed: float = 100_000_000.0
    top_n: int = 10
    window: int = 252
    measure: str = "vol"        # "vol" | "beta"
    rebalance: str = "swap"     # "swap"(교체만) | "equal"(매월 등가중 재조정)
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


def build_features(raw: pd.DataFrame, splits: dict[date, float], calendar: list[date],
                   market_returns: dict[str, np.ndarray], market: str) -> dict[str, np.ndarray]:
    """종목별 신호용 배열을 시장 거래일 달력에 정렬해 반환한다(전부 numpy).

    Returns keys: px_close (분할조정 종가), raw_close, volume, traded(거래일 깃발),
    vol_252/vol_126/vol_60 (연율화 실현변동성), beta_252/beta_126/beta_60 (시장지수 베타).
    """
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.date
    raw = raw.set_index("date")
    raw = raw.rename(columns={c: c.lower() for c in raw.columns})
    px_c, _, _ = split_adjusted_series(raw, splits)
    df = pd.DataFrame({
        "px_close": px_c,
        "raw_close": raw["close"].astype(float),
        "volume": raw["volume"].astype(float),
        "value": raw["value"].astype(float) if "value" in raw.columns else np.nan,
    }).reindex(calendar)
    px = df["px_close"].to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float)
    valid = np.isfinite(px) & np.isfinite(vol) & (vol > 0)
    out: dict[str, np.ndarray] = {
        "px_close": px,
        "raw_close": df["raw_close"].to_numpy(dtype=float),
        "volume": vol,
        "value": df["value"].to_numpy(dtype=float),
        "traded": valid,
    }
    n = len(calendar)
    ret = np.full(n, np.nan)
    ret[1:] = np.where(valid[1:] & valid[:-1], px[1:] / px[:-1] - 1.0, np.nan)
    # W+1일이 모두 유효해야 W개 수익률이 완전하다(valid[i-W..i] 전부 True).
    for w in WINDOWS:
        v = np.full(n, np.nan)
        b = np.full(n, np.nan)
        if n > w:
            cs = np.concatenate([[0], np.cumsum(valid.astype(int))])
            full = (cs[w + 1:] - cs[: n - w]) == (w + 1)   # i = w..n-1
            for i in range(w, n):
                if not full[i - w]:
                    continue
                r = ret[i - w + 1: i + 1]
                v[i] = float(np.std(r, ddof=1) * np.sqrt(252.0))
                m = market_returns[market][i - w + 1: i + 1]
                if np.isfinite(m).all():
                    vm = float(np.var(m, ddof=1))
                    if vm > 0:
                        b[i] = float(np.cov(r, m, ddof=1)[0, 1] / vm)
        out[f"vol_{w}"] = v
        out[f"beta_{w}"] = b
    return out


# ------------------------------------------------------------------ 전략
class LowVolPIT:
    """저변동성(또는 최저베타) 하위 N종목 월 1회 리밸런싱. 연 1회 PIT 유니버스, 공용 현금풀."""

    def __init__(self, cfg: LowVolConfig, all_tickers: list[str], calendar: list[date],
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

    # ----------------------------------------------------------------- helpers
    def _is_rebalance_day(self, i: int) -> bool:
        """T가 그 달의 마지막 거래일인가(다음 거래일이 다음 달)."""
        if i + 1 >= len(self.calendar):
            return False
        nxt = self.calendar[i + 1]
        return (nxt.year, nxt.month) != (self.calendar[i].year, self.calendar[i].month)

    def _score(self, ticker: str, i: int) -> float | None:
        f = self.feat[ticker]
        key = f"beta_{self.cfg.window}" if self.cfg.measure == "beta" else f"vol_{self.cfg.window}"
        s = float(f[key][i])
        if not np.isfinite(s):
            return None
        return s

    def _rank(self, pool: list[str], i: int) -> list[tuple[str, float]]:
        scored = []
        for t in pool:
            s = self._score(t, i)
            if s is not None:
                scored.append((t, s))
        scored.sort(key=lambda x: (x[1], x[0]))
        return scored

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
        target_pairs = ranked[: cfg.top_n]
        target = [t for t, _ in target_pairs]
        target_set = set(target)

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
            reason = "ENTRY_VOL" if is_new else "REBAL_ADD"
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
            "free_slots": int(cfg.top_n - len(held_after)),
            "n_held": int(len(held)),
            "pool_size": len(pool_next),
            "n_eligible": len(ranked),
            "cash": round(float(state.cash), 2),
            "equity": round(float(state.equity), 2),
        }
        return orders


class PoolEqualWeight:
    """동일 유니버스 B&H: 매년 첫 거래일에 그 해 풀을 균등 매수(연 1회 교체). 5-1호·8호·9호 승계."""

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
