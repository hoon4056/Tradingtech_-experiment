"""EXP-2026-006 IBS(Internal Bar Strength) 되돌림 — 신호·주문 구현.

원전의 단순 규칙(IBS<=0.2 매수 / IBS>=0.8 매도)을 실험실 시간축(종가 신호 → T+1 시가 MOO)으로
옮기고, 사전 동결한 가정(추세 필터 SMA200, 최대 보유 5거래일, 공용 현금풀 10슬롯)을 적용한다.

- IBS = (종가 - 저가) / (고가 - 저가), 그날 원주가 OHLC. 고가<=저가·거래량 0(정지) 봉은 신호 없음.
- 진입: T일 종가 > SMA200(분할 조정 종가 200거래일 단순이동평균) AND IBS <= entry_ibs → T+1 시가 매수.
- 청산: T일 IBS >= exit_ibs → T+1 시가 매도, 또는 진입 체결일을 1일차로 센 보유거래일이
  max_hold_days 이상이면 T+1 시가 매도. (체결=lambda D0; D_i 종가에서 i+1일차)
- 슬롯: 공용 현금풀 n_slots. 신규 진입 배정액 = T일 총자산 / n_slots.
  같은 날 매도 체결로 비는 슬롯을 포함해 무료 슬롯을 계산하고, 신호가 더 많으면 IBS가 낮은 순
  (동률은 종목코드 오름차순)으로 고른다.
- 청산 이월(EXIT_PENDING): 매도 주문이 미체결(하한가·거래정지)이면 그 포지션은 EXIT_PENDING 상태가
  되어, 조건 재평가 없이 매일 종가에 전량 매도(MOO)를 재발주한다. 최대 5거래일 이월 후 풀리고
  그날 종가의 정상 청산 조건으로 돌아간다(보유>=5거래일이면 그대로 다시 매도 조건).
- 보유기간: 진입 체결일 D를 1일차로 센다. T일 종가 시점 보유거래일 = idx(T) - idx(D) + 1.
  max_hold_days 이상이면 T+1 시가에 매도한다. (5일 설정이면 D~D+4 다섯 세션 노출 후 D+5 시가 매도)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from engine.execution import Order
from engine.portfolio import PortfolioDayState, TickerOrder

MAX_EXIT_CARRY = 5  # 방법론 §3.5: 미체결 주문 최대 5거래일 이월


@dataclass
class IBSConfig:
    seed: float = 100_000_000.0
    n_slots: int = 10
    entry_ibs: float = 0.20
    exit_ibs: float = 0.80
    max_hold_days: int | None = 5
    use_sma200: bool = True
    sma_window: int = 200


def build_ibs_features(raw: pd.DataFrame, share_actions: dict[date, float] | None = None,
                       adj_close: pd.DataFrame | pd.Series | None = None) -> pd.DataFrame:
    """종목 원주가 일봉 → IBS·분할조정 종가·SMA200 지표(지표 전용).

    raw: date(또는 DatetimeIndex), open, high, low, close, volume, value
    share_actions: {권리락일: 비율} — corporate_actions.csv의 SPLIT/BONUS/REVERSE_SPLIT/
    CAPITAL_REDUCTION/MERGER. 폐지 종목(네이버 조정계열)은 비율 조정이 필요 없어 빈 dict다.
    adj_close: Naver(화면) 조정종가 계열(data/adjusted/{t}.csv). 주면 이동평균의 조정종가로
    그 값을 우선 사용한다(방법론 §2.1 지표=Naver 수정주가). 없으면 원주가 종가+수량비율로 만든다.

    분할조정 종가(폴백): adj[t] = adj[t-1] × (close[t] × ratio[t]) / close[t-1].
    배당은 가격 이동평균에 넣지 않는다(이동평균은 통상 가격 기준).
    """
    share_actions = share_actions or {}
    df = raw.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.date
    else:
        df = df.reset_index().rename(columns={df.index.name or "index": "date"})
        df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.sort_values("date").reset_index(drop=True)
    closes = df["close"].astype(float).to_numpy()
    highs = df["high"].astype(float).to_numpy()
    lows = df["low"].astype(float).to_numpy()
    vols = df["volume"].astype(float).to_numpy()
    days = df["date"].tolist()

    adj_map: dict[date, float] = {}
    if adj_close is not None:
        if isinstance(adj_close, pd.DataFrame):
            a = adj_close.copy()
            a["date"] = pd.to_datetime(a["date"]).dt.date
            adj_map = {d: float(c) for d, c in zip(a["date"], a["close"]) if pd.notna(c) and c > 0}
        elif isinstance(adj_close, pd.Series):
            for d, c in adj_close.items():
                dd = d.date() if hasattr(d, "date") else d
                if pd.notna(c) and c > 0:
                    adj_map[dd] = float(c)

    adj = np.empty(len(df), dtype=float)
    for i in range(len(df)):
        if days[i] in adj_map:
            adj[i] = adj_map[days[i]]
        elif i == 0:
            adj[i] = closes[i]
        else:
            prev = closes[i - 1]
            ratio = share_actions.get(days[i], 1.0)
            if prev <= 0:
                adj[i] = adj[i - 1]
            else:
                adj[i] = adj[i - 1] * (closes[i] * ratio) / prev

    ibs = np.full(len(df), np.nan)
    valid = (vols > 0) & (highs > lows) & (lows > 0) & (closes > 0)
    ibs[valid] = (closes[valid] - lows[valid]) / (highs[valid] - lows[valid])

    out = pd.DataFrame({
        "date": days,
        "open": df["open"].astype(float).to_numpy(),
        "high": highs, "low": lows, "close": closes,
        "volume": vols, "value": df["value"].astype(float).to_numpy(),
        "ibs": ibs, "adj_close": adj,
    })
    # SMA200: 200거래일 단순이동평균(유효한 조정종가가 200개 이상일 때만).
    out["sma200"] = out["adj_close"].rolling(200, min_periods=200).mean()
    out["sma_ok"] = out["adj_close"] > out["sma200"]
    return out


def features_by_date(feat: pd.DataFrame) -> dict:
    """전략이 날짜로 바로 찾을 수 있게 date→값 딕셔너리로 변환."""
    return {
        "ibs": dict(zip(feat["date"], feat["ibs"])),
        "sma_ok": dict(zip(feat["date"], feat["sma_ok"].astype(bool))),
        "close": dict(zip(feat["date"], feat["close"])),
    }


class IBSReversionStrategy:
    """IBS 되돌림 — 공용 현금풀·슬롯 제한·T일 종가 신호 → T+1 시가(MOO)."""

    def __init__(self, cfg: IBSConfig, all_tickers: list[str], calendar: list[date],
                 pool_by_year: dict[int, list[str]], features: dict[str, dict]):
        self.cfg = cfg
        self.all_tickers = list(all_tickers)
        self.calendar = list(calendar)
        self.cal_idx = {d: i for i, d in enumerate(self.calendar)}
        self.pool_by_year = pool_by_year
        self.features = features
        self.entry_day: dict[str, date] = {}
        # 청산 주문을 처음 낸 날(이월 5거래일 한도의 기산점). 포지션이 팔리면 지운다.
        self.exit_carry_start: dict[str, date] = {}
        self._positions = None
        self.order_log: list[dict] = []
        self.signals_by_day: dict[date, dict] = {}
        self.pool_used_by_day: dict[date, list[str]] = {}
        self.entry_attempts = 0
        self.entry_skipped_lot = 0
        self.entry_signals_total = 0
        self.entry_signals_unselected = 0
        self.exit_orders = 0
        self.exit_carry_expired = 0

    # ------------------------------------------------------------------ hooks
    def on_fill(self, fill: dict) -> None:
        ticker = fill["ticker"]
        if fill["side"] == "BUY":
            self.entry_day[ticker] = fill["date"]
        else:
            pos = self._positions.get(ticker) if self._positions is not None else None
            if pos is None or pos.quantity == 0:
                self.entry_day.pop(ticker, None)
                self.exit_carry_start.pop(ticker, None)

    # ----------------------------------------------------------------- decide
    def decide(self, state: PortfolioDayState) -> list[TickerOrder]:
        cfg = self.cfg
        self._positions = state.positions
        day = state.date
        i = self.cal_idx.get(day)
        if i is None or i + 1 >= len(self.calendar):
            return []
        nxt = self.calendar[i + 1]
        # 풀은 신호일 T가 속한 해의 풀을 쓴다. 새해 풀은 새해 첫 거래일부터 쓰인다.
        # (예: 12/30 신호는 그 해 풀, 새해 첫 거래일 종가 신호부터 새해 풀 — T 종가와 T+1 시가를 섞지 않음)
        pool = list(self.pool_by_year.get(day.year, []))
        self.pool_used_by_day[day] = pool

        # 보유 상태 정리(폐지 청산 등으로 사라진 포지션)
        for t in self.all_tickers:
            if state.positions[t].quantity <= 0:
                self.entry_day.pop(t, None)
                self.exit_carry_start.pop(t, None)

        held = [t for t in self.all_tickers if state.positions[t].quantity > 0]
        held_set = set(held)

        # 1) 청산 주문
        orders: list[TickerOrder] = []
        sell_tickers: list[str] = []
        sell_reasons: dict[str, str] = {}
        for t in sorted(held):
            f = self.features[t]
            ibs = f["ibs"].get(day)
            ent = self.entry_day.get(t)
            if ent is None:
                # 안전장치: 진입일을 모르면 오늘을 1일차로 본다(정상 경로에선 on_fill이 기록).
                self.entry_day[t] = day
                ent = day
            held_days = i - self.cal_idx[ent] + 1
            exit_ibs = ibs is not None and not np.isnan(ibs) and ibs >= cfg.exit_ibs
            exit_time = cfg.max_hold_days is not None and held_days >= cfg.max_hold_days

            carry = False
            if t in self.exit_carry_start:
                carry_days = i - self.cal_idx.get(self.exit_carry_start[t], i)
                # 방법론 §3.5: 5거래일을 넘긴 이월은 MISSED로 취소하고 그날의 청산 조건으로 다시 판단한다.
                if carry_days <= MAX_EXIT_CARRY:
                    carry = True
                else:
                    self.exit_carry_start.pop(t, None)
                    self.exit_carry_expired += 1
                    self.order_log.append({"signal_date": day, "ticker": t, "event": "EXIT_CARRY_EXPIRED",
                                           "carry_days": int(carry_days)})

            if exit_ibs or exit_time or carry:
                if exit_ibs:
                    reason = "EXIT_IBS"
                elif exit_time:
                    reason = "EXIT_TIME"
                else:
                    reason = "EXIT_CARRY"
                sell_tickers.append(t)
                sell_reasons[t] = reason
                order = Order("SELL", 0, "MOO", reason=reason, validity="DAY", qty_pct=1.0,
                              created_on=day)
                orders.append(TickerOrder(t, order))
                if t not in self.exit_carry_start:
                    self.exit_carry_start[t] = day
                self.exit_orders += 1
                self.order_log.append({
                    "signal_date": day, "ticker": t, "side": "SELL", "reason": reason,
                    "ibs": None if ibs is None or np.isnan(ibs) else round(float(ibs), 4),
                    "held_days": held_days,
                })

        # 2) 신규 진입 후보
        sell_set = set(sell_tickers)
        free_slots = cfg.n_slots - (len(held_set) - len(sell_set))
        candidates: list[tuple[float, str]] = []
        for t in pool:
            if t in held_set or t in sell_set:
                continue
            f = self.features.get(t)
            if f is None:
                continue
            ibs = f["ibs"].get(day)
            if ibs is None or np.isnan(ibs) or ibs > cfg.entry_ibs:
                continue
            if cfg.use_sma200 and not f["sma_ok"].get(day, False):
                continue
            close = float(f["close"].get(day, 0.0) or 0.0)
            if close <= 0 or (t in self.exit_carry_start):
                continue
            candidates.append((float(ibs), t))
        self.entry_signals_total += len(candidates)
        candidates.sort(key=lambda x: (x[0], x[1]))

        selected = candidates[:max(0, free_slots)]
        self.entry_signals_unselected += max(0, len(candidates) - len(selected))
        self.signals_by_day[day] = {
            "pool": pool,
            "held": sorted(held_set),
            "sell": sorted(sell_set),
            "candidates": [t for _, t in candidates],
            "selected": [t for _, t in selected],
            "free_slots": free_slots,
        }

        if not selected:
            return orders

        planned_cash = float(state.cash)
        for t in sell_tickers:
            planned_cash += float(state.positions[t].quantity) * float(state.closes.get(t, 0.0)) * 0.995
        slot_value = float(state.equity) / cfg.n_slots
        per = min(slot_value, planned_cash / len(selected) * 0.995)

        for ibs, t in selected:
            price = float(state.closes.get(t, 0.0) or 0.0)
            if price <= 0 or per < price * 1.05:
                self.entry_skipped_lot += 1
                continue
            self.entry_attempts += 1
            order = Order("BUY", 10**9, "MOO", reason="ENTRY_IBS", validity="DAY",
                          budget=per, min_lot_value=per, created_on=day)
            orders.append(TickerOrder(t, order))
            self.order_log.append({
                "signal_date": day, "ticker": t, "side": "BUY", "reason": "ENTRY_IBS",
                "ibs": round(ibs, 4), "allocated": round(per, 0),
            })
        return orders
