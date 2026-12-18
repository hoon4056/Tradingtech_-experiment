"""EXP-2026-007 월말·월초 수급 효과(Turn of the Month) — 신호·주문 구현.

원전(Lakonishok & Smidt 1988, McConnell & Xu 2008)의 TOM 4거래일(월 마지막 거래일 −1 +
다음 달 첫 3거래일 +1·+2·+3)을 실험실 시간축(종가 신호 → T+1 시가 MOO)으로 옮긴다.

- 신호는 **거래소 거래일 달력만**으로 결정한다(가격·거래량 데이터를 신호에 쓰지 않는다).
  각 월 M의 마지막 거래일 L(M)을 기준(−1일)으로 한 거래일 전(−2일) 종가에 매수 신호,
  다음 달 +3번째 거래일 종가에 매도 신호를 낸다. 체결은 다음 거래일 시가(각각 −1일, +4일).
- primary 창: −1일 시가 매수 → +1·+2·+3일 보유 → +4일 시가 전량 매도(4세션 노출).
- 변형(사전 선언 민감도, 판정 미사용):
  * academic2   : 학술 한국 정의 2일(−1일 + 첫 거래일): −1일 시가 매수 → +2일 시가 매도
  * first3      : 월초 3거래일만: +1일 시가 매수 → +4일 시가 매도
  * placebo_mid : 위약 — 그 달 10번째 거래일 시가 매수 → 14번째 거래일 시가 매도
  * shift(s)    : 위약 이동 분포용. 기준일 L(M)에서 +s거래일 평탄 이동(s=0이면 primary와 동일)
- 매 창 그 해(매수 체결일이 속한 해)의 PIT 풀 30종목 전원을 균등 매수한다. 종목 선택 없음.
  배정액 per = min(총자산/30, 가용현금/30 × 0.995). per < 1주가격×1.05면 그 종목은스킵하고
  다른 종목에 재배분하지 않는다(고가주 규칙).
- 매수 미체결은 이월 없다(DAY). 청산 미체결(하한가 잠김·거래정지)은 EXIT_PENDING 상태가 되어
  청산될 때까지 매일 종가에 전량 MOO 매도(EXIT_CARRY)를 재발주한다. 최초 청산 주문일로부터
  5거래일을 넘기면 지연 경보(EXIT_CARRY_ALERT)만 기록하고 계속 재시도한다(임의 상각 없음).
- 보유 중(EXIT_PENDING 포함) 종목은 신규 창 매수에서 제외한다. 엔진 체결 루프는 매도를 먼저
  처리하므로, 매도가 미체결이면 실제 현금 한도 안에서만 매수된다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from engine.execution import Order
from engine.portfolio import PortfolioDayState, TickerOrder

EXIT_CARRY_ALERT_DAYS = 5  # 최초 청산 주문일로부터 이 거래일 수를 넘기면 지연 경보
N_STOCKS = 30


@dataclass
class TOMConfig:
    seed: float = 100_000_000.0
    kind: str = "primary"  # primary | academic2 | first3 | placebo_mid | shift
    shift: int = 0
    n_stocks: int = N_STOCKS


def _month_days(calendar: list[date]) -> tuple[dict[tuple[int, int], list[date]], list[tuple[int, int]]]:
    by_month: dict[tuple[int, int], list[date]] = {}
    for d in calendar:
        by_month.setdefault((d.year, d.month), []).append(d)
    return by_month, sorted(by_month)


def build_windows(calendar: list[date], kind: str = "primary", shift: int = 0,
                  start: date | None = None, end: date | None = None) -> list[dict]:
    """거래일 달력 → 창 목록.

    반환 각 항목: {label, kind, buy_signal, entry, sell_signal, exit, pool_year}
    - buy_signal: 매수 신호일(15:30 종가) / entry: 매수 체결일(시가)
    - sell_signal: 매도 신호일(15:30 종가) / exit: 매도 체결일(시가)
    - start/end가 주어지면 entry와 exit가 모두 [start, end] 안에 드는 창만 남긴다(§A15).
    """
    cal = list(calendar)
    idx = {d: i for i, d in enumerate(cal)}
    by_month, months = _month_days(cal)
    windows: list[dict] = []
    for k, ym in enumerate(months):
        days = by_month[ym]
        iL = idx[days[-1]]  # 월 마지막 거래일 = −1일
        label = f"{ym[0]}-{ym[1]:02d}"
        if kind in ("primary", "shift"):
            s = 0 if kind == "primary" else int(shift)
            if iL + s + 4 >= len(cal) or iL + s - 1 < 0:
                continue
            entry = cal[iL + s]
            buy_signal = cal[iL + s - 1]
            sell_signal = cal[iL + s + 3]
            exit_d = cal[iL + s + 4]
        elif kind == "academic2":
            if iL + 2 >= len(cal) or iL - 1 < 0:
                continue
            entry = cal[iL]
            buy_signal = cal[iL - 1]
            sell_signal = cal[iL + 1]
            exit_d = cal[iL + 2]
        elif kind == "first3":
            if iL + 4 >= len(cal):
                continue
            entry = cal[iL + 1]
            buy_signal = cal[iL]
            sell_signal = cal[iL + 3]
            exit_d = cal[iL + 4]
        elif kind == "placebo_mid":
            if len(days) < 14:
                continue
            entry = days[9]       # 10번째 거래일 시가 매수
            buy_signal = days[8]  # 9번째 거래일 종가 신호
            sell_signal = days[12]  # 13번째 거래일 종가 신호
            exit_d = days[13]     # 14번째 거래일 시가 매도
        else:
            raise ValueError(f"unknown window kind: {kind}")
        w = {
            "label": label, "kind": kind,
            "buy_signal": buy_signal, "entry": entry,
            "sell_signal": sell_signal, "exit": exit_d,
            "pool_year": entry.year,
        }
        if start is not None and entry < start:
            continue
        if end is not None and exit_d > end:
            continue
        windows.append(w)
    return windows


class TOMStrategy:
    """TOM — 공용 현금풀, 창마다 PIT 풀 30종목 균등 매수·전량 매도."""

    def __init__(self, cfg: TOMConfig, all_tickers: list[str], calendar: list[date],
                 pool_by_year: dict[int, list[str]], windows: list[dict]):
        self.cfg = cfg
        self.all_tickers = list(all_tickers)
        self.calendar = list(calendar)
        self.cal_idx = {d: i for i, d in enumerate(self.calendar)}
        self.pool_by_year = pool_by_year
        self.windows = list(windows)
        self.buy_by_day: dict[date, dict] = {w["buy_signal"]: w for w in self.windows}
        self.sell_by_day: dict[date, dict] = {w["sell_signal"]: w for w in self.windows}
        self.exit_requested: dict[str, date] = {}  # 청산 주문을 처음 낸 날(EXIT_PENDING 기산점)
        self._positions = None
        self.order_log: list[dict] = []
        self.signals_by_day: dict[date, dict] = {}
        self.entry_attempts = 0
        self.entry_skipped_lot = 0
        self.exit_orders = 0
        self.exit_carry_orders = 0
        self.exit_carry_alert_days = 0
        self.windows_seen: list[dict] = []

    # ------------------------------------------------------------------ hooks
    def on_fill(self, fill: dict) -> None:
        ticker = fill["ticker"]
        if fill["side"] == "SELL":
            pos = self._positions.get(ticker) if self._positions is not None else None
            if pos is None or pos.quantity <= 0:
                self.exit_requested.pop(ticker, None)

    # ----------------------------------------------------------------- decide
    def decide(self, state: PortfolioDayState) -> list[TickerOrder]:
        cfg = self.cfg
        self._positions = state.positions
        day = state.date
        i = self.cal_idx.get(day)
        if i is None or i + 1 >= len(self.calendar):
            return []

        # 이미 팔린 포지션의 청산 상태 정리
        for t in list(self.exit_requested):
            pos = state.positions.get(t)
            if pos is None or pos.quantity <= 0:
                self.exit_requested.pop(t, None)

        held = [t for t in self.all_tickers if state.positions[t].quantity > 0]
        held_set = set(held)
        orders: list[TickerOrder] = []

        # 1) 청산: 오늘 매도 신호인 창의 보유분 + 이월 중(EXIT_PENDING) 포지션
        sell_today: set[str] = set()
        w_sell = self.sell_by_day.get(day)
        if w_sell is not None:
            for t in sorted(held):
                orders.append(TickerOrder(t, Order(
                    "SELL", 0, "MOO", reason="EXIT_TOM", validity="DAY", qty_pct=1.0, created_on=day)))
                self.exit_requested.setdefault(t, day)
                self.exit_orders += 1
                sell_today.add(t)
                self.order_log.append({
                    "signal_date": day, "ticker": t, "side": "SELL", "reason": "EXIT_TOM",
                    "window": w_sell["label"],
                })
        for t in sorted(held):
            if t in sell_today or t not in self.exit_requested:
                continue
            start_day = self.exit_requested[t]
            carry_days = i - self.cal_idx.get(start_day, i)
            if carry_days > EXIT_CARRY_ALERT_DAYS:
                self.exit_carry_alert_days += 1
                self.order_log.append({
                    "signal_date": day, "ticker": t, "side": "SELL",
                    "reason": "EXIT_CARRY_ALERT", "carry_days": int(carry_days),
                })
            orders.append(TickerOrder(t, Order(
                "SELL", 0, "MOO", reason="EXIT_CARRY", validity="DAY", qty_pct=1.0, created_on=day)))
            self.exit_carry_orders += 1
            self.order_log.append({
                "signal_date": day, "ticker": t, "side": "SELL", "reason": "EXIT_CARRY",
                "carry_days": int(carry_days),
            })

        # 2) 신규 매수: 오늘이 어떤 창의 매수 신호일이면 그 해 풀 전원
        w_buy = self.buy_by_day.get(day)
        if w_buy is not None:
            pool = list(self.pool_by_year.get(w_buy["pool_year"], []))
            if w_buy not in self.windows_seen:
                self.windows_seen.append(w_buy)
            per = min(float(state.equity) / cfg.n_stocks,
                      float(state.cash) / cfg.n_stocks * 0.995)
            candidates = [t for t in pool if t not in held_set]
            selected: list[str] = []
            skipped: list[str] = []
            for t in candidates:
                price = float(state.closes.get(t, 0.0) or 0.0)
                if price <= 0:
                    skipped.append(t)
                    self.order_log.append({
                        "signal_date": day, "ticker": t, "side": "BUY", "reason": "ENTRY_NO_PRICE",
                        "window": w_buy["label"],
                    })
                    continue
                if per < price * 1.05:
                    self.entry_skipped_lot += 1
                    skipped.append(t)
                    self.order_log.append({
                        "signal_date": day, "ticker": t, "side": "BUY", "reason": "ENTRY_SKIP_LOT",
                        "window": w_buy["label"], "close": round(price, 2), "allocated": round(per, 0),
                    })
                    continue
                selected.append(t)
                self.entry_attempts += 1
                orders.append(TickerOrder(t, Order(
                    "BUY", 10**9, "MOO", reason="ENTRY_TOM", validity="DAY",
                    budget=per, min_lot_value=per, created_on=day)))
                self.order_log.append({
                    "signal_date": day, "ticker": t, "side": "BUY", "reason": "ENTRY_TOM",
                    "window": w_buy["label"], "close": round(price, 2), "allocated": round(per, 0),
                })
            self.signals_by_day[day] = {
                "window": w_buy["label"],
                "pool": pool,
                "held": sorted(held_set),
                "sell": sorted(sell_today),
                "candidates": candidates,
                "selected": selected,
                "skipped": skipped,
                "per": round(per, 2),
            }
        elif w_sell is not None:
            self.signals_by_day[day] = {"window": w_sell["label"], "held": sorted(held_set),
                                        "sell": sorted(sell_today)}
        return orders
