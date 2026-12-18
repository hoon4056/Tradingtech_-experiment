"""EXP-2026-007 월말·월초 수급 효과(Turn of the Month) — 백테스트 실행·지표·산출물 생성.

사용:
  python3 experiments/EXP-2026-007-turn-of-the-month/run_experiment_6.py --window IS
  python3 experiments/EXP-2026-007-turn-of-the-month/run_experiment_6.py --window IS --variant slots20
  python3 experiments/EXP-2026-007-turn-of-the-month/run_experiment_6.py --window OOS --unseal
  python3 experiments/EXP-2026-007-turn-of-the-month/run_experiment_6.py --window FULL --unseal

봉인 규칙: OOS와 OOS를 포함하는 FULL은 spec.lock이 있고 --unseal이 있을 때만 실행된다.
IS도 spec.lock 동결 뒤에만 실행된다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "EXP-2026-005-dual-momentum-10y"))

from engine import config as ECONFIG  # noqa: E402
from engine import metrics as M  # noqa: E402
from engine.corporate_actions import CorporateAction, dividend_cash  # noqa: E402
from engine.execution import Bar, ExecutionContext  # noqa: E402
from engine.portfolio import PortfolioEngine  # noqa: E402
from strategy_tom import TOMConfig, TOMStrategy, build_windows  # noqa: E402
from strategy_dual_momentum_10y import PoolEqualWeight  # noqa: E402

EXP = "EXP-2026-007-turn-of-the-month"
DATA = HERE / "data"
SEED = 100_000_000.0
IS = (date(2021, 12, 1), date(2025, 11, 30))
OOS = (date(2025, 12, 1), date(2026, 11, 30))
FULL = (date(2021, 12, 1), date(2026, 11, 30))
WINDOWS = {"IS": IS, "OOS": OOS, "FULL": FULL}
VARIANTS = {
    "primary": {"kind": "primary", "shift": 0},
    "academic2": {"kind": "academic2", "shift": 0},
    "first3": {"kind": "first3", "shift": 0},
    "placebo_mid": {"kind": "placebo_mid", "shift": 0},
    "shift": {"kind": "shift", "shift": 0},  # --shift N 으로 위약 이동 분포(진단용)
}
PLACEBO_SHIFTS = list(range(0, 16))
POOL_YEARS = list(range(2021, 2027))
SHARE_TYPES = {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"}

CAND = {c["Code"]: c for c in json.loads((DATA / "candidates.json").read_text(encoding="utf-8"))}
_POOLS_ALL = json.loads((DATA / "universe_pit_mcap.json").read_text(encoding="utf-8"))
POOL_BY_YEAR = {p["year"]: [x["ticker"] for x in p["picks"]] for p in _POOLS_ALL if p["year"] in POOL_YEARS}
POOLS_META = {p["year"]: p for p in _POOLS_ALL if p["year"] in POOL_YEARS}
ALL_TICKERS = sorted({t for pool in POOL_BY_YEAR.values() for t in pool})
MARKETS = {t: CAND[t]["market"] for t in ALL_TICKERS}
NAMES = {t: CAND[t]["Name"] for t in ALL_TICKERS}
STATUS = {t: CAND[t]["status"] for t in ALL_TICKERS}


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return ""


# --------------------------------------------------------------------------- data
def load_calendar() -> list[date]:
    idx = pd.read_csv(DATA / "index5" / "KOSPI.csv", parse_dates=["date"])
    return [d.date() for d in idx["date"]]


def load_raw(ticker: str) -> pd.DataFrame:
    return pd.read_csv(DATA / "raw5" / f"{ticker}.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)


def load_actions() -> list[CorporateAction]:
    df = pd.read_csv(HERE / "corporate_actions.csv", dtype=str).fillna("")
    out: list[CorporateAction] = []
    for r in df.itertuples():
        if r.ticker not in ALL_TICKERS:
            continue
        out.append(CorporateAction(
            date=pd.Timestamp(r.date).date(), ticker=r.ticker, type=r.type,
            ratio=float(r.ratio) if r.ratio else 1.0,
            cash_per_share=float(r.cash_per_share) if r.cash_per_share else 0.0,
            payment_date=pd.Timestamp(r.payment_date).date() if r.payment_date else None,
            source=r.source,
        ))
    dl = pd.read_csv(HERE / "delistings.csv", dtype=str).fillna("")
    for r in dl.itertuples():
        if r.ticker not in ALL_TICKERS:
            continue
        raw = load_raw(r.ticker)
        last_close = float(raw.iloc[-1]["close"])
        merger = any(k in r.reason for k in ("합병", "지주회사", "완전자회사", "공개매수", "상장폐지 신청"))
        out.append(CorporateAction(
            date=pd.Timestamp(r.date).date(), ticker=r.ticker, type="DELISTING", ratio=1.0,
            cash_per_share=last_close if merger else 0.0,
            source=f"{r.reason} / {'합병 청산' if merger else '-90% 상각'}",
        ))
    return out


def _share_action_map(actions: list[CorporateAction]) -> dict[str, dict[date, float]]:
    m: dict[str, dict[date, float]] = defaultdict(dict)
    for a in actions:
        if a.type in SHARE_TYPES and a.ratio:
            m[a.ticker][a.date] = a.ratio
    return m


def build_bars(ticker: str, calendar: list[date], start: date, end: date) -> list[Bar]:
    raw = load_raw(ticker)
    by_day = {d.date(): r for d, r in zip(raw["date"], raw.itertuples())}
    before = raw[raw["date"] < pd.Timestamp(start)]
    prev_close = float(before.iloc[-1]["close"]) if not before.empty else None
    bars: list[Bar] = []
    for day in calendar:
        if day < start or day > end:
            continue
        row = by_day.get(day)
        if row is None or row.volume <= 0 or row.open <= 0:
            if prev_close is None:
                continue
            bars.append(Bar(day, prev_close, prev_close, prev_close, prev_close, 0.0,
                            prev_close=prev_close, suspended=True))
            continue
        bars.append(Bar(day, float(row.open), float(row.high), float(row.low), float(row.close),
                        float(row.volume), prev_close=prev_close))
        prev_close = float(row.close)
    return bars


def liquidity_caps(bars: dict[str, list[Bar]]) -> dict[str, dict[date, int]]:
    caps: dict[str, dict[date, int]] = {}
    for ticker, series in bars.items():
        volumes: deque = deque(maxlen=20)
        caps[ticker] = {}
        for bar in series:
            if volumes:
                median = float(np.median(list(volumes)))
                caps[ticker][bar.date] = max(1, int(median * 0.01))
            volumes.append(bar.volume)
    return caps


def _tier_rate(median_value: float) -> float:
    for threshold, rate, _grade in ECONFIG.SLIPPAGE_TIERS:
        if median_value >= threshold:
            return rate
    return 0.0015


def build_slippage_schedule(tickers: list[str], calendar: list[date]) -> dict[str, dict[date, float]]:
    """실행일 d의 슬리피지 = 직전 20거래일(전일까지)의 중위 일평균 거래대금 등급(방법론 §4.3).

    신호일 T 종가에 알 수 있는 값만 쓴다(T+1 시가 실행).
    """
    value_by_ticker = {}
    for t in tickers:
        raw = load_raw(t)
        value_by_ticker[t] = {d.date(): float(v) for d, v in zip(raw["date"], raw["value"])}
    out: dict[str, dict[date, float]] = {}
    for t in tickers:
        buf: deque = deque(maxlen=20)
        sched: dict[date, float] = {}
        vals = value_by_ticker[t]
        for d in calendar:
            med = float(np.median(list(buf))) if buf else 0.0
            sched[d] = _tier_rate(med)
            buf.append(vals.get(d, 0.0))
        out[t] = sched
    return out


# ------------------------------------------------------------------ shared state
CALENDAR = load_calendar()
CAL_IDX = {d: i for i, d in enumerate(CALENDAR)}
ACTIONS = load_actions()
SHARE_MAP = _share_action_map(ACTIONS)
RAW_CACHE = {t: load_raw(t) for t in ALL_TICKERS}
RAW_OPENS = {t: {d.date(): float(o) for d, o in zip(RAW_CACHE[t]["date"], RAW_CACHE[t]["open"])} for t in ALL_TICKERS}
RAW_RANGE = {
    t: {d.date(): (float(lo), float(hi), float(vo)) for d, lo, hi, vo in
        zip(RAW_CACHE[t]["date"], RAW_CACHE[t]["low"], RAW_CACHE[t]["high"], RAW_CACHE[t]["volume"])}
    for t in ALL_TICKERS
}
SLIPPAGE_SCHEDULE = build_slippage_schedule(ALL_TICKERS, CALENDAR)


def load_index(symbol: str, calendar: list[date], start: date, end: date) -> pd.Series:
    idx = pd.read_csv(DATA / "index5" / f"{symbol}.csv", parse_dates=["date"])
    idx["date"] = idx["date"].dt.date
    s = idx.set_index("date")["close"]
    days = [d for d in calendar if start <= d <= end]
    return s.reindex(days).ffill()


def composite_index(start: date, end: date, calendar: list[date], weights: dict[str, float],
                    dates: list[date] | None = None) -> pd.Series:
    k = load_index("KOSPI", calendar, start, end)
    q = load_index("KOSDAQ", calendar, start, end)
    r = weights["KOSPI"] * k.pct_change().fillna(0) + weights["KOSDAQ"] * q.pct_change().fillna(0)
    nav = (1 + r).cumprod() * 1000
    nav.iloc[0] = 1000.0
    if dates is not None:
        nav = nav.reindex(dates)
    return nav


# --------------------------------------------------------------------------- run
@dataclass
class RunOutput:
    window: str
    variant: str
    daily: pd.DataFrame
    by_asset: pd.DataFrame
    fills: list[dict]
    missed: list[dict]
    expired: list[dict]
    cash_flows: list[dict]
    order_log: list[dict]
    strategy: TOMStrategy
    liquidity_notes: list[dict]
    signal_day: date
    windows: list[dict]


def _config(variant: str, shift: int | None = None) -> TOMConfig:
    v = VARIANTS[variant]
    return TOMConfig(seed=SEED, kind=v["kind"], shift=v["shift"] if shift is None else int(shift), n_stocks=30)


def run_window(window: str, variant: str, shift: int | None = None) -> RunOutput:
    start, end = WINDOWS[window]
    calendar = CALENDAR
    prior = [d for d in calendar if d < start]
    signal_day = prior[-1]
    bars = {t: build_bars(t, calendar, signal_day, end) for t in ALL_TICKERS}
    ctx = {t: ExecutionContext(market=MARKETS[t], instrument="STOCK", slippage_rate=ECONFIG.DEFAULT_SLIPPAGE_RATE)
           for t in ALL_TICKERS}
    engine_cal = [d for d in calendar if signal_day <= d <= end]
    engine = PortfolioEngine(
        bars,
        calendar=engine_cal,
        cash=SEED,
        ctx=ctx,
        mode="cash_pool",
        corporate_actions=ACTIONS,
        liquidity_caps=liquidity_caps(bars),
        slippage_schedule=SLIPPAGE_SCHEDULE,
    )
    cfg = _config(variant, shift)
    windows = build_windows(calendar, kind=cfg.kind, shift=cfg.shift, start=start, end=end)
    strat = TOMStrategy(cfg, ALL_TICKERS, engine_cal, POOL_BY_YEAR, windows)
    result = engine.run(strat)
    daily = pd.DataFrame(result.daily)
    daily["nav_index"] = daily["equity"] / SEED * 1000
    return RunOutput(window, variant, daily, pd.DataFrame(result.daily_by_asset), result.fills,
                     result.missed, result.expired, result.cash_flows, strat.order_log, strat,
                     result.liquidity_notes, signal_day, windows)


def run_bh(window: str) -> pd.DataFrame:
    start, end = WINDOWS[window]
    calendar = CALENDAR
    prior = [d for d in calendar if d < start]
    signal_day = prior[-1]
    bars = {t: build_bars(t, calendar, signal_day, end) for t in ALL_TICKERS}
    ctx = {t: ExecutionContext(market=MARKETS[t], instrument="STOCK", slippage_rate=ECONFIG.DEFAULT_SLIPPAGE_RATE)
           for t in ALL_TICKERS}
    engine = PortfolioEngine(bars, calendar=[d for d in calendar if signal_day <= d <= end], cash=SEED,
                             ctx=ctx, corporate_actions=ACTIONS, liquidity_caps=liquidity_caps(bars),
                             slippage_schedule=SLIPPAGE_SCHEDULE)
    in_window = [d for d in calendar if start <= d <= end]
    first_days: dict[int, date] = {}
    for d in in_window:
        first_days.setdefault(d.year, d)
    strat = PoolEqualWeight(POOL_BY_YEAR, set(first_days.values()), min(first_days.values()))
    result = engine.run(strat)
    daily = pd.DataFrame(result.daily)
    daily["nav_index"] = daily["equity"] / SEED * 1000
    daily.attrs["costs"] = {
        "commission": sum(f["commission"] for f in result.fills),
        "tax": sum(f["tax"] for f in result.fills),
        "slippage": sum(f["slippage_cost"] for f in result.fills),
    }
    return daily


# ----------------------------------------------------------------------- trades
def build_trade_log(out: RunOutput) -> tuple[pd.DataFrame, list[dict]]:
    lots: dict[str, deque] = defaultdict(deque)
    rows: list[dict] = []
    closed_lots: list[dict] = []
    seq = 0
    lot_seq = 0
    daily = out.daily.copy()
    daily["date"] = [d.date() if hasattr(d, "date") else d for d in daily["date"]]
    daily = daily.set_index("date")

    share_actions = [a for a in ACTIONS if a.type in SHARE_TYPES]
    delist_actions = [a for a in ACTIONS if a.type == "DELISTING"]
    events: list[tuple[date, int, str, object]] = []
    for a in share_actions + delist_actions:
        events.append((a.date, 0, "ACTION", a))
    for f in out.fills:
        events.append((f["date"], 1, "FILL", f))
    events.sort(key=lambda e: (e[0], e[1], getattr(e[3], "ticker", "")))

    def _close_lot(lot: dict, take: int, exit_date: date, exit_gross_per_share: float,
                   exit_price: float, exit_reason: str) -> tuple[float, str]:
        """로트의 일부/전부를 청산한다. 같은 로트의 부분 청산은 한 청산 포지션으로 합산한다."""
        nonlocal lot_seq
        entry_open = lot["entry_open_raw"]
        exit_open = float(RAW_OPENS[lot["ticker"]].get(exit_date, exit_gross_per_share))
        gross_pnl_raw = (exit_open - entry_open) * take
        pnl = (exit_gross_per_share - lot["unit_cost"]) * take
        cost_won = gross_pnl_raw - pnl
        entry_cost = lot["unit_cost"] * take
        idx = lot.get("closed_idx")
        if idx is None:
            lot_seq += 1
            idx = len(closed_lots)
            lot["closed_idx"] = idx
            lot["closed_exit_open_sum"] = 0.0
            lot["closed_exit_fill_sum"] = 0.0
            lot["closed_exit_net_sum"] = 0.0
            closed_lots.append({
                "lot_id": f"{lot['ticker']}-L{lot_seq}",
                "ticker": lot["ticker"], "name": NAMES[lot["ticker"]],
                "entry_date": lot["entry_date"], "exit_date": exit_date,
                "quantity": 0,
                "entry_price_fill": round(lot["entry_fill_price"], 2),
                "exit_price_fill": 0.0,
                "entry_open_raw": round(entry_open, 2), "exit_open_raw": 0.0,
                "pnl": 0.0, "entry_cost": 0.0,
                "net_return": 0.0, "gross_return_raw": 0.0,
                "cost_won": 0.0, "cost_pct": 0.0,
                "days_held_calendar": 0, "days_held_trading": 0,
                "exit_reason": exit_reason,
                "exit_gross_per_share": 0.0,
                "partial_exit_count": 0,
            })
        rec = closed_lots[idx]
        rec["quantity"] += take
        rec["pnl"] += pnl
        rec["entry_cost"] += entry_cost
        rec["cost_won"] += cost_won
        rec["partial_exit_count"] += 1
        lot["closed_exit_open_sum"] += exit_open * take
        lot["closed_exit_fill_sum"] += exit_price * take
        lot["closed_exit_net_sum"] += exit_gross_per_share * take
        qty = rec["quantity"]
        rec["exit_date"] = exit_date
        rec["exit_price_fill"] = round(lot["closed_exit_fill_sum"] / qty, 2)
        rec["exit_open_raw"] = round(lot["closed_exit_open_sum"] / qty, 2)
        rec["exit_gross_per_share"] = lot["closed_exit_net_sum"] / qty
        rec["net_return"] = rec["pnl"] / rec["entry_cost"] if rec["entry_cost"] else 0.0
        rec["gross_return_raw"] = (lot["closed_exit_open_sum"] / qty) / entry_open - 1 if entry_open > 0 else 0.0
        rec["cost_pct"] = rec["cost_won"] / (entry_open * qty) if entry_open > 0 else 0.0
        rec["days_held_calendar"] = (exit_date - rec["entry_date"]).days
        rec["days_held_trading"] = CAL_IDX.get(exit_date, 0) - CAL_IDX.get(rec["entry_date"], 0)
        if rec["partial_exit_count"] == 1:
            rec["exit_reason"] = exit_reason
        return pnl, rec["lot_id"]

    for day, _, kind, obj in events:
        if kind == "ACTION":
            a = obj
            if a.type == "DELISTING":
                if lots[a.ticker]:
                    qty_total = sum(l["qty"] for l in lots[a.ticker])
                    per_share = a.cash_per_share if a.cash_per_share > 0 else \
                        float(RAW_CACHE[a.ticker]["close"].iloc[-1]) * 0.10
                    proceeds = int(qty_total * per_share)
                    reason = "DELISTING_CASHOUT" if a.cash_per_share > 0 else "DELISTING_WRITEOFF"
                    realized = 0.0
                    while lots[a.ticker]:
                        lot = lots[a.ticker].popleft()
                        take = lot["qty"]
                        share_proceeds = proceeds * take / qty_total if qty_total else 0.0
                        net_per_share = share_proceeds / take if take else 0.0
                        pnl_part, _lid = _close_lot(lot, take, day, net_per_share, net_per_share, reason)
                        realized += pnl_part
                    seq += 1
                    rows.append({
                        "date": day, "exp_id": EXP, "variant": out.variant, "window": out.window,
                        "ticker": a.ticker, "name": NAMES[a.ticker], "seq": seq, "side": "SELL",
                        "reason_tag": reason, "order_type": "MOO", "signal_date": day,
                        "order_price": "", "fill_price": round(per_share, 2), "quantity": qty_total,
                        "gross_amount": proceeds, "commission": 0, "tax": 0, "slippage_cost": 0,
                        "net_cash_flow": proceeds, "realized_pnl": round(realized, 2),
                        "position_id": f"{a.ticker}-P", "lot_id": "",
                        "cash_after": round(float(daily.loc[day, "cash"]), 2) if day in daily.index else "",
                        "equity_after": round(float(daily.loc[day, "equity"]), 2) if day in daily.index else "",
                        "note": f"delisting forced close ({a.source})",
                    })
                continue
            # 주식분할·무상증자·감자·합병 비율: 보유 로트 수량·단가·진입원가 조정
            ratio = a.ratio
            if not ratio or ratio <= 0 or not lots[a.ticker]:
                continue
            before = sum(l["qty"] for l in lots[a.ticker])
            target = int(before * ratio)
            for lot in lots[a.ticker]:
                lot["qty"] = int(lot["qty"] * ratio)
                lot["unit_cost"] /= ratio
                lot["entry_open_raw"] /= ratio
                lot["entry_fill_price"] /= ratio
            diff = target - sum(l["qty"] for l in lots[a.ticker])
            if diff and lots[a.ticker]:
                lots[a.ticker][0]["qty"] += diff
            continue

        f = obj
        ticker = f["ticker"]
        seq += 1
        realized = 0.0
        lot_ids = []
        if f["side"] == "BUY":
            unit = (f["gross_amount"] + f["commission"]) / f["quantity"]
            lots[ticker].append({
                "ticker": ticker, "qty": int(f["quantity"]), "unit_cost": unit,
                "entry_date": f["date"], "entry_fill_price": float(f["price"]),
                "entry_open_raw": float(RAW_OPENS[ticker].get(f["date"], f["price"])),
            })
        else:
            remaining = int(f["quantity"])
            net_per_share = (f["gross_amount"] - f["commission"] - f["tax"]) / f["quantity"]
            while remaining > 0 and lots[ticker]:
                lot = lots[ticker][0]
                take = min(remaining, lot["qty"])
                pnl_part, lid = _close_lot(lot, take, f["date"], net_per_share, float(f["price"]), f["reason"])
                realized += pnl_part
                lot_ids.append(lid)
                lot["qty"] -= take
                remaining -= take
                if lot["qty"] == 0:
                    lots[ticker].popleft()
            if remaining > 0:
                raise AssertionError(f"{ticker} {f['date']}: 매도 수량 초과")
        rows.append({
            "date": f["date"], "exp_id": EXP, "variant": out.variant, "window": out.window,
            "ticker": ticker, "name": NAMES[ticker], "seq": seq, "side": f["side"],
            "reason_tag": f["reason"], "order_type": f["order_type"],
            "signal_date": f["signal_date"], "order_price": f["order_price"],
            "fill_price": f["price"], "quantity": f["quantity"],
            "gross_amount": f["gross_amount"], "commission": f["commission"], "tax": f["tax"],
            "slippage_cost": f["slippage_cost"], "net_cash_flow": f["net_cash_flow"],
            "realized_pnl": round(realized, 2) if f["side"] == "SELL" else 0.0,
            "position_id": f"{ticker}-P", "lot_id": ";".join(lot_ids),
            "cash_after": round(float(daily.loc[day, "cash"]), 2) if day in daily.index else "",
            "equity_after": round(float(daily.loc[day, "equity"]), 2) if day in daily.index else "",
            "note": "",
        })
    return pd.DataFrame(rows), closed_lots


# ---------------------------------------------------------------------- metrics
def series_metrics(equity: pd.Series, dates: list[date], bench: pd.Series | None = None) -> dict:
    eq = equity.astype(float).tolist()
    rets = M.daily_returns(eq)
    out = {
        "total_return": M.total_return(eq),
        "cagr": M.cagr(eq, dates),
        "volatility": M.volatility(rets),
        "sharpe": M.sharpe(rets),
        "sharpe_rf3": M.sharpe(rets, rf_annual=0.03),
        "sortino": M.sortino(rets),
        "mdd": M.max_drawdown(eq)["mdd"],
        "longest_recovery": M.longest_recovery(eq, dates),
        "calmar": M.calmar(M.cagr(eq, dates), M.max_drawdown(eq)["mdd"]),
        "years": (dates[-1] - dates[0]).days / 365.25,
    }
    if bench is not None and len(bench) == len(eq):
        b = bench.astype(float).tolist()
        out["bench_cagr"] = M.cagr(b, dates)
        out["alpha_vs_bench"] = out["cagr"] - out["bench_cagr"]
        out["capm_alpha"] = M.capm_alpha(rets, M.daily_returns(b))
        out["bench_mdd"] = M.max_drawdown(b)["mdd"]
        out["corr"] = float(np.corrcoef(rets, M.daily_returns(b))[0, 1]) if len(rets) > 2 else 0.0
    return out


def cost_breakdown(trades: pd.DataFrame, out: RunOutput, closed_lots: list[dict]) -> dict:
    fills = out.fills
    buys = [f for f in fills if f["side"] == "BUY"]
    sells = [f for f in fills if f["side"] == "SELL"]
    commission = float(sum(f["commission"] for f in fills))
    tax = float(sum(f["tax"] for f in fills))
    slippage = float(sum(f["slippage_cost"] for f in fills))
    total_cost = commission + tax + slippage
    final_equity = float(out.daily["equity"].iloc[-1])
    pnls = [c["pnl"] for c in closed_lots]
    net_rets = [c["net_return"] for c in closed_lots]
    gross_rets = [c["gross_return_raw"] for c in closed_lots]
    cost_wons = [c["cost_won"] for c in closed_lots]
    entry_costs = [c["entry_cost"] for c in closed_lots]
    raw_cost_base = [c["entry_open_raw"] * c["quantity"] for c in closed_lots]
    n = len(closed_lots)
    return {
        "commission": commission, "tax": tax, "slippage": slippage, "total_cost": total_cost,
        "total_cost_pct_of_seed": total_cost / SEED,
        "buy_turnover": float(sum(f["gross_amount"] for f in buys)),
        "sell_turnover": float(sum(f["gross_amount"] for f in sells)),
        "buy_fills": len(buys), "sell_fills": len(sells),
        "closed_trades": n,
        "cost_per_closed_trade_won": float(np.mean(cost_wons)) if n else 0.0,
        "cost_pct_of_entry": float(sum(cost_wons) / sum(raw_cost_base)) if raw_cost_base and sum(raw_cost_base) else 0.0,
        "gross_expectancy_pct": float(np.mean(gross_rets)) if n else 0.0,
        "net_expectancy_pct": float(np.mean(net_rets)) if n else 0.0,
        "net_expectancy_won": float(np.mean(pnls)) if n else 0.0,
        "realized_net": float(sum(pnls)),
        "net_pnl": final_equity - SEED,
        "dividends_net": float(sum(c["amount"] for c in out.cash_flows if c["type"] == "DIVIDEND")),
        "delisting_flows": float(sum(c["amount"] for c in out.cash_flows if c["type"].startswith("DELISTING"))),
    }


def exposure_stats(out: RunOutput, trades: pd.DataFrame) -> dict:
    daily = out.daily.copy()
    months = pd.to_datetime(daily["date"]).dt.to_period("M")
    open_pos = daily["open_positions"]
    cash_w = daily["cash_weight"]
    buys = trades[trades["side"] == "BUY"] if not trades.empty else pd.DataFrame()
    month_open = open_pos.groupby(months).mean()
    return {
        "months_fully_cash": int((month_open < 0.5).sum()),
        "months_total": int(len(month_open)),
        "avg_positions": float(open_pos.mean()),
        "max_positions": int(open_pos.max()),
        "avg_cash_weight": float(cash_w.mean()),
        "months_avg_cash": float(cash_w.groupby(months).mean().mean()) if len(cash_w) else 0.0,
        "distinct_names_held": int(buys["ticker"].nunique()) if not buys.empty else 0,
    }


def verification(out: RunOutput, n_slots: int = 30) -> dict:
    daily = out.daily
    violations = 0
    for f in out.fills:
        t = f["ticker"]
        rng = RAW_RANGE.get(t, {}).get(f["date"])
        if rng is None:
            continue
        lo, hi, vol = rng
        if f["price"] < lo - 1 or f["price"] > hi + 1:
            violations += 1
    recon = float((daily["equity"] - (daily["cash"] + daily["market_value"])).abs().max())
    filled = len(out.fills)
    missed = list(out.missed)
    expired = len([e for e in out.expired if e["reason"] == "DAY_EXPIRED"])
    return {
        "cash_negative_count": int((daily["cash"] < -1e-6).sum()),
        "trade_equity_reconciled": bool(recon < 1.0),
        "equity_reconcile_max_abs": recon,
        "price_range_violations": violations,
        "fills": filled,
        "execution_failures": len(missed),
        "execution_failure_rate": len(missed) / (filled + len(missed)) if filled + len(missed) else 0.0,
        "day_expired": expired,
        "order_fill_rate": filled / (filled + len(missed) + expired) if filled + len(missed) + expired else 0.0,
        "liquidity_notes": len(out.liquidity_notes),
        "limit_up_rejects": sum(1 for m in missed if m["reason"] == "REJECTED_LIMIT_UP"),
        "limit_down_exit_rejects": sum(1 for m in missed if m["reason"] == "REJECTED_LIMIT_DOWN"),
        "suspended_misses": sum(1 for m in missed if m["reason"] == "REJECTED_SUSPENDED"),
        "no_cash_rejects": sum(1 for m in missed if m["reason"] == "REJECTED_NO_CASH"),
        "lot_too_small": sum(1 for m in missed if m["reason"] == "SKIPPED_LOT_TOO_SMALL"),
        "missed_by_reason": dict(Counter(m["reason"] for m in missed)),
        "entry_attempts": int(getattr(out.strategy, "entry_attempts", 0)),
        "entry_skipped_lot": int(getattr(out.strategy, "entry_skipped_lot", 0)),
        "exit_orders": int(getattr(out.strategy, "exit_orders", 0)),
        "exit_carry_orders": int(getattr(out.strategy, "exit_carry_orders", 0)),
        "exit_carry_alert_days": int(getattr(out.strategy, "exit_carry_alert_days", 0)),
        "windows_traded": int(len(out.windows)),
        "max_open_positions": int(daily["open_positions"].max()),
        "over_30_positions_days": int((daily["open_positions"] > n_slots).sum()),
    }


def window_table(out: RunOutput, closed_lots: list[dict]) -> pd.DataFrame:
    """창(월) 단위 포트폴리오 수익률·비용·배당 표.

    - net_return: (종목별 실현손익 + 귀속 배당 세후) / 원시 진입가치 합.
    - gross_return_raw: (원시 시가−진입 시가 손익 + 귀속 배당 세전) / 원시 진입가치 합(비용 전).
    - cost_pct: (수수료+거래세+슬리피지) / 원시 진입가치 합.
    - equity_return: 계좌 NAV 기준(신호일 종가 → 청산일 종가).
    - 귀속 배당: 배당락일이 (진입일, 청산일] 안에 있고 직전 거래일 종가 보유 수량이 있을 때만.
    """
    d = out.daily.copy()
    d["date"] = [x.date() if hasattr(x, "date") else x for x in d["date"]]
    d = d.set_index("date")
    ba = out.by_asset.copy()
    ba["date"] = [x.date() if hasattr(x, "date") else x for x in ba["date"]]
    qty_at = {(r.date, r.ticker): int(r.quantity) for r in ba.itertuples()}
    div_actions = [a for a in ACTIONS if a.type == "DIVIDEND"]
    rows = []
    for w in out.windows:
        lots = [c for c in closed_lots if c["entry_date"] == w["entry"]]
        entry_val = float(sum(c["entry_open_raw"] * c["quantity"] for c in lots))
        gross_pnl = float(sum((c["exit_open_raw"] - c["entry_open_raw"]) * c["quantity"] for c in lots))
        cost = float(sum(c["cost_won"] for c in lots))
        pnl = float(sum(c["pnl"] for c in lots))
        tick = {c["ticker"] for c in lots}
        div_gross = div_net = 0.0
        div_events = 0
        for a in div_actions:
            if a.ticker in tick and w["entry"] < a.date <= w["exit"]:
                ci = CAL_IDX.get(a.date)
                if ci is None or ci == 0:
                    continue
                prev_day = CALENDAR[ci - 1]
                qty = qty_at.get((prev_day, a.ticker), 0)
                if qty > 0:
                    dc = dividend_cash(qty, a, 0.154)
                    div_gross += dc["gross"]
                    div_net += dc["net"]
                    div_events += 1
        base = float(d.loc[w["buy_signal"], "equity"]) if w["buy_signal"] in d.index else float("nan")
        end_eq = float(d.loc[w["exit"], "equity"]) if w["exit"] in d.index else float("nan")
        span = [x for x in d.index if w["entry"] <= x <= w["exit"]]
        inv_w = float(np.mean([1.0 - d.loc[x, "cash_weight"] for x in span])) if span else float("nan")
        exits = [c["exit_date"] for c in lots]
        lag = max([CAL_IDX.get(e, 0) - CAL_IDX.get(w["exit"], 0) for e in exits], default=0)
        skipped = sum(1 for o in out.order_log
                      if o.get("reason") == "ENTRY_SKIP_LOT" and o.get("window") == w["label"])
        attempts = sum(1 for o in out.order_log
                       if o.get("reason") == "ENTRY_TOM" and o.get("window") == w["label"])
        rows.append({
            "window": w["label"], "kind": w["kind"],
            "buy_signal": w["buy_signal"], "entry": w["entry"],
            "sell_signal": w["sell_signal"], "exit": w["exit"],
            "month": w["entry"].month,
            "n_attempted": int(attempts), "n_lots": int(len(lots)), "n_skipped_lot": int(skipped),
            "entry_value_raw": round(entry_val, 2),
            "gross_pnl_raw": round(gross_pnl, 2),
            "dividend_events": int(div_events), "dividend_gross": round(div_gross, 2), "dividend_net": round(div_net, 2),
            "cost_won": round(cost, 2), "net_pnl": round(pnl + div_net, 2),
            "gross_return_raw": (gross_pnl + div_gross) / entry_val if entry_val > 0 else float("nan"),
            "cost_pct": cost / entry_val if entry_val > 0 else float("nan"),
            "net_return": (pnl + div_net) / entry_val if entry_val > 0 else float("nan"),
            "equity_return": (end_eq / base - 1.0) if base and base > 0 else float("nan"),
            "invested_weight": inv_w,
            "max_exit_lag_td": int(lag),
            "win": bool((pnl + div_net) > 0) if entry_val > 0 else False,
        })
    return pd.DataFrame(rows)


def window_stats(wt: pd.DataFrame) -> dict:
    if wt.empty:
        return {}
    net = wt["net_return"].astype(float)
    gross = wt["gross_return_raw"].astype(float)
    cost = wt["cost_pct"].astype(float)
    n = int(len(wt))
    sd = float(net.std(ddof=1)) if n > 1 else 0.0
    t_stat = float(net.mean() / (sd / np.sqrt(n))) if sd > 0 else 0.0
    dec = wt[wt["month"] == 12]
    non = wt[wt["month"] != 12]
    return {
        "n_windows": n,
        "mean_net_return": float(net.mean()), "median_net_return": float(net.median()),
        "std_net_return": sd, "t_stat_net": t_stat,
        "win_rate_windows": float((net > 0).mean()),
        "mean_gross_return_raw": float(gross.mean()),
        "mean_cost_pct": float(cost.mean()),
        "sum_cost_won": float(wt["cost_won"].sum()),
        "sum_dividend_gross": float(wt["dividend_gross"].sum()),
        "sum_dividend_net": float(wt["dividend_net"].sum()),
        "dividend_events": int(wt["dividend_events"].sum()),
        "mean_invested_weight_in_window": float(wt["invested_weight"].mean()),
        "skipped_lot_total": int(wt["n_skipped_lot"].sum()),
        "max_exit_lag_td": int(wt["max_exit_lag_td"].max()),
        "december": {"n": int(len(dec)), "mean_net_return": float(dec["net_return"].mean()) if len(dec) else 0.0,
                     "win_rate": float((dec["net_return"] > 0).mean()) if len(dec) else 0.0},
        "non_december": {"n": int(len(non)), "mean_net_return": float(non["net_return"].mean()) if len(non) else 0.0,
                         "win_rate": float((non["net_return"] > 0).mean()) if len(non) else 0.0},
    }


def monthly_stats(equity: pd.Series, dates: list[date]) -> dict:
    s = pd.Series(equity.values, index=pd.to_datetime(dates))
    m = s.resample("ME").last().pct_change().dropna()
    if len(m) < 3:
        return {"months": int(len(m)), "t_stat": 0.0}
    t = float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m))))
    return {"months": int(len(m)), "t_stat": t, "mean": float(m.mean()), "std": float(m.std(ddof=1))}


def yearly_returns(equity: pd.Series, dates: list[date]) -> dict:
    s = pd.Series(equity.values, index=pd.to_datetime(dates))
    ye = s.resample("YE").last()
    out = {}
    prev = s.iloc[0]
    for ts, v in ye.items():
        out[str(ts.year)] = float(v / prev - 1) if prev > 0 else 0.0
        prev = v
    return out


def regime_table(equity: pd.Series, dates: list[date], calendar: list[date],
                 weights: dict[str, float]) -> dict:
    full = composite_index(calendar[0], calendar[-1], calendar, weights, dates=calendar).ffill()
    ma200 = full.rolling(200).mean()
    ret60 = full.pct_change(60)
    labels = []
    for d in full.index:
        if pd.isna(ma200.loc[d]) or pd.isna(ret60.loc[d]):
            labels.append(None)
        elif full.loc[d] >= ma200.loc[d] and ret60.loc[d] >= 0.05:
            labels.append("상승장")
        elif full.loc[d] < ma200.loc[d] and ret60.loc[d] <= -0.05:
            labels.append("하락장")
        else:
            labels.append("횡보장")
    label_by_day = dict(zip(full.index, labels))
    s = pd.Series(equity.values, index=pd.to_datetime(dates))
    monthly = s.resample("ME").last().pct_change().dropna()
    out: dict[str, list[float]] = defaultdict(list)
    for ts, r in monthly.items():
        day = max((d for d in dates if d <= ts.date()), default=None)
        lab = label_by_day.get(day) if day else None
        if lab:
            out[lab].append(float(r))
    return {k: {"months": len(v), "mean": float(np.mean(v)), "win": float(np.mean(np.array(v) > 0))}
            for k, v in out.items()}


def _bootstrap(daily: pd.DataFrame, dates: list[date], avg_holding_td: float = 1.0) -> dict:
    eq = daily["equity"].astype(float).tolist()
    rets = M.daily_returns(eq)
    block = min(max(20, int(round(avg_holding_td * 2))), max(20, len(rets) // 5))
    lo, hi = M.bootstrap_ci(rets, M.cagr_from_returns, n_boot=2000, block=block)
    s_lo, s_hi = M.bootstrap_ci(
        rets, lambda r: float(np.mean(r) / np.std(r) * np.sqrt(252)) if np.std(r) else 0.0,
        n_boot=1000, block=block)
    lo20, hi20 = M.bootstrap_ci(rets, M.cagr_from_returns, n_boot=2000, block=20)
    return {"bootstrap_cagr_ci": [lo, hi], "bootstrap_sharpe_ci": [s_lo, s_hi],
            "block_length": block, "bootstrap_cagr_ci_block20": [lo20, hi20]}


def monthly_holdings(out: RunOutput) -> pd.DataFrame:
    daily = out.by_asset.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    rows = []
    for day, g in daily.groupby("date"):
        held = g[g["quantity"] > 0]
        rows.append({
            "date": day.date(),
            "n_held": int(len(held)),
            "names": ";".join(held.sort_values("weight", ascending=False)["ticker"].tolist()),
            "weights": ";".join(f"{w:.4f}" for w in held.sort_values("weight", ascending=False)["weight"].tolist()),
            "cash_weight": float(1 - held["weight"].sum()),
        })
    return pd.DataFrame(rows)


def _trade_stats(trades: pd.DataFrame, closed_lots: list[dict], equity: pd.Series, years: float) -> dict:
    pnls = [c["pnl"] for c in closed_lots]
    sells = trades[trades["side"] == "SELL"] if not trades.empty else pd.DataFrame()
    buys = trades[trades["side"] == "BUY"] if not trades.empty else pd.DataFrame()
    total_buy = float(buys["gross_amount"].sum()) if not buys.empty else 0.0
    total_sell = float(sells["gross_amount"].sum()) if not sells.empty else 0.0
    holding_cal = [c["days_held_calendar"] for c in closed_lots]
    holding_td = [c["days_held_trading"] for c in closed_lots]
    positive = [p for p in pnls if p > 0]
    top5 = sorted(pnls, reverse=True)[:5]
    reasons = Counter(c["exit_reason"] for c in closed_lots)
    return {
        "closed_lots": len(pnls),
        "closed_positions": len(pnls),
        "sell_fills": 0,
        "win_rate": M.win_rate(pnls),
        "payoff_ratio": M.payoff_ratio(pnls),
        "profit_factor": M.profit_factor(pnls),
        "realized_pnl_total": float(sum(pnls)),
        "turnover": M.turnover(total_buy, total_sell, float(equity.mean()), years),
        "trades_per_year": M.trades_per_year(len(pnls), years),
        "avg_holding_days": float(np.mean(holding_cal)) if holding_cal else 0.0,
        "avg_holding_trading_days": float(np.mean(holding_td)) if holding_td else 0.0,
        "max_holding_trading_days": int(max(holding_td)) if holding_td else 0,
        "top5_pnl_share": float(sum(top5) / sum(pnls)) if sum(pnls) != 0 else 0.0,
        "top5_gain_share": float(sum(top5) / sum(positive)) if positive else 0.0,
        "exit_reason_breakdown": dict(reasons),
    }


def run_placebo_scan() -> pd.DataFrame:
    """달력 특이성 검정(§7.2): IS에서 이동 s=0..15 창 시리즈의 창 단위 평균 순수익률 분포."""
    rows = []
    for sh in PLACEBO_SHIFTS:
        out = run_window("IS", "shift", shift=sh)
        _, closed = build_trade_log(out)
        wt = window_table(out, closed)
        net = wt["net_return"].astype(float)
        gross = wt["gross_return_raw"].astype(float)
        cost = wt["cost_pct"].astype(float)
        sd = float(net.std(ddof=1)) if len(net) > 1 else 0.0
        rows.append({
            "shift": sh, "n_windows": int(len(wt)), "n_lots": int(len(closed)),
            "mean_net": float(net.mean()), "median_net": float(net.median()),
            "mean_gross": float(gross.mean()), "mean_cost": float(cost.mean()),
            "win_rate": float((net > 0).mean()),
            "t_stat": float(net.mean() / (sd / np.sqrt(len(net)))) if sd > 0 else 0.0,
            "total_return": float(out.daily["equity"].iloc[-1] / SEED - 1.0),
        })
    df = pd.DataFrame(rows)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", choices=list(WINDOWS), default="IS")
    parser.add_argument("--variant", choices=list(VARIANTS), default="primary")
    parser.add_argument("--shift", type=int, default=None)
    parser.add_argument("--unseal", action="store_true")
    parser.add_argument("--placebo-scan", action="store_true")
    args = parser.parse_args()

    lock = HERE / "spec.lock"
    if not lock.exists():
        raise SystemExit("spec.md를 먼저 동결하라(spec.lock 없음).")

    if args.placebo_scan:
        df = run_placebo_scan()
        df.to_csv(HERE / "placebo_shifts_IS.csv", index=False)
        primary_net = float(df.loc[df["shift"] == 0, "mean_net"].iloc[0])
        pct = float((df["mean_net"] <= primary_net).mean() * 100.0)
        summary = {
            "n_shifts": int(len(df)), "primary_shift0_mean_net": primary_net,
            "primary_percentile_of_shifts": pct,
            "n_shifts_above_primary": int((df["mean_net"] > primary_net).sum()),
            "shift_mean_net_min": float(df["mean_net"].min()),
            "shift_mean_net_median": float(df["mean_net"].median()),
            "shift_mean_net_max": float(df["mean_net"].max()),
            "note": "s=0은 primary와 동일한 창 정의. 이동 s=1..15는 매수 체결일을 기준일 L(M)에서 +s거래일 이동, 진입+4거래일 시가 청산(4세션). 판정 미사용·n_trials 미산입.",
        }
        (HERE / "placebo_shift_summary_IS.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(df.to_string(index=False))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.window in {"OOS", "FULL"} and not args.unseal:
        raise SystemExit("OOS/FULL은 --unseal로만 연다(방법론 §5.2).")
    if args.variant == "shift" and args.shift is None:
        raise SystemExit("--variant shift 는 --shift N 이 필요하다.")

    out = run_window(args.window, args.variant, shift=args.shift)
    start, end = WINDOWS[args.window]
    calendar = CALENDAR
    weights = {"KOSPI": 20 / 30, "KOSDAQ": 10 / 30}
    daily = out.daily.copy()
    daily_dates = [d.date() if hasattr(d, "date") else d for d in daily["date"]]
    idx_nav = composite_index(daily_dates[0], daily_dates[-1], calendar, weights, dates=daily_dates).ffill().bfill()
    bh_daily = run_bh(args.window)
    daily["bench_index_nav"] = idx_nav.values
    daily["bh_equity"] = bh_daily["equity"].values[len(bh_daily) - len(daily):]
    daily["bh_nav_index"] = daily["bh_equity"] / SEED * 1000
    dates = daily_dates

    trades, closed_lots = build_trade_log(out)
    years = (dates[-1] - dates[0]).days / 365.25
    trades_stats = _trade_stats(trades, closed_lots, daily["equity"], years)
    trades_stats["sell_fills"] = int(sum(1 for f in out.fills if f["side"] == "SELL"))
    trades_stats["buy_fills"] = int(sum(1 for f in out.fills if f["side"] == "BUY"))
    trades_stats["round_trips"] = trades_stats["sell_fills"]
    avg_holding_td = trades_stats["avg_holding_trading_days"] or 1.0
    costs = cost_breakdown(trades, out, closed_lots)
    tier_fills = Counter()
    for f in out.fills:
        tier_fills[round(float(SLIPPAGE_SCHEDULE.get(f["ticker"], {}).get(f["date"], 0.0)), 4)] += 1
    costs["slippage_tier_fills"] = {str(k): int(v) for k, v in sorted(tier_fills.items())}
    wt = window_table(out, closed_lots)
    wstats = window_stats(wt)
    series = series_metrics(daily["equity"], dates, daily["bench_index_nav"])
    equity_list = daily["equity"].astype(float).tolist()
    dd = M.max_drawdown(equity_list)
    exposure = exposure_stats(out, trades)
    max_single = float(out.by_asset["weight"].max()) if not out.by_asset.empty else 0.0
    kind = VARIANTS[args.variant]["kind"]
    shift = VARIANTS[args.variant]["shift"] if args.shift is None else args.shift

    metrics = {
        "meta": {
            "exp_id": EXP, "window": args.window, "variant": args.variant,
            "spec_sha256": json.loads(lock.read_text())["sha256"] if lock.exists() else "",
            "engine_commit": _git_commit(),
            "data_manifest_sha256": hashlib.sha256((DATA / "manifest.json").read_bytes()).hexdigest(),
            "period": [str(start), str(end)],
            "series_start": str(dates[0]), "series_end": str(dates[-1]),
            "seed": SEED,
            "universe": "PIT 연 1회 재선정(연말 시가총액 상위 KOSPI 20·KOSDAQ 10, 2021~2026)",
            "universe_source": "FinanceData marcap (KRX 전종목시세 일별 스냅샷, 5-1호 스냅샷 재사용)",
            "window_kind": kind, "shift": int(shift),
            "trade_window": "primary: -1일 시가 매수 → +3일 종가 신호 → +4일 시가 매도 (4세션)",
            "n_stocks": 30, "n_trials": 4, "rf_source": "fallback_zero",
            "slippage_model": "trailing_20d_median_turnover_tier (A 0.03/B 0.05/C 0.08/D 0.15 %, MOO)",
            "n_spec_windows": int(len(out.windows)),
        },
        "returns": series,
        "risk": {
            "volatility": series["volatility"], "mdd": series["mdd"],
            "mdd_start": str(dates[dd["peak_index"]]), "mdd_end": str(dates[dd["trough_index"]]),
            "longest_recovery_days": series["longest_recovery"], "calmar": series["calmar"],
        },
        "benchmark": {
            "index_cagr": M.cagr(daily["bench_index_nav"].tolist(), dates),
            "index_mdd": M.max_drawdown(daily["bench_index_nav"].tolist())["mdd"],
            "index_sharpe": M.sharpe(M.daily_returns(daily["bench_index_nav"].astype(float).tolist())),
            "index_vol": M.volatility(M.daily_returns(daily["bench_index_nav"].astype(float).tolist())),
            "index_calmar": M.calmar(M.cagr(daily["bench_index_nav"].astype(float).tolist(), dates),
                                     M.max_drawdown(daily["bench_index_nav"].tolist())["mdd"]),
            "index_total_return": M.total_return(daily["bench_index_nav"].astype(float).tolist()),
            "bh_cagr": M.cagr(daily["bh_equity"].astype(float).tolist(), dates),
            "bh_mdd": M.max_drawdown(daily["bh_equity"].astype(float).tolist())["mdd"],
            "bh_sharpe": M.sharpe(M.daily_returns(daily["bh_equity"].astype(float).tolist())),
            "bh_vol": M.volatility(M.daily_returns(daily["bh_equity"].astype(float).tolist())),
            "bh_calmar": M.calmar(M.cagr(daily["bh_equity"].astype(float).tolist(), dates),
                                  M.max_drawdown(daily["bh_equity"].astype(float).tolist())["mdd"]),
            "bh_total_return": M.total_return(daily["bh_equity"].astype(float).tolist()),
            "bh_costs": bh_daily.attrs.get("costs", {}),
        },
        "efficiency": {
            **trades_stats, "costs": costs, "exposure": exposure,
            "clustering": {
                "best_month": float(pd.Series(daily["equity"].to_numpy(), index=pd.to_datetime(dates))
                                     .resample("ME").last().pct_change().max()),
                "worst_month": float(pd.Series(daily["equity"].to_numpy(), index=pd.to_datetime(dates))
                                      .resample("ME").last().pct_change().min()),
            },
            "windows": wstats,
        },
        "practicality": {
            "avg_cash_weight": float(daily["cash_weight"].mean()),
            "avg_open_positions": float(daily["open_positions"].mean()),
            "max_open_positions": int(daily["open_positions"].max()),
            "max_single_weight": max_single,
            "avg_holding_days": trades_stats["avg_holding_days"],
            "avg_holding_trading_days": trades_stats["avg_holding_trading_days"],
            "max_holding_days": trades_stats["max_holding_trading_days"],
            "difficulty": 1 if years >= 1 and len(closed_lots) / max(years, 1e-9) <= 50 and kind == "primary" else 2,
        },
        "statistics": {
            **_bootstrap(daily, dates, avg_holding_td),
            "monthly": monthly_stats(daily["equity"], dates),
            "regime": regime_table(daily["equity"], dates, calendar, weights),
            "yearly_returns": yearly_returns(daily["equity"], dates),
        },
        "verification": verification(out, 30),
    }

    suffix = f"{args.variant}{'' if args.shift is None else args.shift}_{args.window}"
    daily["exp_id"] = EXP
    daily["close_price"] = ""
    daily["note"] = ""
    daily.to_csv(HERE / f"daily_equity_{suffix}.csv", index=False)
    out.by_asset.to_csv(HERE / f"daily_by_asset_{suffix}.csv", index=False)
    trades.to_csv(HERE / f"trade_log_{suffix}.csv", index=False)
    pd.DataFrame(closed_lots).to_csv(HERE / f"round_trips_{suffix}.csv", index=False)
    pd.DataFrame(out.cash_flows).to_csv(HERE / f"cash_flows_{suffix}.csv", index=False)
    pd.DataFrame(out.missed).to_csv(HERE / f"missed_{suffix}.csv", index=False)
    pd.DataFrame(out.order_log).to_csv(HERE / f"order_log_{suffix}.csv", index=False)
    pd.DataFrame([{"signal_date": d, "window": out.strategy.signals_by_day.get(d, {}).get("window", ""),
                   "held": ";".join(out.strategy.signals_by_day.get(d, {}).get("held", [])),
                   "sell": ";".join(out.strategy.signals_by_day.get(d, {}).get("sell", [])),
                   "candidates": ";".join(out.strategy.signals_by_day.get(d, {}).get("candidates", [])),
                   "selected": ";".join(out.strategy.signals_by_day.get(d, {}).get("selected", [])),
                   "skipped": ";".join(out.strategy.signals_by_day.get(d, {}).get("skipped", [])),
                   "per": out.strategy.signals_by_day.get(d, {}).get("per", "")}
                  for d in sorted(out.strategy.signals_by_day)]).to_csv(
        HERE / f"rebalances_{suffix}.csv", index=False)
    monthly_holdings(out).to_csv(HERE / f"holdings_{suffix}.csv", index=False)
    wt.to_csv(HERE / f"windows_{suffix}.csv", index=False)
    (HERE / f"metrics_{suffix}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))

    r = metrics["returns"]
    print(f"[{args.variant}{'' if args.shift is None else args.shift}/{args.window}] {dates[0]}~{dates[-1]} 거래일 {len(daily)} 창 {len(out.windows)}")
    print(f"  총수익 {r['total_return']*100:.2f}%  CAGR {r['cagr']*100:.2f}%  MDD {r['mdd']*100:.2f}%  "
          f"Sharpe {r['sharpe']:.2f}  Sortino {r['sortino']:.2f}  칼마 {r['calmar']:.3f}  변동성 {r['volatility']*100:.2f}%")
    print(f"  지수 CAGR {metrics['benchmark']['index_cagr']*100:.2f}%  B&H CAGR {metrics['benchmark']['bh_cagr']*100:.2f}%  "
          f"B&H MDD {metrics['benchmark']['bh_mdd']*100:.2f}%  B&H Sharpe {metrics['benchmark']['bh_sharpe']:.2f}")
    e = metrics["efficiency"]
    print(f"  청산 {e['closed_positions']}건  승률 {e['win_rate']*100:.1f}%  PF {e['profit_factor']:.2f}  "
          f"손익비 {e['payoff_ratio']:.2f}  회전율 {e['turnover']:.2f}x/년  평균현금 {e['exposure']['avg_cash_weight']*100:.1f}%  "
          f"평균보유 {e['avg_holding_trading_days']:.2f}거래일")
    w = e["windows"]
    print(f"  창 단위: {w['n_windows']}창  평균 순수익 {w['mean_net_return']*100:.3f}%  원시 {w['mean_gross_return_raw']*100:.3f}%  "
          f"비용 {w['mean_cost_pct']*100:.3f}%  t={w['t_stat_net']:.2f}  창 승률 {w['win_rate_windows']*100:.1f}%")
    c = e["costs"]
    print(f"  비용 수수료 {c['commission']:,.0f} 세금 {c['tax']:,.0f} 슬리피지 {c['slippage']:,.0f} 합계 {c['total_cost']:,.0f}  "
          f"배당(세후) {c['dividends_net']:,.0f}")
    v = metrics["verification"]
    print(f"  실행실패율 {v['execution_failure_rate']*100:.2f}%  현금음수 {v['cash_negative_count']}  체결가위반 {v['price_range_violations']}  "
          f"시도 {v['entry_attempts']}  스킵 {v['entry_skipped_lot']}  이월 {v['exit_carry_orders']}  경보 {v['exit_carry_alert_days']}")


if __name__ == "__main__":
    main()
