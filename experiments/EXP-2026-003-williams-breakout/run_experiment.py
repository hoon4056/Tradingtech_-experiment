"""EXP-2026-003 백테스트 실행·지표·산출물 생성.

사용:
  python3 experiments/EXP-2026-003-williams-breakout/run_experiment.py --window IS
  python3 experiments/EXP-2026-003-williams-breakout/run_experiment.py --window FULL --variant orig_close
  python3 experiments/EXP-2026-003-williams-breakout/run_experiment.py --window OOS --unseal

봉인 규칙: --window OOS는 spec.lock이 존재하고 --unseal 플래그가 있을 때만 실행된다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from engine import metrics as M  # noqa: E402
from engine.corporate_actions import CorporateAction  # noqa: E402
from engine.execution import Bar, ExecutionContext  # noqa: E402
from engine.portfolio import PortfolioEngine  # noqa: E402
from strategy_breakout import BreakoutConfig, BuyAndHoldPortfolio, WilliamsBreakout  # noqa: E402

EXP = "EXP-2026-003"
DATA = HERE / "data"
SEED = 100_000_000.0
IS = (date(2021, 12, 1), date(2025, 11, 30))
OOS = (date(2025, 12, 1), date(2026, 11, 30))
FULL = (date(2021, 12, 1), date(2026, 11, 30))
WINDOWS = {"IS": IS, "OOS": OOS, "FULL": FULL}
VARIANTS = {
    "primary": {"exit_mode": "next_open", "allocation": "equal_split", "judgment": True},
    "orig_close": {"exit_mode": "same_close", "allocation": "equal_split", "judgment": False},
    "slot_alloc": {"exit_mode": "next_open", "allocation": "slot", "judgment": False},
}

_uni = json.loads((DATA / "universe.json").read_text(encoding="utf-8"))
UNIVERSE = [u["ticker"] for u in _uni]
MARKETS = {u["ticker"]: u["market"] for u in _uni}
NAMES = {u["ticker"]: u["name"] for u in _uni}


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return ""


# --------------------------------------------------------------------------- data
def load_calendar() -> list[date]:
    idx = pd.read_csv(DATA / "index" / "KOSPI.csv", parse_dates=["date"])
    return [d.date() for d in idx["date"]]


def load_raw(ticker: str) -> pd.DataFrame:
    return pd.read_csv(DATA / "raw" / f"{ticker}.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)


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
        if row is None or row.volume <= 0:
            if prev_close is None:
                continue
            bars.append(Bar(day, prev_close, prev_close, prev_close, prev_close, 0.0,
                            prev_close=prev_close, suspended=True))
            continue
        bars.append(Bar(day, float(row.open), float(row.high), float(row.low), float(row.close),
                        float(row.volume), prev_close=prev_close))
        prev_close = float(row.close)
    return bars


def load_actions() -> list[CorporateAction]:
    df = pd.read_csv(HERE / "corporate_actions.csv", dtype=str).fillna("")
    out = []
    for r in df.itertuples():
        out.append(CorporateAction(
            date=pd.Timestamp(r.date).date(), ticker=r.ticker, type=r.type,
            ratio=float(r.ratio) if r.ratio else 1.0,
            cash_per_share=float(r.cash_per_share) if r.cash_per_share else 0.0,
            payment_date=pd.Timestamp(r.payment_date).date() if r.payment_date else None,
            source=r.source,
        ))
    return out


def liquidity_caps(bars: dict[str, list[Bar]]) -> dict[str, dict[date, int]]:
    caps: dict[str, dict[date, int]] = {}
    for ticker, series in bars.items():
        volumes = deque(maxlen=20)
        caps[ticker] = {}
        for bar in series:
            if volumes:
                median = float(np.median(list(volumes)))
                caps[ticker][bar.date] = max(1, int(median * 0.01))
            volumes.append(bar.volume)
    return caps


def load_index(symbol: str, calendar: list[date], start: date, end: date) -> pd.Series:
    idx = pd.read_csv(DATA / "index" / f"{symbol}.csv", parse_dates=["date"])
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
    strategy: object
    liquidity_notes: list[dict]


def run_window(window: str, variant: str) -> RunOutput:
    start, end = WINDOWS[window]
    calendar = load_calendar()
    prior = [d for d in calendar if d < start]
    signal_day = prior[-1]
    bars = {t: build_bars(t, calendar, signal_day, end) for t in UNIVERSE}
    ctx = {t: ExecutionContext(market=MARKETS[t], instrument="STOCK", slippage_rate=0.0005) for t in UNIVERSE}
    engine = PortfolioEngine(
        bars,
        calendar=[d for d in calendar if signal_day <= d <= end],
        cash=SEED,
        ctx=ctx,
        mode="cash_pool",
        corporate_actions=load_actions(),
        liquidity_caps=liquidity_caps(bars),
    )
    cfg = BreakoutConfig(
        seed=SEED, n_slots=len(UNIVERSE), k=0.5, max_positions=len(UNIVERSE),
        exit_mode=VARIANTS[variant]["exit_mode"], allocation=VARIANTS[variant]["allocation"],
        markets=MARKETS,
    )
    strat = WilliamsBreakout(cfg, UNIVERSE, signal_start=signal_day)
    result = engine.run(strat)
    daily = pd.DataFrame(result.daily)
    daily["nav_index"] = daily["equity"] / SEED * 1000
    return RunOutput(window, variant, daily, pd.DataFrame(result.daily_by_asset), result.fills,
                     result.missed, result.expired, result.cash_flows, strat.order_log, strat,
                     result.liquidity_notes)


def run_bh(window: str) -> pd.DataFrame:
    start, end = WINDOWS[window]
    calendar = load_calendar()
    prior = [d for d in calendar if d < start]
    signal_day = prior[-1]
    in_window = [d for d in calendar if start <= d <= end]
    bars = {t: build_bars(t, calendar, signal_day, end) for t in UNIVERSE}
    ctx = {t: ExecutionContext(market=MARKETS[t], instrument="STOCK", slippage_rate=0.0005) for t in UNIVERSE}
    engine = PortfolioEngine(
        bars, calendar=[d for d in calendar if signal_day <= d <= end], cash=SEED, ctx=ctx,
        corporate_actions=load_actions(), liquidity_caps=liquidity_caps(bars),
    )
    strat = BuyAndHoldPortfolio(UNIVERSE, SEED, last_signal_date=in_window[-2])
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
    """체결 로그 + FIFO 로트 실현손익. 기업행위는 체결 전에 로트 수량·단가를 조정한다."""
    actions = [a for a in load_actions()
               if a.type in {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"}]
    lots: dict[str, deque] = defaultdict(deque)
    rows: list[dict] = []
    closed_lots: list[dict] = []
    seq = 0
    daily = out.daily.copy()
    daily["date"] = [d.date() if hasattr(d, "date") else d for d in daily["date"]]
    daily = daily.set_index("date")

    events: list[tuple[date, int, str, object]] = []
    for a in actions:
        events.append((a.date, 0, "ACTION", a))
    for f in out.fills:
        events.append((f["date"], 1, "FILL", f))
    events.sort(key=lambda e: (e[0], e[1], getattr(e[3], "ticker", "")))

    for day, _, kind, obj in events:
        if kind == "ACTION":
            a = obj
            before = sum(l[0] for l in lots[a.ticker])
            target = int(before * a.ratio)
            for lot in lots[a.ticker]:
                lot[0] = int(lot[0] * a.ratio)
                lot[1] = lot[1] / a.ratio
            diff = target - sum(l[0] for l in lots[a.ticker])
            if diff:
                if lots[a.ticker]:
                    lots[a.ticker][0][0] += diff
                else:
                    lots[a.ticker].append([diff, 0.0, a.date])
            continue
        f = obj
        ticker = f["ticker"]
        seq += 1
        realized = 0.0
        lot_ids = []
        if f["side"] == "BUY":
            unit = (f["gross_amount"] + f["commission"]) / f["quantity"]
            lots[ticker].append([f["quantity"], unit, f["date"]])
        else:
            remaining = f["quantity"]
            net_per_share = (f["gross_amount"] - f["commission"] - f["tax"]) / f["quantity"]
            while remaining > 0 and lots[ticker]:
                lot = lots[ticker][0]
                take = min(remaining, lot[0])
                pnl = (net_per_share - lot[1]) * take
                realized += pnl
                closed_lots.append({
                    "ticker": ticker, "date": f["date"], "quantity": take, "pnl": pnl,
                    "entry_cost": lot[1], "exit_price": f["price"], "reason": f["reason"],
                    "entry_date": lot[2], "days_held": (f["date"] - lot[2]).days if lot[2] else 0,
                })
                lot_ids.append(f"{ticker}-{len(closed_lots)}")
                lot[0] -= take
                remaining -= take
                if lot[0] == 0:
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
            "position_id": f"{ticker}-P",
            "lot_id": ";".join(lot_ids),
            "lot_ids": ";".join(lot_ids),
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


def cost_breakdown(trades: pd.DataFrame, out: RunOutput) -> dict:
    if trades.empty:
        return {}
    buys = trades[trades["side"] == "BUY"]
    sells = trades[trades["side"] == "SELL"]
    commission = float(trades["commission"].sum())
    tax = float(trades["tax"].sum())
    slippage = float(trades["slippage_cost"].sum())
    total_cost = commission + tax + slippage
    realized = float(sells["realized_pnl"].sum())
    final_equity = float(out.daily["equity"].iloc[-1])
    return {
        "commission": commission,
        "tax": tax,
        "slippage": slippage,
        "total_cost": total_cost,
        "total_cost_pct_of_seed": total_cost / SEED,
        "buy_turnover": float(buys["gross_amount"].sum()),
        "sell_turnover": float(sells["gross_amount"].sum()),
        "round_trips": int(len(sells)),
        "cost_per_round_trip": total_cost / max(1, len(sells)),
        "cost_pct_per_round_trip": total_cost / max(1.0, float(buys["gross_amount"].sum())),
        "effective_slippage_pct_two_sides": slippage / max(1.0, float(buys["gross_amount"].sum())),
        "nominal_slippage_pct_two_sides": 0.001,
        "realized_net": realized,
        # (a) 슬리피지 후·수수료·세금 전 = 체결가 기준 가격 손익
        "gross_pnl_after_slippage": realized + commission + tax,
        "gross_edge_pct_per_round_trip": (realized + commission + tax) / max(1.0, float(buys["gross_amount"].sum())),
        # (b) 슬리피지까지 되돌린 트리거 가격 기준 손익
        "price_effect_at_trigger": realized + total_cost,
        "trigger_edge_pct_per_round_trip": (realized + total_cost) / max(1.0, float(buys["gross_amount"].sum())),
        "final_equity": final_equity,
        "net_pnl": final_equity - SEED,
        "dividends_net": float(sum(c["amount"] for c in out.cash_flows if c["type"] == "DIVIDEND")),
    }


def cluster_stats(trades: pd.DataFrame, daily: pd.DataFrame) -> dict:
    sells = trades[trades["side"] == "SELL"].copy() if not trades.empty else pd.DataFrame()
    if sells.empty:
        return {}
    by_day = sells.groupby("date")["realized_pnl"].sum()
    total = float(by_day.sum())
    return {
        "sell_days": int(len(by_day)),
        "best_day_pnl": float(by_day.max()),
        "worst_day_pnl": float(by_day.min()),
        "top10_days_abs_share": float(by_day.abs().sort_values(ascending=False).head(10).sum() / by_day.abs().sum())
        if by_day.abs().sum() else 0.0,
        "profitable_day_share": float((by_day > 0).mean()),
    }


def verification(out: RunOutput) -> dict:
    daily = out.daily
    frames = {t: load_raw(t).set_index("date") for t in UNIVERSE}
    violations = 0
    for f in out.fills:
        ts = pd.Timestamp(f["date"])
        if ts not in frames[f["ticker"]].index:
            continue
        row = frames[f["ticker"]].loc[ts]
        if f["price"] < row["low"] - 1 or f["price"] > row["high"] + 1:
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
        "gap_branch_fills": None,  # 수식상 도달 불가(Target>Open) — 단위 테스트로 고정, 보고서 §4에 증명
        "limit_up_rejects": sum(1 for m in missed if m["reason"] == "REJECTED_LIMIT_UP"),
        "limit_down_exit_rejects": sum(1 for m in missed if m["reason"] == "REJECTED_LIMIT_DOWN"),
        "suspended_misses": sum(1 for m in missed if m["reason"] == "REJECTED_SUSPENDED"),
        "lot_too_small": sum(1 for m in missed if m["reason"] == "SKIPPED_LOT_TOO_SMALL"),
        "strategy_skips": {
            "entry_budget_below_one_share": getattr(out.strategy, "entry_skipped_slot", 0),
            "entry_max_positions": getattr(out.strategy, "entry_skipped_maxpos", 0),
            "entry_zero_range": getattr(out.strategy, "entry_skipped_range", 0),
            "entry_orders": getattr(out.strategy, "entry_attempts", 0),
        },
    }


def monthly_stats(equity: pd.Series, dates: list[date]) -> dict:
    s = pd.Series(equity.values, index=pd.to_datetime(dates))
    m = s.resample("ME").last().pct_change().dropna()
    if len(m) < 3:
        return {"months": int(len(m)), "t_stat": 0.0}
    t = float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m))))
    return {"months": int(len(m)), "t_stat": t, "mean": float(m.mean()), "std": float(m.std(ddof=1))}


def regime_table(equity: pd.Series, dates: list[date], calendar: list[date],
                 weights: dict[str, float]) -> dict:
    """방법론 §5.3: 월말 종가로 다음 달 국면 라벨링(상승/하락/횡보)."""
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
        # 그 달의 마지막 거래일 라벨(없으면 직전 값)
        day = max((d for d in dates if d <= ts.date()), default=None)
        lab = label_by_day.get(day) if day else None
        if lab:
            out[lab].append(float(r))
    return {k: {"months": len(v), "mean": float(np.mean(v)), "win": float(np.mean(np.array(v) > 0))}
            for k, v in out.items()}


def _bootstrap(daily: pd.DataFrame, dates: list[date], avg_holding: float = 1.0) -> dict:
    eq = daily["equity"].astype(float).tolist()
    rets = M.daily_returns(eq)
    block = min(max(20, int(round(avg_holding * 2))), max(20, len(rets) // 5))
    lo, hi = M.bootstrap_ci(rets, M.cagr_from_returns, n_boot=2000, block=block)
    s_lo, s_hi = M.bootstrap_ci(
        rets, lambda r: float(np.mean(r) / np.std(r) * np.sqrt(252)) if np.std(r) else 0.0,
        n_boot=1000, block=block)
    lo5, hi5 = M.bootstrap_ci(rets, M.cagr_from_returns, n_boot=2000, block=5)
    return {"bootstrap_cagr_ci": [lo, hi], "bootstrap_sharpe_ci": [s_lo, s_hi], "block_length": block,
            "bootstrap_cagr_ci_block5": [lo5, hi5]}


def _avg_holding(closed_lots: list[dict]) -> tuple[float, int]:
    days = [c["days_held"] for c in closed_lots if c.get("days_held") is not None]
    if not days:
        return 1.0, 1
    return float(np.mean(days)), int(np.max(days))


def _equity_from_trades(trades: pd.DataFrame, seed: float, start: date, end: date) -> tuple[float, float]:
    """비용을 0으로 둔 그로스 손익(가격효과). 매수 gross·매도 gross만으로 계산."""
    if trades.empty:
        return 0.0, 0.0
    buys = trades[trades["side"] == "BUY"]["gross_amount"].sum()
    sells = trades[trades["side"] == "SELL"]["gross_amount"].sum()
    return float(sells - buys), float(sells / buys - 1) if buys else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", choices=list(WINDOWS), required=True)
    parser.add_argument("--variant", choices=list(VARIANTS), default="primary")
    parser.add_argument("--unseal", action="store_true")
    args = parser.parse_args()

    lock = HERE / "spec.lock"
    if args.window == "OOS" and not (lock.exists() and args.unseal):
        raise SystemExit("OOS는 spec.lock 동결 후 --unseal로만 연다(§5.2).")

    out = run_window(args.window, args.variant)
    start, end = WINDOWS[args.window]
    calendar = load_calendar()
    weights = {"KOSPI": sum(1 for t in UNIVERSE if MARKETS[t] == "KOSPI") / len(UNIVERSE),
               "KOSDAQ": sum(1 for t in UNIVERSE if MARKETS[t] == "KOSDAQ") / len(UNIVERSE)}
    daily = out.daily.copy()
    daily_dates = [d.date() if hasattr(d, "date") else d for d in daily["date"]]
    idx_nav = composite_index(daily_dates[0], daily_dates[-1], calendar, weights, dates=daily_dates).ffill().bfill()
    bh_daily = run_bh(args.window)
    daily["bench_index_nav"] = idx_nav.values
    daily["bh_equity"] = bh_daily["equity"].values[len(bh_daily) - len(daily):]
    daily["bh_nav_index"] = daily["bh_equity"] / SEED * 1000
    dates = daily_dates

    trades, closed_lots = build_trade_log(out)
    avg_holding, max_holding = _avg_holding(closed_lots)
    costs = cost_breakdown(trades, out)
    series = series_metrics(daily["equity"], dates, daily["bench_index_nav"])
    equity_list = daily["equity"].astype(float).tolist()
    dd = M.max_drawdown(equity_list)
    gross_pnl, gross_ret = _equity_from_trades(trades, SEED, start, end)
    metrics = {
        "meta": {
            "exp_id": EXP,
            "window": args.window,
            "variant": args.variant,
            "spec_sha256": json.loads(lock.read_text())["sha256"] if lock.exists() else "",
            "engine_commit": _git_commit(),
            "data_manifest_sha256": hashlib.sha256((DATA / "manifest.json").read_bytes()).hexdigest(),
            "period": [str(start), str(end)],
            "seed": SEED,
            "universe": UNIVERSE,
            "k": 0.5,
            "exit_mode": VARIANTS[args.variant]["exit_mode"],
            "allocation": VARIANTS[args.variant]["allocation"],
            "n_trials": 3,
            "rf_source": "fallback_zero",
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
            "bh_cagr": M.cagr(daily["bh_equity"].astype(float).tolist(), dates),
            "bh_mdd": M.max_drawdown(daily["bh_equity"].astype(float).tolist())["mdd"],
            "bh_sharpe": M.sharpe(M.daily_returns(daily["bh_equity"].astype(float).tolist())),
            "bh_vol": M.volatility(M.daily_returns(daily["bh_equity"].astype(float).tolist())),
            "bh_calmar": M.calmar(M.cagr(daily["bh_equity"].astype(float).tolist(), dates),
                                  M.max_drawdown(daily["bh_equity"].astype(float).tolist())["mdd"]),
            "bh_alpha": series.get("alpha_vs_bench", 0.0),
            "bh_costs": bh_daily.attrs.get("costs", {}),
        },
        "efficiency": {
            **_trade_stats(trades, closed_lots, daily["equity"], series["years"]),
            "costs": costs,
            "gross_pnl_price_effect": gross_pnl,
            "gross_equity_return": gross_ret,
            "clustering": cluster_stats(trades, daily),
        },
        "practicality": {
            "avg_cash_weight": float(daily["cash_weight"].mean()),
            "avg_open_positions": float(daily["open_positions"].mean()),
            "max_open_positions": int(daily["open_positions"].max()),
            "max_single_weight": float(out.by_asset["weight"].max()) if not out.by_asset.empty else 0.0,
            "avg_holding_days": avg_holding,
            "max_holding_days": max_holding,
            "difficulty": 4,  # 장중 스톱 주문·당일/익일 청산 → 매일 장 시작과 장중 대응 필요
        },
        "statistics": {
            **_bootstrap(daily, dates, avg_holding),
            "monthly": monthly_stats(daily["equity"], dates),
            "regime": regime_table(daily["equity"], dates, calendar, weights),
        },
        "verification": verification(out),
    }

    suffix = f"{args.variant}_{args.window}"
    # 방법론 §9.2 스키마 충족: 포트폴리오에는 단일 close_price가 없어 빈 값으로 둔다.
    daily["exp_id"] = EXP
    daily["close_price"] = ""
    daily["note"] = ""
    daily.to_csv(HERE / f"daily_equity_{suffix}.csv", index=False)
    out.by_asset.to_csv(HERE / f"daily_by_asset_{suffix}.csv", index=False)
    trades.to_csv(HERE / f"trade_log_{suffix}.csv", index=False)
    pd.DataFrame(out.cash_flows).to_csv(HERE / f"cash_flows_{suffix}.csv", index=False)
    pd.DataFrame(out.missed).to_csv(HERE / f"missed_{suffix}.csv", index=False)
    (HERE / f"metrics_{suffix}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))

    r = metrics["returns"]
    print(f"[{args.variant}/{args.window}] 기간 {start}~{end} 거래일 {len(daily)}")
    print(f"  총수익 {r['total_return']*100:.2f}%  CAGR {r['cagr']*100:.2f}%  MDD {r['mdd']*100:.2f}%  "
          f"Sharpe {r['sharpe']:.2f}  변동성 {r['volatility']*100:.2f}%")
    print(f"  지수 CAGR {metrics['benchmark']['index_cagr']*100:.2f}%  B&H CAGR {metrics['benchmark']['bh_cagr']*100:.2f}%")
    e = metrics["efficiency"]
    print(f"  왕복 {e['round_trips']}건  승률 {e['win_rate']*100:.1f}%  PF {e['profit_factor']:.2f}  "
          f"회전율 {e['turnover']:.1f}x/년")
    c = e["costs"]
    print(f"  비용 수수료 {c['commission']:,.0f} 세금 {c['tax']:,.0f} 슬리피지 {c['slippage']:,.0f} "
          f"합계 {c['total_cost']:,.0f} (시드의 {c['total_cost_pct_of_seed']*100:.1f}%)")
    print(f"  슬리피지 후·세전 {c['gross_pnl_after_slippage']:,.0f} / 트리거 기준 {c['price_effect_at_trigger']:,.0f}"
          f" / 비용 후 실현 {c['realized_net']:,.0f}")
    print(f"  실행실패율 {metrics['verification']['execution_failure_rate']*100:.2f}%  "
          f"주문체결률 {metrics['verification']['order_fill_rate']*100:.2f}%  "
          f"현금음수 {metrics['verification']['cash_negative_count']}  "
          f"체결가위반 {metrics['verification']['price_range_violations']}")


def _trade_stats(trades: pd.DataFrame, closed_lots: list[dict], equity: pd.Series, years: float) -> dict:
    pnls = [c["pnl"] for c in closed_lots]
    sells = trades[trades["side"] == "SELL"] if not trades.empty else pd.DataFrame()
    total_buy = float(trades[trades["side"] == "BUY"]["gross_amount"].sum()) if not trades.empty else 0.0
    total_sell = float(sells["gross_amount"].sum()) if not sells.empty else 0.0
    return {
        "closed_lots": len(pnls),
        "sell_fills": int(len(sells)),
        "round_trips": int(len(sells)),
        "win_rate": M.win_rate(pnls),
        "payoff_ratio": M.payoff_ratio(pnls),
        "profit_factor": M.profit_factor(pnls),
        "realized_pnl_total": float(sum(pnls)),
        "turnover": M.turnover(total_buy, total_sell, float(equity.mean()), years),
        "trades_per_year": M.trades_per_year(len(sells), years),
    }


if __name__ == "__main__":
    main()
