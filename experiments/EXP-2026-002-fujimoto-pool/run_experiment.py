"""EXP-2026-002 백테스트 실행·지표·산출물 생성.

사용:
  python3 experiments/EXP-2026-002-fujimoto-pool/run_experiment.py --window IS
  python3 experiments/EXP-2026-002-fujimoto-pool/run_experiment.py --window IS --mode segmented
  python3 experiments/EXP-2026-002-fujimoto-pool/run_experiment.py --window OOS --unseal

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
from strategy_pool import BuyAndHoldPortfolio, FujimotoPool, PoolConfig  # noqa: E402

EXP = "EXP-2026-002"
DATA = HERE / "data"
SEED = 100_000_000.0
IS = (date(2021, 12, 1), date(2025, 11, 30))
OOS = (date(2025, 12, 1), date(2026, 11, 30))
FULL = (date(2021, 12, 1), date(2026, 11, 30))
WINDOWS = {"IS": IS, "OOS": OOS, "FULL": FULL}

UNIVERSE = [u["ticker"] for u in json.loads((DATA / "universe.json").read_text(encoding="utf-8"))]
MARKETS = {u["ticker"]: u["market"] for u in json.loads((DATA / "universe.json").read_text(encoding="utf-8"))}
NAMES = {u["ticker"]: u["name"] for u in json.loads((DATA / "universe.json").read_text(encoding="utf-8"))}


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
            date=pd.Timestamp(r.date).date(),
            ticker=r.ticker,
            type=r.type,
            ratio=float(r.ratio) if r.ratio else 1.0,
            cash_per_share=float(r.cash_per_share) if r.cash_per_share else 0.0,
            payment_date=pd.Timestamp(r.payment_date).date() if r.payment_date else None,
            source=r.source,
        ))
    return out


def liquidity_caps(bars: dict[str, list[Bar]]) -> dict[str, dict[date, int]]:
    """§3.5 유동성 한도: 직전 20거래일 원거래량 중윗값의 1%(최소 1주)."""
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
    mode: str
    daily: pd.DataFrame
    by_asset: pd.DataFrame
    fills: list[dict]
    missed: list[dict]
    expired: list[dict]
    cash_flows: list[dict]
    order_log: list[dict]
    cycles: list[dict]
    strategy: object
    liquidity_notes: list[dict]


def run_window(window: str, mode: str, n_slots: int = 0) -> RunOutput:
    start, end = WINDOWS[window]
    calendar = load_calendar()
    prior = [d for d in calendar if d < start]
    signal_day = prior[-1]
    bars = {t: build_bars(t, calendar, signal_day, end) for t in UNIVERSE}
    actions = load_actions()
    ctx = {t: ExecutionContext(market=MARKETS[t], instrument="STOCK", slippage_rate=0.0005) for t in UNIVERSE}
    slots = n_slots or len(UNIVERSE)
    wallets = {t: SEED / slots for t in UNIVERSE} if mode == "segmented" else None
    engine = PortfolioEngine(
        bars,
        calendar=[d for d in calendar if signal_day <= d <= end],
        cash=SEED,
        ctx=ctx,
        mode=mode,
        wallets=wallets,
        corporate_actions=actions,
        liquidity_caps=liquidity_caps(bars),
    )
    cfg = PoolConfig(seed=SEED, n_slots=slots, markets=MARKETS)
    strat = FujimotoPool(cfg, UNIVERSE, entry_signal_date=signal_day)
    result = engine.run(strat)
    daily = pd.DataFrame(result.daily)
    daily["nav_index"] = daily["equity"] / SEED * 1000
    return RunOutput(window, mode, daily, pd.DataFrame(result.daily_by_asset), result.fills,
                     result.missed, result.expired, result.cash_flows, strat.order_log,
                     [c for st in strat.state.values() for c in st.cycles], strat,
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
            if diff:  # 액면병합 단수주: 로트별 절사 합과 총수량 절사의 차이를 첫 로트에 보정
                if lots[a.ticker]:
                    lots[a.ticker][0][0] += diff
                else:
                    lots[a.ticker].append([diff, 0.0])
            continue
        f = obj
        ticker = f["ticker"]
        seq += 1
        realized = 0.0
        lot_ids = []
        if f["side"] == "BUY":
            unit = (f["gross_amount"] + f["commission"]) / f["quantity"]
            lots[ticker].append([f["quantity"], unit])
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
                    "entry_cost": lot[1], "exit_price": f["price"],
                })
                lot_ids.append(f"{ticker}-{len(closed_lots)}")
                lot[0] -= take
                remaining -= take
                if lot[0] == 0:
                    lots[ticker].popleft()
            if remaining > 0:
                raise AssertionError(f"{ticker} {f['date']}: 매도 수량 초과")
        rows.append({
            "date": f["date"],
            "exp_id": EXP,
            "window": out.window,
            "mode": out.mode,
            "ticker": ticker,
            "name": NAMES[ticker],
            "seq": seq,
            "side": f["side"],
            "reason_tag": f["reason"],
            "order_type": f["order_type"],
            "signal_date": f["signal_date"],
            "order_price": f["order_price"],
            "fill_price": f["price"],
            "quantity": f["quantity"],
            "gross_amount": f["gross_amount"],
            "commission": f["commission"],
            "tax": f["tax"],
            "slippage_cost": f["slippage_cost"],
            "net_cash_flow": f["net_cash_flow"],
            "realized_pnl": round(realized, 2) if f["side"] == "SELL" else 0.0,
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


def trade_stats(trades: pd.DataFrame, closed_lots: list[dict], equity: pd.Series, years: float) -> dict:
    pnls = [c["pnl"] for c in closed_lots]
    sells = trades[trades["side"] == "SELL"]
    total_buy = float(trades[trades["side"] == "BUY"]["gross_amount"].sum()) if not trades.empty else 0.0
    total_sell = float(sells["gross_amount"].sum()) if not sells.empty else 0.0
    return {
        "closed_lots": len(pnls),
        "sell_fills": int(len(sells)),
        "cycles": None,
        "win_rate": M.win_rate(pnls),
        "payoff_ratio": M.payoff_ratio(pnls),
        "profit_factor": M.profit_factor(pnls),
        "realized_pnl_total": float(sum(pnls)),
        "turnover": M.turnover(total_buy, total_sell, float(equity.mean()), years),
        "trades_per_year": M.trades_per_year(len(sells), years),
    }


def verification(out: RunOutput) -> dict:
    daily = out.daily
    frames = {t: load_raw(t).set_index("date") for t in UNIVERSE}
    violations = 0
    for f in out.fills:
        row = frames[f["ticker"]].loc[pd.Timestamp(f["date"])] if pd.Timestamp(f["date"]) in frames[f["ticker"]].index else None
        if row is None:
            continue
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
        "lot_too_small_skips": len([m for m in out.missed if m["reason"] == "SKIPPED_LOT_TOO_SMALL"]),
        "strategy_skips": {
            "entry_lot_too_small": getattr(out.strategy, "entry_skipped_lot", 0),
            "entry_no_cash": getattr(out.strategy, "entry_skipped_cash", 0),
            "add_lot_too_small": getattr(out.strategy, "add_skipped_lot", 0),
            "add_no_cash": getattr(out.strategy, "add_skipped_cash", 0),
        },
    }


def monthly_stats(equity: pd.Series, dates: list[date]) -> dict:
    s = pd.Series(equity.values, index=pd.to_datetime(dates))
    m = s.resample("ME").last().pct_change().dropna()
    if len(m) < 3:
        return {"months": int(len(m)), "t_stat": 0.0}
    t = float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m))))
    return {"months": int(len(m)), "t_stat": t, "mean": float(m.mean()), "std": float(m.std(ddof=1))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", choices=list(WINDOWS), required=True)
    parser.add_argument("--mode", choices=["cash_pool", "segmented"], default="cash_pool")
    parser.add_argument("--unseal", action="store_true")
    parser.add_argument("--slots", type=int, default=0, help="슬롯 수(민감도용). 0이면 유니버스 종목 수")
    args = parser.parse_args()

    lock = HERE / "spec.lock"
    if args.window == "OOS" and not (lock.exists() and args.unseal):
        raise SystemExit("OOS는 spec.lock 동결 후 --unseal로만 연다(§5.2).")

    out = run_window(args.window, args.mode, args.slots)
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
    metrics_avg_holding = _avg_holding(trades)
    metrics = {
        "meta": {
            "exp_id": EXP,
            "window": args.window,
            "mode": args.mode,
            "spec_sha256": json.loads(lock.read_text())["sha256"] if lock.exists() else "",
            "engine_commit": _git_commit(),
            "data_manifest_sha256": hashlib.sha256((DATA / "manifest.json").read_bytes()).hexdigest(),
            "period": [str(start), str(end)],
            "seed": SEED,
            "universe": UNIVERSE,
            "n_slots": args.slots or len(UNIVERSE),
        },
        "returns": series_metrics(daily["equity"], dates, daily["bench_index_nav"]),
        "benchmark": {
            "index_cagr": M.cagr(daily["bench_index_nav"].tolist(), dates),
            "index_mdd": M.max_drawdown(daily["bench_index_nav"].tolist())["mdd"],
            "bh_cagr": M.cagr(daily["bench_equity"] if "bench_equity" in daily else daily["bh_equity"].tolist(), dates),
            "bh_mdd": M.max_drawdown(daily["bh_equity"].tolist())["mdd"],
            "bh_alpha": series_metrics(daily["equity"], dates, daily["bh_equity"])["alpha_vs_bench"],
            "bh_alpha_capm": series_metrics(daily["equity"], dates, daily["bh_equity"])["capm_alpha"],
            "bh_sharpe": M.sharpe(M.daily_returns(daily["bh_equity"].astype(float).tolist())),
            "bh_vol": M.volatility(M.daily_returns(daily["bh_equity"].astype(float).tolist())),
            "bh_calmar": M.calmar(M.cagr(daily["bh_equity"].astype(float).tolist(), dates),
                                  M.max_drawdown(daily["bh_equity"].astype(float).tolist())["mdd"]),
            "index_sharpe": M.sharpe(M.daily_returns(daily["bench_index_nav"].astype(float).tolist())),
            "index_vol": M.volatility(M.daily_returns(daily["bench_index_nav"].astype(float).tolist())),
            "index_calmar": M.calmar(M.cagr(daily["bench_index_nav"].astype(float).tolist(), dates),
                                     M.max_drawdown(daily["bench_index_nav"].astype(float).tolist())["mdd"]),
        },
        "efficiency": trade_stats(trades, closed_lots, daily["equity"], (dates[-1] - dates[0]).days / 365.25),
        "practicality": {
            "avg_cash_weight": float(daily["cash_weight"].mean()),
            "avg_open_positions": float(daily["open_positions"].mean()),
            "max_open_positions": int(daily["open_positions"].max()),
            "max_single_weight": float(out.by_asset["weight"].max()),
            "avg_holding_days": metrics_avg_holding,
        },
        "statistics": {
            **_bootstrap(daily, dates, metrics_avg_holding),
            "monthly": monthly_stats(daily["equity"], dates),
        },
        "verification": verification(out),
    }
    metrics["efficiency"]["cycles"] = len(out.cycles)

    suffix = f"{args.mode}_{args.window}" + (f"_s{args.slots}" if args.slots else "")
    daily.to_csv(HERE / f"daily_equity_{suffix}.csv", index=False)
    out.by_asset.to_csv(HERE / f"daily_by_asset_{suffix}.csv", index=False)
    trades.to_csv(HERE / f"trade_log_{suffix}.csv", index=False)
    pd.DataFrame(out.cash_flows).to_csv(HERE / f"cash_flows_{suffix}.csv", index=False)
    pd.DataFrame(out.missed).to_csv(HERE / f"missed_{suffix}.csv", index=False)
    (HERE / f"metrics_{suffix}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))
    (HERE / f"cycles_{suffix}.json").write_text(json.dumps(out.cycles, ensure_ascii=False, indent=2, default=str))

    r = metrics["returns"]
    print(f"[{args.mode}/{args.window}] 기간 {start}~{end} 거래일 {len(daily)}")
    print(f"  총수익 {r['total_return']*100:.2f}%  CAGR {r['cagr']*100:.2f}%  MDD {r['mdd']*100:.2f}%  "
          f"Sharpe {r['sharpe']:.2f}  변동성 {r['volatility']*100:.2f}%")
    print(f"  지수 CAGR {metrics['benchmark']['index_cagr']*100:.2f}%  B&H CAGR {metrics['benchmark']['bh_cagr']*100:.2f}%")
    print(f"  청산 로트 {metrics['efficiency']['closed_lots']}  매도체결 {metrics['efficiency']['sell_fills']}  "
          f"사이클 {metrics['efficiency']['cycles']}  승률 {metrics['efficiency']['win_rate']*100:.1f}%")
    print(f"  실행실패율 {metrics['verification']['execution_failure_rate']*100:.3f}%  주문체결률 "
          f"{metrics['verification']['order_fill_rate']*100:.2f}%  검증 {metrics['verification']}")


def _avg_holding(trades: pd.DataFrame) -> float:
    if trades.empty:
        return 0.0
    first = trades[trades["side"] == "BUY"].groupby("ticker")["date"].min()
    sells = trades[trades["side"] == "SELL"].groupby("ticker")["date"].agg(["min", "max"])
    spans = [(sells.loc[t, "max"] - first[t]).days for t in sells.index if t in first.index]
    return float(np.mean(spans)) if spans else 0.0


def _bootstrap(daily: pd.DataFrame, dates: list[date], avg_holding: float = 60.0) -> dict:
    eq = daily["equity"].astype(float).tolist()
    rets = M.daily_returns(eq)
    block = min(M.dynamic_block_length(avg_holding), max(20, len(rets) // 5))
    lo, hi = M.bootstrap_ci(rets, M.cagr_from_returns, n_boot=2000, block=block)
    s_lo, s_hi = M.bootstrap_ci(rets, lambda r: float(np.mean(r) / np.std(r) * np.sqrt(252)) if np.std(r) else 0.0,
                                n_boot=1000, block=block)
    return {"bootstrap_cagr_ci": [lo, hi], "bootstrap_sharpe_ci": [s_lo, s_hi], "block_length": block}


if __name__ == "__main__":
    main()
