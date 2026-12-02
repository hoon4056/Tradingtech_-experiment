"""EXP-2026-001 백테스트 실행·지표·산출물 생성.

사용:
  python3 experiments/EXP-2026-001-fujimoto-split/run_experiment.py --window IS
  python3 experiments/EXP-2026-001-fujimoto-split/run_experiment.py --window OOS --unseal
  python3 experiments/EXP-2026-001-fujimoto-split/run_experiment.py --variant reentry --window IS

봉인 규칙: --window OOS는 spec.lock이 존재하고 --unseal 플래그가 있어야 실행된다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from engine import config, metrics as M  # noqa: E402
from engine.corporate_actions import CorporateAction  # noqa: E402
from engine.execution import Bar, ExecutionContext  # noqa: E402
from engine.runner import BacktestEngine  # noqa: E402
from strategy import BuyAndHold, FujimotoSplit, LadderConfig  # noqa: E402

EXP = "EXP-2026-001"
DATA = HERE / "data"
SEED = 10_000_000.0

UNIVERSE = [
    ("005930", "삼성전자", "KOSPI"),
    ("000660", "SK하이닉스", "KOSPI"),
    ("005380", "현대차", "KOSPI"),
    ("035420", "NAVER", "KOSPI"),
    ("051910", "LG화학", "KOSPI"),
    ("247540", "에코프로비엠", "KOSDAQ"),
    ("196170", "알테오젠", "KOSDAQ"),
]

IS = (date(2021, 12, 1), date(2025, 11, 30))
OOS = (date(2025, 12, 1), date(2026, 11, 30))
FULL = (date(2021, 12, 1), date(2026, 11, 30))
WINDOWS = {"IS": IS, "OOS": OOS, "FULL": FULL}


# --------------------------------------------------------------------------- data
def load_calendar() -> list[date]:
    idx = pd.read_csv(DATA / "index" / "KOSPI.csv", parse_dates=["date"])
    return [d.date() for d in idx["date"]]


def load_raw(ticker: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / "raw" / f"{ticker}.csv", parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def build_bars(ticker: str, calendar: list[date], start: date, end: date) -> list[Bar]:
    raw = load_raw(ticker)
    by_day = {d.date(): r for d, r in zip(raw["date"], raw.itertuples())}
    prev_close = None
    bars: list[Bar] = []
    # 시작 직전 종가 확보
    before = raw[raw["date"] < pd.Timestamp(start)]
    if not before.empty:
        prev_close = float(before.iloc[-1]["close"])
    for day in calendar:
        if day < start or day > end:
            continue
        row = by_day.get(day)
        if row is None or row.volume <= 0:
            bars.append(Bar(day, prev_close, prev_close, prev_close, prev_close, 0.0,
                            prev_close=prev_close, suspended=True))
            continue
        bars.append(Bar(day, float(row.open), float(row.high), float(row.low), float(row.close),
                        float(row.volume), prev_close=prev_close))
        prev_close = float(row.close)
    return bars


def load_corporate_actions(ticker: str) -> list[CorporateAction]:
    df = pd.read_csv(HERE / "corporate_actions.csv", dtype=str).fillna("")
    out = []
    for r in df[df["ticker"] == ticker].itertuples():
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


def load_index(symbol: str, calendar: list[date], start: date, end: date) -> pd.Series:
    idx = pd.read_csv(DATA / "index" / f"{symbol}.csv", parse_dates=["date"])
    idx["date"] = idx["date"].dt.date
    s = idx.set_index("date")["close"]
    days = [d for d in calendar if start <= d <= end]
    return s.reindex(days).ffill()


# ----------------------------------------------------------------------- run one
@dataclass
class RunOutput:
    ticker: str
    name: str
    market: str
    window: str
    daily: pd.DataFrame
    fills: list
    missed: list
    expired: list
    cash_flows: list
    orders: list
    cycles: list
    same_bar_dual_days: int = 0
    decide_days: int = 0


def run_one(ticker: str, name: str, market: str, window: str, reentry: bool) -> RunOutput:
    start, end = WINDOWS[window]
    calendar = load_calendar()
    prior = [d for d in calendar if d < start]
    signal_day = prior[-1]
    bars = build_bars(ticker, calendar, signal_day, end)
    cfg = LadderConfig(seed=SEED, market=market, reentry=reentry)
    strat = FujimotoSplit(cfg, entry_signal_date=signal_day)
    engine = BacktestEngine(
        bars, cash=SEED,
        ctx=ExecutionContext(market=market, instrument="STOCK", slippage_rate=0.0005),
        corporate_actions=load_corporate_actions(ticker),
    )
    result = engine.run(_with_hook(strat))
    daily = pd.DataFrame(result.daily)
    daily["nav_index"] = daily["equity"] / SEED * 1000
    out = RunOutput(ticker, name, market, window, daily, result.fills, result.missed,
                    result.expired, result.cash_flows, strat.order_log, strat.cycles)
    out.same_bar_dual_days = strat.same_bar_dual_days
    out.decide_days = strat.decide_days
    return out


def _with_hook(strategy):
    """엔진이 체결 직후 strategy.on_fill을 호출하도록 감싼다."""
    class Hooked:
        def decide(self, state, history):
            return strategy.decide(state, history)

        def on_fill(self, fill):
            strategy.on_fill(fill)
    return Hooked()


def run_bh(ticker: str, window: str) -> pd.DataFrame:
    start, end = WINDOWS[window]
    calendar = load_calendar()
    signal_day = [d for d in calendar if d < start][-1]
    bars = build_bars(ticker, calendar, signal_day, end)
    strat = BuyAndHold(SEED, entry_signal_date=signal_day)
    engine = BacktestEngine(
        bars, cash=SEED,
        ctx=ExecutionContext(market="KOSPI" if ticker not in ("247540", "196170") else "KOSDAQ",
                             instrument="STOCK", slippage_rate=0.0005),
        corporate_actions=load_corporate_actions(ticker),
    )
    result = engine.run(strat)
    df = pd.DataFrame(result.daily)
    df["nav_index"] = df["equity"] / SEED * 1000
    return df


# ---------------------------------------------------------------------- verify
def verify(out: RunOutput) -> dict:
    d = out.daily
    cash_neg = int((d["cash"] < -1e-6).sum())
    recon = float((d["equity"] - (d["cash"] + d["market_value"])).abs().max())
    closes = dict(zip(d["date"], d["close_price"]))
    lows = {}
    highs = {}
    raw = load_raw(out.ticker)
    for r in raw.itertuples():
        lows[r.date.date()] = float(r.low)
        highs[r.date.date()] = float(r.high)
    violations = 0
    for f in out.fills:
        lo, hi = lows.get(f.date), highs.get(f.date)
        if lo is None:
            continue
        if f.price < lo - 1 or f.price > hi + 1:
            violations += 1
    return {
        "cash_negative_count": cash_neg,
        "trade_equity_reconciled": bool(recon < 1.0),
        "equity_reconcile_max_abs": recon,
        "price_range_violations": violations,
    }


# ----------------------------------------------------------------------- trades
def build_trade_log(out: RunOutput) -> pd.DataFrame:
    """체결 로그 + 기업행위·배당을 반영한 평균원가 실현손익.

    현금은 엔진 일별 잔고(daily)에서 직접 가져와 체결·배당·기업행위가 모두 반영되게 한다.
    """
    win_start, win_end = out.daily["date"].iloc[0], out.daily["date"].iloc[-1]
    actions = [a for a in load_corporate_actions(out.ticker) if win_start <= a.date <= win_end]
    daily = out.daily.set_index("date")
    events = []
    for a in actions:
        events.append((a.date, 0, "ACTION", a))
    for cf in out.cash_flows:
        events.append((cf["date"], 1, "CASH", cf))
    for f in out.fills:
        events.append((f.date, 2, "FILL", f))
    events.sort(key=lambda e: (e[0], e[1]))

    order_meta: dict[tuple, dict] = {}
    for o in out.orders:
        order_meta[(o["signal_date"], o["tag"])] = o

    qty, avg_cost = 0, 0.0
    rows = []
    seq = 0
    for day, _priority, kind, obj in events:
        if kind == "ACTION":
            a = obj
            if a.type in {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"} and qty > 0:
                raw = qty * a.ratio
                new_qty = int(raw)
                frac = raw - new_qty
                if frac > 0:
                    try:
                        open_px = float(load_raw(out.ticker).set_index("date").loc[pd.Timestamp(day), "open"])
                    except KeyError:
                        open_px = 0.0
                    # 단수주 현금은 엔진이 현금에 반영하므로 손익에는 영향 없음
                qty = new_qty
                avg_cost = avg_cost / a.ratio if a.ratio else avg_cost
            continue
        if kind == "CASH":
            continue
        f = obj
        seq += 1
        realized = 0.0
        if f.side == "BUY":
            unit_cost = (f.gross_amount + f.commission) / f.quantity
            avg_cost = (avg_cost * qty + unit_cost * f.quantity) / (qty + f.quantity)
            qty += f.quantity
        else:
            if f.quantity > qty:
                raise AssertionError(f"{out.ticker} {f.date}: 매도 수량이 보유 수량을 초과({f.quantity}>{qty})")
            realized = (f.gross_amount - f.commission - f.tax) - avg_cost * f.quantity
            qty -= f.quantity
            if qty == 0:
                avg_cost = 0.0
        meta = None
        for (sig, tag), o in order_meta.items():
            if tag == f.reason and sig <= f.date:
                meta = o
        cash_after = float(daily.loc[day, "cash"]) if day in daily.index else None
        equity_after = float(daily.loc[day, "equity"]) if day in daily.index else None
        rows.append({
            "date": day,
            "exp_id": EXP,
            "window": out.window,
            "ticker": f"A{out.ticker}",
            "seq": seq,
            "side": f.side,
            "reason_tag": f.reason,
            "order_type": meta["type"] if meta else "",
            "signal_date": meta["signal_date"] if meta else "",
            "order_price": meta["limit_price"] if meta and meta["limit_price"] else "",
            "fill_price": f.price,
            "quantity": f.quantity,
            "gross_amount": f.gross_amount,
            "commission": f.commission,
            "tax": f.tax,
            "slippage_cost": f.slippage_cost,
            "net_cash_flow": f.net_cash_flow,
            "realized_pnl": round(realized, 2) if f.side == "SELL" else 0.0,
            "position_after": qty,
            "avg_cost_after": round(avg_cost, 2),
            "cash_after": round(cash_after, 2) if cash_after is not None else "",
            "equity_after": round(equity_after, 2) if equity_after is not None else "",
            "note": "",
        })
    final_engine_qty = int(out.daily["position_qty"].iloc[-1])
    if qty != final_engine_qty:
        raise AssertionError(f"{out.ticker}: 로그 최종 수량 {qty} != 엔진 최종 수량 {final_engine_qty}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- metrics
def series_metrics(equity: pd.Series, dates: list[date], bench: pd.Series | None = None,
                   rf_annual: float = 0.0) -> dict:
    eq = equity.astype(float).tolist()
    rets = M.daily_returns(eq)
    y = (dates[-1] - dates[0]).days / 365.25
    out = {
        "total_return": M.total_return(eq),
        "cagr": M.cagr(eq, dates),
        "volatility": M.volatility(rets),
        "sharpe": M.sharpe(rets, rf_annual=rf_annual),
        "sharpe_rf3": M.sharpe(rets, rf_annual=0.03),
        "sortino": M.sortino(rets, rf_annual=rf_annual),
        "mdd": M.max_drawdown(eq)["mdd"],
        "longest_recovery": M.longest_recovery(eq, dates),
        "calmar": M.calmar(M.cagr(eq, dates), M.max_drawdown(eq)["mdd"]),
        "years": y,
    }
    if bench is not None and len(bench) == len(eq):
        b = bench.astype(float).tolist()
        out["bench_cagr"] = M.cagr(b, dates)
        out["alpha_vs_bench"] = out["cagr"] - out["bench_cagr"]
        out["capm_alpha"] = M.capm_alpha(rets, M.daily_returns(b))
        out["bench_mdd"] = M.max_drawdown(b)["mdd"]
        out["corr"] = float(np.corrcoef(rets, M.daily_returns(b))[0, 1]) if len(rets) > 2 else 0.0
        out["downside_capture"] = _capture(rets, M.daily_returns(b), "down")
        out["upside_capture"] = _capture(rets, M.daily_returns(b), "up")
    return out


def _capture(rets, bench, side):
    pairs = [(r, b) for r, b in zip(rets, bench) if (b < 0 if side == "down" else b > 0)]
    if not pairs:
        return 0.0
    r = sum(p[0] for p in pairs) / len(pairs)
    b = sum(p[1] for p in pairs) / len(pairs)
    return r / b if b else 0.0


def trade_stats(trades: pd.DataFrame, equity: pd.Series, years: float) -> dict:
    sells = trades[trades["side"] == "SELL"] if not trades.empty else trades
    pnls = sells["realized_pnl"].tolist() if not sells.empty else []
    total_buy = trades[trades["side"] == "BUY"]["gross_amount"].sum() if not trades.empty else 0.0
    total_sell = trades[trades["side"] == "SELL"]["gross_amount"].sum() if not trades.empty else 0.0
    avg_eq = float(equity.mean())
    return {
        "closed_trades": len(pnls),
        "win_rate": M.win_rate(pnls),
        "payoff_ratio": M.payoff_ratio(pnls),
        "profit_factor": M.profit_factor(pnls),
        "turnover": M.turnover(total_buy, total_sell, avg_eq, years),
        "trades_per_year": M.trades_per_year(len(pnls), years),
        "realized_pnl_total": float(sum(pnls)),
    }


# --------------------------------------------------------------- regime labels
def regime_series(index_close: pd.Series, calendar: list[date]) -> dict[date, str]:
    idx = index_close.dropna()
    ma200 = idx.rolling(200, min_periods=200).mean()
    ret60 = idx.pct_change(60)
    labels: dict[date, str] = {}
    months = sorted({(d.year, d.month) for d in idx.index})
    month_end = {}
    for d in idx.index:
        month_end[(d.year, d.month)] = d
    ordered = [month_end[m] for m in months]
    for i in range(len(ordered) - 1):
        d = ordered[i]
        if pd.isna(ma200.get(d)) or pd.isna(ret60.get(d)):
            label = "횡보장"
        elif idx[d] >= ma200[d] and ret60[d] >= 0.05:
            label = "상승장"
        elif idx[d] < ma200[d] and ret60[d] <= -0.05:
            label = "하락장"
        else:
            label = "횡보장"
        nxt = ordered[i + 1]
        for day in idx.index:
            if ordered[i] < day <= nxt:
                labels[day] = label
        mm = (nxt.year, nxt.month)
    # 마지막 달은 직전 라벨 유지
    last_label = labels.get(ordered[-2], "횡보장")
    for day in idx.index:
        if day > ordered[-2]:
            labels.setdefault(day, last_label)
    return labels


def monthly_returns(equity: pd.Series) -> pd.Series:
    s = equity.copy()
    s.index = pd.to_datetime(s.index)
    m = s.resample("ME").last().dropna()
    return m.pct_change().dropna()


def regime_table(strat: pd.Series, bench: pd.Series, labels: dict[date, str]) -> list[dict]:
    sr = monthly_returns(strat)
    br = monthly_returns(bench)
    lab_by_month = {}
    for day, lab in labels.items():
        lab_by_month[pd.Timestamp(day).to_period("M")] = lab
    rows = []
    for name in ["상승장", "하락장", "횡보장"]:
        months = [p for p in sr.index.to_period("M") if lab_by_month.get(p) == name and p in br.index.to_period("M")]
        if not months:
            rows.append({"regime": name, "months": 0})
            continue
        sv = [sr[pd.Timestamp(p.to_timestamp("M"))] for p in months if pd.Timestamp(p.to_timestamp("M")) in sr.index]
        bv = [br[pd.Timestamp(p.to_timestamp("M"))] for p in months if pd.Timestamp(p.to_timestamp("M")) in br.index]
        rows.append({
            "regime": name, "months": len(sv),
            "strategy_avg": float(np.mean(sv)) if sv else 0.0,
            "bench_avg": float(np.mean(bv)) if bv else 0.0,
            "hit_rate": float(np.mean([1 if x > 0 else 0 for x in sv])) if sv else 0.0,
        })
    return rows


# -------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", choices=["IS", "OOS", "FULL"], default="IS")
    ap.add_argument("--variant", choices=["primary", "reentry"], default="primary")
    ap.add_argument("--unseal", action="store_true")
    args = ap.parse_args()

    if args.window == "OOS" and not (HERE / "spec.lock").exists():
        raise SystemExit("OOS는 규칙 동결(spec.lock) 전에는 열 수 없다.")
    if args.window == "OOS" and not args.unseal:
        raise SystemExit("OOS 개봉은 --unseal 플래그가 필요하다(1회 개봉 원칙).")

    reentry = args.variant == "reentry"
    suffix = ("_reentry" if reentry else "") + "_" + args.window.lower()
    outputs = []
    for ticker, name, market in UNIVERSE:
        outputs.append(run_one(ticker, name, market, args.window, reentry))

    calendar = load_calendar()
    start, end = WINDOWS[args.window]
    base_day = [d for d in calendar if d < start][-1]
    idx_kospi = load_index("KOSPI", calendar, base_day, end)
    idx_kosdaq = load_index("KOSDAQ", calendar, base_day, end)
    dates = list(outputs[0].daily["date"])
    kospi_al = idx_kospi.reindex(dates).ffill()
    kosdaq_al = idx_kosdaq.reindex(dates).ffill()

    per_stock = {}
    out_same_bar = {o.ticker: getattr(o, "same_bar_dual_days", 0) for o in outputs}
    trade_frames = []
    daily_frames = []
    for out in outputs:
        bench = (kospi_al if out.market == "KOSPI" else kosdaq_al).astype(float)
        bench_equity = bench / bench.iloc[0] * SEED
        bh = run_bh(out.ticker, args.window)
        bh_equity = bh["equity"].astype(float)
        bh_equity.index = bh["date"]
        bh_equity = bh_equity.reindex(dates).ffill()

        strat_metrics = series_metrics(out.daily["equity"], dates, bench_equity)
        bench_metrics = series_metrics(bench_equity, dates)
        bh_metrics = series_metrics(bh_equity, dates)

        trades = build_trade_log(out)
        trade_frames.append(trades)
        years = (dates[-1] - dates[0]).days / 365.25
        eff = trade_stats(trades, out.daily["equity"], years)
        eff["avg_cash_weight"] = float(out.daily["cash_weight"].mean())
        # 미체결(§3.5): 실행 실패·이월만기만. SKIPPED_LOT_TOO_SMALL·SKIPPED_NO_CASH는 '건너뜀'으로 별도 집계.
        exec_fail = [m for m in out.missed if m["reason"] not in ("SKIPPED_LOT_TOO_SMALL", "SKIPPED_NO_CASH", "SKIPPED_ZERO_QTY")]
        skips = [m for m in out.missed if m["reason"] in ("SKIPPED_LOT_TOO_SMALL", "SKIPPED_NO_CASH", "SKIPPED_ZERO_QTY")]
        eff["missed_rate"] = len(exec_fail) / max(1, len(out.fills) + len(exec_fail))
        eff["missed_execution"] = len(exec_fail)
        eff["skipped_orders"] = len(skips)
        eff["order_fill_rate"] = len(out.fills) / max(1, len(out.fills) + len(exec_fail) + len(out.expired))
        eff["day_expired_orders"] = len(out.expired)
        eff["same_bar_dual_days"] = out_same_bar.get(out.ticker, 0)
        eff["filled_orders"] = len(out.fills)
        eff["cycles"] = len(out.cycles)
        eff["avg_holding_days"] = float(np.mean([
            (pd.Timestamp(c["exit_date"]) - pd.Timestamp(c["entry_date"])).days
            for c in out.cycles if c.get("exit_date") and c.get("entry_date")
        ])) if out.cycles else 0.0
        eff["max_position_weight"] = float(((out.daily["market_value"] / out.daily["equity"]).max()))
        ver = verify(out)

        d = out.daily.copy()
        d["bench_index_nav"] = bench_equity.values / SEED * 1000
        d["bh_equity"] = bh_equity.values
        d["bh_nav"] = bh_equity.values / SEED * 1000
        d["cash_weight"] = d["cash_weight"]
        d["ticker"] = f"A{out.ticker}"
        d["window"] = args.window
        daily_frames.append(d)

        per_stock[out.ticker] = {
            "name": out.name, "market": out.market,
            "strategy": strat_metrics, "index": bench_metrics, "bh": bh_metrics,
            "efficiency": eff, "verification": ver,
            "dividends": float(sum(c["amount"] for c in out.cash_flows if c["type"] == "DIVIDEND")),
            "split_cash": float(sum(c["amount"] for c in out.cash_flows if c["type"] != "DIVIDEND")),
        }

    trades_all = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    daily_all = pd.concat(daily_frames, ignore_index=True)

    # 집계(7종목 동일 시드 합산)
    agg = daily_all.groupby("date").agg({
        "cash": "sum", "market_value": "sum", "equity": "sum",
        "bench_index_nav": "sum", "bh_equity": "sum", "bh_nav": "sum",
        "position_qty": "sum", "cash_weight": "mean",
    }).reset_index()
    agg = agg.sort_values("date").reset_index(drop=True)
    agg["nav_index"] = agg["equity"] / (SEED * len(UNIVERSE)) * 1000
    agg["bench_index_nav"] = agg["bench_index_nav"] / len(UNIVERSE)
    agg["bh_nav"] = agg["bh_nav"] / len(UNIVERSE)
    agg["cash_weight"] = agg["cash"] / agg["equity"]

    dates_agg = list(agg["date"])
    agg_metrics = series_metrics(agg["equity"], dates_agg, agg["bench_index_nav"])
    idx_agg_metrics = series_metrics(agg["bench_index_nav"], dates_agg)
    bh_agg_metrics = series_metrics(agg["bh_equity"], dates_agg)
    years = (dates_agg[-1] - dates_agg[0]).days / 365.25
    agg_eff = trade_stats(trades_all, agg["equity"], years)
    agg_eff["avg_cash_weight"] = float(agg["cash_weight"].mean())
    agg_eff["closed_trades"] = int((trades_all["side"] == "SELL").sum()) if not trades_all.empty else 0
    _fail = sum(1 for o in outputs for m in o.missed if m["reason"] not in ("SKIPPED_LOT_TOO_SMALL", "SKIPPED_NO_CASH", "SKIPPED_ZERO_QTY"))
    _skip = sum(1 for o in outputs for m in o.missed if m["reason"] in ("SKIPPED_LOT_TOO_SMALL", "SKIPPED_NO_CASH", "SKIPPED_ZERO_QTY"))
    _fills = sum(len(o.fills) for o in outputs)
    _expired = sum(len(o.expired) for o in outputs)
    agg_eff["missed_execution"] = _fail
    agg_eff["skipped_orders"] = _skip
    agg_eff["missed_rate"] = _fail / max(1, _fills + _fail)
    agg_eff["order_fill_rate"] = _fills / max(1, _fills + _fail + _expired)
    agg_eff["day_expired_orders"] = _expired
    agg_eff["total_cycles"] = sum(len(o.cycles) for o in outputs)
    _cd = [(pd.Timestamp(c["exit_date"]) - pd.Timestamp(c["entry_date"])).days
           for o in outputs for c in o.cycles if c.get("exit_date") and c.get("entry_date")]
    agg_eff["avg_cycle_days"] = float(np.mean(_cd)) if _cd else 0.0

    # 부트스트랩
    rets = M.daily_returns(agg["equity"].tolist())
    cycle_days = []
    for out in outputs:
        for c in out.cycles:
            if c.get("entry_date") and c.get("exit_date"):
                cycle_days.append((pd.Timestamp(c["exit_date"]) - pd.Timestamp(c["entry_date"])).days * 252 / 365)
    avg_hold_trading_days = float(np.mean(cycle_days)) if cycle_days else 60.0
    block = int(max(20, min(M.dynamic_block_length(avg_hold_trading_days), max(20, len(rets) // 5))))
    cagr_lo, cagr_hi = M.bootstrap_ci(rets, M.cagr_from_returns, block=block, seed=20261202)
    sharpe_fn = lambda x: float(np.mean(x) / np.std(x) * math.sqrt(252)) if np.std(x) > 0 else 0.0
    sharpe_lo, sharpe_hi = M.bootstrap_ci(rets, sharpe_fn, block=block, seed=20261202)
    monthly = monthly_returns(pd.Series(agg["equity"].values, index=pd.to_datetime(agg["date"])))
    t_stat = float(np.mean(monthly) / (np.std(monthly, ddof=1) / math.sqrt(len(monthly)))) if len(monthly) > 2 and np.std(monthly) > 0 else 0.0

    # 국면
    labels_kospi = regime_series(idx_kospi, calendar)
    labels_kosdaq = regime_series(idx_kosdaq, calendar)
    labels_comp = labels_kospi  # 집계는 KOSPI 라벨(5/7 비중)로 표기, 종목별은 시장별
    agg_dates = pd.to_datetime(agg["date"])
    regime_rows = regime_table(
        pd.Series(agg["equity"].values, index=agg_dates),
        pd.Series((agg["bench_index_nav"] * SEED * len(UNIVERSE) / 1000).values, index=agg_dates),
        labels_comp,
    )
    per_stock_regime = {}
    for out in outputs:
        lab = labels_kospi if out.market == "KOSPI" else labels_kosdaq
        bench = (kospi_al if out.market == "KOSPI" else kosdaq_al).astype(float)
        per_stock_regime[out.ticker] = regime_table(
            pd.Series(out.daily["equity"].values, index=out.daily["date"]),
            pd.Series(bench.values / bench.iloc[0] * SEED, index=out.daily["date"]),
            lab,
        )

    # 산출물
    trades_all.to_csv(HERE / f"trade_log{suffix}.csv", index=False, encoding="utf-8-sig")
    agg.to_csv(HERE / f"daily_equity{suffix}.csv", index=False, encoding="utf-8-sig")
    daily_all.to_csv(HERE / f"daily_equity_by_stock{suffix}.csv", index=False, encoding="utf-8-sig")
    cf = pd.concat([pd.DataFrame(o.cash_flows).assign(ticker=o.ticker, window=args.window) for o in outputs], ignore_index=True)
    if not cf.empty:
        cf.to_csv(HERE / f"cash_flows{suffix}.csv", index=False, encoding="utf-8-sig")

    metrics_out = {
        "meta": {
            "exp_id": EXP,
            "variant": args.variant,
            "window": args.window,
            "period": [str(dates_agg[0]), str(dates_agg[-1])],
            "seed_per_stock": SEED,
            "universe": [t for t, _, _ in UNIVERSE],
            "rf_source": "fallback_zero",
            "engine_commit": _engine_commit(),
            "spec_sha256": _spec_sha(),
            "data_manifest_sha256": _manifest_sha(),
        },
        "returns": {
            "total_return": agg_metrics["total_return"],
            "cagr": agg_metrics["cagr"],
            "alpha_vs_index": agg_metrics["alpha_vs_bench"],
            "alpha_vs_bh": agg_metrics["cagr"] - bh_agg_metrics["cagr"],
            "capm_alpha": agg_metrics["capm_alpha"],
        },
        "risk": {
            "volatility": agg_metrics["volatility"],
            "mdd": agg_metrics["mdd"],
            "longest_recovery_days": agg_metrics["longest_recovery"],
            "calmar": agg_metrics["calmar"],
        },
        "efficiency": agg_eff,
        "practicality": {
            "trades_per_year": agg_eff["trades_per_year"],
            "avg_holding_days": float(np.mean([v["efficiency"]["avg_holding_days"] for v in per_stock.values()])),
            "missed_rate": float(np.mean([v["efficiency"]["missed_rate"] for v in per_stock.values()])),
            "difficulty": 2,
        },
        "benchmark": {
            "index_cagr": agg_metrics["bench_cagr"],
            "index_sharpe": idx_agg_metrics["sharpe"],
            "index_calmar": idx_agg_metrics["calmar"],
            "index_volatility": idx_agg_metrics["volatility"],
            "bh_cagr": bh_agg_metrics["cagr"],
            "bh_sharpe": bh_agg_metrics["sharpe"],
            "bh_calmar": bh_agg_metrics["calmar"],
            "strategy_sharpe": agg_metrics["sharpe"],
            "strategy_calmar": agg_metrics["calmar"],
            "index_mdd": idx_agg_metrics["mdd"],
            "bh_mdd": bh_agg_metrics["mdd"],
            "index_total_return": float(agg["bench_index_nav"].iloc[-1] / agg["bench_index_nav"].iloc[0] - 1),
            "bh_total_return": bh_agg_metrics["total_return"],
        },
        "statistics": {
            "bootstrap_cagr_ci": [cagr_lo, cagr_hi],
            "bootstrap_sharpe_ci": [sharpe_lo, sharpe_hi],
            "block_length": block,
            "monthly_t_stat": t_stat,
            "n_trials": 1,
        },
        "verification": {
            "cash_negative_count": int(sum(v["verification"]["cash_negative_count"] for v in per_stock.values())),
            "price_range_violations": int(sum(v["verification"]["price_range_violations"] for v in per_stock.values())),
            "trade_equity_reconciled": all(v["verification"]["trade_equity_reconciled"] for v in per_stock.values()),
        },
        "regime": regime_rows,
        "sensitivity": {
            "same_bar_dual_days": int(sum(o.same_bar_dual_days for o in outputs)),
            "signal_days": int(sum(o.decide_days for o in outputs)),
            "same_bar_dual_ratio": float(sum(o.same_bar_dual_days for o in outputs) / max(1, sum(o.decide_days for o in outputs))),
        },
        "per_stock": per_stock,
        "per_stock_regime": per_stock_regime,
    }
    (HERE / f"metrics{suffix}.json").write_text(
        json.dumps(_clean(metrics_out), ensure_ascii=False, indent=2)
    )

    print(f"[{args.window}/{args.variant}] 총수익률 {agg_metrics['total_return']*100:.2f}%  "
          f"CAGR {agg_metrics['cagr']*100:.2f}%  MDD {agg_metrics['mdd']*100:.2f}%  "
          f"B&H CAGR {bh_agg_metrics['cagr']*100:.2f}%  지수 CAGR {agg_metrics['bench_cagr']*100:.2f}%")
    for t, v in per_stock.items():
        print(f"  {t} {v['name']:<7} 전략 {v['strategy']['total_return']*100:8.2f}%  "
              f"B&H {v['bh']['total_return']*100:8.2f}%  지수 {v['index']['total_return']*100:8.2f}%  "
              f"체결 {v['efficiency']['filled_orders']:3d}  미체결률 {v['efficiency']['missed_rate']*100:5.2f}%")
    print("regime:", regime_rows)


def _clean(obj):
    """numpy 스칼라·날짜를 JSON 직렬화 가능한 기본형으로 변환."""
    import datetime as _dt
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (_dt.date, _dt.datetime, pd.Timestamp)):
        return str(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _engine_commit() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _spec_sha() -> str | None:
    lock = HERE / "spec.lock"
    if lock.exists():
        return json.loads(lock.read_text()).get("sha256")
    return None


def _manifest_sha() -> str | None:
    p = DATA / "manifest.json"
    if not p.exists():
        return None
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
