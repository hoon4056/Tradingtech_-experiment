"""EXP-2026-003 진단 — 왕복 거래 쌍 복원·비용 분해·신호 군집 (보고서 수치 원천).

산출물:
  trade_pairs_{variant}_{window}.csv  왕복 거래 단위 진단
  diagnostics_{variant}_{window}.json 보고서에 쓰는 요약 수치
"""
from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 100_000_000.0


def pairs(variant: str, window: str) -> pd.DataFrame:
    t = pd.read_csv(HERE / f"trade_log_{variant}_{window}.csv", dtype={"ticker": str})
    opens: dict[str, deque] = defaultdict(deque)
    rows = []
    for r in t.itertuples():
        if r.side == "BUY":
            opens[r.ticker].append({
                "date": r.date, "price": r.fill_price, "qty": r.quantity,
                "commission": r.commission, "slippage": r.slippage_cost,
            })
            continue
        remaining = r.quantity
        while remaining > 0 and opens[r.ticker]:
            lot = opens[r.ticker][0]
            take = min(remaining, lot["qty"])
            share = take / lot["qty"]
            entry_notional = lot["price"] * take
            exit_notional = r.fill_price * take
            sell_commission_share = r.commission * (take / r.quantity)
            sell_tax_share = r.tax * (take / r.quantity)
            sell_slip_share = r.slippage_cost * (take / r.quantity)
            buy_comm_share = lot["commission"] * share
            buy_slip_share = lot["slippage"] * share
            costs = buy_comm_share + sell_commission_share + sell_tax_share + buy_slip_share + sell_slip_share
            gross = exit_notional - entry_notional
            net = gross - costs
            rows.append({
                "ticker": r.ticker, "name": r.name,
                "entry_date": lot["date"], "exit_date": r.date,
                "entry_price": lot["price"], "exit_price": r.fill_price,
                "quantity": take, "entry_notional": entry_notional,
                "gross_pnl": gross, "costs": costs, "net_pnl": net,
                "gross_return": gross / entry_notional if entry_notional else 0.0,
                "net_return": net / entry_notional if entry_notional else 0.0,
                "buy_slippage": buy_slip_share, "sell_slippage": sell_slip_share,
                "buy_commission": buy_comm_share, "sell_commission": sell_commission_share,
                "tax": sell_tax_share,
                "entry_gap_from_open": np.nan,
                "days_held": (pd.Timestamp(r.date) - pd.Timestamp(lot["date"])).days,
                "market": "KOSDAQ" if r.ticker in KOSDAQ else "KOSPI",
            })
            lot["qty"] -= take
            remaining -= take
            if lot["qty"] == 0:
                opens[r.ticker].popleft()
    return pd.DataFrame(rows)


UNIVERSE = json.loads((HERE / "data" / "universe.json").read_text(encoding="utf-8"))
KOSDAQ = {u["ticker"] for u in UNIVERSE if u["market"] == "KOSDAQ"}


def summarize(p: pd.DataFrame, variant: str, window: str) -> dict:
    if p.empty:
        return {}
    gross_pos = p[p["gross_pnl"] > 0]["gross_pnl"]
    gross_neg = p[p["gross_pnl"] <= 0]["gross_pnl"]
    net_pos = p[p["net_pnl"] > 0]["net_pnl"]
    net_neg = p[p["net_pnl"] <= 0]["net_pnl"]
    cost_lines = p[["buy_commission", "sell_commission", "tax", "buy_slippage", "sell_slippage"]].sum()
    total_cost = float(cost_lines.sum())
    # 실효 슬리피지: 명목 0.05% 대비 초과분(호가단위 올림 효과)
    nominal_slip = 0.0005 * (p["entry_notional"].sum() + p["exit_price"].mul(p["quantity"]).sum())
    realized_slip = float(p["buy_slippage"].sum() + p["sell_slippage"].sum())
    by_year = p.assign(year=pd.to_datetime(p["exit_date"]).dt.year).groupby("year").agg(
        trades=("net_pnl", "size"), gross=("gross_pnl", "sum"), costs=("costs", "sum"),
        net=("net_pnl", "sum"))
    tickers = p.groupby("name").agg(trades=("net_pnl", "size"), gross=("gross_pnl", "sum"),
                                    net=("net_pnl", "sum"), avg_gross_return=("gross_return", "mean")).sort_values("net")
    return {
        "variant": variant, "window": window,
        "trades": int(len(p)),
        "gross_mean_pct": float(p["gross_return"].mean()),
        "gross_median_pct": float(p["gross_return"].median()),
        "net_mean_pct": float(p["net_return"].mean()),
        "net_median_pct": float(p["net_return"].median()),
        "gross_win_rate": float((p["gross_pnl"] > 0).mean()),
        "net_win_rate": float((p["net_pnl"] > 0).mean()),
        "gross_pf": float(gross_pos.sum() / abs(gross_neg.sum())) if len(gross_neg) else None,
        "net_pf": float(net_pos.sum() / abs(net_neg.sum())) if len(net_neg) else None,
        "gross_payoff": float(gross_pos.mean() / abs(gross_neg.mean())) if len(gross_neg) else None,
        "net_payoff": float(net_pos.mean() / abs(net_neg.mean())) if len(net_neg) else None,
        "cost_pct_mean": float((p["costs"] / p["entry_notional"]).mean()),
        "cost_lines": {k: float(v) for k, v in cost_lines.items()},
        "total_cost": total_cost,
        "nominal_slippage": float(nominal_slip),
        "realized_slippage": realized_slip,
        "tick_rounding_excess": float(realized_slip - nominal_slip),
        "buy_slippage_median_pct": float((p["buy_slippage"] / p["entry_notional"]).median()),
        "gross_return_buckets": {
            "<=-3%": float((p["gross_return"] <= -0.03).mean()),
            "-3~-1%": float(((p["gross_return"] > -0.03) & (p["gross_return"] <= -0.01)).mean()),
            "-1~0%": float(((p["gross_return"] > -0.01) & (p["gross_return"] <= 0)).mean()),
            "0~1%": float(((p["gross_return"] > 0) & (p["gross_return"] <= 0.01)).mean()),
            "1~3%": float(((p["gross_return"] > 0.01) & (p["gross_return"] <= 0.03)).mean()),
            ">3%": float((p["gross_return"] > 0.03).mean()),
        },
        "best_trades": p.nlargest(3, "net_pnl")[["name", "entry_date", "exit_date", "gross_return", "net_return", "net_pnl"]].to_dict("records"),
        "worst_trades": p.nsmallest(3, "net_pnl")[["name", "entry_date", "exit_date", "gross_return", "net_return", "net_pnl"]].to_dict("records"),
        "by_year": {str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in by_year.to_dict("index").items()},
        "by_market": {k: {"trades": int(v["net_pnl"].size), "gross": float(v["gross_pnl"].sum()),
                          "net": float(v["net_pnl"].sum())} for k, v in p.groupby("market")},
        "worst_tickers": tickers.head(5).reset_index().to_dict("records"),
        "best_tickers": tickers.tail(5).reset_index().to_dict("records"),
        "days_held_median": float(p["days_held"].median()),
    }


def main() -> None:
    out = {}
    for variant, window in [("primary", "IS"), ("primary", "OOS"), ("primary", "FULL"),
                            ("orig_close", "IS"), ("orig_close", "OOS"), ("slot_alloc", "IS")]:
        p = pairs(variant, window)
        p.to_csv(HERE / f"trade_pairs_{variant}_{window}.csv", index=False)
        out[f"{variant}_{window}"] = summarize(p, variant, window)
        s = out[f"{variant}_{window}"]
        print(f"{variant}/{window}: trades {s['trades']} gross {s['gross_mean_pct']*100:.3f}% "
              f"net {s['net_mean_pct']*100:.3f}% grossWR {s['gross_win_rate']*100:.1f}% "
              f"cost {s['cost_pct_mean']*100:.3f}% tick_excess {s['tick_rounding_excess']:,.0f}")
    (HERE / "diagnostics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                                           encoding="utf-8")
    p = pd.read_csv(HERE / "trade_pairs_primary_FULL.csv")
    print("\nby year:\n", p.assign(year=pd.to_datetime(p["exit_date"]).dt.year)
          .groupby("year")[["gross_pnl", "costs", "net_pnl"]].sum() / 1e6)
    print("\ntick rounding: nominal slip {:,.0f} vs realized {:,.0f}".format(
        out["primary_FULL"]["nominal_slippage"], out["primary_FULL"]["realized_slippage"]))
    print("median buy slippage %:", out["primary_FULL"]["buy_slippage_median_pct"])


if __name__ == "__main__":
    main()
