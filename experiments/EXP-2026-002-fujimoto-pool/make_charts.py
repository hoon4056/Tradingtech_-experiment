"""EXP-2026-002 보고서용 차트 생성."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "charts"
OUT.mkdir(exist_ok=True)

for name in ("Noto Sans CJK KR", "Noto Sans CJK KR Regular"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

COLORS = {"strat": "#1f6feb", "index": "#8a8f98", "bh": "#d29922", "alt": "#bf3989"}


def load_suffix(suffix: str) -> pd.DataFrame:
    df = pd.read_csv(HERE / f"daily_equity_{suffix}.csv", parse_dates=["date"])
    return df


def chart_equity(full: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(full["date"], full["nav_index"], color=COLORS["strat"], lw=1.8, label="전략(공용 현금풀)")
    ax.plot(full["date"], full["bh_nav_index"], color=COLORS["bh"], lw=1.3, label="동일 30종목 균등 B&H")
    ax.plot(full["date"], full["bench_index_nav"], color=COLORS["index"], lw=1.3, label="KOSPI·KOSDAQ 복합지수")
    ax.axvline(pd.Timestamp("2025-12-01"), color="#57606a", ls="--", lw=1)
    ax.text(pd.Timestamp("2025-12-08"), full["nav_index"].min() * 1.02, "봉인 OOS 개봉", fontsize=8, color="#57606a")
    ax.set_title("자산곡선 — NAV 지수(시작 1,000), 2021-12~2026-11")
    ax.set_ylabel("NAV 지수")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_equity.png")
    plt.close(fig)


def chart_drawdown(full: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    for col, color, label in (("nav_index", COLORS["strat"], "전략"), ("bh_nav_index", COLORS["bh"], "B&H"),
                              ("bench_index_nav", COLORS["index"], "지수")):
        s = full[col].astype(float)
        dd = s / s.cummax() - 1
        ax.plot(full["date"], dd * 100, color=color, lw=1.2, label=label)
    ax.set_title("낙폭(Drawdown) — 고점 대비 하락률(%)")
    ax.set_ylabel("%")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_drawdown.png")
    plt.close(fig)


def chart_cash(full: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    ax.fill_between(full["date"], full["cash_weight"] * 100, color="#8fb8ff", alpha=0.6)
    ax.plot(full["date"], full["cash_weight"] * 100, color=COLORS["strat"], lw=1.0)
    ax.set_ylim(0, 100)
    ax.set_title("현금 비중(%) — 계좌에서 놀고 있는 돈")
    ax.set_ylabel("%")
    ax2 = ax.twinx()
    ax2.plot(full["date"], full["open_positions"], color=COLORS["alt"], lw=1.0)
    ax2.set_ylabel("보유 종목 수")
    ax2.grid(False)
    fig.tight_layout()
    fig.savefig(OUT / "chart_cash.png")
    plt.close(fig)


def chart_monthly(full: pd.DataFrame) -> None:
    s = full.set_index("date")["nav_index"].astype(float)
    m = s.resample("ME").last().pct_change().dropna() * 100
    table = pd.DataFrame({"y": m.index.year, "m": m.index.month, "r": m.values})
    pivot = table.pivot(index="y", columns="m", values="r")
    fig, ax = plt.subplots(figsize=(9.5, 2.6))
    vmax = float(np.nanmax(np.abs(pivot.values)))
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(pivot.shape[1]), [f"{c}월" for c in pivot.columns])
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7)
    ax.set_title("월별 수익률(%) — 전략")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(OUT / "chart_monthly.png")
    plt.close(fig)


def chart_positions(full: pd.DataFrame) -> None:
    last = full.iloc[-1]
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    ax.bar(["주식", "현금"], [last["market_value"] / 1e8, last["cash"] / 1e8],
           color=[COLORS["strat"], "#c9d1d9"])
    ax.set_title(f"종료 시점 자산 구성 — 총 {last['equity']/1e8:.2f}억 원 (주식 {last['market_value']/1e8:.2f}억·현금 {last['cash']/1e8:.2f}억)")
    ax.set_ylabel("억 원")
    fig.tight_layout()
    fig.savefig(OUT / "chart_positions.png")
    plt.close(fig)


def chart_stocks() -> None:
    t = pd.read_csv(HERE / "trade_log_cash_pool_FULL.csv", dtype={"ticker": str})
    t["ticker"] = t["ticker"].str.zfill(6)
    realized = t[t["side"] == "SELL"].groupby("name")["realized_pnl"].sum() / 1e6
    by = pd.read_csv(HERE / "daily_by_asset_cash_pool_FULL.csv", dtype={"ticker": str})
    by["ticker"] = by["ticker"].str.zfill(6)
    last = by[by["date"] == by["date"].max()].copy()
    last["unreal"] = last["quantity"] * (last["close"] - last["average_price"]) / 1e6
    unreal = last.set_index("ticker")["unreal"]
    names = {r.ticker: r.name for r in t.drop_duplicates("ticker").itertuples()}
    last["name"] = last["ticker"].map(names)
    unreal = last.set_index("name")["unreal"]
    total = realized.add(unreal, fill_value=0).sort_values()
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    colors = ["#cf222e" if v < 0 else "#1a7f37" for v in total.values]
    ax.barh(range(len(total)), total.values, color=colors)
    ax.set_yticks(range(len(total)), [n[:12] for n in total.index], fontsize=7)
    ax.set_xlabel("백만 원 (실현 + 미실현)")
    ax.set_title("종목별 손익 기여 — 청산이익 + 기말 미실현 평가손익")
    fig.tight_layout()
    fig.savefig(OUT / "chart_stocks.png")
    plt.close(fig)


def chart_sensitivity() -> None:
    base = load_suffix("cash_pool_IS")
    alt = load_suffix("cash_pool_IS_s20")
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    ax.plot(base["date"], base["nav_index"], color=COLORS["strat"], lw=1.4, label="슬롯 30 (계획 100%·본 실험)")
    ax.plot(alt["date"], alt["nav_index"], color=COLORS["alt"], lw=1.4, label="슬롯 20 (계획 150%·과다배정 민감도)")
    ax.plot(base["date"], base["bh_nav_index"], color=COLORS["bh"], lw=1.0, ls="--", label="B&H")
    ax.set_title("민감도 — 자금이 모자랄 때(슬롯 20) 공용풀의 작동")
    ax.set_ylabel("NAV 지수")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_sensitivity.png")
    plt.close(fig)


if __name__ == "__main__":
    full = load_suffix("cash_pool_FULL")
    chart_equity(full)
    chart_drawdown(full)
    chart_cash(full)
    chart_monthly(full)
    chart_positions(full)
    chart_stocks()
    if (HERE / "daily_equity_cash_pool_IS_s20.csv").exists():
        chart_sensitivity()
    print(sorted(p.name for p in OUT.glob("*.png")))
