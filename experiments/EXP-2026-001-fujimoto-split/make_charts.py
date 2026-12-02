"""EXP-2026-001 보고서용 차트 생성."""
from __future__ import annotations

import json
import sys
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

COLORS = {"strat": "#1f6feb", "index": "#8a8f98", "bh": "#d29922"}


def load(window: str) -> pd.DataFrame:
    df = pd.read_csv(HERE / f"daily_equity_{window}.csv", parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def drawdown(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1


def chart_equity():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, window, title in zip(axes, ["is", "oos"], ["설계 구간(IS) 2021-12 ~ 2025-11", "봉인 구간(OOS) 2025-12 ~ 2026-11"]):
        d = load(window)
        ax.plot(d["date"], d["nav_index"], color=COLORS["strat"], lw=1.8, label="전략")
        ax.plot(d["date"], d["bench_index_nav"], color=COLORS["index"], lw=1.2, ls="--", label="시장지수(복합)")
        ax.plot(d["date"], d["bh_nav"], color=COLORS["bh"], lw=1.2, ls=":", label="동일종목 B&H")
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("NAV (시작 1,000)")
        ax.legend(fontsize=8, loc="upper left")
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("EXP-2026-001 후지모토 분할매매 — 7종목 동일가중 합산 NAV", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "chart_equity.png", bbox_inches="tight")
    plt.close(fig)


def chart_drawdown():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6))
    for ax, window in zip(axes, ["is", "oos"]):
        d = load(window)
        ax.fill_between(d["date"], drawdown(d["nav_index"]) * 100, 0, color=COLORS["strat"], alpha=0.35, label="전략")
        ax.plot(d["date"], drawdown(d["bh_nav"]) * 100, color=COLORS["bh"], lw=1.0, ls=":", label="B&H")
        ax.plot(d["date"], drawdown(d["bench_index_nav"]) * 100, color=COLORS["index"], lw=1.0, ls="--", label="지수")
        ax.set_title("낙폭 곡선 " + ("(IS)" if window == "is" else "(OOS)"), fontsize=11)
        ax.set_ylabel("Drawdown (%)")
        ax.legend(fontsize=8, loc="lower left")
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_drawdown.png", bbox_inches="tight")
    plt.close(fig)


def chart_heatmap():
    d = load("full")
    s = pd.Series(d["nav_index"].values, index=d["date"]).resample("ME").last()
    m = s.pct_change().dropna() * 100
    table = pd.DataFrame({"y": m.index.year, "m": m.index.month, "v": m.values})
    pivot = table.pivot(index="y", columns="m", values="v").reindex(columns=range(1, 13))
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    data = pivot.values.astype(float)
    vmax = np.nanmax(np.abs(data))
    im = ax.imshow(data, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(12), [f"{i}월" for i in range(1, 13)], fontsize=8)
    ax.set_yticks(range(len(pivot.index)), [str(y) for y in pivot.index], fontsize=8)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", fontsize=7)
    ax.set_title("월별 수익률(%) — 전체 기간(2021-12 ~ 2026-11)", fontsize=11)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_monthly_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def chart_position():
    d = load("full")
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(d["date"], (1 - d["cash_weight"]) * 100, color=COLORS["strat"], lw=1.2)
    ax.set_ylabel("주식 비중 (%)")
    ax.set_ylim(0, 100)
    ax.set_title("합산 주식 투입 비중 추이(전체 기간)", fontsize=11)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_position.png", bbox_inches="tight")
    plt.close(fig)


def chart_stock_bars():
    m = json.load(open(HERE / "metrics_is.json"))
    rows = []
    for code, v in m["per_stock"].items():
        rows.append((v["name"], v["strategy"]["total_return"] * 100, v["bh"]["total_return"] * 100, v["index"]["total_return"] * 100))
    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(x - 0.27, [r[1] for r in rows], 0.27, label="전략", color=COLORS["strat"])
    ax.bar(x, [r[3] for r in rows], 0.27, label="지수", color=COLORS["index"])
    ax.bar(x + 0.27, [r[2] for r in rows], 0.27, label="B&H", color=COLORS["bh"])
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("총수익률 (%)")
    ax.set_title("종목별 총수익률(IS 4년) — 전략 · 지수 · B&H", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_stock_bars.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    chart_equity()
    chart_drawdown()
    chart_heatmap()
    chart_position()
    chart_stock_bars()
    print("charts:", sorted(p.name for p in OUT.glob("*.png")))
