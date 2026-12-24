"""EXP-2026-008 터틀 55/20 돈치안 돌파 — 보고서용 차트 생성."""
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

COLORS = {"strat": "#1f6feb", "index": "#8a8f98", "bh": "#d29922", "alt": "#bf3989",
          "neg": "#cf222e", "pos": "#1a7f37"}


def load(suffix: str) -> pd.DataFrame:
    return pd.read_csv(HERE / f"daily_equity_{suffix}.csv", parse_dates=["date"])


def chart_equity(full: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(full["date"], full["nav_index"], color=COLORS["strat"], lw=1.7,
            label="전략(터틀 55/20 · N=10 · 2N 손절)")
    ax.plot(full["date"], full["bh_nav_index"], color=COLORS["bh"], lw=1.3,
            label="동일 유니버스 30종목 균등 B&H")
    ax.plot(full["date"], full["bench_index_nav"], color=COLORS["index"], lw=1.3,
            label="KOSPI·KOSDAQ 복합지수")
    ax.axvline(pd.Timestamp("2025-12-01"), color="#57606a", ls="--", lw=1)
    ymin, ymax = ax.get_ylim()
    ax.text(pd.Timestamp("2025-12-08"), ymax * 0.80, "봉인 OOS 개봉", fontsize=8, color="#57606a")
    ax.set_title("자산곡선 — NAV 지수(시작 1,000), 2016-12~2026-11 (FULL)")
    ax.set_ylabel("NAV 지수")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_equity.png")
    plt.close(fig)


def chart_drawdown(full: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    for col, color, label in (("nav_index", COLORS["strat"], "전략"),
                              ("bh_nav_index", COLORS["bh"], "B&H"),
                              ("bench_index_nav", COLORS["index"], "지수")):
        s = full[col].astype(float)
        dd = s / s.cummax() - 1
        ax.plot(full["date"], dd * 100, color=color, lw=1.2, label=label)
    ax.set_title("낙폭(Drawdown) — 고점 대비 하락률(%), FULL")
    ax.set_ylabel("%")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_drawdown.png")
    plt.close(fig)


def chart_yearly(full: pd.DataFrame) -> None:
    d = full.set_index("date")
    s = d["equity"].resample("YE").last()
    b = d["bh_equity"].resample("YE").last()
    sr = s.pct_change()
    br = b.pct_change()
    sr.iloc[0] = s.iloc[0] / 1e8 - 1
    br.iloc[0] = b.iloc[0] / 1e8 - 1
    years = [f"{i.year}" for i in sr.index]
    x = np.arange(len(years))
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.bar(x - 0.2, sr.values * 100, width=0.4, color=COLORS["strat"], label="전략")
    ax.bar(x + 0.2, br.values * 100, width=0.4, color=COLORS["bh"], label="동일 유니버스 B&H")
    ax.axhline(0, color="#24292f", lw=0.8)
    ax.set_xticks(x, years)
    ax.set_ylabel("연 수익률(%)")
    ax.set_title("연도별 수익률 — 전략 vs 동일 유니버스 B&H (2016은 12월 한 달)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_yearly.png")
    plt.close(fig)


def chart_exit_reasons() -> None:
    t = pd.read_csv(HERE / "trade_log_primary_IS.csv")
    sell = t[t["side"] == "SELL"]
    order = ["EXIT_STOP", "EXIT_LOW", "EXIT_POOL_DROP", "EXIT_CARRY"]
    labels = {"EXIT_STOP": "2N 손절", "EXIT_LOW": "20일 저가", "EXIT_POOL_DROP": "풀 탈락",
              "EXIT_CARRY": "청산 이월"}
    cnt = [int((sell["reason_tag"] == k).sum()) for k in order]
    pnl = [float(sell.loc[sell["reason_tag"] == k, "realized_pnl"].sum()) / 1e6 for k in order]
    win = [float((sell.loc[sell["reason_tag"] == k, "realized_pnl"] > 0).mean() * 100) if cnt[i] else 0.0
           for i, k in enumerate(order)]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))
    ax = axes[0]
    ax.bar([labels[k] for k in order], cnt, color=["#cf222e", "#1a7f37", "#8250df", "#57606a"])
    for i, v in enumerate(cnt):
        ax.text(i, v + 3, str(v), ha="center", fontsize=8)
    ax.set_ylabel("청산 건수 (IS)")
    ax.set_title("IS 청산 사유별 건수 — 2N 손절이 절반 이상")
    ax2 = axes[1]
    cols = ["#cf222e" if v < 0 else "#1a7f37" for v in pnl]
    ax2.bar([labels[k] for k in order], pnl, color=cols)
    for i, v in enumerate(pnl):
        ax2.text(i, v + (3 if v >= 0 else -8), f"{v:+.1f}M\n승률 {win[i]:.0f}%", ha="center", fontsize=7)
    ax2.axhline(0, color="#24292f", lw=0.8)
    ax2.set_ylabel("실현손익 합계 (백만 원)")
    ax2.set_title("청산 사유별 실현손익(IS) — 손절 227건이 −170M")
    fig.tight_layout()
    fig.savefig(OUT / "chart_exit_reasons.png")
    plt.close(fig)


def chart_variants() -> None:
    names = [("primary", "primary\n55/20·2N·N10"), ("no_stop", "no_stop\n2N 제외"),
             ("fast20_10", "fast20_10\n20/10"), ("n5", "n5\n슬롯 5"),
             ("n15", "n15\n슬롯 15"), ("close_ch", "close_ch\n종가 채널")]
    ms = [json.loads((HERE / f"metrics_{k}_IS.json").read_text(encoding="utf-8")) for k, _ in names]
    cagr = [m["returns"]["cagr"] * 100 for m in ms]
    mdd = [m["returns"]["mdd"] * 100 for m in ms]
    sharpe = [m["returns"]["sharpe"] for m in ms]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, vals, title, ylab in ((axes[0], cagr, "IS CAGR(%) — B&H 7.61%·지수 7.11%", "%"),
                                  (axes[1], mdd, "IS MDD(%) — B&H −47.31%", "%"),
                                  (axes[2], sharpe, "IS Sharpe — B&H 0.471", "")):
        cols = [COLORS["strat"]] + ["#8a8f98"] * (len(names) - 1)
        bars = ax.bar(x, vals, color=cols)
        ax.axhline(7.61 if ylab == "%" and "CAGR" in title else (-47.31 if "MDD" in title else 0.471),
                   color=COLORS["bh"], ls="--", lw=1.1, label="B&H")
        if "MDD" in title:
            ax.axhline(0, color="#24292f", lw=0.8)
        ax.set_xticks(x, [n for _, n in names], fontsize=6.5)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "chart_variants.png")
    plt.close(fig)


def chart_heatmap(full: pd.DataFrame) -> None:
    d = full.set_index("date")["equity"].resample("ME").last().pct_change().dropna() * 100
    tbl = pd.DataFrame({"year": d.index.year, "month": d.index.month, "ret": d.values})
    pv = tbl.pivot(index="year", columns="month", values="ret")
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    vmax = np.nanmax(np.abs(pv.values))
    im = ax.imshow(pv.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(12), [f"{m}월" for m in range(1, 13)], fontsize=8)
    ax.set_yticks(range(len(pv.index)), [str(y) for y in pv.index], fontsize=8)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) > vmax * 0.6 else "#24292f")
    ax.set_title("월별 수익률 히트맵(%) — FULL 2016-12~2026-11")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(OUT / "chart_heatmap.png")
    plt.close(fig)


def chart_exposure(full: pd.DataFrame) -> None:
    d = full.set_index("date")
    fig, ax = plt.subplots(figsize=(9.5, 3.3))
    ax.fill_between(d.index, (1 - d["cash_weight"]) * 100, color=COLORS["strat"], alpha=0.35,
                    label="주식 노출 비중(%)")
    ax.set_ylabel("노출 비중(%)")
    ax.set_ylim(0, 100)
    ax2 = ax.twinx()
    ax2.plot(d.index, d["open_positions"], color=COLORS["alt"], lw=0.9, label="보유 종목 수")
    ax2.set_ylabel("보유 종목 수")
    ax2.set_ylim(0, 10.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    ax.set_title("주식 노출 비중과 보유 종목 수 — 추세가 없으면 자동으로 현금 (FULL)")
    fig.tight_layout()
    fig.savefig(OUT / "chart_exposure.png")
    plt.close(fig)


def main() -> None:
    full = load("primary_FULL")
    chart_equity(full)
    chart_drawdown(full)
    chart_yearly(full)
    chart_exit_reasons()
    chart_variants()
    chart_heatmap(full)
    chart_exposure(full)
    print("charts written to", OUT)


if __name__ == "__main__":
    main()
