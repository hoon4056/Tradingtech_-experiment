"""EXP-2026-003 보고서용 차트 생성."""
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

COLORS = {"strat": "#1f6feb", "index": "#8a8f98", "bh": "#d29922", "alt": "#bf3989", "neg": "#cf222e"}


def load(suffix: str) -> pd.DataFrame:
    return pd.read_csv(HERE / f"daily_equity_{suffix}.csv", parse_dates=["date"])


def chart_equity(full: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(full["date"], full["nav_index"], color=COLORS["strat"], lw=1.8, label="전략(변동성 돌파 K=0.5)")
    ax.plot(full["date"], full["bh_nav_index"], color=COLORS["bh"], lw=1.3, label="동일 30종목 균등 B&H")
    ax.plot(full["date"], full["bench_index_nav"], color=COLORS["index"], lw=1.3, label="KOSPI·KOSDAQ 복합지수")
    ax.axvline(pd.Timestamp("2025-12-01"), color="#57606a", ls="--", lw=1)
    ax.text(pd.Timestamp("2025-12-05"), full["nav_index"].max() * 0.55, "봉인 OOS 개봉", fontsize=8, color="#57606a")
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


def chart_cost() -> None:
    """연도별 그로스 ↔ 비용 ↔ 넷."""
    d = json.loads((HERE / "diagnostics.json").read_text(encoding="utf-8"))["primary_FULL"]["by_year"]
    years = sorted(d)
    gross = [d[y]["gross"] / 1e6 for y in years]
    costs = [-d[y]["costs"] / 1e6 for y in years]
    net = [d[y]["net"] / 1e6 for y in years]
    x = np.arange(len(years))
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.bar(x - 0.22, gross, width=0.2, color="#1a7f37", label="슬리피지 후·세전(가격 손익)")
    ax.bar(x, costs, width=0.2, color=COLORS["neg"], label="비용(수수료+세금+슬리피지)")
    ax.bar(x + 0.22, net, width=0.2, color="#57606a", label="비용 후 순손익")
    ax.axhline(0, color="#24292f", lw=0.8)
    ax.set_xticks(x, years)
    ax.set_ylabel("백만 원")
    ax.set_title("연도별 손익 분해 — 가격으로 번 돈보다 비용이 크다")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_cost.png")
    plt.close(fig)


def chart_trade_hist() -> None:
    p = pd.read_csv(HERE / "trade_pairs_primary_FULL.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    bins = np.arange(-6, 6.2, 0.4)
    for ax, col, title in ((axes[0], "gross_return", "체결가 기준(슬리피지 후·세전)"),
                           (axes[1], "net_return", "비용 전액 차감 후")):
        v = p[col] * 100
        ax.hist(v.clip(-6, 6), bins=bins, color=COLORS["strat"] if col == "gross_return" else "#57606a")
        ax.axvline(0, color="#24292f", lw=0.8)
        ax.axvline(v.mean(), color=COLORS["neg"], lw=1.2, ls="--")
        ax.set_title(f"{title} · 평균 {v.mean():.2f}%", fontsize=9)
        ax.set_xlabel("거래당 수익률(%)")
    axes[0].set_ylabel("거래 수")
    fig.suptitle(f"왕복 거래 {len(p):,}건의 수익률 분포 (x축 -6~+6%로 자름)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "chart_trade_hist.png")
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


def chart_cluster(full: pd.DataFrame) -> None:
    t = pd.read_csv(HERE / "trade_log_primary_FULL.csv", dtype={"ticker": str})
    entries = t[t["side"] == "BUY"].groupby("date").size()
    entries.index = pd.to_datetime(entries.index)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1, 2]})
    axes[0].hist(entries.values, bins=range(0, 32), color=COLORS["strat"])
    axes[0].set_title("하루 진입 종목 수 분포", fontsize=9)
    axes[0].set_xlabel("종목 수")
    axes[0].set_ylabel("일수")
    axes[1].plot(full["date"], full["open_positions"], color=COLORS["strat"], lw=1.0)
    axes[1].set_title("보유 종목 수 추이(최대 30)", fontsize=9)
    axes[1].set_ylim(0, 31)
    fig.tight_layout()
    fig.savefig(OUT / "chart_cluster.png")
    plt.close(fig)


def chart_variants() -> None:
    base = load("primary_IS")
    orig = load("orig_close_IS")
    slot = load("slot_alloc_IS")
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.plot(base["date"], base["nav_index"], color=COLORS["strat"], lw=1.5, label="1차(익일 시가 청산·비례 배분)")
    ax.plot(orig["date"], orig["nav_index"], color=COLORS["alt"], lw=1.2, label="원전형(당일 종가 청산)")
    ax.plot(slot["date"], slot["nav_index"], color="#1a7f37", lw=1.2, ls="--", label="배분 민감도(슬롯·종목코드 순)")
    ax.plot(base["date"], base["bh_nav_index"], color=COLORS["bh"], lw=1.0, ls=":", label="B&H")
    ax.set_title("사전 선언 변형 비교 — 설계 구간(IS) NAV")
    ax.set_ylabel("NAV 지수")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "chart_variants.png")
    plt.close(fig)


if __name__ == "__main__":
    full = load("primary_FULL")
    chart_equity(full)
    chart_drawdown(full)
    chart_cost()
    chart_trade_hist()
    chart_monthly(full)
    chart_cluster(full)
    chart_variants()
    print(sorted(p.name for p in OUT.glob("*.png")))
