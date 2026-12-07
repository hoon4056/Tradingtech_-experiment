"""EXP-2026-005-1(시가총액 상위 유니버스) 보고서용 차트 생성."""
from __future__ import annotations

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
    ax.plot(full["date"], full["nav_index"], color=COLORS["strat"], lw=1.8, label="전략(듀얼 모멘텀 상위 5 · 시총 유니버스)")
    ax.plot(full["date"], full["bh_nav_index"], color=COLORS["bh"], lw=1.3, label="연 1회 교체 풀 30종목 균등 B&H")
    ax.plot(full["date"], full["bench_index_nav"], color=COLORS["index"], lw=1.3, label="KOSPI·KOSDAQ 복합지수")
    ax.axvline(pd.Timestamp("2025-12-01"), color="#57606a", ls="--", lw=1)
    ax.text(pd.Timestamp("2025-12-05"), full["nav_index"].max() * 0.45, "봉인 OOS 개봉", fontsize=8, color="#57606a")
    ax.set_yscale("log")
    ax.set_title("자산곡선 — NAV 지수(시작 1,000, 로그 축), 2016-12~2026-11")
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


def chart_monthly(full: pd.DataFrame) -> None:
    s = full.set_index("date")["nav_index"].astype(float)
    m = s.resample("ME").last().pct_change().dropna() * 100
    table = pd.DataFrame({"y": m.index.year, "m": m.index.month, "r": m.values})
    pivot = table.pivot(index="y", columns="m", values="r")
    fig, ax = plt.subplots(figsize=(9.5, 3.0))
    vmax = float(np.nanmax(np.abs(pivot.values)))
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(pivot.shape[1]), [f"{c}월" for c in pivot.columns])
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7)
    ax.set_title("월별 수익률(%) — 전략")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(OUT / "chart_monthly.png")
    plt.close(fig)


def chart_concentration() -> None:
    ba = pd.read_csv(HERE / "daily_by_asset_primary_FULL.csv", parse_dates=["date"])
    eq = pd.read_csv(HERE / "daily_equity_primary_FULL.csv", parse_dates=["date"])
    px = ba.pivot_table(index="date", columns="ticker", values="weight", aggfunc="sum").fillna(0)
    top = px.max().sort_values(ascending=False)
    focus = list(top.index[:3])
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    ax = axes[0]
    for t, color in zip(focus, ("#cf222e", "#bf3989", "#1f6feb")):
        ax.plot(px.index, px[t] * 100, color=color, lw=1.2, label=f"{t}")
    ax.plot(eq["date"], eq["cash_weight"] * 100, color="#57606a", lw=1.0, ls="--", label="현금 비중")
    ax.set_ylabel("%")
    ax.set_title("총자산 대비 비중(%) — 교체만 하고 비중을 조정하지 않은 결과")
    ax.legend(fontsize=8)
    ax2 = axes[1]
    ax2.plot(eq["date"], eq["open_positions"], color=COLORS["strat"], lw=1.0)
    ax2.set_ylabel("보유 종목 수")
    ax2.set_ylim(0, 6)
    fig.tight_layout()
    fig.savefig(OUT / "chart_concentration.png")
    plt.close(fig)


def chart_contrib() -> None:
    t = pd.read_csv(HERE / "trade_log_primary_FULL.csv", dtype={"ticker": str})
    t["ticker"] = t["ticker"].str.zfill(6)
    s = (t[t["side"] == "SELL"].groupby(["ticker", "name"])["realized_pnl"].sum())
    # 기말 보유 종목의 미실현 손익도 같은 이름 축에 더한다(집중도가 이익의 대부분임을 보이기 위해)
    ba = pd.read_csv(HERE / "daily_by_asset_primary_FULL.csv", parse_dates=["date"])
    last = ba[ba["date"] == ba["date"].max()].copy()
    last = last[last["quantity"] > 0]
    last["ticker"] = last["ticker"].astype(str).str.zfill(6)
    cash = pd.read_csv(HERE / "daily_equity_primary_FULL.csv").iloc[-1]["cash"]
    for _, r in last.iterrows():
        upnl = (float(r["close"]) * float(r["quantity"])) - float(r["average_price"]) * float(r["quantity"])
        key = (str(r["ticker"]), str(r["ticker"]))
        s.loc[key] = s.get(key, 0.0) + upnl
    s = s.sort_values()
    names = dict(zip(t["ticker"], t["name"]))
    labels = [f"{names.get(k, k)} ({k})" for k, n in s.index]
    fig, ax = plt.subplots(figsize=(9.5, 7.0))
    colors = ["#cf222e" if v < 0 else "#1a7f37" for v in s.values]
    ax.barh(range(len(s)), s.values / 1e6, color=colors)
    ax.set_yticks(range(len(s)), labels, fontsize=6.5)
    ax.axvline(0, color="#24292f", lw=0.8)
    ax.set_xlabel("손익(백만 원, 실현 + 기말 미실현)")
    ax.set_title("종목별 손익 기여(전체 10년, 실현손익 + 기말 미실현)")
    fig.tight_layout()
    fig.savefig(OUT / "chart_contrib.png")
    plt.close(fig)


def chart_variants() -> None:
    base = load("primary_FULL")
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.plot(base["date"], base["nav_index"], color=COLORS["strat"], lw=1.5, label="1차(상위 5·절대 rf 0%)")
    for suffix, color, label, ls in (("no_abs_FULL", "#bf3989", "절대 필터 제거", "--"),
                                     ("top3_FULL", "#8250df", "상위 3종목", "-."),
                                     ("top10_FULL", "#1a7f37", "상위 10종목", ":"),
                                     ("rf3_FULL", "#57606a", "절대 기준 rf 3%", (0, (1, 1))),
                                     ("surv_only_FULL", "#0969da", "폐지종목 제외", (0, (3, 1, 1, 1)))):
        p = HERE / f"daily_equity_{suffix}.csv"
        if p.exists():
            d = load(suffix)
            ax.plot(d["date"], d["nav_index"], color=color, lw=1.0, ls=ls, label=label)
    ax.plot(base["date"], base["bh_nav_index"], color=COLORS["bh"], lw=1.0, ls=":", label="B&H")
    ax.set_yscale("log")
    ax.set_title("사전 선언 변형 비교 — 전체 구간 NAV(로그 축)")
    ax.set_ylabel("NAV 지수")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "chart_variants.png")
    plt.close(fig)


def chart_yearly() -> None:
    full = load("primary_FULL")
    d = full.copy()
    d["year"] = d["date"].dt.year
    rows = []
    for y, g in d.groupby("year"):
        rows.append({"year": y,
                     "전략": g["nav_index"].iloc[-1] / g["nav_index"].iloc[0] - 1,
                     "B&H": g["bh_nav_index"].iloc[-1] / g["bh_nav_index"].iloc[0] - 1,
                     "지수": g["bench_index_nav"].iloc[-1] / g["bench_index_nav"].iloc[0] - 1})
    t = pd.DataFrame(rows).set_index("year") * 100
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    x = np.arange(len(t))
    for i, (col, color) in enumerate((("전략", COLORS["strat"]), ("B&H", COLORS["bh"]), ("지수", COLORS["index"]))):
        ax.bar(x + (i - 1) * 0.27, t[col], width=0.25, color=color, label=col)
    ax.axhline(0, color="#24292f", lw=0.8)
    ax.set_xticks(x, t.index)
    ax.set_ylabel("%")
    ax.set_title("연도별 수익률(%) — 전략 vs B&H vs 지수")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_yearly.png")
    plt.close(fig)


if __name__ == "__main__":
    full = load("primary_FULL")
    chart_equity(full)
    chart_drawdown(full)
    chart_monthly(full)
    chart_concentration()
    chart_contrib()
    chart_variants()
    chart_yearly()
    print(sorted(p.name for p in OUT.glob("*.png")))
