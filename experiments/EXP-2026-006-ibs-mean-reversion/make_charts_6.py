"""EXP-2026-006 IBS 되돌림 — 보고서용 차트 생성."""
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

COLORS = {"strat": "#1f6feb", "index": "#8a8f98", "bh": "#d29922", "alt": "#bf3989", "neg": "#cf222e", "pos": "#1a7f37"}


def load(suffix: str) -> pd.DataFrame:
    return pd.read_csv(HERE / f"daily_equity_{suffix}.csv", parse_dates=["date"])


def chart_equity(full: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(full["date"], full["nav_index"], color=COLORS["strat"], lw=1.7, label="전략(IBS 되돌림 · 10슬롯)")
    ax.plot(full["date"], full["bh_nav_index"], color=COLORS["bh"], lw=1.3, label="동일 유니버스 30종목 균등 B&H")
    ax.plot(full["date"], full["bench_index_nav"], color=COLORS["index"], lw=1.3, label="KOSPI·KOSDAQ 복합지수")
    ax.axvline(pd.Timestamp("2025-12-01"), color="#57606a", ls="--", lw=1)
    ymin, ymax = ax.get_ylim()
    ax.text(pd.Timestamp("2025-12-08"), ymax * 0.78, "봉인 OOS 개봉", fontsize=8, color="#57606a")
    ax.set_title("자산곡선 — NAV 지수(시작 1,000, 로그 축), 2021-12~2026-11")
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
    ax.set_title("월별 수익률(%) — 전략(전체 5년)")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(OUT / "chart_monthly.png")
    plt.close(fig)


def chart_yearly(full: pd.DataFrame) -> None:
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
    ax.set_xticks(x, [f"{y}" for y in t.index])
    ax.set_ylabel("%")
    ax.set_title("연도별 수익률(%) — 전략 vs B&H vs 지수 (2021·2026은 부분 연도)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_yearly.png")
    plt.close(fig)


def chart_expectancy() -> None:
    m_is = json.loads((HERE / "metrics_primary_IS.json").read_text(encoding="utf-8"))
    m_oos = json.loads((HERE / "metrics_primary_OOS.json").read_text(encoding="utf-8"))
    m_full = json.loads((HERE / "metrics_primary_FULL.json").read_text(encoding="utf-8"))
    rt = pd.read_csv(HERE / "round_trips_primary_IS.csv")
    by = rt.groupby("exit_reason").agg(gross=("gross_return_raw", "mean"), net=("net_return", "mean"),
                                       cost=("cost_pct", "mean"), n=("pnl", "size")).reindex(["EXIT_IBS", "EXIT_TIME"])
    labels = ["전체 IS", "IBS≥0.8 청산", "5일 시간청산", "전체 FULL", "봉인 OOS"]
    gross = [m_is["efficiency"]["costs"]["gross_expectancy_pct"] * 100,
             by.loc["EXIT_IBS", "gross"] * 100, by.loc["EXIT_TIME", "gross"] * 100,
             m_full["efficiency"]["costs"]["gross_expectancy_pct"] * 100,
             m_oos["efficiency"]["costs"]["gross_expectancy_pct"] * 100]
    cost = [m_is["efficiency"]["costs"]["cost_pct_of_entry"] * 100,
            by.loc["EXIT_IBS", "cost"] * 100, by.loc["EXIT_TIME", "cost"] * 100,
            m_full["efficiency"]["costs"]["cost_pct_of_entry"] * 100,
            m_oos["efficiency"]["costs"]["cost_pct_of_entry"] * 100]
    net = [m_is["efficiency"]["costs"]["net_expectancy_pct"] * 100,
           by.loc["EXIT_IBS", "net"] * 100, by.loc["EXIT_TIME", "net"] * 100,
           m_full["efficiency"]["costs"]["net_expectancy_pct"] * 100,
           m_oos["efficiency"]["costs"]["net_expectancy_pct"] * 100]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.bar(x - 0.27, gross, width=0.26, color="#1f6feb", label="신호 기대값(원시가 기준)")
    ax.bar(x, cost, width=0.26, color="#cf222e", label="거래당 비용")
    ax.bar(x + 0.27, net, width=0.26, color="#1a7f37", label="순기대값")
    for i in range(len(labels)):
        for dx, v in ((-0.27, gross[i]), (0.0, cost[i]), (0.27, net[i])):
            ax.text(x[i] + dx, v + (0.04 if v >= 0 else -0.12), f"{v:+.2f}", ha="center", fontsize=7)
    ax.axhline(0, color="#24292f", lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("% (거래당)")
    ax.set_title("거래당 기대값 vs 비용 — IBS 청산은 양(+), 시간청산은 음(−)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_expectancy.png")
    plt.close(fig)


def chart_cost_waterfall() -> None:
    m = json.loads((HERE / "metrics_primary_IS.json").read_text(encoding="utf-8"))
    c = m["efficiency"]["costs"]
    gross = c["gross_expectancy_pct"] * 100
    total_cost = c["cost_pct_of_entry"] * 100
    # 총비용을 수수료·거래세·슬리피지로 비중 배분(표시용)
    gross_won = c["gross_expectancy_pct"] * 0 + total_cost  # placeholder
    n = c["closed_trades"]
    total_cost_won = c["total_cost"]
    shares = {"수수료": c["commission"] / total_cost_won, "거래세": c["tax"] / total_cost_won,
              "슬리피지": c["slippage"] / total_cost_won}
    parts = {k: total_cost * v for k, v in shares.items()}
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    names = ["신호 기대값", "수수료", "거래세", "슬리피지", "순기대값"]
    values = [gross, parts["수수료"], parts["거래세"], parts["슬리피지"]]
    colors = ["#1f6feb", "#cf222e", "#a40e26", "#cf222e"]
    ax.bar(names[:4], values, color=colors)
    ax.bar(["순기대값"], [c["net_expectancy_pct"] * 100], color="#1a7f37" if c["net_expectancy_pct"] > 0 else "#cf222e")
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f"{v:.3f}%", ha="center", fontsize=8)
    ax.text(4, c["net_expectancy_pct"] * 100 + (0.01 if c["net_expectancy_pct"] >= 0 else -0.025),
            f"{c['net_expectancy_pct']*100:+.3f}%", ha="center", fontsize=8)
    ax.axhline(0, color="#24292f", lw=0.8)
    ax.set_ylabel("% (거래당, IS)")
    ax.set_title("IS 거래당 원가 분해 — 신호 +0.420% vs 비용 0.478%")
    fig.tight_layout()
    fig.savefig(OUT / "chart_cost.png")
    plt.close(fig)


def chart_variants() -> None:
    base = load("primary_IS")
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.plot(base["date"], base["nav_index"], color=COLORS["strat"], lw=1.6, label="primary(10슬롯·5일·SMA200·0.2/0.8)")
    for suffix, color, label, ls in (("slots20_IS", "#bf3989", "S1 20슬롯", "--"),
                                     ("hold3_IS", "#8250df", "S2 최대보유 3일", "-."),
                                     ("no_sma_IS", "#1a7f37", "S3 SMA200 제거", ":"),
                                     ("thresh10_90_IS", "#57606a", "S4 임계 0.10/0.90", (0, (3, 1, 1, 1)))):
        p = HERE / f"daily_equity_{suffix}.csv"
        if p.exists():
            d = load(suffix)
            ax.plot(d["date"], d["nav_index"], color=color, lw=1.0, ls=ls, label=label)
    ax.plot(base["date"], base["bh_nav_index"], color=COLORS["bh"], lw=1.0, ls=":", label="B&H")
    ax.set_title("사전 선언 민감도(IS, 판정 미사용) — NAV(시작 1,000)")
    ax.set_ylabel("NAV 지수")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "chart_variants.png")
    plt.close(fig)


def chart_exposure() -> None:
    d = load("primary_FULL")
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 4.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(d["date"], d["cash_weight"] * 100, color="#57606a", lw=0.9, label="현금 비중(%)")
    axes[0].plot(d["date"], d["open_positions"] * 10, color=COLORS["strat"], lw=0.9, label="보유 종목 수(×10%)")
    axes[0].axhline(100, color="#cf222e", lw=0.7, ls="--")
    axes[0].set_ylabel("% / 종목수×10")
    axes[0].set_title("노출 — 평균 현금 46.1%, 평균 보유 5.5종목(최대 11종목 1일)")
    axes[0].legend(fontsize=8)
    axes[1].plot(d["date"], d["open_positions"], color=COLORS["strat"], lw=0.8)
    axes[1].axhline(10, color="#cf222e", lw=0.7, ls="--")
    axes[1].set_ylabel("보유 종목 수")
    axes[1].set_ylim(0, 12)
    fig.tight_layout()
    fig.savefig(OUT / "chart_exposure.png")
    plt.close(fig)


def chart_contrib() -> None:
    t = pd.read_csv(HERE / "round_trips_primary_FULL.csv", dtype={"ticker": str})
    t["ticker"] = t["ticker"].str.zfill(6)
    s = t.groupby(["ticker", "name"])["pnl"].sum().sort_values()
    names = {k[0]: k[1] for k in s.index}
    fig, ax = plt.subplots(figsize=(9.5, 6.6))
    colors = ["#cf222e" if v < 0 else "#1a7f37" for v in s.values]
    ax.barh(range(len(s)), s.values / 1e6, color=colors)
    ax.set_yticks(range(len(s)), [f"{names[t]} ({t})" for t, _ in s.index], fontsize=6.2)
    ax.axvline(0, color="#24292f", lw=0.8)
    ax.set_xlabel("실현손익(백만 원)")
    ax.set_title("종목별 손익 기여(전체 5년, 청산 포지션 기준)")
    fig.tight_layout()
    fig.savefig(OUT / "chart_contrib.png")
    plt.close(fig)


if __name__ == "__main__":
    full = load("primary_FULL")
    chart_equity(full)
    chart_drawdown(full)
    chart_monthly(full)
    chart_yearly(full)
    chart_expectancy()
    chart_cost_waterfall()
    chart_variants()
    chart_exposure()
    chart_contrib()
    print(sorted(p.name for p in OUT.glob("*.png")))
