"""EXP-2026-007 월말·월초 수급 효과(Turn of the Month) — 보고서용 차트 생성."""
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
    ax.plot(full["date"], full["nav_index"], color=COLORS["strat"], lw=1.7, label="전략(TOM 4일 창 · 30종목 균등)")
    ax.plot(full["date"], full["bh_nav_index"], color=COLORS["bh"], lw=1.3, label="동일 유니버스 30종목 균등 B&H")
    ax.plot(full["date"], full["bench_index_nav"], color=COLORS["index"], lw=1.3, label="KOSPI·KOSDAQ 복합지수")
    ax.axvline(pd.Timestamp("2025-12-01"), color="#57606a", ls="--", lw=1)
    ymin, ymax = ax.get_ylim()
    ax.text(pd.Timestamp("2025-12-08"), ymax * 0.78, "봉인 OOS 개봉", fontsize=8, color="#57606a")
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


def chart_windows() -> None:
    """IS 창별 순수익률 막대 + 누적선, 그리고 위약 이동 분포."""
    wt = pd.read_csv(HERE / "windows_primary_IS.csv")
    pl = pd.read_csv(HERE / "placebo_shifts_IS.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    x = np.arange(len(wt))
    vals = wt["net_return"].astype(float) * 100
    ax.bar(x, vals, color=[COLORS["pos"] if v > 0 else COLORS["neg"] for v in vals], width=0.8)
    ax.axhline(0, color="#24292f", lw=0.8)
    ax.axhline(vals.mean(), color=COLORS["strat"], lw=1.1, ls="--", label=f"평균 {vals.mean():+.3f}%")
    ax.set_xticks(x[::6], wt["window"].iloc[::6], fontsize=7)
    ax.set_ylabel("창 순수익률(%)")
    ax.set_title("IS 47개 창별 순수익률(비용 후) — 평균 −0.142%, t=−0.34")
    ax.legend(fontsize=8)
    ax2 = axes[1]
    sh = np.arange(len(pl))
    pv = pl["mean_net"].astype(float) * 100
    cols = [COLORS["strat"] if int(s) == 0 else ("#8a8f98" if v < 0 else "#9a6700") for s, v in zip(pl["shift"], pv)]
    ax2.bar(sh, pv, color=cols, width=0.75)
    ax2.axhline(pv.mean(), color="#24292f", lw=0.9, ls="--", label=f"16개 평균 {pv.mean():+.3f}%")
    ax2.axhline(pv.iloc[0], color=COLORS["strat"], lw=1.0)
    ax2.set_xticks(sh[::3], pl["shift"].iloc[::3])
    ax2.set_xlabel("기준일에서 이동한 거래일 수")
    ax2.set_ylabel("창 평균 순수익(%)")
    ax2.set_title("위약 이동 분포(IS) — primary(0)는 75백분위")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_windows.png")
    plt.close(fig)


def chart_expectancy() -> None:
    m_is = json.loads((HERE / "metrics_primary_IS.json").read_text(encoding="utf-8"))
    m_oos = json.loads((HERE / "metrics_primary_OOS.json").read_text(encoding="utf-8"))
    m_full = json.loads((HERE / "metrics_primary_FULL.json").read_text(encoding="utf-8"))
    labels = ["IS (47창)", "봉인 OOS (11창)", "전체 (59창)"]
    ms = [m_is, m_oos, m_full]
    gross = [m["efficiency"]["windows"]["mean_gross_return_raw"] * 100 for m in ms]
    cost = [m["efficiency"]["windows"]["mean_cost_pct"] * 100 for m in ms]
    net = [m["efficiency"]["windows"]["mean_net_return"] * 100 for m in ms]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    ax.bar(x - 0.27, gross, width=0.26, color="#1f6feb", label="창 원시 수익(비용 전)")
    ax.bar(x, cost, width=0.26, color="#cf222e", label="창 왕복 비용")
    ax.bar(x + 0.27, net, width=0.26, color="#1a7f37", label="창 순수익")
    for i in range(len(labels)):
        for dx, v in ((-0.27, gross[i]), (0.0, cost[i]), (0.27, net[i])):
            ax.text(x[i] + dx, v + (0.03 if v >= 0 else -0.10), f"{v:+.3f}", ha="center", fontsize=7)
    ax.axhline(0, color="#24292f", lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("% (창당)")
    ax.set_title("창당 원시 수익 vs 비용 — TOM 원시 +0.36%가 비용 0.50%를 넘지 못함")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_expectancy.png")
    plt.close(fig)


def chart_cost() -> None:
    m = json.loads((HERE / "metrics_primary_IS.json").read_text(encoding="utf-8"))
    c = m["efficiency"]["costs"]
    w = m["efficiency"]["windows"]
    total = c["total_cost"]
    parts = {"수수료": c["commission"] / total, "거래세": c["tax"] / total, "슬리피지": c["slippage"] / total}
    mean_cost = w["mean_cost_pct"] * 100
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    names = ["창 원시 수익", "수수료", "거래세", "슬리피지", "창 순수익"]
    vals = [w["mean_gross_return_raw"] * 100, mean_cost * parts["수수료"], mean_cost * parts["거래세"],
            mean_cost * parts["슬리피지"], w["mean_net_return"] * 100]
    cols = ["#1f6feb", "#cf222e", "#a40e26", "#d1242f", "#1a7f37" if vals[-1] >= 0 else "#cf222e"]
    ax.bar(names, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + (0.015 if v >= 0 else -0.045), f"{v:+.3f}%", ha="center", fontsize=8)
    ax.axhline(0, color="#24292f", lw=0.8)
    ax.set_ylabel("% (창당, IS)")
    ax.set_title("IS 창당 원가 분해 — 원시 +0.360% vs 비용 0.502%")
    ax2 = axes[1]
    tiers = c.get("slippage_tier_fills", {})
    labels = {"0.0003": "A 0.03%", "0.0005": "B 0.05%", "0.0008": "C 0.08%", "0.0015": "D 0.15%"}
    ks = [k for k in ("0.0003", "0.0005", "0.0008", "0.0015") if k in tiers]
    ax2.bar([labels[k] for k in ks], [tiers[k] for k in ks], color="#57606a")
    for i, k in enumerate(ks):
        ax2.text(i, tiers[k] + 10, str(tiers[k]), ha="center", fontsize=8)
    ax2.set_ylabel("체결 수(IS)")
    ax2.set_title("슬리피지 유동성 등급별 체결 수")
    fig.tight_layout()
    fig.savefig(OUT / "chart_cost.png")
    plt.close(fig)


def chart_variants() -> None:
    base = load("primary_IS")
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.plot(base["date"], base["nav_index"], color=COLORS["strat"], lw=1.6, label="primary (TOM 4일: −1일 시가→+4일 시가)")
    for suffix, color, label, ls in (("academic2_IS", "#bf3989", "S1 학술 2일(−1일→+2일)", "--"),
                                     ("first3_IS", "#8250df", "S2 월초 3일(+1일→+4일)", "-."),
                                     ("placebo_mid_IS", "#1a7f37", "S3 월중 위약(10~13번째 거래일)", ":")):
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
    axes[0].plot(d["date"], d["open_positions"] / 30 * 100, color=COLORS["strat"], lw=0.9, label="보유 종목 수/30(%)")
    axes[0].set_ylabel("비중(%)")
    axes[0].set_title("노출 — 평균 현금 81.7%(IS), 창 4세션만 투자, 최대 30종목")
    axes[0].legend(fontsize=8)
    axes[1].plot(d["date"], d["open_positions"], color=COLORS["strat"], lw=0.8)
    axes[1].set_ylabel("보유 종목 수")
    axes[1].set_ylim(0, 31)
    fig.tight_layout()
    fig.savefig(OUT / "chart_exposure.png")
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
    ax.set_xticks(x, [f"{y}" for y in t.index])
    ax.set_ylabel("%")
    ax.set_title("연도별 수익률(%) — 전략 vs B&H vs 지수 (2021·2026은 부분 연도)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_yearly.png")
    plt.close(fig)


if __name__ == "__main__":
    full = load("primary_FULL")
    chart_equity(full)
    chart_drawdown(full)
    chart_windows()
    chart_expectancy()
    chart_cost()
    chart_variants()
    chart_exposure()
    chart_yearly()
    print(sorted(p.name for p in OUT.glob("*.png")))
