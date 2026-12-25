"""EXP-2026-009 댄 쟁거식 하락 추세선 돌파 + 절반 익절(Exit A/B) — 보고서용 차트 생성."""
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

COLORS = {"A": "#1f6feb", "B": "#bf3989", "index": "#8a8f98", "bh": "#d29922",
          "neg": "#cf222e", "pos": "#1a7f37"}


def load(suffix: str) -> pd.DataFrame:
    return pd.read_csv(HERE / f"daily_equity_{suffix}.csv", parse_dates=["date"])


def m(v: str, w: str) -> dict:
    return json.loads((HERE / f"metrics_{v}_{w}.json").read_text(encoding="utf-8"))


def chart_equity(full_a: pd.DataFrame, full_b: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(full_a["date"], full_a["nav_index"], color=COLORS["A"], lw=1.7,
            label="Exit A — 상승 추세선 이탈 전량 청산")
    ax.plot(full_b["date"], full_b["nav_index"], color=COLORS["B"], lw=1.7,
            label="Exit B — +5.8% 절반 익절 + 잔여 추세선 이탈")
    ax.plot(full_a["date"], full_a["bh_nav_index"], color=COLORS["bh"], lw=1.3,
            label="동일 유니버스 30종목 균등 B&H")
    ax.plot(full_a["date"], full_a["bench_index_nav"], color=COLORS["index"], lw=1.3,
            label="KOSPI·KOSDAQ 복합지수")
    ax.axvline(pd.Timestamp("2025-12-01"), color="#57606a", ls="--", lw=1)
    ymin, ymax = ax.get_ylim()
    ax.text(pd.Timestamp("2025-12-08"), ymax * 0.80, "봉인 OOS 개봉", fontsize=8, color="#57606a")
    ax.set_title("자산곡선 — NAV 지수(시작 1,000), 2016-12~2026-11 (FULL)")
    ax.set_ylabel("NAV 지수")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_equity_ab.png")
    plt.close(fig)


def chart_drawdown(full_a: pd.DataFrame, full_b: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    for df, col, color, label in ((full_a, "nav_index", COLORS["A"], "Exit A"),
                                  (full_b, "nav_index", COLORS["B"], "Exit B"),
                                  (full_a, "bh_nav_index", COLORS["bh"], "B&H"),
                                  (full_a, "bench_index_nav", COLORS["index"], "지수")):
        s = df[col].astype(float)
        dd = s / s.cummax() - 1
        ax.plot(df["date"], dd * 100, color=color, lw=1.2, label=label)
    ax.set_title("낙폭(Drawdown) — 고점 대비 하락률(%), FULL: Exit A vs Exit B")
    ax.set_ylabel("%")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_drawdown_ab.png")
    plt.close(fig)


def chart_ab_compare() -> None:
    windows = ("IS", "OOS", "FULL")
    labels = {"IS": "IS 10년", "OOS": "봉인 OOS 1년", "FULL": "FULL 10년"}
    panels = [
        ("총수익률(%)", lambda x: x["returns"]["total_return"] * 100, "{:+.1f}"),
        ("CAGR(%) — B&H IS 7.61%", lambda x: x["returns"]["cagr"] * 100, "{:+.2f}"),
        ("Sharpe(rf0) — B&H IS 0.471", lambda x: x["returns"]["sharpe"], "{:.2f}"),
        ("MDD(%) — B&H IS −47.31%", lambda x: x["returns"]["mdd"] * 100, "{:.1f}"),
        ("포지션 승률(%)", lambda x: x["efficiency"]["win_rate_position"] * 100, "{:.1f}"),
        ("거래당 평균 손익(만원)", lambda x: x["efficiency"]["avg_pnl_per_position"] / 10000, "{:+.1f}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.4))
    x = np.arange(len(windows))
    for ax, (title, fn, fmt) in zip(axes.ravel(), panels):
        va = [fn(m("A", w)) for w in windows]
        vb = [fn(m("B", w)) for w in windows]
        ax.bar(x - 0.2, va, width=0.4, color=COLORS["A"], label="Exit A")
        ax.bar(x + 0.2, vb, width=0.4, color=COLORS["B"], label="Exit B")
        for i, (a, b) in enumerate(zip(va, vb)):
            ax.text(i - 0.2, a, fmt.format(a), ha="center", va="bottom" if a >= 0 else "top", fontsize=6.5)
            ax.text(i + 0.2, b, fmt.format(b), ha="center", va="bottom" if b >= 0 else "top", fontsize=6.5)
        if "MDD" in title or "손익" in title or "총수익" in title or "CAGR" in title:
            ax.axhline(0, color="#24292f", lw=0.8)
        ax.set_xticks(x, [labels[w] for w in windows], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Exit A vs Exit B — 진입은 같고 청산만 다르다 (IS·OOS·FULL)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "chart_ab_compare.png")
    plt.close(fig)


def chart_exit_reasons() -> None:
    order = ["EXIT_HALF", "EXIT_TREND", "EXIT_STOP", "EXIT_POOL_DROP", "EXIT_CARRY"]
    labels = {"EXIT_HALF": "절반 익절\n(+5.8%)", "EXIT_TREND": "상승 추세선\n이탈", "EXIT_STOP": "초기 손절\n(−8%)",
              "EXIT_POOL_DROP": "풀 탈락", "EXIT_CARRY": "청산 이월"}
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0))
    t = pd.read_csv(HERE / "trade_log_A_IS.csv")
    sell = t[t["side"] == "SELL"]
    cnt = [int((sell["reason_tag"] == k).sum()) for k in order]
    pnl = [float(sell.loc[sell["reason_tag"] == k, "realized_pnl"].sum()) / 1e6 for k in order]
    ax = axes[0]
    ax.bar([labels[k] for k in order], cnt, color=["#8250df", "#1f6feb", "#cf222e", "#57606a", "#8a8f98"])
    for i, v in enumerate(cnt):
        ax.text(i, v + 4, str(v), ha="center", fontsize=8)
    ax.set_ylabel("청산 lot 건수 (IS · Exit A)")
    ax.set_title("Exit A 청산 사유별 건수 (IS) — 추세선 이탈이 72%")
    t2 = pd.read_csv(HERE / "trade_log_B_IS.csv")
    sell2 = t2[t2["side"] == "SELL"]
    cnt2 = [int((sell2["reason_tag"] == k).sum()) for k in order]
    pnl2 = [float(sell2.loc[sell2["reason_tag"] == k, "realized_pnl"].sum()) / 1e6 for k in order]
    ax2 = axes[1]
    cols = ["#cf222e" if v < 0 else "#1a7f37" for v in pnl2]
    ax2.bar([labels[k] for k in order], pnl2, color=cols)
    for i, v in enumerate(pnl2):
        ax2.text(i, v + (4 if v >= 0 else -9), f"{v:+.0f}M\nn={cnt2[i]}", ha="center", fontsize=7)
    ax2.axhline(0, color="#24292f", lw=0.8)
    ax2.set_ylabel("lot 실현손익 합계 (백만 원, IS · Exit B)")
    ax2.set_title("Exit B 청산 사유별 lot 실현손익(IS) — 절반 익절 +84M")
    fig.tight_layout()
    fig.savefig(OUT / "chart_exit_reasons.png")
    plt.close(fig)


def chart_variants() -> None:
    names = [("A", "Exit A\nprimary"), ("B", "Exit B\nprimary"), ("A_k5", "A_k5\n피벗 5봉"),
             ("B_k5", "B_k5\n피벗 5봉"), ("A_vol10", "A_vol10\n거래량 1.0배"),
             ("B_t10", "B_t10\n목표 +10%"), ("A_nostop", "A_nostop\n손절 없음"),
             ("B_nostop", "B_nostop\n손절 없음")]
    ms = [m(k, "IS") for k, _ in names]
    cagr = [x["returns"]["cagr"] * 100 for x in ms]
    mdd = [x["returns"]["mdd"] * 100 for x in ms]
    sharpe = [x["returns"]["sharpe"] for x in ms]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.8))
    for ax, vals, title, ylab, bench in (
            (axes[0], cagr, "IS CAGR(%) — B&H 7.61%·지수 7.11%", "%", 7.61),
            (axes[1], mdd, "IS MDD(%) — B&H −47.31%", "%", -47.31),
            (axes[2], sharpe, "IS Sharpe — B&H 0.471", "", 0.471)):
        cols = [COLORS["A"] if k.startswith("A") else COLORS["B"] for k, _ in names]
        ax.bar(x, vals, color=cols)
        ax.axhline(bench, color=COLORS["bh"], ls="--", lw=1.1, label="B&H")
        if ylab == "%":
            ax.axhline(0, color="#24292f", lw=0.8)
        ax.set_xticks(x, [n for _, n in names], fontsize=6.2)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "chart_variants.png")
    plt.close(fig)


def chart_yearly(full_a: pd.DataFrame, full_b: pd.DataFrame) -> None:
    da = full_a.set_index("date")
    db = full_b.set_index("date")
    sa = da["equity"].resample("YE").last()
    sb = db["equity"].resample("YE").last()
    sbh = da["bh_equity"].resample("YE").last()
    ra, rb, rbh = sa.pct_change(), sb.pct_change(), sbh.pct_change()
    ra.iloc[0], rb.iloc[0], rbh.iloc[0] = sa.iloc[0] / 1e8 - 1, sb.iloc[0] / 1e8 - 1, sbh.iloc[0] / 1e8 - 1
    years = [f"{i.year}" for i in ra.index]
    x = np.arange(len(years))
    fig, ax = plt.subplots(figsize=(10.4, 3.8))
    ax.bar(x - 0.27, ra.values * 100, width=0.27, color=COLORS["A"], label="Exit A")
    ax.bar(x, rb.values * 100, width=0.27, color=COLORS["B"], label="Exit B")
    ax.bar(x + 0.27, rbh.values * 100, width=0.27, color=COLORS["bh"], label="동일 유니버스 B&H")
    ax.axhline(0, color="#24292f", lw=0.8)
    ax.set_xticks(x, years, fontsize=8)
    ax.set_ylabel("연 수익률(%)")
    ax.set_title("연도별 수익률 — Exit A vs Exit B vs B&H (2016은 12월 한 달)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_yearly.png")
    plt.close(fig)


def chart_exposure(full_a: pd.DataFrame, full_b: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 3.3))
    da = full_a.set_index("date")
    db = full_b.set_index("date")
    ax.fill_between(da.index, (1 - da["cash_weight"]) * 100, color=COLORS["A"], alpha=0.28, label="Exit A 노출")
    ax.plot(db.index, (1 - db["cash_weight"]) * 100, color=COLORS["B"], lw=0.8, label="Exit B 노출")
    ax.set_ylabel("주식 노출 비중(%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("주식 노출 비중 — 진입 신호가 없으면 현금 (FULL)")
    fig.tight_layout()
    fig.savefig(OUT / "chart_exposure.png")
    plt.close(fig)


def main() -> None:
    fa, fb = load("A_FULL"), load("B_FULL")
    chart_equity(fa, fb)
    chart_drawdown(fa, fb)
    chart_ab_compare()
    chart_exit_reasons()
    chart_variants()
    chart_yearly(fa, fb)
    chart_exposure(fa, fb)
    print("charts written to", OUT)


if __name__ == "__main__":
    main()
