"""EXP-2026-011 52주 신고가 근접도 모멘텀(11호) — 보고서용 차트 생성."""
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

COLORS = {"P": "#1f6feb", "index": "#8a8f98", "bh": "#d29922", "neg": "#cf222e", "pos": "#1a7f37"}


def load(suffix: str) -> pd.DataFrame:
    return pd.read_csv(HERE / f"daily_equity_{suffix}.csv", parse_dates=["date"])


def m(v: str, w: str) -> dict:
    return json.loads((HERE / f"metrics_{v}_{w}.json").read_text(encoding="utf-8"))


def chart_equity(full: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(full["date"], full["nav_index"], color=COLORS["P"], lw=1.7,
            label="11호 52주 신고가 근접도 — 상위 10종목·월 1회")
    ax.plot(full["date"], full["bh_nav_index"], color=COLORS["bh"], lw=1.3,
            label="동일 유니버스 30종목 균등 B&H")
    ax.plot(full["date"], full["bench_index_nav"], color=COLORS["index"], lw=1.3,
            label="KOSPI·KOSDAQ 복합지수")
    ax.axvline(pd.Timestamp("2025-12-01"), color="#57606a", ls="--", lw=1)
    ymin, ymax = ax.get_ylim()
    ax.text(pd.Timestamp("2025-12-08"), ymax * 0.80, "관측 OOS 개봉", fontsize=8, color="#57606a")
    ax.set_title("자산곡선 — NAV 지수(시작 1,000), 2016-12~2026-11 (FULL)")
    ax.set_ylabel("NAV 지수")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_equity.png")
    plt.close(fig)


def chart_drawdown(full: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    for col, color, label in (("nav_index", COLORS["P"], "11호 52주 신고가 근접도"),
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


def chart_windows() -> None:
    windows = ("IS", "OOS", "FULL")
    labels = {"IS": "IS 9년", "OOS": "관측 OOS 1년", "FULL": "FULL 10년"}
    panels = [
        ("총수익률(%)", lambda x: x["returns"]["total_return"] * 100, "{:+.1f}"),
        ("CAGR(%) — B&H IS 7.61%", lambda x: x["returns"]["cagr"] * 100, "{:+.2f}"),
        ("Sharpe(rf0) — B&H IS 0.471", lambda x: x["returns"]["sharpe"], "{:.2f}"),
        ("MDD(%) — B&H IS −47.31%", lambda x: x["returns"]["mdd"] * 100, "{:.1f}"),
        ("변동성(%) — B&H IS 20.46%", lambda x: x["returns"]["volatility"] * 100, "{:.1f}"),
        ("청산 포지션 수", lambda x: x["efficiency"]["round_trips"], "{:.0f}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.4))
    x = np.arange(len(windows))
    for ax, (title, fn, fmt) in zip(axes.ravel(), panels):
        va = [fn(m("P", w)) for w in windows]
        vb = [m("P", w)["benchmark"]["bh_cagr"] * 100 if "CAGR" in title else
              (m("P", w)["benchmark"]["bh_sharpe"] if "Sharpe" in title else
               (m("P", w)["benchmark"]["bh_mdd"] * 100 if "MDD" in title else
                (m("P", w)["benchmark"]["bh_vol"] * 100 if "변동성" in title else 0))) for w in windows]
        ax.bar(x - 0.2, va, width=0.4, color=COLORS["P"], label="11호 52주 신고가 근접도")
        if any(vb):
            ax.bar(x + 0.2, vb, width=0.4, color=COLORS["bh"], label="B&H")
        for i, a in enumerate(va):
            ax.text(i - 0.2, a, fmt.format(a), ha="center", va="bottom" if a >= 0 else "top", fontsize=7)
        if "MDD" in title or "총수익" in title or "CAGR" in title:
            ax.axhline(0, color="#24292f", lw=0.8)
        ax.set_xticks(x, [labels[w] for w in windows], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("11호 52주 신고가 근접도 — IS(판정) · 관측 OOS · FULL", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "chart_windows.png")
    plt.close(fig)


def chart_variants() -> None:
    names = [("P", "P\nprimary"), ("S1_n5", "S1\nN=5"), ("S2_n15", "S2\nN=15"),
             ("S3_high252", "S3\n장중고가"), ("S4_window126", "S4\n126일"),
             ("S5_absmom", "S5\n절대모멘텀"), ("S6_reweight", "S6\n등가중")]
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
        cols = [COLORS["P"] if k == "P" else "#8250df" for k, _ in names]
        ax.bar(x, vals, color=cols)
        ax.axhline(bench, color=COLORS["bh"], ls="--", lw=1.1, label="B&H")
        if ylab == "%":
            ax.axhline(0, color="#24292f", lw=0.8)
        ax.set_xticks(x, [n for _, n in names], fontsize=6.6)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7)
    fig.suptitle("민감도 6종 (IS, 판정 미사용) — n_trials=7", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "chart_variants.png")
    plt.close(fig)


def chart_yearly(full: pd.DataFrame) -> None:
    d = full.set_index("date")
    s = d["equity"].resample("YE").last()
    sbh = d["bh_equity"].resample("YE").last()
    sidx = d["bench_index_nav"].resample("YE").last()
    r, rbh, ridx = s.pct_change(), sbh.pct_change(), sidx.pct_change()
    r.iloc[0], rbh.iloc[0], ridx.iloc[0] = s.iloc[0] / 1e8 - 1, sbh.iloc[0] / 1e8 - 1, sidx.iloc[0] / 1000 - 1
    years = [f"{i.year}" for i in r.index]
    x = np.arange(len(years))
    fig, ax = plt.subplots(figsize=(10.4, 3.8))
    ax.bar(x - 0.27, r.values * 100, width=0.27, color=COLORS["P"], label="11호 52주 신고가 근접도")
    ax.bar(x, rbh.values * 100, width=0.27, color=COLORS["bh"], label="동일 유니버스 B&H")
    ax.bar(x + 0.27, ridx.values * 100, width=0.27, color=COLORS["index"], label="복합지수")
    ax.axhline(0, color="#24292f", lw=0.8)
    ax.set_xticks(x, years, fontsize=8)
    ax.set_ylabel("연 수익률(%)")
    ax.set_title("연도별 수익률 — 11호 52주 신고가 근접도 vs B&H vs 복합지수 (2016은 12월 한 달)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_yearly.png")
    plt.close(fig)


def chart_holdings() -> None:
    ba = pd.read_csv(HERE / "daily_by_asset_P_IS.csv")
    names = pd.read_csv(HERE / "trade_log_P_IS.csv", dtype={"ticker": str})
    names["ticker"] = names["ticker"].str.zfill(6)
    name_map = names.drop_duplicates("ticker").set_index("ticker")["name"].to_dict()
    ba["ticker"] = ba["ticker"].astype(str).str.zfill(6)
    held = ba[ba["quantity"] > 0]
    g = held.groupby("ticker").agg(days=("quantity", "size"), avg_w=("weight", "mean")).sort_values("days", ascending=False).head(14)
    g["label"] = [f"{name_map.get(str(t).zfill(6), t)}" for t in g.index]
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.bar(range(len(g)), g["days"], color=COLORS["P"])
    for i, w in enumerate(g["avg_w"]):
        ax.text(i, g["days"].iloc[i] + 15, f"{w*100:.0f}%", ha="center", fontsize=7)
    ax.set_xticks(range(len(g)), g["label"], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("보유 거래일 수 (IS 2,206일 중)")
    ax.set_title("가장 오래 보유한 14종목 — 막대 위 숫자는 보유 기간 평균 비중")
    fig.tight_layout()
    fig.savefig(OUT / "chart_holdings.png")
    plt.close(fig)


def main() -> None:
    full = load("P_FULL")
    chart_equity(full)
    chart_drawdown(full)
    chart_windows()
    chart_variants()
    chart_yearly(full)
    chart_holdings()
    print("charts written to", OUT)


if __name__ == "__main__":
    main()
