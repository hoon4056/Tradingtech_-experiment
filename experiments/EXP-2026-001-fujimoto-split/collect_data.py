"""EXP-2026-001 데이터 수집·교차검증·매니페스트.

METHODOLOGY v1.0 §2를 따른다.
- 원주가(체결·평가): Daum 금융 API 1차
- 교차검증: 네이버 금융(원주가와 동일 기준 확인용), Yahoo Finance(제3 소스)
- 지표용 수정주가: pykrx(Naver 경유)
- 지수: 네이버 금융 siseJson
- 배당: Yahoo Finance dividend events (원주가 기준으로 환산)

실행: python3 experiments/EXP-2026-001-fujimoto-split/collect_data.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from engine.data import fetch_ohlcv_daum, fetch_ohlcv_yahoo  # noqa: E402

EXP = "EXP-2026-001"
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

START = "2020-11-01"   # 워밍업 포함
END = "2026-11-30"
WARMUP_FROM = "2021-11-01"

UNIVERSE = [
    ("005930", "삼성전자", "KOSPI"),
    ("000660", "SK하이닉스", "KOSPI"),
    ("005380", "현대차", "KOSPI"),
    ("035420", "NAVER", "KOSPI"),
    ("051910", "LG화학", "KOSPI"),
    ("247540", "에코프로비엠", "KOSDAQ"),
    ("196170", "알테오젠", "KOSDAQ"),
]

# 기업행위 원장(§2.2). pykrx(Naver) 수정계수의 단차와 Yahoo split 이벤트로 검출하고
# 공시로 확인한 비율. ratio = 1주 → ratio주.
CORPORATE_ACTIONS = [
    # 2021-03-24 알테오젠 1.5:1 무상증자 (IS 기간 이전, 워밍업 구간 지표 연속성용)
    {"date": "2021-03-24", "ticker": "196170", "type": "BONUS", "ratio": 1.5,
     "source": "https://finance.yahoo.com/quote/196170.KQ/history (split events)"},
    {"date": "2022-06-27", "ticker": "247540", "type": "SPLIT", "ratio": 4.0,
     "source": "https://finance.yahoo.com/quote/247540.KQ/history (split events)"},
    {"date": "2022-10-25", "ticker": "196170", "type": "BONUS", "ratio": 1.2,
     "source": "https://finance.yahoo.com/quote/196170.KQ/history (split events)"},
    {"date": "2026-08-05", "ticker": "196170", "type": "BONUS", "ratio": 1.3,
     "source": "https://finance.yahoo.com/quote/196170.KQ/history (split events)"},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_naver_daily(ticker: str, start: str, end: str) -> pd.DataFrame:
    """네이버 금융 일봉. 주의: 주식은 수정주가 계열로 내려온다(액면분할 반영)."""
    url = (
        f"https://api.finance.naver.com/siseJson.naver?symbol={ticker}"
        f"&requestType=1&startTime={start}&endTime={end}&timeframe=day"
    )
    txt = requests.get(url, headers=HEADERS, timeout=30).text.replace("'", '"')
    rows = re.findall(
        r'\["(\d{8})",\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*(\d+)', txt
    )
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df.sort_values("date").reset_index(drop=True)


def fetch_index(symbol: str, start: str, end: str) -> pd.DataFrame:
    """네이버 금융 지수 일봉(가격지수)."""
    url = (
        f"https://api.finance.naver.com/siseJson.naver?symbol={symbol}"
        f"&requestType=1&startTime={start}&endTime={end}&timeframe=day"
    )
    txt = requests.get(url, headers=HEADERS, timeout=30).text.replace("'", '"')
    rows = re.findall(
        r'\["(\d{8})",\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)', txt
    )
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c].astype(float)
    return df.sort_values("date").reset_index(drop=True)


def yahoo_events(symbol: str, start: str, end: str) -> dict:
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(pd.Timestamp(end).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit"
    )
    payload = requests.get(url, headers=HEADERS, timeout=30).json()
    return payload["chart"]["result"][0].get("events", {})


def cumulative_split_factor(ticker: str, day: pd.Timestamp) -> float:
    """day 이후 발생한 분할·무상증자 누적 배율(배당액을 당시 주당 기준으로 되돌린다)."""
    factor = 1.0
    for a in CORPORATE_ACTIONS:
        if a["ticker"] == ticker and pd.Timestamp(a["date"]) > day:
            factor *= a["ratio"]
    return factor


def main() -> None:
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    (DATA / "adj").mkdir(parents=True, exist_ok=True)
    (DATA / "index").mkdir(parents=True, exist_ok=True)

    quality: dict[str, dict] = {}
    dividend_rows: list[dict] = []
    cross_rows: list[dict] = []

    for ticker, name, market in UNIVERSE:
        raw = fetch_ohlcv_daum(ticker, START, END)
        raw = raw[(raw["date"] >= pd.Timestamp(START)) & (raw["date"] <= pd.Timestamp(END))]
        raw["date"] = raw["date"].dt.strftime("%Y-%m-%d")
        raw.to_csv(DATA / "raw" / f"{ticker}.csv", index=False)

        adj = pd.read_csv(DATA / "adj" / f"{ticker}.csv") if (DATA / "adj" / f"{ticker}.csv").exists() else None
        from engine.data import fetch_ohlcv

        adj = fetch_ohlcv(ticker, START, END, adjusted=True)
        adj["date"] = pd.to_datetime(adj["date"]).dt.strftime("%Y-%m-%d")
        adj.to_csv(DATA / "adj" / f"{ticker}.csv", index=False)

        raw_df = pd.read_csv(DATA / "raw" / f"{ticker}.csv", parse_dates=["date"])
        naver = fetch_naver_daily(ticker, START.replace("-", ""), END.replace("-", ""))
        merged = raw_df.merge(naver, on="date", how="outer", indicator=True, suffixes=("_daum", "_naver"))
        both = merged[merged["_merge"] == "both"].copy()
        both = both.sort_values("date").reset_index(drop=True)

        # 네이버 계열은 액면분할·무상증자를 반영한 수정주가이므로, 원장 배율을 곱해 원주가로 환산해 비교한다.
        factor = pd.Series(1.0, index=both.index)
        for a in CORPORATE_ACTIONS:
            if a["ticker"] == ticker:
                factor[both["date"] < pd.Timestamp(a["date"])] *= a["ratio"]
        both["close_naver_raw"] = both["close_naver"] * factor
        both["diff"] = (both["close_daum"] / both["close_naver_raw"] - 1).abs()

        yahoo = fetch_ohlcv_yahoo(ticker, START, END)
        yahoo["date"] = pd.to_datetime(yahoo["date"])
        ym = raw_df.merge(yahoo[["date", "close"]].rename(columns={"close": "close_yahoo"}), on="date", how="left")
        yfac = pd.Series(1.0, index=ym.index)
        for a in CORPORATE_ACTIONS:
            if a["ticker"] == ticker:
                yfac[ym["date"] < pd.Timestamp(a["date"])] *= a["ratio"]
        ym["close_yahoo_raw"] = ym["close_yahoo"] * yfac
        ym["ydiff"] = (ym["close_daum_"] if "close_daum_" in ym else ym["close"]) / ym["close_yahoo_raw"] - 1
        ym["ydiff"] = ym["ydiff"].abs()

        period = ym[ym["date"] >= pd.Timestamp(WARMUP_FROM)]
        naver_period = both[both["date"] >= pd.Timestamp(WARMUP_FROM)]

        # OHLC 관계·이상 변동 검사(등록된 권리락일은 제외)
        action_days = {pd.Timestamp(a["date"]) for a in CORPORATE_ACTIONS if a["ticker"] == ticker}
        pct = raw_df["close"].pct_change().abs()
        jump_mask = (pct > 0.30) & ~raw_df["date"].isin(action_days)
        bad_ohlc = (
            (raw_df["high"] < raw_df[["open", "close"]].max(axis=1))
            | (raw_df["low"] > raw_df[["open", "close"]].min(axis=1))
            | (raw_df["low"] <= 0)
        )

        quality[ticker] = {
            "name": name,
            "market": market,
            "rows": int(len(raw_df)),
            "rows_naver": int(len(naver)),
            "date_min": str(raw_df["date"].min().date()),
            "date_max": str(raw_df["date"].max().date()),
            "naver_raw_mismatch_gt_0.1pct": int((naver_period["diff"] > 0.001).sum()),
            "naver_max_abs_diff_pct": round(float(naver_period["diff"].max() * 100), 4),
            "naver_median_abs_diff_pct": round(float(naver_period["diff"].median() * 100), 4),
            "yahoo_mismatch_gt_0.1pct": int((period["ydiff"] > 0.001).sum()),
            "yahoo_days_compared": int(len(period)),
            "yahoo_max_abs_diff_pct": round(float(period["ydiff"].max() * 100), 4),
            "zero_volume_days": int((raw_df["volume"] <= 0).sum()),
            "bad_ohlc_rows": int(bad_ohlc.sum()),
            "jumps_over_30pct_excl_actions": int(jump_mask.sum()),
        }
        for _, r in naver_period[naver_period["diff"] > 0.001].iterrows():
            cross_rows.append({
                "ticker": ticker,
                "date": str(r["date"].date()),
                "close_daum": float(r["close_daum"]),
                "close_naver_unadjusted": round(float(r["close_naver_raw"]), 4),
                "rel_diff": round(float(r["diff"]), 6),
            })

        events = yahoo_events(f"{ticker}.KS" if market == "KOSPI" else f"{ticker}.KQ", START, END)
        for key, ev in events.get("dividends", {}).items():
            day = pd.to_datetime(int(key), unit="s").normalize()
            if not (pd.Timestamp("2021-11-01") <= day <= pd.Timestamp(END)):
                continue
            factor = cumulative_split_factor(ticker, day)
            dps = round(ev["amount"] * factor)
            dividend_rows.append({
                "date": str(day.date()),
                "ticker": ticker,
                "type": "DIVIDEND",
                "ratio": 1.0,
                "cash_per_share": dps,
                "payment_date": "",
                "source": f"https://finance.yahoo.com/quote/{ticker}.KS/history (dividend events, x{factor:g} 원주가 환산)",
                "note": f"Yahoo amount {ev['amount']} x split factor {factor:g}",
            })

    for symbol in ["KOSPI", "KOSDAQ"]:
        idx = fetch_index(symbol, START.replace("-", ""), END.replace("-", ""))
        idx["date"] = idx["date"].dt.strftime("%Y-%m-%d")
        idx.to_csv(DATA / "index" / f"{symbol}.csv", index=False)

    # 기업행위 원장
    ledger = pd.DataFrame(CORPORATE_ACTIONS)[["date", "ticker", "type", "ratio", "source"]]
    ledger["cash_per_share"] = 0.0
    ledger["payment_date"] = ""
    ledger["note"] = "분할·무상증자(권리락일 수량·평단 조정)"
    divs = pd.DataFrame(dividend_rows)
    full = pd.concat([ledger, divs], ignore_index=True)
    full = full.sort_values(["date", "ticker"]).reset_index(drop=True)
    full.to_csv(HERE / "corporate_actions.csv", index=False)

    pd.DataFrame(cross_rows).to_csv(DATA / "cross_check_flaged_days.csv", index=False)

    # 매니페스트
    files = []
    for sub in ["raw", "adj", "index"]:
        for path in sorted((DATA / sub).glob("*.csv")):
            df = pd.read_csv(path)
            files.append({"name": f"{sub}/{path.name}", "sha256": sha256_file(path), "rows": int(len(df))})
    manifest = {
        "exp_id": EXP,
        "source": {
            "raw": "Daum 금융 API (adjusted=false)",
            "crosscheck": "네이버 금융 siseJson(수정계열 → 원장 배율로 원주가 환산), Yahoo Finance chart API",
            "adjusted": "pykrx 1.2.10 adjusted=True (Naver 경유)",
            "index": "네이버 금융 siseJson (KOSPI, KOSDAQ 가격지수)",
            "dividends": "Yahoo Finance dividend events (당시 주당 기준으로 환산)",
        },
        "collected_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tickers": [t for t, _, _ in UNIVERSE],
        "period": [START, END],
        "quality": quality,
        "files": files,
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(quality, ensure_ascii=False, indent=2))
    print("dividends rows:", len(divs), "cross-check flagged:", len(cross_rows))


if __name__ == "__main__":
    main()
