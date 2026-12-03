"""EXP-2026-002 데이터 수집·교차검증·기업행위 원장·매니페스트.

METHODOLOGY v1.0 §2 규격.
- 원주가: Daum 금융 API (adjusted=false) — 체결·평가
- 교차검증: Yahoo Finance 원주가(전체 일자 종가, 허용오차 0.1%), 네이버 금융 수정주가(기업행위 단차 점검)
- 지수: 네이버 금융 siseJson (KOSPI·KOSDAQ 가격지수)
- 배당: Yahoo Finance dividend events (당시 주당 기준으로 환산)

실행: python3 experiments/EXP-2026-002-fujimoto-pool/collect_data.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from engine.data import fetch_ohlcv_daum, fetch_ohlcv_yahoo  # noqa: E402

EXP = "EXP-2026-002"
DATA = HERE / "data"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
START, END = "2020-11-01", "2026-11-30"

UNIVERSE = [
    ("005930", "삼성전자", "KOSPI"),
    ("035720", "카카오", "KOSPI"),
    ("000660", "SK하이닉스", "KOSPI"),
    ("302440", "SK바이오사이언스", "KOSPI"),
    ("034020", "두산에너빌리티", "KOSPI"),
    ("035420", "NAVER", "KOSPI"),
    ("051910", "LG화학", "KOSPI"),
    ("011200", "HMM", "KOSPI"),
    ("006400", "삼성SDI", "KOSPI"),
    ("036570", "NC", "KOSPI"),
    ("019170", "신풍제약", "KOSPI"),
    ("068270", "셀트리온", "KOSPI"),
    ("066970", "엘앤에프", "KOSPI"),
    ("005380", "현대차", "KOSPI"),
    ("000270", "기아", "KOSPI"),
    ("096770", "SK이노베이션", "KOSPI"),
    ("066570", "LG전자", "KOSPI"),
    ("005490", "POSCO홀딩스", "KOSPI"),
    ("352820", "하이브", "KOSPI"),
    ("361610", "SK아이이테크놀로지", "KOSPI"),
    ("293490", "카카오게임즈", "KOSDAQ"),
    ("256840", "한국비엔씨", "KOSDAQ"),
    ("112040", "위메이드", "KOSDAQ"),
    ("247540", "에코프로비엠", "KOSDAQ"),
    ("096530", "씨젠", "KOSDAQ"),
    ("028300", "HLB", "KOSDAQ"),
    ("263750", "펄어비스", "KOSDAQ"),
    ("086520", "에코프로", "KOSDAQ"),
    ("064260", "다날", "KOSDAQ"),
    ("206560", "덱스터", "KOSDAQ"),
]

# 주식수 변동 행사(액면분할·액면병합). 네이버 수정주가/다음 원주가 단차로 검출하고
# 원주가 당일 변동으로 비율을 검증했다(spec 부록 A).
SHARE_EVENTS = [
    {"date": "2022-06-27", "ticker": "247540", "type": "SPLIT", "ratio": 4.0,
     "source": "다음 원주가 -72.7% 단차, 네이버 수정계열 4.0 (에코프로비엠 4:1 액면분할)"},
    {"date": "2024-04-25", "ticker": "086520", "type": "SPLIT", "ratio": 5.0,
     "source": "다음 원주가 -79.1% 단차, 네이버 수정계열 5.0 (에코프로 5:1 액면분할)"},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_naver_adjusted(ticker: str) -> pd.DataFrame:
    url = (
        f"https://api.finance.naver.com/siseJson.naver?symbol={ticker}"
        f"&requestType=1&startTime={START.replace('-', '')}&endTime={END.replace('-', '')}&timeframe=day"
    )
    text = requests.get(url, headers=HEADERS, timeout=30).text.replace("'", '"')
    rows = re.findall(r'\["(\d{8})",\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*(\d+)', text)
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df.sort_values("date").reset_index(drop=True)


def fetch_index(symbol: str) -> pd.DataFrame:
    url = (
        f"https://api.finance.naver.com/siseJson.naver?symbol={symbol}"
        f"&requestType=1&startTime={START.replace('-', '')}&endTime={END.replace('-', '')}&timeframe=day"
    )
    text = requests.get(url, headers=HEADERS, timeout=30).text.replace("'", '"')
    rows = re.findall(r'\["(\d{8})",\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)', text)
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c].astype(float)
    return df.sort_values("date").reset_index(drop=True)


def yahoo_events(ticker: str, market: str) -> dict:
    suffix = "KS" if market == "KOSPI" else "KQ"
    p1 = int(pd.Timestamp("2021-01-01").timestamp())
    p2 = int(pd.Timestamp(END).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}.{suffix}"
        f"?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit"
    )
    payload = requests.get(url, headers=HEADERS, timeout=30).json()
    return payload["chart"]["result"][0].get("events", {})


def split_factor_after(ticker: str, day: pd.Timestamp) -> float:
    factor = 1.0
    for event in SHARE_EVENTS:
        if event["ticker"] == ticker and pd.Timestamp(event["date"]) > day:
            factor *= event["ratio"]
    return factor


def main() -> None:
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    (DATA / "adj").mkdir(parents=True, exist_ok=True)
    (DATA / "index").mkdir(parents=True, exist_ok=True)

    quality: dict[str, dict] = {}
    cross_rows: list[dict] = []
    dividend_rows: list[dict] = []
    step_rows: list[dict] = []

    for ticker, name, market in UNIVERSE:
        raw = fetch_ohlcv_daum(ticker, START, END)
        raw["date"] = pd.to_datetime(raw["date"])
        raw.to_csv(DATA / "raw" / f"{ticker}.csv", index=False)

        adj = fetch_naver_adjusted(ticker)
        adj.to_csv(DATA / "adj" / f"{ticker}.csv", index=False)
        events = yahoo_events(ticker, market)
        div_days = {
            pd.to_datetime(int(k), unit="s").normalize() for k in events.get("dividends", {})
        }

        # 기업행위 단차 점검: 원주가/수정주가 비율이 3% 넘게 바뀌는 날을 모두 기록한다.
        merged = raw.merge(adj[["date", "close"]], on="date", suffixes=("_raw", "_adj")).reset_index(drop=True)
        merged = merged[merged["date"] >= pd.Timestamp("2021-11-01")].reset_index(drop=True)
        merged["factor"] = merged["close_raw"] / merged["close_adj"]
        merged["step"] = merged["factor"].pct_change()
        for i in range(1, len(merged)):
            if abs(merged["step"].iloc[i]) > 0.03:
                step_rows.append(
                    {
                        "ticker": ticker,
                        "date": str(merged["date"].iloc[i].date()),
                        "factor": round(float(merged["factor"].iloc[i]), 4),
                        "factor_step": round(float(merged["step"].iloc[i]), 4),
                        "raw_change": round(float(merged["close_raw"].iloc[i] / merged["close_raw"].iloc[i - 1] - 1), 4),
                        "classified": "SHARE_EVENT" if abs(float(merged["step"].iloc[i])) > 0.3 else "DIVIDEND_OR_RIGHTS",
                    }
                )

        # Yahoo 교차검증(원주가 종가)
        yahoo = fetch_ohlcv_yahoo(ticker, START, END, market=market)
        yahoo["date"] = pd.to_datetime(yahoo["date"])
        ycheck = raw.merge(yahoo[["date", "close"]].rename(columns={"close": "close_yahoo"}), on="date", how="left")
        factor = pd.Series(1.0, index=ycheck.index)
        for event in SHARE_EVENTS:
            if event["ticker"] == ticker:
                factor[ycheck["date"] < pd.Timestamp(event["date"])] *= event["ratio"]
        ycheck["close_yahoo_raw"] = ycheck["close_yahoo"] * factor
        ycheck["rel_diff"] = (ycheck["close"] / ycheck["close_yahoo_raw"] - 1).abs()
        ycheck_period = ycheck[ycheck["date"] >= pd.Timestamp("2021-11-01")]
        # 교차검증 §2.1: 원주가(다음) 일별 수익률을 ①네이버 수정계열(단차·배당락일 제외) ②야후(원주가)와 대조.
        merged["r_daum"] = merged["close_raw"].pct_change()
        merged["r_nvr"] = merged["close_adj"].pct_change()
        merged["r_nvr_diff"] = (merged["r_daum"] - merged["r_nvr"]).abs()
        adj_days = set(merged.loc[merged["step"].abs() > 0.003, "date"]) | div_days
        adj_days |= {pd.Timestamp(e["date"]) for e in SHARE_EVENTS if e["ticker"] == ticker}
        nvr_check = merged[(merged["date"] >= pd.Timestamp("2021-11-01"))
                           & ~merged["date"].isin(adj_days)
                           & ~merged["date"].shift(1).isin(adj_days)
                           & merged["r_nvr_diff"].notna()]

        ycheck["r_daum"] = ycheck["close"].pct_change()
        ycheck["r_yahoo"] = ycheck["close_yahoo_raw"].pct_change()
        ycheck["r_diff"] = (ycheck["r_daum"] - ycheck["r_yahoo"]).abs()
        ycheck["naver_raw_diff"] = (ycheck["close"] - ycheck["close_yahoo_raw"].fillna(ycheck["close"])).abs()
        ycheck["naver_same"] = (ycheck["r_daum"] - merged.set_index("date")["r_nvr"].reindex(ycheck["date"]).values).abs()
        ycheck["stale"] = ycheck["close_yahoo_raw"].pct_change().abs() < 1e-9
        ret_check = ycheck[(ycheck["date"] >= pd.Timestamp("2021-11-01"))
                           & ~ycheck["date"].isin(adj_days)
                           & ~ycheck["date"].shift(1).isin(adj_days)
                           & ycheck["r_diff"].notna()]
        flagged = ret_check[ret_check["r_diff"] > 0.001].copy()
        # 불일치일의 판정: 네이버(=다음과 동일 배율)가 다음 값과 일치하면 야후 결측으로 판정
        flagged["naver_supports_daum"] = flagged["naver_same"] < 0.001
        for row in flagged.itertuples():
            cross_rows.append(
                {
                    "ticker": ticker,
                    "date": str(row.date.date()),
                    "close_daum": row.close,
                    "close_naver_adj_series": row.close_adj if hasattr(row, "close_adj") else "",
                    "close_yahoo": row.close_yahoo_raw,
                    "r_daum": round(float(row.r_daum), 6),
                    "r_yahoo": round(float(row.r_yahoo), 6),
                    "resolution": "YAHOO_STALE(다음·네이버 일치)" if row.naver_supports_daum else "확인 필요",
                }
            )

        # 품질 검사
        period = raw[raw["date"] >= pd.Timestamp("2021-11-01")]
        action_days = {pd.Timestamp(e["date"]) for e in SHARE_EVENTS if e["ticker"] == ticker}
        pct = period["close"].pct_change().abs()
        jumps = (pct > 0.30) & ~period["date"].isin(action_days)
        bad_ohlc = (
            (period["high"] < period[["open", "close"]].max(axis=1))
            | (period["low"] > period[["open", "close"]].min(axis=1))
            | (period["low"] <= 0)
        )
        quality[ticker] = {
            "name": name,
            "market": market,
            "rows": int(len(period)),
            "date_min": str(raw["date"].min().date()),
            "date_max": str(raw["date"].max().date()),
            "naver_return_days_compared": int(len(nvr_check)),
            "naver_return_mismatch_gt_0.1pct": int((nvr_check["r_nvr_diff"] > 0.001).sum()),
            "yahoo_return_days_compared": int(len(ret_check)),
            "yahoo_return_mismatch_gt_0.1pct": int(len(flagged)),
            "yahoo_return_mismatch_pct": round(float(len(flagged) / len(ret_check) * 100), 3) if len(ret_check) else 0.0,
            "yahoo_mismatch_resolved_as_stale": int(flagged["naver_supports_daum"].sum()),
            "yahoo_mismatch_unresolved": int((~flagged["naver_supports_daum"]).sum()),
            "zero_volume_days": int((period["volume"] <= 0).sum()),
            "bad_ohlc_rows": int(bad_ohlc.sum()),
            "jumps_over_30pct_excl_actions": int(jumps.sum()),
        }

        # 배당(배당락일 기준, 당시 주당 환산)
        for key, ev in sorted(events.get("dividends", {}).items(), key=lambda kv: int(kv[0])):
            day = pd.to_datetime(int(key), unit="s").normalize()
            if not (pd.Timestamp("2021-11-01") <= day <= pd.Timestamp(END)):
                continue
            factor_ = split_factor_after(ticker, day)
            dps = round(ev["amount"] * factor_)
            if dps <= 0:
                continue
            close_at = period.set_index("date")["close"]
            near = close_at[close_at.index >= day]
            px = float(near.iloc[0]) if len(near) else float(period["close"].iloc[-1])
            dividend_rows.append(
                {
                    "date": str(day.date()),
                    "ticker": ticker,
                    "type": "DIVIDEND",
                    "ratio": 1.0,
                    "cash_per_share": dps,
                    "payment_date": "",
                    "source": f"https://finance.yahoo.com/quote/{ticker}.{'KS' if market == 'KOSPI' else 'KQ'}/history (dividend events, x{factor_:g} 원주가 환산)",
                    "note": f"Yahoo amount {ev['amount']} x 분할배율 {factor_:g}; 배당락일 종가 {px:,.0f}원",
                }
            )

    for symbol in ["KOSPI", "KOSDAQ"]:
        idx = fetch_index(symbol)
        idx.to_csv(DATA / "index" / f"{symbol}.csv", index=False)

    ledger = pd.DataFrame(
        [
            {
                "date": e["date"],
                "ticker": e["ticker"],
                "type": e["type"],
                "ratio": e["ratio"],
                "cash_per_share": 0.0,
                "payment_date": "",
                "source": e["source"],
                "note": "주식수 변동(권리락일 수량·평단 조정)",
            }
            for e in SHARE_EVENTS
        ]
    )
    divs = pd.DataFrame(dividend_rows)
    full = pd.concat([ledger, divs], ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    full.to_csv(HERE / "corporate_actions.csv", index=False)
    pd.DataFrame(step_rows).to_csv(DATA / "adjustment_steps.csv", index=False)
    pd.DataFrame(cross_rows).to_csv(DATA / "cross_check_flagged_days.csv", index=False)

    files = []
    for sub in ["raw", "adj", "index"]:
        for path in sorted((DATA / sub).glob("*.csv")):
            files.append({"name": f"{sub}/{path.name}", "sha256": sha256_file(path),
                          "rows": int(len(pd.read_csv(path)))})
    manifest = {
        "exp_id": EXP,
        "source": {
            "raw": "Daum 금융 API (adjusted=false)",
            "crosscheck": "Yahoo Finance chart API(원주가 종가, 분할배율 환산), 네이버 금융 siseJson(수정계열 단차 점검)",
            "index": "네이버 금융 siseJson (KOSPI·KOSDAQ 가격지수)",
            "dividends": "Yahoo Finance dividend events (당시 주당 기준 환산)",
        },
        "collected_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tickers": [t for t, _, _ in UNIVERSE],
        "period": [START, END],
        "quality": quality,
        "dividend_rows": int(len(divs)),
        "share_events": len(SHARE_EVENTS),
        "files": files,
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA / "universe.json").write_text(
        json.dumps([{"ticker": t, "name": n, "market": m} for t, n, m in UNIVERSE], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(quality, ensure_ascii=False, indent=2)[:4000])
    print("dividends", len(divs), "steps", len(step_rows))


if __name__ == "__main__":
    main()
