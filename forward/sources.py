#!/usr/bin/env python3
"""5-1호 포워드 테스트 — 외부 데이터 수집기.

소스는 백테스트(EXP-2026-005-1)와 **같은 것**을 쓴다(규칙·데이터 동일성).

| 데이터 | 소스 | 비고 |
|---|---|---|
| 종목 일봉 | Daum 금융 API `adjusted=false` | 원주가·원거래대금. 백테스트 raw5와 같은 소스 |
| 지수 일봉 | 네이버 금융 siseJson | KOSPI·KOSDAQ 가격지수(복합 벤치마크) |
| 기업행위 | Yahoo Finance chart `events=div,split` | 배당(배당락일)·분할. 백테스트 원장과 같은 소스 |
| 유니버스 | FinanceData marcap parquet | 연말 시가총액 PIT 재선정(A17·A18) |

수집 실패는 None 을 돌려주고 호출자가 `data_flags.csv` 에 남긴다. 조용히 넘어가지 않는다.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
DAUM_URL = "https://finance.daum.net/api/charts/A{t}/days?limit=4000&adjusted=false"
NAVER_URL = ("https://api.finance.naver.com/siseJson.naver?symbol={s}&requestType=1"
             "&startTime={a}&endTime={b}&timeframe=day")
YAHOO_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{t}.{sfx}"
             "?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit")
MARCAP_URL = "https://raw.githubusercontent.com/FinanceData/marcap/master/data/marcap-{y}.parquet"


def _get(url: str, headers: dict | None = None, timeout: int = 30, retries: int = 3):
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers={**UA, **(headers or {})}, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception as exc:  # noqa: BLE001 — 네트워크 예외는 재시도 후 None
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(1.0 * (attempt + 1))
    return None


def fetch_daum_daily(ticker: str, timeout: int = 30) -> pd.DataFrame | None:
    """종목 일봉(원주가). 실패하면 None."""
    r = _get(DAUM_URL.format(t=ticker),
             headers={"Referer": f"https://finance.daum.net/quotes/A{ticker}"}, timeout=timeout)
    if r is None:
        return None
    try:
        rows = r.json().get("data") or []
    except json.JSONDecodeError:
        return None
    if not rows:
        return None
    df = pd.DataFrame({
        "date": [x["date"] for x in rows],
        "open": [x["openingPrice"] for x in rows],
        "high": [x["highPrice"] for x in rows],
        "low": [x["lowPrice"] for x in rows],
        "close": [x["tradePrice"] for x in rows],
        "volume": [x.get("candleAccTradeVolume", 0) for x in rows],
        "value": [x.get("candleAccTradePrice", 0) for x in rows],
    })
    df["date"] = pd.to_datetime(df["date"])
    for c in ("open", "high", "low", "close", "volume", "value"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("date").reset_index(drop=True)


def fetch_naver_index(symbol: str, start: str, end: str, timeout: int = 30) -> pd.DataFrame | None:
    """지수 일봉(가격지수). start·end 는 YYYY-MM-DD."""
    url = NAVER_URL.format(s=symbol, a=start.replace("-", ""), b=end.replace("-", ""))
    r = _get(url, timeout=timeout)
    if r is None:
        return None
    text = r.text.replace("'", '"')
    import re
    rows = re.findall(r'\["(\d{8})",\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)', text)
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)


def fetch_yahoo_events(ticker: str, market: str, start: str, end: str,
                       timeout: int = 30) -> dict | None:
    """배당·분할 이벤트. 실패하면 None(빈 dict 와 구분한다)."""
    sfx = "KS" if market == "KOSPI" else "KQ"
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(pd.Timestamp(end).timestamp())
    url = YAHOO_URL.format(t=ticker, sfx=sfx, p1=p1, p2=p2)
    r = _get(url, timeout=timeout)
    if r is None:
        return None
    try:
        result = r.json()["chart"]["result"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if not result:
        return None
    return result[0].get("events", {}) or {}


def download_marcap(year: int, dest: Path, timeout: int = 120) -> Path | None:
    """FinanceData marcap 연도 parquet. 이미 있으면 그대로 쓴다(갱신은 --refresh-marcap)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    r = _get(MARCAP_URL.format(y=year), timeout=timeout, retries=2)
    if r is None:
        return None
    dest.write_bytes(r.content)
    return dest
