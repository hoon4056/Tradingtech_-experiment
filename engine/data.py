"""데이터 수집·교차검증·매니페스트 (METHODOLOGY v1.0 §2).

원주가(체결·현금흐름용)는 Daum 금융 API를 1차 소스로 쓰고, 야후 파이낸스 원주가로
교차검증한다. pykrx는 수정주가(지표용)·지수·종목 메타데이터에 쓴다.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume", "value"]
DAUM_URL = "https://finance.daum.net/api/charts/A{ticker}/days?limit={limit}&adjusted=false"
YAHOO_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    "?period1={p1}&period2={p2}&interval=1d"
)
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def _daum_headers(ticker: str) -> dict[str, str]:
    return {**HEADERS, "Referer": f"https://finance.daum.net/quotes/A{ticker}"}


def _pykrx():
    from pykrx import stock  # 지연 임포트: 단위 테스트가 네트워크에 의존하지 않도록

    return stock


def _ymd(value: str | date) -> str:
    return value.strftime("%Y%m%d") if isinstance(value, date) else str(value).replace("-", "")


def market_for_ticker(ticker: str) -> str:
    """KOSPI/KOSDAQ 판별. KRX 로그인 없이 동작하도록 야후 심볼을 탐침한다."""
    end = datetime.now()
    start = end - pd.Timedelta(days=10)
    for symbol, market in ((f"{ticker}.KS", "KOSPI"), (f"{ticker}.KQ", "KOSDAQ")):
        try:
            df = _fetch_yahoo_symbol(symbol, start, end)
            if not df.empty:
                return market
        except Exception:
            continue
    raise ValueError(f"unknown ticker or market: {ticker}")


def fetch_ohlcv_daum(ticker: str, start: str | date, end: str | date, limit: int = 3000) -> pd.DataFrame:
    """Daum 금융 원주가 OHLCV + 거래대금(§2.2 표준 소스)."""
    url = DAUM_URL.format(ticker=ticker, limit=limit)
    response = requests.get(url, headers=_daum_headers(ticker), timeout=30)
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != 200:
        raise ValueError(f"daum error for {ticker}: {payload.get('message')}")
    rows = payload["data"]
    if not rows:
        raise ValueError(f"no daum data for {ticker}")
    df = pd.DataFrame(
        {
            "date": pd.to_datetime([r["date"] for r in rows]),
            "open": [r["openingPrice"] for r in rows],
            "high": [r["highPrice"] for r in rows],
            "low": [r["lowPrice"] for r in rows],
            "close": [r["tradePrice"] for r in rows],
            "volume": [r.get("candleAccTradeVolume", 0) for r in rows],
            "value": [r.get("candleAccTradePrice", 0) for r in rows],
        }
    )
    df = df.sort_values("date").reset_index(drop=True)
    s = pd.Timestamp(datetime.strptime(_ymd(start), "%Y%m%d"))
    e = pd.Timestamp(datetime.strptime(_ymd(end), "%Y%m%d"))
    df = df[(df["date"] >= s) & (df["date"] <= e)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"no daum data for {ticker} in range")
    return df[REQUIRED_COLUMNS]


def yahoo_symbol(ticker: str, market: str | None = None) -> str:
    market = market or market_for_ticker(ticker)
    return f"{ticker}.KS" if market == "KOSPI" else f"{ticker}.KQ"


def _fetch_yahoo_symbol(symbol: str, start, end) -> pd.DataFrame:
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(pd.Timestamp(end).timestamp()) + 86_400
    response = requests.get(YAHOO_URL.format(symbol=symbol, p1=p1, p2=p2), headers=HEADERS, timeout=30)
    response.raise_for_status()
    result = response.json()["chart"]["result"]
    if not result:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    quote = result[0]["indicators"]["quote"][0]
    timestamps = result[0].get("timestamp", [])
    if not timestamps:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(timestamps, unit="s").normalize(),
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": quote["close"],
            "volume": quote["volume"],
        }
    ).dropna()
    df["value"] = 0.0
    return df[REQUIRED_COLUMNS].reset_index(drop=True)


def fetch_ohlcv_yahoo(
    ticker: str,
    start: str | date,
    end: str | date,
    market: str | None = None,
) -> pd.DataFrame:
    """야후 파이낸스 원주가(교차검증·fallback). 거래대금은 제공되지 않아 value=0."""
    s = pd.Timestamp(datetime.strptime(_ymd(start), "%Y%m%d"))
    e = pd.Timestamp(datetime.strptime(_ymd(end), "%Y%m%d"))
    if market:
        return _fetch_yahoo_symbol(yahoo_symbol(ticker, market), s, e)
    last_error: Exception | None = None
    for suffix in ("KS", "KQ"):
        try:
            df = _fetch_yahoo_symbol(f"{ticker}.{suffix}", s, e)
            if not df.empty:
                return df
        except Exception as exc:  # 다음 심볼 시도
            last_error = exc
    if last_error:
        raise last_error
    raise ValueError(f"no yahoo data for {ticker}")


def fetch_ohlcv(
    ticker: str,
    start: str | date,
    end: str | date,
    adjusted: bool = False,
    source: str = "auto",
) -> pd.DataFrame:
    """일봉 OHLCV.

    adjusted=False(기본): 원주가 — Daum → 야후 → pykrx(KRX 로그인 필요) 순.
    adjusted=True: 지표용 수정주가 — pykrx(Naver 경유).
    """
    if adjusted:
        stock = _pykrx()
        raw = stock.get_market_ohlcv_by_date(_ymd(start), _ymd(end), ticker, adjusted=True)
        if raw is None or raw.empty:
            raise ValueError(f"no adjusted data for {ticker}")
        df = raw.reset_index()
        df.columns = ["date", "open", "high", "low", "close", "volume", "change_pct"]
        df["date"] = pd.to_datetime(df["date"])
        df["value"] = 0.0
        return df.sort_values("date").reset_index(drop=True)[REQUIRED_COLUMNS]

    if source in {"auto", "daum"}:
        try:
            return fetch_ohlcv_daum(ticker, start, end)
        except Exception:
            if source == "daum":
                raise
    if source in {"auto", "yahoo"}:
        return fetch_ohlcv_yahoo(ticker, start, end)
    stock = _pykrx()
    raw = stock.get_market_ohlcv_by_date(_ymd(start), _ymd(end), ticker, adjusted=False)
    if raw is None or raw.empty:
        raise ValueError(f"no raw data for {ticker}")
    df = raw.reset_index()
    df.columns = ["date", "open", "high", "low", "close", "volume", "change_pct"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = 0.0
    return df.sort_values("date").reset_index(drop=True)[REQUIRED_COLUMNS]


def fetch_adjusted_ohlcv(ticker: str, start: str | date, end: str | date) -> pd.DataFrame:
    """지표 계산용 수정주가 계열(체결·평가에는 쓰지 않는다, §2.2)."""
    return fetch_ohlcv(ticker, start, end, adjusted=True)


def cross_check(
    primary: pd.DataFrame,
    secondary: pd.DataFrame,
    tolerance: float = 0.001,
) -> pd.DataFrame:
    """두 소스의 종가를 대조해 허용오차를 넘는 행을 돌려준다(§2.1)."""
    a = primary[["date", "close"]].rename(columns={"close": "close_primary"})
    b = secondary[["date", "close"]].rename(columns={"close": "close_secondary"})
    merged = a.merge(b, on="date", how="outer", indicator=True)
    both = merged["_merge"] == "both"
    diff = (merged.loc[both, "close_primary"] - merged.loc[both, "close_secondary"]).abs() / merged.loc[
        both, "close_secondary"
    ].replace(0, pd.NA)
    flagged = merged.loc[both].assign(rel_diff=diff)
    return flagged[(flagged["rel_diff"] > tolerance) | flagged["rel_diff"].isna()]


def data_quality_report(
    df: pd.DataFrame,
    corporate_action_dates: Iterable[date] | None = None,
) -> dict:
    """행 수·결측·가격관계·이상 변동 요약(§2.6).

    corporate_action_dates에 등록된 권리락일은 ±30% 이상치 검사에서 제외한다.
    """
    issues = {
        "bad_ohlc": int(
            (
                (df["high"] < df[["open", "close"]].max(axis=1))
                | (df["low"] > df[["open", "close"]].min(axis=1))
                | (df["low"] <= 0)
            ).sum()
        ),
        "zero_volume_days": int((df["volume"] <= 0).sum()),
        "duplicate_dates": int(df["date"].duplicated().sum()),
        "rows": int(len(df)),
    }
    pct = df["close"].pct_change().abs()
    jump_mask = pct > 0.30
    if corporate_action_dates:
        action_days = {pd.Timestamp(d).normalize() for d in corporate_action_dates}
        jump_mask = jump_mask & ~df["date"].dt.normalize().isin(action_days)
    issues["jumps_over_30pct"] = int(jump_mask.sum())
    return issues


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    csv_paths: Iterable[str | Path],
    source: str,
    tickers: Iterable[str],
    period: tuple[str, str],
    out_path: str | Path | None = None,
) -> dict:
    files = []
    total_rows = 0
    for path in csv_paths:
        path = Path(path)
        df = pd.read_csv(path)
        total_rows += len(df)
        files.append({"name": path.name, "sha256": sha256_file(path), "rows": len(df)})
    manifest = {
        "source": source,
        "collected_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tickers": list(tickers),
        "period": list(period),
        "total_rows": total_rows,
        "files": files,
    }
    if out_path:
        Path(out_path).write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest
