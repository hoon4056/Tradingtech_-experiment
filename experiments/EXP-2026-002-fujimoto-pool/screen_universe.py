"""EXP-2026-002 유니버스 스크리닝 (결과를 보기 전에 실행·동결).

선정 규칙(사전 고정):
  1) 후보 풀 = 네이버 증권 모바일 시가총액 순위 API에서 받은 KOSPI 상위 250·KOSDAQ 상위 200 종목
     (2026-12-03 수집). 우선주·ETF·ETN·스팩·리츠는 제외.
  2) 2021-11-01 이전에 상장되어 있어야 한다(첫 봉 날짜 ≤ 2021-11-01).
  3) 기간(2021-12-01~2026-11-30) KRX 영업일 대비 일봉 행이 95% 이상 있어야 한다.
  4) 2021-06-01~2021-11-30 일평균 거래대금(원)으로 정렬해 KOSPI 상위 20, KOSDAQ 상위 10을 뽑는다.
     이는 IS 시작 시점에 알 수 있었던 정보만 쓰는 PIT(시점 기준) 선정이다.

사용: python3 screen_universe.py [--batch 0]   (캐시된 원주가 CSV를 재사용한다)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from engine.data import fetch_ohlcv_daum  # noqa: E402

CACHE = HERE / "data" / "screen_raw"
CAL = HERE / "data" / "index" / "KOSPI.csv"  # EXP-001의 지수 일봉을 거래일 달력으로 재사용
START, END = "2020-11-01", "2026-11-30"
LIQ_FROM, LIQ_TO = "2021-06-01", "2021-11-30"
LIST_BY = pd.Timestamp("2021-11-01")
IS_OOS_FROM, IS_OOS_TO = pd.Timestamp("2021-12-01"), pd.Timestamp("2026-11-30")
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://m.stock.naver.com/"}

EXCLUDE_NAME = re.compile(r"(우$|우B$|우C$|스팩|ETN|인버스|레버리지|리츠)")


def naver_top(market: str, pages: int) -> list[dict]:
    out: list[dict] = []
    for page in range(1, pages + 1):
        url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize=100"
        payload = requests.get(url, headers=HEADERS, timeout=30).json()
        out.extend(payload.get("stocks", []))
        if len(payload.get("stocks", [])) < 100:
            break
        time.sleep(0.1)
    return out


def candidates() -> list[dict]:
    rows: list[dict] = []
    for market, pages, limit in (("KOSPI", 3, 250), ("KOSDAQ", 2, 200)):
        for s in naver_top(market, pages)[:limit]:
            name = s.get("stockName", "")
            code = s.get("itemCode", "")
            if s.get("stockEndType") != "stock" or not re.fullmatch(r"\d{6}", code):
                continue
            if EXCLUDE_NAME.search(name):
                continue
            rows.append({"ticker": code, "name": name, "market": market})
    return rows


def calendar_days() -> int:
    idx = pd.read_csv(CAL, parse_dates=["date"])
    return int(((idx["date"] >= IS_OOS_FROM) & (idx["date"] <= IS_OOS_TO)).sum())


def load_raw(ticker: str) -> pd.DataFrame | None:
    path = CACHE / f"{ticker}.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    try:
        df = fetch_ohlcv_daum(ticker, START, END)
    except Exception:
        return None
    df.to_csv(path, index=False)
    time.sleep(0.05)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=-1, help="0부터 시작하는 배치 번호(각 150종목)")
    parser.add_argument("--size", type=int, default=150)
    args = parser.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    pool = candidates()
    (HERE / "data").mkdir(parents=True, exist_ok=True)
    (HERE / "data" / "candidate_pool.json").write_text(
        json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.batch >= 0:
        chunk = pool[args.batch * args.size : (args.batch + 1) * args.size]
        fetched = 0
        for row in chunk:
            if load_raw(row["ticker"]) is not None:
                fetched += 1
        print(f"batch {args.batch}: {fetched}/{len(chunk)} fetched, cache={len(list(CACHE.glob('*.csv')))}")
        return

    print("pool size", len(pool), "calendar days", calendar_days())


if __name__ == "__main__":
    main()
