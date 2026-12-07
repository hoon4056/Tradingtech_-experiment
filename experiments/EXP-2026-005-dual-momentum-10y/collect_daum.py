"""EXP-2026-005 — 현재 상장 종목 원주가 수집(Daum, adjusted=false).

스크린(거래대금)과 체결·평가에 쓸 **원주가**를 받는다. 네이버 조정계열은 분할·감자 종목에서
가격과 거래량 조정이 서로 어긋나 거래대금(종가×거래량)이 왜곡되므로, 상장 유지 종목은
Daum 원주가·원거래대금(candleAccTradePrice)을 1차 소스로 쓴다(방법론 §2.1 표준).

저장: data/daum/{ticker}.csv  (date, open, high, low, close, volume, value)
이어받기: 이미 있고 행이 200개 이상이면 건너뛴다.
사용: python3 experiments/EXP-2026-005-dual-momentum-10y/collect_daum.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = DATA / "daum"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
URL = "https://finance.daum.net/api/charts/A{t}/days?limit=4000&adjusted=false"


def fetch(ticker: str) -> pd.DataFrame | None:
    for attempt in range(3):
        try:
            r = requests.get(URL.format(t=ticker), headers={**HEADERS, "Referer": f"https://finance.daum.net/quotes/A{ticker}"}, timeout=30)
            if r.status_code != 200:
                return None
            rows = r.json().get("data") or []
            if not rows:
                return None
            df = pd.DataFrame(
                {
                    "date": [x["date"] for x in rows],
                    "open": [x["openingPrice"] for x in rows],
                    "high": [x["highPrice"] for x in rows],
                    "low": [x["lowPrice"] for x in rows],
                    "close": [x["tradePrice"] for x in rows],
                    "volume": [x.get("candleAccTradeVolume", 0) for x in rows],
                    "value": [x.get("candleAccTradePrice", 0) for x in rows],
                }
            )
            df["date"] = pd.to_datetime(df["date"])
            return df.sort_values("date").reset_index(drop=True)
        except Exception:
            time.sleep(0.8 + attempt)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    cands = json.loads((DATA / "candidates.json").read_text(encoding="utf-8"))
    todo = [c["Code"] for c in cands if c["status"] != "DELISTED"]
    todo = [t for t in todo if not ((OUT / f"{t}.csv").exists() and len(pd.read_csv(OUT / f"{t}.csv", usecols=["date"])) >= 200)]
    if args.limit:
        todo = todo[: args.limit]
    print(f"todo={len(todo)}", flush=True)

    status_path = DATA / "daum_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, t): t for t in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            df = fut.result()
            if df is None:
                status[t] = {"ok": False}
            else:
                df.to_csv(OUT / f"{t}.csv", index=False)
                status[t] = {"ok": True, "rows": int(len(df)),
                             "start": str(df["date"].min().date()), "end": str(df["date"].max().date())}
            if i % 200 == 0:
                status_path.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
                print(f"{i}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    status_path.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
    ok = sum(1 for v in status.values() if v.get("ok"))
    print(f"done ok={ok} fail={len(status)-ok} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
