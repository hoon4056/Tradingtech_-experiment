"""EXP-2026-005 (듀얼 모멘텀 10년) — 1단계: PIT 유니버스 스크린용 전종목 시세 수집.

왜 전종목을 받는가
------------------
4호는 2021년 거래대금 상위 30종목을 **고정**해서 썼다. 그래서 (a) 2021년에 유행한
종목을 2016년에 쓰는 룩어헤드, (b) 지금까지 살아남은 종목만 후보가 되는 생존편향이
있었다. 10년 확장에서는 방법론 §2.7대로 **각 선정 시점의 상장 종목**으로 유니버스를
다시 짜야 하고, 그러려면 전종목 거래대금이 필요하다.

소스
----
- 후보 목록: FinanceDataReader `StockListing('KRX')`(현재 상장) + `StockListing('KRX-DELISTING')`
  (폐지 4,232건, 상장일·폐지일·사유). 스팩·우선주 제외.
- 스크린 시세: 네이버 siseJson(일봉, 2014-01-01~). 첫 선정일(2015-12-30)에 12개월 이력을
  요구하므로 2014년부터 받는다. 폐지종목도 폐지일까지 전 시계열 제공.
  Daum(원주가)은 폐지종목에 403을 주므로 스크린에는 쓸 수 없다. 네이버 계열은 분할·유상증자
  조정계열이고 배당은 반영하지 않는다. 거래대금 컬럼이 없어 `종가×거래량`으로 근사한다
  (분할 조정에는 불변, 유상증자일 하루만 왜곡 — 6개월 평균에서 영향 미미).

산출물
------
- `data/candidates.json`  : 후보 메타(코드·이름·시장·상장일·폐지일·폐지사유·소스)
- `data/screen/{ticker}.csv`: date, open, high, low, close, volume, value(근사)
- `data/screen_status.json`: 수집 성공/실패 기록

사용: python3 experiments/EXP-2026-005-dual-momentum-10y/collect_screen.py [--limit N]
재실행하면 이미 받은 파일은 건너뛴다(이어받기).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SCREEN = DATA / "screen"
START, END = "20140101", "20261231"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
PREFERRED = re.compile(r"(우|우B|우C|우D|1우|2우|3우|4우|5우|6우|7우|8우|9우)$")
SPAC = re.compile(r"스팩|SPAC", re.IGNORECASE)


def load_listings() -> pd.DataFrame:
    import FinanceDataReader as fdr

    cur = fdr.StockListing("KRX")
    cur = cur[cur["Market"].str.startswith(("KOSPI", "KOSDAQ"))].copy()  # 'KOSDAQ GLOBAL' 포함
    cur["Code"] = cur["Code"].astype(str).str.zfill(6)
    cur["ListingDate"] = ""
    cur["DelistingDate"] = ""
    cur["Reason"] = ""
    cur["status"] = "LISTED"
    cur["shares"] = pd.to_numeric(cur.get("Stocks"), errors="coerce")

    d = fdr.StockListing("KRX-DELISTING")
    d = d[(d["Market"].astype(str).str.startswith(("KOSPI", "KOSDAQ"))) & (d["SecuGroup"] == "주권")].copy()
    d["DelistingDate"] = pd.to_datetime(d["DelistingDate"], errors="coerce")
    d = d[(d["DelistingDate"] >= "2016-01-01")]
    d["Symbol"] = d["Symbol"].astype(str).str.zfill(6)
    d["ListingDate"] = pd.to_datetime(d["ListingDate"], errors="coerce").dt.strftime("%Y-%m-%d")
    d["Reason"] = d["Reason"].fillna("")
    d["status"] = "DELISTED"
    d["shares"] = pd.to_numeric(d.get("ListingShares"), errors="coerce")
    d = d.rename(columns={"Symbol": "Code"})[["Code", "Name", "Market", "ListingDate", "DelistingDate", "Reason", "status", "shares"]]
    d["DelistingDate"] = d["DelistingDate"].dt.strftime("%Y-%m-%d")

    cols = ["Code", "Name", "Market", "ListingDate", "DelistingDate", "Reason", "status", "shares"]
    allx = pd.concat([cur[cols], d[cols]], ignore_index=True).drop_duplicates(subset=["Code"], keep="first")
    allx["market"] = allx["Market"].apply(lambda m: "KOSPI" if str(m).startswith("KOSPI") else ("KOSDAQ" if str(m).startswith("KOSDAQ") else ""))
    allx["is_spac"] = allx["Name"].str.contains(SPAC)
    allx["is_preferred"] = allx["Name"].str.contains(PREFERRED)
    allx = allx[(allx["market"] != "") & ~allx["is_spac"] & ~allx["is_preferred"]].reset_index(drop=True)
    allx["shares"] = allx["shares"].astype(float)
    return allx


def fetch_naver(ticker: str) -> pd.DataFrame | None:
    url = (
        f"https://api.finance.naver.com/siseJson.naver?symbol={ticker}"
        f"&requestType=1&startTime={START}&endTime={END}&timeframe=day"
    )
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            if r.status_code != 200:
                time.sleep(1.0 + attempt)
                continue
            rows = re.findall(
                r'\["(\d{8})",\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*(\d+)', r.text
            )
            if not rows:
                return None
            df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
            df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
            for c in ["open", "high", "low", "close", "volume"]:
                df[c] = df[c].astype(float)
            df["value"] = df["close"] * df["volume"]
            return df.sort_values("date").reset_index(drop=True)
        except Exception:
            time.sleep(1.0 + attempt)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="이번 실행에서 처리할 최대 종목 수")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    SCREEN.mkdir(parents=True, exist_ok=True)
    cand_path = DATA / "candidates.json"
    if cand_path.exists():
        cands = json.loads(cand_path.read_text(encoding="utf-8"))
    else:
        df = load_listings()
        cands = df.to_dict("records")
        cand_path.write_text(json.dumps(cands, ensure_ascii=False, indent=2), encoding="utf-8")

    status_path = DATA / "screen_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}

    todo = [c for c in cands if c["Code"] not in status]
    if args.limit:
        todo = todo[: args.limit]
    print(f"candidates={len(cands)} done={len(status)} todo_this_run={len(todo)}", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(fetch_naver, c["Code"]): c for c in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            c = futures[fut]
            df = fut.result()
            if df is None or len(df) < 30:
                status[c["Code"]] = {"rows": 0, "ok": False}
            else:
                df.to_csv(SCREEN / f"{c['Code']}.csv", index=False)
                status[c["Code"]] = {
                    "rows": int(len(df)),
                    "ok": True,
                    "start": str(df["date"].min().date()),
                    "end": str(df["date"].max().date()),
                }
            if i % 100 == 0:
                status_path.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
                print(f"{i}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    status_path.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
    ok = sum(1 for v in status.values() if v.get("ok"))
    print(f"done. ok={ok} fail={len(status)-ok} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
