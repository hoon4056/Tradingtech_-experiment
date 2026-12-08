#!/usr/bin/env python3
"""EXP-2026-005-1 포워드 — 연말 PIT 시가총액 유니버스 재선정(2027년 풀부터).

백테스트의 `build_universe_mcap.py`(A17·A18)와 **같은 규칙·같은 데이터**를 쓴다.
포워드 테스트는 매년 12월 마지막 거래일 종가가 확정된 뒤 이 스크립트로 다음 해 풀을
만들고, 그 결과를 `data/universe_pit_forward.json` 에 덧붙인다(백테스트 파일은 건드리지 않는다).

규칙(A18)
 ① KOSPI·KOSDAQ 보통주(우선주 코드 끝 5·7·9·K, 이름 '우/우B/2우B/3우B/1우B' 끝 제외)
 ② 스팩·리츠 제외
 ③ 선정일 365일 전(±10일)에도 상장 → 상장 12개월 이상
 ④ 선정일 종가 > 0, 상장주식수 > 0
 ⑤ 선정일 시가총액 내림차순(동률은 종목코드 오름차순), 시장별 KOSPI 20 · KOSDAQ 10
가격 계열을 확보할 수 없는 종목은 다음 순위로 대체하고 `substituted` 에 남긴다.

사용
  python3 forward/build_pool.py --year 2027              # 2026-12 마지막 거래일 기준
  python3 forward/build_pool.py --year 2027 --screen-date 2026-12-30 --refresh
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FORWARD = ROOT / "forward"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FORWARD))

import sources as S  # noqa: E402
from forward_runner import (  # noqa: E402
    EXP, PRICES, UNIVERSE_LOCAL, MARCAP_DIR, EXP_DIR, load_prices,
)

TOP = {"KOSPI": 20, "KOSDAQ": 10}
PREF_LAST = {"5", "7", "9", "K"}
EXCLUDE_NAME = ("스팩", "SPAC", "리츠", "REITs", "REIT")


def is_common(code: str, name: str) -> bool:
    code = str(code).zfill(6)
    name = str(name).replace(" ", "")
    if code[-1] in PREF_LAST:
        return False
    if name.endswith(("우", "우B", "2우B", "3우B", "1우B")):
        return False
    if any(k.lower() in name.lower() for k in EXCLUDE_NAME):
        return False
    return True


def select_pool(snapshot: pd.DataFrame, year: int, prev_frame: pd.DataFrame,
                usable: set[str]) -> tuple[list[dict], list[dict], dict]:
    """스냅샷 → (선정 30종목, 대체 기록, 감사 요약). snapshot 은 그 날짜의 전 종목 행."""
    snap = snapshot.copy()
    snap["Code"] = snap["Code"].astype(str).str.zfill(6)
    screen_date = pd.Timestamp(snap["Date"].max())
    prev_dates = pd.to_datetime(prev_frame["Date"])
    window = prev_frame.loc[(prev_dates >= screen_date - pd.Timedelta(days=375))
                            & (prev_dates <= screen_date - pd.Timedelta(days=355)), "Code"]
    old = set(window.astype(str).str.zfill(6))
    snap = snap[snap["Market"].isin(TOP)]
    snap = snap[[is_common(r.Code, r.Name) for r in snap.itertuples()]]
    snap = snap[(snap["Close"] > 0) & (snap["Stocks"] > 0)]
    snap = snap[snap["Code"].isin(old)]
    snap = snap.sort_values(["Market", "Marcap", "Code"], ascending=[True, False, True])
    picks: list[dict] = []
    subs: list[dict] = []
    for market, n in TOP.items():
        pool = snap[snap["Market"] == market]
        chosen = 0
        for rank, row in enumerate(pool.itertuples(), 1):
            if chosen >= n:
                break
            if row.Code not in usable:
                subs.append({"ticker": row.Code, "name": row.Name, "market": market,
                             "marcap_eok": round(float(row.Marcap) / 1e8, 1),
                             "why": "가격 계열 확보 실패(다음 순위로 대체)"})
                continue
            chosen += 1
            picks.append({"rank": chosen, "screen_rank": rank, "ticker": row.Code,
                          "name": row.Name, "market": market,
                          "marcap_eok": round(float(row.Marcap) / 1e8, 1),
                          "close": float(row.Close), "stocks": int(row.Stocks)})
    summary = {"year": year, "screen_date": str(pd.Timestamp(screen_date).date()),
               "candidates": int(len(snap)), "picked": len(picks),
               "kospi": sum(1 for p in picks if p["market"] == "KOSPI"),
               "kosdaq": sum(1 for p in picks if p["market"] == "KOSDAQ")}
    return picks, subs, summary


def load_marcap(year: int, refresh: bool) -> pd.DataFrame:
    path = MARCAP_DIR / f"marcap-{year}.parquet"
    if refresh and path.exists():
        path.unlink()
    got = S.download_marcap(year, path)
    if got is None:
        raise SystemExit(f"[오류] marcap-{year}.parquet 를 받지 못했다.")
    return pd.read_parquet(got, columns=["Date", "Code", "Name", "Close", "Stocks", "Marcap", "Market"])


def price_usable(ticker: str, allow_fetch: bool) -> bool:
    if not load_prices(ticker).empty:
        return True
    backtest = ROOT / "experiments" / "EXP-2026-005-1-dual-momentum-mcap-10y" / "data"
    if (backtest / "raw5" / f"{ticker}.csv").exists():
        return True
    if not allow_fetch:
        return False
    got = S.fetch_daum_daily(ticker)
    return got is not None and len(got) > 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True, help="만들 풀의 해(예: 2027)")
    ap.add_argument("--screen-date", default=None, help="선정 기준일(기본: 12월 마지막 거래일)")
    ap.add_argument("--refresh", action="store_true", help="marcap parquet 다시 내려받기")
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()

    screen_year = args.year - 1
    frame = load_marcap(screen_year, args.refresh)
    if args.screen_date:
        target = pd.Timestamp(args.screen_date)
        frame = frame[frame["Date"] == target]
        if frame.empty:
            raise SystemExit(f"[오류] {args.screen_date} 스냅샷이 없다(휴장일이거나 데이터 미갱신).")
    else:
        dec = frame[frame["Date"].dt.month == 12]
        if dec.empty:
            raise SystemExit(f"[오류] {screen_year}년 12월 스냅샷이 없다.")
        last = dec["Date"].max()
        frame = frame[frame["Date"] == last]
    prev = load_marcap(screen_year - 1, False)

    codes = frame["Code"].astype(str).str.zfill(6).tolist()
    usable = set()
    for c in codes:
        if price_usable(c, not args.no_fetch):
            usable.add(c)
    picks, subs, summary = select_pool(frame, args.year, prev, usable)
    print(json.dumps({**summary, "substituted": len(subs)}, ensure_ascii=False))

    store = json.loads(UNIVERSE_LOCAL.read_text(encoding="utf-8")) if UNIVERSE_LOCAL.exists() else {"pools": []}
    store["source"] = "FinanceData marcap (KRX 전종목시세 일별 스냅샷) — 포워드 연말 재선정"
    store["rules"] = "A17·A18 (spec 동결) — 시가총액 상위 KOSPI 20·KOSDAQ 10"
    store["pools"] = [p for p in store.get("pools", []) if int(p["year"]) != args.year]
    store["pools"].append({**summary, "picks": picks, "substituted": subs})
    store["pools"].sort(key=lambda p: int(p["year"]))
    UNIVERSE_LOCAL.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit = EXP_DIR / "data" / f"universe_audit_{args.year}.csv"
    pd.DataFrame([{**summary, **p} for p in picks]).to_csv(audit, index=False, encoding="utf-8-sig")
    print(f"written {UNIVERSE_LOCAL.relative_to(ROOT)} ({args.year}: {len(picks)}종목), audit {audit.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
