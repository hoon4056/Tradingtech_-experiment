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
    EXP, PRICES, UNIVERSE_LOCAL, MARCAP_DIR, EXP_DIR, load_prices, save_prices,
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
    if got is None or not len(got):
        return False
    # 새로 편입되는 종목은 백테스트 캐시에 없다 — 받은 이력을 포워드 가격 폴더에 바로 쌓는다
    got = got.copy()
    got["source"] = "daum"
    save_prices(ticker, got)
    return True


def build_reference_pool(year: int, screen_date: str | None = None, refresh: bool = False,
                         allow_fetch: bool = True) -> dict:
    """`year`년 풀을 만들어 `data/universe_pit_forward.json` 에 기록하고 요약을 돌려준다.

    `screen_date` 를 주면 그 날짜 스냅샷을 쓴다. marcap 이 아직 그날까지 갱신되지 않았으면
    그 달의 마지막 스냅샷으로 만들고 `stale=True` 로 알린다(조용히 넘어가지 않는다).
    """
    screen_year = year - 1
    frame = load_marcap(screen_year, refresh)
    dec = frame[frame["Date"].dt.month == 12]
    used, stale = None, False
    if screen_date:
        target = pd.Timestamp(screen_date)
        hit = frame[frame["Date"] == target]
        if not hit.empty:
            used = target
            frame = hit
        elif not dec.empty:
            used = dec["Date"].max()
            stale = True
            frame = frame[frame["Date"] == used]
    if used is None:
        if dec.empty:
            raise RuntimeError(f"{screen_year}년 12월 marcap 스냅샷이 없다")
        used = dec["Date"].max()
        frame = frame[frame["Date"] == used]
    prev = load_marcap(screen_year - 1, False)

    # 가격 계열 확인은 select_pool 이 순위대로 물을 때만 한다(시장별 정원이 차면 거기서 멈춘다).
    # 스냅샷 전 종목(2,800여 개)을 미리 Daum 으로 확인하면 신호일 실행이 수십 분 걸려 멈춘다.
    # 결과(선정·대체 목록)는 전 종목을 미리 확인했을 때와 같다.
    checked: dict[str, bool] = {}

    class _LazyUsable:
        def __contains__(self, code: str) -> bool:
            code = str(code).zfill(6)
            if code not in checked:
                checked[code] = price_usable(code, allow_fetch)
            return checked[code]

    picks, subs, summary = select_pool(frame, year, prev, _LazyUsable())
    summary["stale"] = stale

    store = json.loads(UNIVERSE_LOCAL.read_text(encoding="utf-8")) if UNIVERSE_LOCAL.exists() else {"pools": []}
    store["source"] = "FinanceData marcap (KRX 전종목시세 일별 스냅샷) — 포워드 연말 재선정"
    store["rules"] = "A17·A18 (spec 동결) — 시가총액 상위 KOSPI 20·KOSDAQ 10"
    store["pools"] = [p for p in store.get("pools", []) if int(p["year"]) != year]
    store["pools"].append({**summary, "picks": picks, "substituted": subs})
    store["pools"].sort(key=lambda p: int(p["year"]))
    UNIVERSE_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    UNIVERSE_LOCAL.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit = EXP_DIR / "data" / f"universe_audit_{year}.csv"
    audit.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{**summary, **p} for p in picks]).to_csv(audit, index=False, encoding="utf-8-sig")
    return {"summary": summary, "picks": picks, "substituted": subs, "audit": str(audit)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True, help="만들 풀의 해(예: 2027)")
    ap.add_argument("--screen-date", default=None, help="선정 기준일(기본: 12월 마지막 거래일)")
    ap.add_argument("--refresh", action="store_true", help="marcap parquet 다시 내려받기")
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    res = build_reference_pool(args.year, args.screen_date, args.refresh, not args.no_fetch)
    print(json.dumps({**res["summary"], "substituted": len(res["substituted"])}, ensure_ascii=False))
    print(f"written {UNIVERSE_LOCAL} ({args.year}: {len(res['picks'])}종목), audit {res['audit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
