"""EXP-2026-005-1 — 2단계: 연 1회 PIT 유니버스 재선정(**시가총액** 기준).

5호(EXP-2026-005)와 유일한 차이: 순위 지표가 직전 126거래일 일평균 **거래대금** → 연말 **시가총액**.

순위 데이터
-----------
FinanceData `marcap` 데이터셋(공개, 일별 KRX 전종목시세 스냅샷)의 연도별 parquet
(`data/marcap/marcap-YYYY.parquet`, 컬럼 Date/Code/Name/Close/Stocks/Marcap/Market/Dept...).
이 데이터셋은 **그 날짜에 상장돼 있던 전 종목**의 종가·상장주식수·시가총액을 담으므로
폐지 종목도 당시 시점 값으로 들어 있다(생존편향 없음). 순위는 연말 그 날의 시가총액이며,
그 시점 이후 정보(현재 상장 여부 등)를 전혀 쓰지 않는다(룩어헤드 없음).

규칙
----
- 선정 시점: 매년 12월 마지막 거래일(2015-12-30 ~ 2025-12-30). 다음 해 1~12월 풀.
- 순위: **시가총액(종가×상장주식수) 내림차순**, 동률은 종목코드 오름차순.
- 후보 조건:
    ① KOSPI·KOSDAQ 보통주(우선주 코드 5·7·9·K 제외, 이름 '우/우B/2우B/3우B' 끝 제외)
    ② 스팩·리츠 제외
    ③ 선정일 365일 전(±10일)에도 상장돼 있어 **상장 12개월 이상**
    ④ 선정일 종가 > 0
- 규모: 시장별 KOSPI 20 · KOSDAQ 10 = 30종목.
- 가격 데이터 사용 가능성: 후보의 가격 계열이 Daum(상장 유지) 또는 네이버(폐지, 데이터 게이트)로
  존재해야 백테스트가 가능하다. 없으면 다음 순위 종목으로 대체하고 `substituted`에 기록한다.

산출물: data/universe_pit_mcap.json, data/universe_mcap_audit.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MARCAP = DATA / "marcap"
EXP5 = HERE.parent / "EXP-2026-005-dual-momentum-10y"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

TOP = {"KOSPI": 20, "KOSDAQ": 10}
PREF_LAST = {"5", "7", "9", "K"}
EXCLUDE_NAME = ("스팩", "SPAC", "리츠", "REITs", "REIT")
YEARS = list(range(2015, 2026))


def is_common(row) -> bool:
    code = str(row["Code"])
    name = str(row["Name"]).replace(" ", "")
    if code[-1] in PREF_LAST:
        return False
    if name.endswith(("우", "우B", "2우B", "3우B", "1우B")):
        return False
    if any(k.lower() in name.lower() for k in EXCLUDE_NAME):
        return False
    return True


def load_year(y: int) -> pd.DataFrame:
    return pd.read_parquet(MARCAP / f"marcap-{y}.parquet", columns=["Date", "Code", "Name", "Close", "Stocks", "Marcap", "Market"])


def main() -> None:
    frames = {y: load_year(y) for y in range(2014, 2027)}
    # 백테스트 가격 데이터가 있는 종목(5호 캐시 재사용)
    cands = {c["Code"]: c for c in json.loads((EXP5 / "data" / "candidates.json").read_text(encoding="utf-8"))}
    have_daum = {p.stem for p in (EXP5 / "data" / "daum").glob("*.csv")}
    have_screen = {p.stem for p in (EXP5 / "data" / "screen").glob("*.csv")}
    gate = pd.read_csv(EXP5 / "data" / "data_gate_delisted.csv")
    gate_pass = set(gate[gate["pass"] == True]["ticker"].astype(str).str.zfill(6))  # noqa: E712
    usable = have_daum | (have_screen & gate_pass)
    print(f"price-usable tickers: {len(usable)} (daum {len(have_daum)}, screen-gate {len(have_screen & gate_pass)})")

    out, audit = [], []
    for y in YEARS:
        df = frames[max(y, 2014)]
        screen_date = df["Date"].max()
        snap = df[df["Date"] == screen_date].copy()
        prev = frames[y - 1]
        prev_dates = prev["Date"]
        window = prev.loc[(prev_dates >= screen_date - pd.Timedelta(days=375)) & (prev_dates <= screen_date - pd.Timedelta(days=355)), "Code"]
        old = set(window.astype(str))
        snap["Code"] = snap["Code"].astype(str)
        snap = snap[snap["Market"].isin(TOP)]
        snap = snap[[is_common(r) for _, r in snap.iterrows()]]
        snap = snap[(snap["Close"] > 0) & (snap["Stocks"] > 0)]
        snap = snap[snap["Code"].isin(old)]
        snap["usable"] = snap["Code"].isin(usable)
        snap = snap.sort_values(["Market", "Marcap", "Code"], ascending=[True, False, True])
        picks, subs = [], []
        for market, n in TOP.items():
            pool = snap[snap["Market"] == market]
            chosen = []
            for rank, (_, r) in enumerate(pool.iterrows(), 1):
                if len(chosen) >= n:
                    break
                if not r["usable"]:
                    subs.append({"ticker": r["Code"], "name": r["Name"], "market": market,
                                 "rank": rank, "marcap_eok": round(r["Marcap"] / 1e8, 1),
                                 "why": "가격 계열 없음(상장 유지 자료 없음 또는 폐지 게이트 미통과)"})
                    continue
                chosen.append({"rank": len(chosen) + 1, "screen_rank": rank, "ticker": r["Code"],
                               "name": r["Name"], "market": market,
                               "marcap_eok": round(float(r["Marcap"]) / 1e8, 1),
                               "close": float(r["Close"]), "stocks": int(r["Stocks"])})
            picks.extend(chosen)
            print(f"{y} {market}: n={len(chosen)} cutoff rank={chosen[-1]['screen_rank'] if chosen else '-'} "
                  f"marcap={chosen[-1]['marcap_eok'] if chosen else 0:,.0f}억")
        out.append({"year": y + 1, "screen_date": str(screen_date.date()), "candidates": int(len(snap)),
                    "picks": picks, "substituted": subs})
        if subs:
            print(f"  substituted(out of price data): {[s['name'] for s in subs]}")
        delisted = [p["ticker"] for p in picks if cands.get(p["ticker"], {}).get("status") == "DELISTED"]
        print(f"  pool {y + 1}: delisted names = {len(delisted)}")
        for p in picks:
            audit.append({"year": y + 1, "screen_date": str(screen_date.date()), **p,
                          "status": cands.get(p["ticker"], {}).get("status", "NOT_IN_CANDIDATES")})

    (DATA / "universe_pit_mcap.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(audit).to_csv(DATA / "universe_mcap_audit.csv", index=False, encoding="utf-8-sig")
    tickers = sorted({p["ticker"] for y in out for p in y["picks"]})
    print(f"distinct tickers across pools: {len(tickers)}")
    print("written data/universe_pit_mcap.json")


if __name__ == "__main__":
    main()
