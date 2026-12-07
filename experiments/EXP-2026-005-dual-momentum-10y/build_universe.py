"""EXP-2026-005 — 2단계: 연 1회 PIT 유니버스 재선정(거래대금 기준, 데이터 게이트 적용).

규칙
----
- 선정 시점: 매년 12월 마지막 거래일 종가 확정 후(2015-12-30 ~ 2025-12-30). 다음 해 1~12월 풀.
- 순위: 직전 126거래일 **일평균 거래대금** 내림차순.
    · 상장 유지 종목: Daum 원주가·원거래대금(candleAccTradePrice) — 정확값.
    · 폐지 종목: 네이버 조정계열 종가×거래량. 단 **데이터 게이트**를 통과한 종목만:
       ① 일별 |수익률| > 31.5%인 날 0일(KRX 가격제한폭 ±30% 초과 = 조정 불일치 신호)
       ② 가격 범위 max/min ≤ 100배
      게이트를 통과하면 주식수 변동(분할·감자) 신호가 없는 계열이라 원주가·원거래량과 같다.
- 후보 조건: ①선정일까지 거래일 250일 이상 ②직전 126거래일 중 거래량>0 100일 이상
  ③선정일 직전 5거래일 내 시세 존재.
- 시장별 상위 KOSPI 20 · KOSDAQ 10, 동률은 종목코드 오름차순.

산출물: data/universe_pit.json, data/data_gate_delisted.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
LOOKBACK = 126
MIN_HISTORY = 250
MIN_TRADED_DAYS = 100
JUMP_LIMIT = 0.315
RANGE_LIMIT = 100.0


def load_series(code: str, status: str) -> pd.DataFrame | None:
    if status == "DELISTED":
        p = DATA / "screen" / f"{code}.csv"
    else:
        p = DATA / "daum" / f"{code}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p, parse_dates=["date"], usecols=["date", "close", "volume", "value"])


def main() -> None:
    cands = {c["Code"]: c for c in json.loads((DATA / "candidates.json").read_text(encoding="utf-8"))}
    frames: dict[str, pd.DataFrame] = {}
    gate_rows = []
    for code, meta in cands.items():
        s = load_series(code, meta["status"])
        if s is None or len(s) < 30:
            continue
        if meta["status"] == "DELISTED":
            ret = s["close"].pct_change().abs()
            jumps = int((ret > JUMP_LIMIT).sum())
            rng = float(s["close"].max() / max(s["close"].min(), 1e-9))
            ok = jumps == 0 and rng <= RANGE_LIMIT
            gate_rows.append({"ticker": code, "name": meta["Name"], "market": meta["market"],
                              "jumps_gt_31p5": jumps, "price_range": round(rng, 1), "pass": ok})
            if not ok:
                continue
        frames[code] = s
    pd.DataFrame(gate_rows).to_csv(DATA / "data_gate_delisted.csv", index=False, encoding="utf-8-sig")
    print(f"usable series={len(frames)} (delisted passed gate={sum(1 for r in gate_rows if r['pass'])}/{len(gate_rows)})")

    cal = pd.Series(sorted({d for s in frames.values() for d in s["date"]}))
    out = []
    for year in range(2016, 2027):
        prev = cal[(cal >= f"{year-1}-12-01") & (cal <= f"{year-1}-12-31")]
        screen_date = prev.iloc[-1]
        rows = []
        for code, s in frames.items():
            d = s[s["date"] <= screen_date]
            if len(d) < MIN_HISTORY:
                continue
            if (screen_date - d["date"].iloc[-1]).days > 10:
                continue
            tail = d.tail(LOOKBACK)
            if len(tail) < LOOKBACK * 0.8:
                continue
            if int((tail["volume"] > 0).sum()) < MIN_TRADED_DAYS:
                continue
            rows.append({
                "ticker": code,
                "name": cands[code]["Name"],
                "market": cands[code]["market"],
                "turnover_eok": round(float(tail["value"].mean()) / 1e8, 1),
                "delisted": cands[code]["status"] == "DELISTED",
                "delisting_date": cands[code].get("DelistingDate") or "",
                "delisting_reason": (cands[code].get("Reason") or "")[:40],
            })
        r = pd.DataFrame(rows)
        picks = []
        for market, n in (("KOSPI", 20), ("KOSDAQ", 10)):
            sub = r[r["market"] == market].sort_values(["turnover_eok", "ticker"], ascending=[False, True]).head(n)
            for rank, row in enumerate(sub.itertuples(), 1):
                picks.append({"rank": rank, "ticker": row.ticker, "name": row.name, "market": row.market,
                              "turnover_eok": row.turnover_eok, "delisted": row.delisted,
                              "delisting_date": row.delisting_date, "delisting_reason": row.delisting_reason})
            print(f"{year} {market}: n={len(sub)} cutoff={sub['turnover_eok'].iloc[-1]:,.1f}억")
        out.append({"year": year, "screen_date": str(screen_date.date()), "candidates": int(len(r)), "picks": picks})
        dels = [p for p in picks if p["delisted"]]
        print(f"  {year}: delisted-in-pool={[p['name'] for p in dels]}")
    (DATA / "universe_pit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written data/universe_pit.json")


if __name__ == "__main__":
    main()
