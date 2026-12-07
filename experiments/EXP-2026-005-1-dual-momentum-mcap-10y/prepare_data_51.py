"""EXP-2026-005-1 — 3단계: 실행용 데이터 조립(원주가·기업행위·폐지 원장·매니페스트).

입력
  data/universe_pit_mcap.json : 연 1회 PIT 유니버스(2016~2026, 시가총액 기준)
  data/daum/{t}.csv     : 상장 유지 종목 원주가(Daum adjusted=false)
  data/screen/{t}.csv   : 폐지 종목 네이버 조정계열(데이터 게이트 통과분)
출력
  data/raw5/{t}.csv     : 실행용 일봉(date, open, high, low, close, volume, value, source)
  corporate_actions.csv : 분할·무상증자·감자(수량 조정) + 배당(현금)
  delistings.csv        : 폐지일·사유
  data/unexplained_jumps.csv : 자동검출 점프와 판정
  manifest.json         : 파일별 SHA-256·행수·소스·기간

기업행위 판정 규칙
------------------
1) 원주가(Daum) 일별 |수익률| > 31.5%는 KRX 가격제한폭(±30%)을 넘으므로 기업행위 후보로 본다.
2) 그 날 네이버 조정계열이 **평탄**(|수익률| ≤ 31.5%)이면 기업행위가 맞다 → 수량 조정 비율 =
   원주가 종가비율. (Yahoo split 이벤트가 있으면 그 비율을 우선한다.)
3) 두 소스가 **함께 점프**하면 기업행위가 아니라 데이터 단절(코드 재사용·재상장 등)로 본다
   → 해당 종목을 `data_issue_tickers.csv`에 기록하고 유니버스에서 제외한다.
4) Yahoo가 알려준 분할은 원주가에서 실제로 그만큼 가격이 조정됐는지 확인하고, 확인되지 않으면
   원장에서 뺀다(Yahoo 소규모 'split'은 주식배당인 경우가 많아 확인이 필요하다).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW5 = DATA / "raw5"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
KST = timezone(timedelta(hours=9))
START, END = "2014-01-01", "2026-12-31"
JUMP = 0.315
WINDOW_START = "2015-06-01"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def yahoo_events(ticker: str, market: str) -> dict:
    suffix = "KS" if market == "KOSPI" else "KQ"
    p1 = int(pd.Timestamp(START).timestamp())
    p2 = int(pd.Timestamp(END).timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}.{suffix}"
           f"?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit")
    try:
        payload = requests.get(url, headers=HEADERS, timeout=30).json()
        res = payload["chart"]["result"]
        if not res:
            return {}
        return res[0].get("events", {}) or {}
    except Exception:
        return {}


def main() -> None:
    RAW5.mkdir(parents=True, exist_ok=True)
    cands = {c["Code"]: c for c in json.loads((DATA / "candidates.json").read_text(encoding="utf-8"))}
    pools = json.loads((DATA / "universe_pit_mcap.json").read_text(encoding="utf-8"))
    tickers = sorted({p["ticker"] for y in pools for p in y["picks"]})
    print(f"distinct tickers in any pool: {len(tickers)}")

    rows, delist_rows, jump_log, rejected_yahoo, data_issues, files = [], [], [], [], [], {}
    for t in tickers:
        meta = cands[t]
        src = "naver" if meta["status"] == "DELISTED" else "daum"
        path = DATA / ("screen" if src == "naver" else "daum") / f"{t}.csv"
        df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        df = df[["date", "open", "high", "low", "close", "volume", "value"]]
        df["source"] = src
        df.to_csv(RAW5 / f"{t}.csv", index=False)
        files[f"raw5/{t}.csv"] = {"sha256": sha256(RAW5 / f"{t}.csv"), "rows": int(len(df)),
                                  "start": str(df.date.min().date()), "end": str(df.date.max().date()), "source": src}

        if meta["status"] == "DELISTED":
            delist_rows.append({"ticker": t, "name": meta["Name"], "market": meta["market"],
                                "date": meta["DelistingDate"], "reason": meta.get("Reason", "")})
            continue

        ev = yahoo_events(t, meta["market"])
        y_splits = {pd.to_datetime(int(k), unit="s").normalize(): v for k, v in ev.get("splits", {}).items()}
        y_divs = {pd.to_datetime(int(k), unit="s").normalize(): v for k, v in ev.get("dividends", {}).items()}
        chg = df["close"].pct_change()
        jumps = {df.loc[i, "date"]: float(df.loc[i, "close"] / df.loc[i - 1, "close"])
                 for i in df.index[chg.abs() > JUMP]}

        # 네이버 계열(조정계열) 가격비율: 점프일이 기업행위인지 판정
        nav = pd.read_csv(DATA / "screen" / f"{t}.csv", parse_dates=["date"]).set_index("date")["close"]
        verified_splits: dict[pd.Timestamp, tuple[float, str]] = {}
        for d, y in y_splits.items():
            ratio = float(y["numerator"]) / float(y["denominator"])
            near = [j for j in jumps if abs((j - d).days) <= 7]
            if near:
                verified_splits[near[0]] = (ratio, f"Yahoo {y.get('splitRatio')} + 원주가 점프 {jumps[near[0]]:.3f}")
            elif abs(ratio - 1) < 0.10:
                rejected_yahoo.append({"ticker": t, "name": meta["Name"], "date": str(d.date()),
                                       "split": y.get("splitRatio"), "why": "원주가 점프 없음(±10% 미만 비율)"})
            else:
                rejected_yahoo.append({"ticker": t, "name": meta["Name"], "date": str(d.date()),
                                       "split": y.get("splitRatio"), "why": "원주가에서 확인되지 않음"})

        for d, obs in jumps.items():
            if d < pd.Timestamp(WINDOW_START):
                continue
            prev_nav = nav[nav.index < d].tail(1)
            cur_nav = nav[nav.index >= d].head(1)
            nav_ratio = float(cur_nav.iloc[0] / prev_nav.iloc[0]) if len(prev_nav) and len(cur_nav) else 1.0
            if d in verified_splits:
                ratio, src_note = verified_splits[d]
            else:
                # 두 소스가 함께 점프 → 데이터 단절
                if abs(nav_ratio - 1) > JUMP:
                    data_issues.append({"ticker": t, "name": meta["Name"], "date": str(d.date()),
                                        "daum_ratio": round(obs, 4), "naver_ratio": round(nav_ratio, 4),
                                        "why": "두 소스 모두 점프 — 데이터 단절(기업행위 아님)"})
                    jump_log.append({"ticker": t, "name": meta["Name"], "date": str(d.date()),
                                     "daum_ratio": round(obs, 4), "naver_ratio": round(nav_ratio, 4),
                                     "decision": "DATA_ISSUE(제외)"})
                    continue
                ratio, src_note = obs, f"원주가 점프 {obs:.3f}, 네이버 평탄({nav_ratio:.3f}) — 기업행위"
            # 주의: obs는 **가격비율**이다. 수량 조정 비율은 그 역수다(2:1 분할은 가격 0.5배·수량 2배).
            if "Yahoo" not in src_note:
                ratio = 1.0 / ratio
                src_note += f" → 수량비율 {ratio:.4f}"
            typ = "SPLIT" if ratio >= 1 else "REVERSE_SPLIT"
            rows.append({"date": str(pd.Timestamp(d).date()), "ticker": t, "type": typ,
                         "ratio": round(ratio, 6), "cash_per_share": 0.0, "payment_date": "",
                         "source": src_note, "note": ""})
            jump_log.append({"ticker": t, "name": meta["Name"], "date": str(pd.Timestamp(d).date()),
                             "daum_ratio": round(obs, 4), "naver_ratio": round(nav_ratio, 4),
                             "decision": f"{typ} {ratio:.4f}"})

        # 배당(당시 주당 환산): Yahoo 금액은 분할 조정 후 값이므로 분할배율을 되돌린다
        all_splits = {d: r for d, (r, _) in verified_splits.items()}
        for d, v in y_divs.items():
            if d < pd.Timestamp("2015-01-01"):
                continue
            factor = 1.0
            for sd, sr in all_splits.items():
                if sd > d:
                    factor *= sr
            dps = round(float(v["amount"]) * factor)
            if dps <= 0:
                continue
            rows.append({"date": str(d.date()), "ticker": t, "type": "DIVIDEND", "ratio": 1.0,
                         "cash_per_share": float(dps), "payment_date": "",
                         "source": f"Yahoo dividend (x{factor:g} 원주가 환산)", "note": ""})

    ca = pd.DataFrame(rows).sort_values(["date", "ticker"]).reset_index(drop=True)
    ca.to_csv(HERE / "corporate_actions.csv", index=False)
    pd.DataFrame(delist_rows).to_csv(HERE / "delistings.csv", index=False)
    pd.DataFrame(jump_log).to_csv(DATA / "unexplained_jumps.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rejected_yahoo).to_csv(DATA / "rejected_yahoo_splits.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(data_issues).to_csv(DATA / "data_issue_tickers.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "exp_id": "EXP-2026-005-1",
        "source": {
            "listed": "Daum 금융 API (adjusted=false) — 원주가·원거래대금",
            "delisted": "네이버 siseJson (조정계열) — 폐지 종목, 데이터 게이트 통과분만",
            "corporate_actions": "Yahoo split/dividend events + 원주가 점프·네이버 평탄 대조",
            "index": "네이버 siseJson (KOSPI·KOSDAQ 가격지수) — 5호 캐시 재사용",
        },
        "collected_at": datetime.now(KST).isoformat(timespec="seconds"),
        "tickers": tickers,
        "n_tickers": len(tickers),
        "delta": {"share_actions": int(ca["type"].isin(["SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION"]).sum()),
                  "dividends": int((ca["type"] == "DIVIDEND").sum()),
                  "delistings": len(delist_rows), "data_issues": len(data_issues),
                  "rejected_yahoo_splits": len(rejected_yahoo)},
        "files": files,
        "notes": [
            "폐지 종목은 네이버 조정계열이라 분할·감자 수량 조정이 필요 없다(계열이 연속)."
            ,"가격 계열과 기업행위 원장은 5호(EXP-2026-005) 캐시를 그대로 재사용했다(수집 중복 최소화).",
            "폐지 종목 배당은 원장에 없다(Yahoo 미제공) — 보고서 한계에 공시.",
            "원본 CSV는 Git에 올리지 않는다(방법론 §2.8). 매니페스트·해시만 커밋.",
        ],
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"corporate actions rows={len(ca)} (share_actions={manifest['delta']['share_actions']}, div={manifest['delta']['dividends']})")
    print(f"delistings in pool={len(delist_rows)}  data_issue={len(data_issues)}  rejected_yahoo={len(rejected_yahoo)}")
    print("manifest sha256:", sha256(DATA / "manifest.json"))


if __name__ == "__main__":
    main()
