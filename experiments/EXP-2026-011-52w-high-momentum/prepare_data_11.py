"""EXP-2026-010 52주 신고가 근접도 모멘텀(George & Hwang 2004, 11호) — 데이터 스냅샷 검증·매니페스트 생성.

9호(EXP-2026-009)·8호(EXP-2026-008)·5-1호(EXP-2026-005-1)의 10년 데이터 스냅샷(원주가·폐지 조정계열·기업행위 원장·폐지 원장·
PIT 시총 유니버스, 2016~2026 85종목)을 그대로 복사해 쓴다. 이 스크립트는 복사된 파일의
무결성을 검증하고 `data/manifest.json`(파일별 SHA-256·행수·기간)을 만든다.

사용: python3 experiments/EXP-2026-011-52w-high-momentum/prepare_data_11.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
KST = timezone(timedelta(hours=9))
POOL_YEARS = list(range(2016, 2027))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    pools = json.loads((DATA / "universe_pit_mcap.json").read_text(encoding="utf-8"))
    by_year = {p["year"]: p for p in pools}
    for y in POOL_YEARS:
        assert y in by_year, f"missing pool year {y}"
        p = by_year[y]
        assert len(p["picks"]) == 30, f"{y} picks != 30"
        assert sum(1 for x in p["picks"] if x["market"] == "KOSPI") == 20
        assert sum(1 for x in p["picks"] if x["market"] == "KOSDAQ") == 10
        assert len({x["ticker"] for x in p["picks"]}) == 30
    tickers = sorted({x["ticker"] for y in POOL_YEARS for x in by_year[y]["picks"]})
    assert len(tickers) == 85, f"unexpected union size {len(tickers)}"
    cands = {c["Code"]: c for c in json.loads((DATA / "candidates.json").read_text(encoding="utf-8"))}

    cal = pd.read_csv(DATA / "index5" / "KOSPI.csv", parse_dates=["date"])
    cal_days = set(cal["date"].dt.date)
    assert len(cal) > 3000 and cal["date"].min().date() <= pd.Timestamp("2014-01-10").date()
    assert cal["date"].max().date() >= pd.Timestamp("2026-11-30").date()

    first_pool_year: dict[str, int] = {}
    for p in pools:
        for x in p["picks"]:
            first_pool_year.setdefault(x["ticker"], p["year"])

    files: dict[str, dict] = {}
    total_rows = 0
    missing_rows_total = 0
    zero_volume_days = 0
    warmup_short: list[dict] = []
    for t in tickers:
        path = DATA / "raw5" / f"{t}.csv"
        assert path.exists(), f"missing raw5 for {t}"
        df = pd.read_csv(path, parse_dates=["date"])
        assert not df.empty and list(df.columns[:7]) == ["date", "open", "high", "low", "close", "volume", "value"]
        assert (df["close"] > 0).all(), f"non-positive close in {t}"
        traded = df[df["volume"] > 0]
        assert (traded["open"] > 0).all() and (traded["high"] >= traded["low"]).all(), f"bad OHLC row in {t}"
        # 거래정지 행은 Daum=OHLC 평탄(직전 종가)·volume 0, 폐지종목 조정계열=OHLC 0·close 직전 종가로 표현된다(5-1호와 동일).
        halted = df[df["volume"] <= 0]
        assert ((halted[["open", "high", "low"]].eq(0).all(axis=1)) |
                (halted[["open", "high", "low"]].eq(halted["close"], axis=0).all(axis=1))).all(), \
            f"unexpected zero-volume row in {t}"
        dmin, dmax = df["date"].min().date(), df["date"].max().date()
        # 52주(252거래일) 워밍업: 종목이 처음 풀에 등장하는 해의 첫 신호(전년 12월) 전 이력을 점검한다.
        first_signal_cut = pd.Timestamp(f"{first_pool_year[t] - 1}-12-01")
        n_before = int((df["date"] < first_signal_cut).sum())
        if n_before < 252:
            warmup_short.append({"ticker": t, "name": cands[t]["Name"], "pool_from": first_pool_year[t],
                                  "data_start": str(dmin), "rows_before_first_signal": n_before})
        n_cal = sum(1 for d in cal_days if dmin <= d <= dmax)
        missing_rows_total += max(0, n_cal - len(df))
        zero_volume_days += int((df["volume"] <= 0).sum())
        total_rows += len(df)
        files[f"raw5/{t}.csv"] = {
            "sha256": sha256(path), "rows": int(len(df)), "start": str(dmin), "end": str(dmax),
            "source": str(df["source"].iloc[0]) if "source" in df.columns else "",
        }
    assert missing_rows_total == 0, f"missing rows in calendar: {missing_rows_total}"

    for rel in ("index5/KOSPI.csv", "index5/KOSDAQ.csv"):
        p = DATA / rel
        df = pd.read_csv(p)
        files[rel] = {"sha256": sha256(p), "rows": int(len(df)),
                      "start": str(df["date"].iloc[0]), "end": str(df["date"].iloc[-1]), "source": "naver_index"}

    root_files = {
        "corporate_actions.csv": HERE / "corporate_actions.csv",
        "delistings.csv": HERE / "delistings.csv",
        "data/universe_pit_mcap.json": DATA / "universe_pit_mcap.json",
        "data/candidates.json": DATA / "candidates.json",
        "data/universe_mcap_audit.csv": DATA / "universe_mcap_audit.csv",
    }
    for rel, p in root_files.items():
        files[rel] = {"sha256": sha256(p), "rows": int(sum(1 for _ in p.open(encoding="utf-8", errors="ignore"))),
                      "bytes": int(p.stat().st_size)}
    ca = pd.read_csv(HERE / "corporate_actions.csv", dtype={"ticker": str})
    dl = pd.read_csv(HERE / "delistings.csv", dtype={"ticker": str})
    ca = ca[ca["ticker"].astype(str).isin(tickers)]
    dl = dl[dl["ticker"].astype(str).isin(tickers)]
    share_actions = ca[ca["type"] != "DIVIDEND"]
    delisted = [t for t in tickers if cands[t]["status"] != "LISTED"]

    manifest = {
        "exp_id": "EXP-2026-011-52w-high-momentum",
        "source": {
            "listed": "Daum 금융 API (adjusted=false) — 원주가·원거래대금 (5-1호 스냅샷 재사용)",
            "delisted": "네이버 siseJson (조정계열) — 폐지 6종목(016170·028150·036490·048260·091990·130960), 데이터 게이트 통과분만 (5-1호 스냅샷)",
            "corporate_actions": "Yahoo split/dividend events + 원주가 점프·네이버 평탄 대조 (5-1호 원장)",
            "index": "네이버 siseJson KOSPI·KOSDAQ 가격지수 (5-1호 스냅샷)",
            "universe": "FinanceData marcap 연말 스냅샷 PIT 시가총액 상위 30 (5-1호 universe_pit_mcap.json, 2016~2026 11개 풀)",
            "adjusted": "지표용 252일 최고가(종가·장중 고가)와 현재 종가의 비율은 원주가+분할·감자 원장으로 계산한 가격지수(현금배당 미반영)로 파생",
        },
        "collected_at": datetime.now(KST).isoformat(timespec="seconds"),
        "copied_from": "experiments/EXP-2026-005-1-dual-momentum-mcap-10y/data (2026-12-07 스냅샷)",
        "pool_years": POOL_YEARS,
        "tickers": tickers,
        "n_tickers": len(tickers),
        "delta": {
            "share_actions_all": int(len(share_actions)),
            "dividends_all": int((ca["type"] == "DIVIDEND").sum()),
            "delistings": int(len(dl)),
            "delisted_in_universe": sorted(delisted),
            "rows_total": int(total_rows),
            "zero_volume_rows": int(zero_volume_days),
            "first_signal_warmup_short": warmup_short,
        },
        "files": files,
        "notes": [
            "원본 CSV는 Git에 올리지 않는다(방법론 §2.8). 매니페스트·해시만 커밋한다.",
            "폐지 종목은 네이버 조정계열이라 수량 조정이 필요 없고, 배당 원장·분할 원장이 없다(5-1호 A14와 동일 예외).",
            "11호의 52주 신고가 근접도(종가/252일 최고가)는 분할만 반영한 가격지수(현금배당 미반영)의 종가 일수익률(253개 종가 → 252개 수익률)로 계산하고, 체결·평가는 raw5 원주가(폐지 6종목은 조정계열)로 한다.",
            "2016~2026년 11개 연도 PIT 시총 풀의 합집합 85종목을 보관한다(5-1호와 동일).",
        ],
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"tickers={len(tickers)} files={len(files)} rows={total_rows:,} zero_volume={zero_volume_days} "
          f"delisted_in_universe={delisted}")
    print(f"manifest sha256={sha256(DATA / 'manifest.json')}")


if __name__ == "__main__":
    main()
