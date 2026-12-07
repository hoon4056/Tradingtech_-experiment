"""EXP-2026-004 데이터 스냅샷 매니페스트 생성.

4호는 2호(EXP-2026-002)·3호(EXP-2026-003)와 **같은 원주가 스냅샷**을 그대로 쓴다.
유니버스·기간·데이터 소스를 동일하게 두어야 1~3호와 같은 저울에서 비교된다.
재수집하지 않고, 파일별 SHA-256을 다시 계산해 이 실험의 매니페스트로 봉인한다.

모멘텀 지표(12개월 총수익률)는 원주가 + 기업행위 원장으로 만든 **총수익 지수**로 계산하며,
체결·평가는 원주가로 한다(방법론 §2.2).

사용: python3 experiments/EXP-2026-004-dual-momentum/prepare_data.py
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


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    universe = json.loads((DATA / "universe.json").read_text(encoding="utf-8"))
    files = {}
    rows_total = 0
    first_dates, last_dates = [], []
    for item in universe:
        ticker = item["ticker"]
        path = DATA / "raw" / f"{ticker}.csv"
        df = pd.read_csv(path, parse_dates=["date"])
        rows_total += len(df)
        first_dates.append(df["date"].min())
        last_dates.append(df["date"].max())
        files[f"raw/{ticker}.csv"] = {"sha256": sha256(path), "rows": int(len(df)),
                                      "start": str(df["date"].min().date()),
                                      "end": str(df["date"].max().date())}
    for name in ("index/KOSPI.csv", "index/KOSDAQ.csv"):
        path = DATA / name
        df = pd.read_csv(path, parse_dates=["date"])
        files[name] = {"sha256": sha256(path), "rows": int(len(df)),
                       "start": str(df["date"].min().date()), "end": str(df["date"].max().date())}
    files["universe.json"] = {"sha256": sha256(DATA / "universe.json")}
    files["corporate_actions.csv"] = {"sha256": sha256(HERE / "corporate_actions.csv"),
                                      "rows": int(len(pd.read_csv(HERE / "corporate_actions.csv")))}

    actions = pd.read_csv(HERE / "corporate_actions.csv", dtype=str).fillna("")
    manifest = {
        "exp_id": "EXP-2026-004",
        "source": {
            "raw": "Daum 금융 API (adjusted=false)",
            "crosscheck": "Yahoo Finance chart API(원주가 종가, 분할배율 환산), 네이버 금융 siseJson(수정계열 단차 점검)",
            "index": "네이버 금융 siseJson (KOSPI·KOSDAQ 가격지수)",
            "dividends": "Yahoo Finance dividend events (당시 주당 기준 환산)",
        },
        "provenance": "EXP-2026-002 데이터 스냅샷(2026-12-03 수집)을 3호와 동일하게 승계. 재수집 없음 — 1~3호와 같은 저울.",
        "provenance_manifest_sha256": sha256(
            HERE.parent / "EXP-2026-002-fujimoto-pool" / "data" / "manifest.json"),
        "collected_at": "2026-12-03T16:02:50+09:00",
        "manifest_generated_at": datetime.now(KST).isoformat(timespec="seconds"),
        "tickers": [u["ticker"] for u in universe],
        "n_tickers": len(universe),
        "period": [str(min(first_dates).date()), str(max(last_dates).date())],
        "rows_total": rows_total,
        "files": files,
        "corporate_actions": {
            "rows": int(len(actions)),
            "splits": int((actions["type"].isin(["SPLIT", "BONUS", "REVERSE_SPLIT",
                                                 "CAPITAL_REDUCTION", "MERGER"])).sum()),
            "dividends": int((actions["type"] == "DIVIDEND").sum()),
        },
        "notes": [
            "원본 CSV는 Git에 올리지 않는다(방법론 §2.8). 매니페스트·해시만 커밋한다.",
            "상장폐지 종목 데이터는 확보하지 못했다(Daum 403) — survivorship_bias=partial(unresolved).",
            "모멘텀 지표용 총수익 지수는 원주가 종가 + 분할·배당 원장으로 만든다(체결에는 쓰지 않는다).",
        ],
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(f"manifest written: {len(files)} files, {rows_total} rows, "
          f"{min(first_dates).date()}~{max(last_dates).date()}")
    print("manifest sha256:", sha256(DATA / "manifest.json"))


if __name__ == "__main__":
    main()
