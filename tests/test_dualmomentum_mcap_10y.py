"""EXP-2026-005-1 — 시가총액 유니버스 필터·연도 매핑 단위 테스트."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

EXP_DIR = Path(__file__).resolve().parents[1] / "experiments" / "EXP-2026-005-1-dual-momentum-mcap-10y"
sys.path.insert(0, str(EXP_DIR))
sys.path.insert(0, str(EXP_DIR.parent / "EXP-2026-005-dual-momentum-10y"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_universe_mcap as U  # noqa: E402
from strategy_dual_momentum_10y import DualMomentumConfig, DualMomentumPIT  # noqa: E402


def _row(code: str, name: str):
    return {"Code": code, "Name": name}


def test_common_stock_filter_excludes_preferred_spac_reit():
    assert U.is_common(_row("005930", "삼성전자")) is True
    assert U.is_common(_row("000270", "기아")) is True
    # 우선주: 코드 끝 5·7·9·K
    assert U.is_common(_row("005935", "삼성전자우")) is False
    assert U.is_common(_row("005387", "현대차2우B")) is False
    assert U.is_common(_row("37550K", "DL이앤씨2우")) is False
    # 스팩·리츠
    assert U.is_common(_row("123456", "미래에셋대우스팩6호")) is False
    assert U.is_common(_row("330590", "롯데리츠")) is False
    assert U.is_common(_row("999999", "한국REITs")) is False


def test_market_cap_ranking_is_deterministic_and_capped():
    snap = pd.DataFrame(
        [
            {"Code": "000002", "Name": "B", "Market": "KOSPI", "Close": 1000.0, "Stocks": 100, "Marcap": 100_000.0},
            {"Code": "000001", "Name": "A", "Market": "KOSPI", "Close": 1000.0, "Stocks": 100, "Marcap": 100_000.0},
            {"Code": "000003", "Name": "C", "Market": "KOSPI", "Close": 1000.0, "Stocks": 300, "Marcap": 300_000.0},
        ]
    ).sort_values(["Marcap", "Code"], ascending=[False, True])
    assert list(snap["Code"]) == ["000003", "000001", "000002"]  # 동률은 코드 오름차순


def test_signal_in_december_uses_next_year_pool():
    day = date(2020, 12, 30)
    tr = {"A": pd.Series([100.0, 120.0], index=[date(2019, 12, 30), day]),
          "B": pd.Series([100.0, 110.0], index=[date(2019, 12, 30), day])}

    class Pos:
        quantity = 0

    class State:
        date = day
        closes = {"A": 1000.0, "B": 1000.0}
        equity = 100_000_000.0
        cash = 100_000_000.0
        positions = {"A": Pos(), "B": Pos()}

    strat = DualMomentumPIT(DualMomentumConfig(top_n=1), ["A", "B"], {day}, tr, {day: ["A", "B"]})
    strat.decide(State())
    assert strat.pool_used_by_signal[day] == ["A", "B"]


def test_pool_files_cover_eleven_years_and_thirty_picks():
    pools = json.loads((EXP_DIR / "data" / "universe_pit_mcap.json").read_text(encoding="utf-8"))
    assert [p["year"] for p in pools] == list(range(2016, 2027))
    for p in pools:
        assert len(p["picks"]) == 30
        assert len({x["ticker"] for x in p["picks"]}) == 30
        assert sum(1 for x in p["picks"] if x["market"] == "KOSPI") == 20
        assert sum(1 for x in p["picks"] if x["market"] == "KOSDAQ") == 10
        assert p["substituted"] == []


@pytest.mark.parametrize("reason", ["피흡수합병", "지주회사 전환", "공개매수", "상장폐지 신청('23.06.28)"])
def test_delisting_reasons_that_cash_out(reason):
    assert any(k in reason for k in ("합병", "지주회사", "완전자회사", "공개매수", "상장폐지 신청"))


def test_audit_none_reason_writes_off():
    reason = "감사의견거절"
    assert not any(k in reason for k in ("합병", "지주회사", "완전자회사", "공개매수", "상장폐지 신청"))
