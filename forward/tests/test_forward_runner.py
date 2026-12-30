#!/usr/bin/env python3
"""5-1호 포워드 테스트 단위·통합 테스트.

네트워크를 쓰지 않는다 — 합성 가격·지수로 데이터 폴더를 만들고, 실행기 모듈의 경로 전역을
임시 폴더로 바꿔 실제 코드 경로(체결·비용·신호·장부·봉인)를 그대로 돌린다.

    python3 -m pytest forward/tests -q
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "forward"))
sys.path.insert(0, str(ROOT / "experiments" / "EXP-2026-005-1-dual-momentum-mcap-10y"))

import forward_runner as fr  # noqa: E402
import otstamp  # noqa: E402
from engine.execution import Order, Position  # noqa: E402
from strategy_dual_momentum_10y import moment_12m, total_return_index  # noqa: E402

TICKERS = ["000010", "000020", "000030", "000040", "000050", "000060"]
NAMES = {t: f"종목{t[-2:]}" for t in TICKERS}
END = date(2026, 12, 30)


def business_days(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5 and d.isoformat() not in fr.KRX_CLOSED:
            out.append(d)
        d += timedelta(days=1)
    return out


def make_lab(tmp_path: Path, monkeypatch, seed_prices: dict | None = None):
    """합성 데이터 폴더 + 경로 전역 패치."""
    prices = tmp_path / "prices"
    index = tmp_path / "index"
    prices.mkdir(parents=True)
    index.mkdir(parents=True)
    days = business_days(date(2025, 1, 2), END)
    for i, t in enumerate(TICKERS):
        base = 10_000 + i * 1_000
        # 완만한 우상향 + 종목별 기울기(모멘텀 순위가 결정적으로 나오게)
        closes = [base * (1 + 0.0004 * (i + 1) * n) for n in range(len(days))]
        if seed_prices and t in seed_prices:
            closes = [closes[0] * v for v in seed_prices[t]]
        rows = []
        for d, c in zip(days, closes):
            o = c * 0.998
            rows.append({"date": d, "open": round(o, 0), "high": round(c * 1.01, 0),
                         "low": round(o * 0.99, 0), "close": round(c, 0), "volume": 1_000_000,
                         "value": round(c, 0) * 1_000_000})
        pd.DataFrame(rows).to_csv(prices / f"{t}.csv", index=False)
    for sym, base in (("KOSPI", 3000.0), ("KOSDAQ", 900.0)):
        rows = [{"date": d, "open": base, "high": base * 1.01, "low": base * 0.99,
                 "close": base * (1 + 0.0002 * n)} for n, d in enumerate(days)]
        pd.DataFrame(rows).to_csv(index / f"{sym}.csv", index=False)

    universe = tmp_path / "universe_backtest.json"
    universe.write_text(json.dumps([
        {"year": 2026, "screen_date": "2025-12-30", "candidates": len(TICKERS),
         "picks": [{"rank": i + 1, "ticker": t, "name": NAMES[t], "market": "KOSPI",
                    "marcap_eok": 1000 - i, "close": 10000, "stocks": 100}
                   for i, t in enumerate(TICKERS)], "substituted": []},
    ], ensure_ascii=False), encoding="utf-8")
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps(
        [{"Code": t, "Name": NAMES[t], "market": "KOSPI", "status": "LISTED"} for t in TICKERS],
        ensure_ascii=False), encoding="utf-8")
    actions = tmp_path / "corporate_actions.csv"
    actions.write_text("date,ticker,type,ratio,cash_per_share,payment_date,source,note\n",
                       encoding="utf-8")

    exp_dir = tmp_path / "EXP-2026-005-1"
    (exp_dir / "data").mkdir(parents=True)
    patches = {
        "PRICES": prices, "INDICES": index, "BACKTEST_UNIVERSE": universe,
        "BACKTEST_CANDIDATES": candidates, "BACKTEST_ACTIONS": actions,
        "LIVE_ACTIONS": tmp_path / "ca_live.csv", "UNIVERSE_LOCAL": tmp_path / "universe_forward.json",
        "MARCAP_DIR": tmp_path / "marcap", "EXP_DIR": exp_dir, "OTS_DIR": exp_dir / "ots",
        "REPORT_DIR": exp_dir / "report", "STATE_PATH": exp_dir / "state.json",
        "CONFIG_PATH": exp_dir / "config.json", "DAILY_CSV": exp_dir / "daily_equity.csv",
        "TRADE_CSV": exp_dir / "trade_log.csv", "MISSED_CSV": exp_dir / "missed_orders.csv",
        "PENDING_JSON": exp_dir / "pending_orders.json", "HOLDINGS_CSV": exp_dir / "holdings.csv",
        "SIGNAL_CSV": exp_dir / "signal_log.csv", "FLAGS_CSV": exp_dir / "data_flags.csv",
        "RUNLOG_JSONL": exp_dir / "run_log.jsonl", "OTS_MANIFEST": exp_dir / "ots" / "manifest.json",
        "MANIFEST_JSON": exp_dir / "manifest.json",
    }
    for k, v in patches.items():
        monkeypatch.setattr(fr, k, v)
    return patches


def args(**kw) -> argparse.Namespace:
    base = dict(date=None, no_fetch=True, no_events=True, no_seal=True, no_commit=True,
                no_push=True, dry_run=False, init=False, force=False)
    base.update(kw)
    return argparse.Namespace(**base)


def boot(tmp_path, monkeypatch, start=date(2026, 11, 30), **kw):
    make_lab(tmp_path, monkeypatch)
    fr.cmd_init(args(date=str(start), **kw))
    return fr.read_json(fr.STATE_PATH)


# ------------------------------------------------------------------ 신호 규칙
def test_month_end_signal_detection():
    assert fr.is_month_end_signal(date(2026, 11, 30))          # 월요일, 그 달 마지막 거래일
    assert not fr.is_month_end_signal(date(2026, 11, 27))      # 11-30 이 남아 있다
    assert fr.is_month_end_signal(date(2026, 12, 30))          # 12-31 은 연말 휴장
    assert not fr.is_month_end_signal(date(2026, 12, 29))
    assert not fr.is_month_end_signal(date(2026, 12, 26))      # 토요일
    assert fr.is_month_end_signal(date(2027, 1, 29))           # 1/30·31 은 주말


def test_pool_for_signal_uses_fill_year():
    pools = {2026: ["A"], 2027: ["B"]}
    assert fr.pool_for_signal(date(2026, 11, 30), pools) == ["A"]   # 12-01 체결 → 2026 풀
    assert fr.pool_for_signal(date(2026, 12, 30), pools) == ["B"]   # 2027-01-04 체결 → 2027 풀


def test_momentum_has_no_lookahead():
    idx = [date(2025, 1, 2) + timedelta(days=i) for i in range(0, 700)]
    closes = pd.Series([100.0 + i for i in range(len(idx))], index=idx)
    tr = total_return_index(closes, {}, {})
    a = moment_12m(tr, date(2026, 1, 2))
    # 같은 날 이후 가격을 크게 바꿔도 그 날 점수는 변하지 않는다(시계열 자체가 미래를 담아도)
    closes2 = closes.copy()
    closes2.loc[idx[400:]] *= 100
    tr2 = total_return_index(closes2, {}, {})
    assert moment_12m(tr2, date(2026, 1, 2)) == pytest.approx(a)


# --------------------------------------------------------------- 체결·비용
def test_buy_fill_uses_open_and_charges_costs(tmp_path, monkeypatch):
    make_lab(tmp_path, monkeypatch)
    market = fr.Market(TICKERS, fr.load_candidates())
    day = date(2026, 11, 30)
    bars = market.bars(day)
    book = fr.new_book()
    poss = fr.positions_of(book, TICKERS)
    per = 20_000_000.0
    book["pending"] = [{"ticker": TICKERS[0], "side": "BUY", "quantity": 10 ** 9,
                        "order_type": "MOO", "reason": "ENTRY_MOMENTUM", "signal_date": "2026-11-27",
                        "validity": "DAY", "budget": per, "qty_pct": None, "min_lot_value": per}]
    fills, missed = fr.fill_book(book, "STRATEGY", day, bars, market,
                                 market.liquidity_caps(day), poss)
    assert not missed and len(fills) == 1
    f = fills[0]
    assert f["side"] == "BUY" and f["quantity"] > 0
    assert f["fill_price"] > bars[TICKERS[0]].open          # 슬리피지 0.05% 불리한 방향
    assert f["tax"] == 0
    assert book["cash"] == pytest.approx(fr.SEED - f["gross_amount"] - f["commission"])
    assert f["gross_amount"] == f["fill_price"] * f["quantity"]
    assert book["entry_done_for"][TICKERS[0]] == "2026-11-27"


def test_sell_charges_tax_and_realizes_pnl(tmp_path, monkeypatch):
    make_lab(tmp_path, monkeypatch)
    market = fr.Market(TICKERS, fr.load_candidates())
    day = date(2026, 11, 30)
    bars = market.bars(day)
    book = fr.new_book()
    book["cash"] = 50_000_000.0
    book["positions"] = {TICKERS[0]: {"quantity": 100, "average_price": 10_000.0}}
    book["lots"] = {TICKERS[0]: [[100, 10_000.0, "2026-10-30"]]}
    poss = fr.positions_of(book, TICKERS)
    book["pending"] = [{"ticker": TICKERS[0], "side": "SELL", "quantity": 10 ** 9,
                        "order_type": "MOO", "reason": "EXIT_ROTATION", "signal_date": "2026-11-27",
                        "validity": "DAY", "budget": None, "qty_pct": 1.0, "min_lot_value": None}]
    fills, _ = fr.fill_book(book, "STRATEGY", day, bars, market, market.liquidity_caps(day), poss)
    f = fills[0]
    assert f["quantity"] == 100 and poss[TICKERS[0]].quantity == 0
    assert f["tax"] > 0                                      # 2026년 KOSPI 0.20%
    assert book["cash"] == pytest.approx(50_000_000.0 + f["gross_amount"] - f["commission"] - f["tax"])
    assert f["realized_pnl"] == pytest.approx(f["gross_amount"] - f["commission"] - f["tax"] - 1_000_000,
                                              abs=1.0)


def test_suspended_ticker_order_expires_without_fill(tmp_path, monkeypatch):
    make_lab(tmp_path, monkeypatch)
    market = fr.Market(TICKERS, fr.load_candidates())
    day = date(2026, 11, 30)
    bars = market.bars(day)
    bars[TICKERS[1]] = fr.Bar(day, 10, 10, 10, 10, 0.0, prev_close=10, suspended=True)
    book = fr.new_book()
    poss = fr.positions_of(book, TICKERS)
    book["pending"] = [{"ticker": TICKERS[1], "side": "BUY", "quantity": 10 ** 9,
                        "order_type": "MOO", "reason": "ENTRY_MOMENTUM", "signal_date": "2026-11-27",
                        "validity": "DAY", "budget": 1e7, "qty_pct": None, "min_lot_value": 1e7}]
    fills, missed = fr.fill_book(book, "STRATEGY", day, bars, market, {}, poss)
    assert fills == [] and missed[0]["reason"] == "SUSPENDED"
    assert book["pending"] == []


# ------------------------------------------------------- 리밸런싱·장부 일관성
def test_init_writes_day0_and_no_orders_on_non_signal(tmp_path, monkeypatch):
    boot(tmp_path, monkeypatch, start=date(2026, 12, 8))
    daily = fr.read_csv(fr.DAILY_CSV, fr.DAILY_COLS)
    assert len(daily) == 1
    row = daily.iloc[0]
    assert row["date"] == "2026-12-08"
    assert float(row["equity"]) == fr.SEED
    assert float(row["nav_index"]) == 1000.0
    assert float(row["cash_weight"]) == 1.0
    assert float(row["bh_equity"]) == fr.SEED
    pending = fr.read_json(fr.PENDING_JSON)
    assert pending["orders"] == []
    state = fr.read_json(fr.STATE_PATH)
    assert state["last_signal_date"] is None


def test_signal_day_creates_next_open_orders_and_next_day_fills(tmp_path, monkeypatch):
    state = boot(tmp_path, monkeypatch, start=date(2026, 11, 2))
    market, _, _ = fr.load_runtime(date(2026, 11, 30), state, fetch=False, do_events=False)
    pools = fr.load_pools()
    res = fr.process([date(2026, 11, 30)], state, market, pools, dry=False)
    assert res["signals"], "11-30 은 월말 신호일이어야 한다"
    target = res["signals"][0]["target"]
    assert len(target) == fr.TOP_N
    orders = state["books"]["STRATEGY"]["pending"]
    assert {o["ticker"] for o in orders} == set(target)
    per = [o["budget"] for o in orders]
    assert all(p > 0 for p in per)
    assert max(per) <= fr.SEED / fr.TOP_N + 1

    res2 = fr.process([date(2026, 12, 1)], state, market, pools, dry=False)
    buys = [f for f in res2["fills"] if f["book"] == "STRATEGY" and f["side"] == "BUY"]
    assert len(buys) == fr.TOP_N
    assert all(f["signal_date"] == "2026-11-30" for f in buys)
    equity = res2["rows"][0]["equity"]
    cash = state["books"]["STRATEGY"]["cash"]
    mv = sum(int(p["quantity"]) * float(p["close"]) for p in res2["holdings"]
             if p["book"] == "STRATEGY")
    assert equity == pytest.approx(cash + mv, abs=1.0)
    assert cash >= 0


def test_absolute_filter_keeps_cash_when_momentum_negative(tmp_path, monkeypatch):
    # 2종목은 급락 → 절대 모멘텀(>0%) 미달 슬롯은 현금 (다른 종목으로 몰아주지 않는다, A6)
    falling = [1.0] * 400 + [1.0 - 0.002 * i for i in range(1, 200)]
    make_lab(tmp_path, monkeypatch, seed_prices={TICKERS[-1]: falling, TICKERS[-2]: falling})
    fr.cmd_init(args(date="2026-11-02"))
    state = fr.read_json(fr.STATE_PATH)
    market, _, _ = fr.load_runtime(date(2026, 11, 30), state, fetch=False, do_events=False)
    res = fr.process([date(2026, 11, 30)], state, market, fr.load_pools(), dry=False)
    target = res["signals"][0]["target"]
    assert TICKERS[-1] not in target and TICKERS[-2] not in target
    assert len(target) == len(TICKERS) - 2      # 남은 4종목 < top_n → 4칸만 채우고 나머지는 현금


def test_rerun_same_day_is_idempotent(tmp_path, monkeypatch):
    boot(tmp_path, monkeypatch, start=date(2026, 11, 30))
    before = len(fr.read_csv(fr.DAILY_CSV, fr.DAILY_COLS))
    fr.cmd_run(args(date="2026-11-30"))
    after = fr.read_csv(fr.DAILY_CSV, fr.DAILY_COLS)
    assert len(after) == before
    assert fr.read_json(fr.STATE_PATH)["last_processed_date"] == "2026-11-30"


def test_catch_up_after_missed_days(tmp_path, monkeypatch):
    boot(tmp_path, monkeypatch, start=date(2026, 11, 27))
    fr.cmd_run(args(date="2026-12-02"))
    daily = fr.read_csv(fr.DAILY_CSV, fr.DAILY_COLS)
    dates = list(daily["date"])
    assert dates[:3] == ["2026-11-27", "2026-11-30", "2026-12-01"]
    assert "2026-12-02" in dates
    assert fr.read_json(fr.STATE_PATH)["last_processed_date"] == "2026-12-02"


def test_holiday_run_is_silent(tmp_path, monkeypatch, capsys):
    boot(tmp_path, monkeypatch, start=date(2026, 12, 8))
    fr.cmd_run(args(date="2026-12-24"))          # 여기까지 정상 기록
    capsys.readouterr()
    fr.cmd_run(args(date="2026-12-25"))          # 성탄절 — 지수 달력에 없는 날
    out = capsys.readouterr().out
    assert "[silent]" in out
    assert len(fr.read_csv(fr.DAILY_CSV, fr.DAILY_COLS)) == 13   # 12-08~12-24 영업일


def test_dividend_schedules_net_cash_after_tax(tmp_path, monkeypatch):
    make_lab(tmp_path, monkeypatch)
    market = fr.Market(TICKERS, fr.load_candidates())
    from engine.corporate_actions import CorporateAction
    market.actions = [CorporateAction(date=date(2026, 11, 30), ticker=TICKERS[0], type="DIVIDEND",
                                      cash_per_share=1000.0, source="test")]
    book = fr.new_book()
    book["positions"] = {TICKERS[0]: {"quantity": 100, "average_price": 10_000.0}}
    poss = fr.positions_of(book, TICKERS)
    events = fr.apply_actions(book, date(2026, 11, 30), market.bars(date(2026, 11, 30)), market,
                              poss, [])
    assert any(e["type"] == "DIVIDEND_SCHEDULED" for e in events)
    d = book["dividends"][0]
    assert d["gross"] == 100_000 and d["tax"] == 15_400 and d["net"] == 84_600
    assert d["payment_date"] > "2026-11-30"
    cash0 = book["cash"]
    paid = fr.pay_dividends(book, date.fromisoformat(d["payment_date"]), [])
    assert paid and book["cash"] == pytest.approx(cash0 + 84_600)


def test_split_adjusts_quantity_and_average(tmp_path, monkeypatch):
    make_lab(tmp_path, monkeypatch)
    market = fr.Market(TICKERS, fr.load_candidates())
    from engine.corporate_actions import CorporateAction
    day = date(2026, 11, 30)
    market.actions = [CorporateAction(date=day, ticker=TICKERS[0], type="SPLIT", ratio=2.0)]
    book = fr.new_book()
    book["positions"] = {TICKERS[0]: {"quantity": 10, "average_price": 20_000.0}}
    poss = fr.positions_of(book, TICKERS)
    fr.apply_actions(book, day, market.bars(day), market, poss, [])
    assert poss[TICKERS[0]].quantity == 20
    assert poss[TICKERS[0]].average_price == pytest.approx(10_000.0)


def test_signal_log_records_daily_ranking(tmp_path, monkeypatch):
    boot(tmp_path, monkeypatch, start=date(2026, 11, 30))
    fr.cmd_run(args(date="2026-12-01"))
    log = fr.read_csv(fr.SIGNAL_CSV, fr.SIGNAL_COLS)
    day_rows = log[log["date"] == "2026-12-01"]
    assert len(day_rows) == len(TICKERS)
    assert day_rows["rank"].astype(int).min() == 1
    assert (day_rows["is_rebalance_signal"] == "").all()


def test_daily_equity_schema_matches_methodology(tmp_path, monkeypatch):
    boot(tmp_path, monkeypatch, start=date(2026, 11, 30))
    df = pd.read_csv(fr.DAILY_CSV)
    for col in ["date", "exp_id", "cash", "market_value", "equity", "nav_index",
                "bench_index_nav", "bh_equity", "position_qty", "close_price", "cash_weight"]:
        assert col in df.columns
    assert df["exp_id"].unique().tolist() == [fr.EXP]


# ------------------------------------------------------------------- 봉인
def test_seal_writes_manifest_and_verifies(tmp_path, monkeypatch):
    make_lab(tmp_path, monkeypatch)
    fr.DAILY_CSV.write_text("date,equity\n2026-12-08,100000000\n", encoding="utf-8")
    fr.TRADE_CSV.write_text(",".join(fr.TRADE_COLS) + "\n", encoding="utf-8")

    def fake_stamp(path, out=None, **kw):
        out = out or path.with_suffix(path.suffix + ".ots")
        import hashlib
        digest = hashlib.sha256(path.read_bytes()).digest()
        root = otstamp.Node(digest)
        root.attestations.add((otstamp.ATT_PENDING, otstamp._write_varbytes(b"https://calendar.test")))
        otstamp.write_ots(out, digest, root)
        return {"calendars": {"test": "submitted"}}

    monkeypatch.setattr(fr.otstamp, "stamp_file", fake_stamp)
    fr.MANIFEST_JSON.write_text(json.dumps({"as_of": "2026-12-08"}), encoding="utf-8")
    res = fr.seal_day(date(2026, 12, 8))
    assert len(res["sealed"]) == 3
    man = fr.read_json(fr.OTS_MANIFEST)
    assert len(man["items"]) == 3
    for item in man["items"]:
        ots = fr.EXP_DIR / item["ots"]
        assert ots.exists()
        verified = otstamp.verify_file(fr.EXP_DIR / item["file"], ots)
        assert verified["ok"] and verified["digest_match"]
    # 같은 내용을 다시 봉인하면 건너뛴다(제출 시각을 덮어쓰지 않는다)
    again = fr.seal_day(date(2026, 12, 8))
    assert again["sealed"] == [] and len(again["skipped"]) == 3


def test_verify_detects_tampering(tmp_path, monkeypatch):
    make_lab(tmp_path, monkeypatch)
    target = tmp_path / "a.csv"
    target.write_text("original", encoding="utf-8")
    out = tmp_path / "a.csv.ots"
    digest = __import__("hashlib").sha256(target.read_bytes()).digest()
    root = otstamp.Node(digest)
    root.attestations.add((otstamp.ATT_PENDING, otstamp._write_varbytes(b"https://c.test")))
    otstamp.write_ots(out, digest, root)
    target.write_text("tampered", encoding="utf-8")
    res = otstamp.verify_file(target, out)
    assert not res["ok"] and not res["digest_match"]


# --------------------------------------------------------------- 유니버스 재선정
def test_pool_selection_rules():
    import build_pool as bp
    rows = []
    day = pd.Timestamp("2026-12-30")
    prev_day = pd.Timestamp("2025-12-29")
    prev = pd.DataFrame({"Date": [prev_day] * 40, "Code": [f"{i:06d}" for i in range(40)]})
    specs = [
        ("000001", "가나전자", 5_000_000, "KOSPI"),
        ("000005", "가나전자우", 900_000, "KOSPI"),      # 우선주 제외
        ("000002", "스팩제일호", 800_000, "KOSPI"),      # 스팩 제외
        ("000003", "한빛리츠", 700_000, "KOSPI"),        # 리츠 제외
        ("000004", "다라화학", 600_000, "KOSPI"),
        ("000006", "마바바이오", 10_000_000, "KOSDAQ"),
        ("000007", "신규상장", 9_000_000, "KOSDAQ"),     # 전년 창에 없음 → 상장 12개월 미만
    ]
    for i, (code, name, marcap, market) in enumerate(specs):
        rows.append({"Date": day, "Code": code, "Name": name, "Close": 10_000,
                     "Stocks": 100, "Marcap": marcap, "Market": market})
    for i in range(8, 40):
        rows.append({"Date": day, "Code": f"{i:06d}", "Name": f"종목{i}", "Close": 10_000,
                     "Stocks": 100, "Marcap": 100_000, "Market": "KOSPI"})
    snap = pd.DataFrame(rows)
    usable = {r["Code"] for r in rows}
    picks, subs, summary = bp.select_pool(snap, 2027, prev, usable)
    codes = [p["ticker"] for p in picks]
    assert "000005" not in codes and "000002" not in codes and "000003" not in codes
    assert "000007" not in codes
    assert codes[0] == "000001"                     # 시가총액 1위
    assert picks[0]["market"] == "KOSPI" and picks[-1]["market"] == "KOSDAQ"
    assert summary["picked"] == len(picks)


def test_pool_selection_substitutes_missing_price_data():
    import build_pool as bp
    day = pd.Timestamp("2026-12-30")
    rows = []
    for i in range(1, 6):
        rows.append({"Date": day, "Code": f"{i:06d}", "Name": f"종목{i}", "Close": 10_000,
                     "Stocks": 100, "Marcap": 100_000 - i * 100, "Market": "KOSPI"})
    prev = pd.DataFrame({"Date": [pd.Timestamp("2025-12-29")] * 5,
                         "Code": [f"{i:06d}" for i in range(1, 6)]})
    picks, subs, _ = bp.select_pool(pd.DataFrame(rows), 2027, prev, {"000002", "000003", "000004", "000005"})
    assert [p["ticker"] for p in picks] == ["000002", "000003", "000004"]
    assert subs[0]["ticker"] == "000001"


def test_ensure_pool_is_noop_when_pool_exists(tmp_path, monkeypatch):
    make_lab(tmp_path, monkeypatch)
    market = fr.Market(TICKERS, fr.load_candidates())
    pools = fr.load_pools()
    flags: list[dict] = []
    assert fr.ensure_pool(date(2026, 11, 30), pools, market, flags) == pools
    assert flags == []


def test_ensure_pool_failure_is_flagged_and_skips_signal(tmp_path, monkeypatch):
    make_lab(tmp_path, monkeypatch)
    market = fr.Market(TICKERS, fr.load_candidates())
    import build_pool as bp

    def boom(*a, **k):
        raise RuntimeError("marcap 없음")

    monkeypatch.setattr(bp, "build_reference_pool", boom)
    flags: list[dict] = []
    pools = fr.load_pools()
    out = fr.ensure_pool(date(2026, 12, 30), pools, market, flags)   # 2027 풀 없음 → 재선정 시도
    assert out == pools                       # 실패하면 기존 풀 그대로
    assert flags[0]["kind"] == "POOL_BUILD_FAILED"


def test_ensure_pool_build_adds_tickers_to_market(tmp_path, monkeypatch):
    make_lab(tmp_path, monkeypatch)
    market = fr.Market(TICKERS, fr.load_candidates())
    import build_pool as bp
    new_pool = {"year": 2027, "screen_date": "2026-12-30", "candidates": 6, "picked": 1,
                "picks": [{"rank": 1, "ticker": "999999", "name": "새종목", "market": "KOSPI",
                           "marcap_eok": 1.0, "close": 1000.0, "stocks": 100}],
                "substituted": [], "stale": True}

    def fake_build(year, screen_date=None, refresh=False, allow_fetch=True):
        (tmp_path / "universe_forward.json").write_text(json.dumps({"pools": [new_pool]}),
                                                        encoding="utf-8")
        return {"summary": new_pool, "picks": new_pool["picks"], "substituted": [], "audit": "x"}

    monkeypatch.setattr(bp, "build_reference_pool", fake_build)
    refreshed: list[tuple] = []

    def fake_refresh(tickers, until, flags, fetch=True, events=True):
        refreshed.append((list(tickers), until, fetch, events))
        return {"appended": 0, "revisions": 0, "failed": [], "events_added": 0, "events_failed": []}

    monkeypatch.setattr(fr, "refresh_data", fake_refresh)
    monkeypatch.setattr(fr, "verify_day_close", lambda *a, **k: {"checked": 0, "corrected": [], "failed": []})
    flags: list[dict] = []
    pools = fr.ensure_pool(date(2026, 12, 30), fr.load_pools(), market, flags)
    assert pools[2027] == ["999999"]
    assert "999999" in market.tickers
    assert any(f["kind"] == "POOL_SCREEN_DATE_STALE" for f in flags)
    # 새 풀 종목의 가격·종가 대조를 신호일까지 다시 맞춘다
    assert refreshed == [(["999999"], date(2026, 12, 30), True, False)]


def test_pool_build_flags_from_process_reach_data_flags(tmp_path, monkeypatch):
    import build_pool as bp
    new_pool = {"year": 2027, "screen_date": "2026-12-28", "candidates": 6, "picked": 1,
                "picks": [{"rank": 1, "ticker": "000010", "name": NAMES["000010"], "market": "KOSPI",
                           "marcap_eok": 1.0, "close": 1000.0, "stocks": 100}],
                "substituted": [], "stale": True}

    def fake_build(year, screen_date=None, refresh=False, allow_fetch=True):
        (tmp_path / "universe_forward.json").write_text(json.dumps({"pools": [new_pool]}),
                                                        encoding="utf-8")
        return {"summary": new_pool, "picks": new_pool["picks"], "substituted": [], "audit": "x"}

    monkeypatch.setattr(bp, "build_reference_pool", fake_build)
    monkeypatch.setattr(fr, "refresh_data", lambda *a, **k: {"appended": 0, "revisions": 0, "failed": [], "events_added": 0, "events_failed": []})
    monkeypatch.setattr(fr, "verify_day_close", lambda *a, **k: {"checked": 0, "corrected": [], "failed": []})
    boot(tmp_path, monkeypatch, start=date(2026, 12, 30))
    log = fr.read_csv(fr.FLAGS_CSV, fr.FLAG_COLS)
    day = log[log["date"] == "2026-12-30"]
    assert "POOL_BUILT" in set(day["kind"])
    assert "POOL_SCREEN_DATE_STALE" in set(day["kind"])


def test_build_reference_pool_checks_price_data_lazily(tmp_path, monkeypatch):
    import build_pool as bp

    day = pd.Timestamp("2026-12-30")
    rows = []
    for i in range(1, 41):   # KOSPI 40종목(정원 20) — 21위 이하는 확인할 필요가 없다
        rows.append({"Date": day, "Code": f"{i:06d}", "Name": f"종목{i}", "Close": 10_000,
                     "Stocks": 100, "Marcap": 1_000_000 - i * 100, "Market": "KOSPI"})
    for i in range(41, 56):  # KOSDAQ 15종목(정원 10)
        rows.append({"Date": day, "Code": f"{i:06d}", "Name": f"종목{i}", "Close": 10_000,
                     "Stocks": 100, "Marcap": 500_000 - i * 100, "Market": "KOSDAQ"})
    cur = pd.DataFrame(rows)
    prev = pd.DataFrame({"Date": [pd.Timestamp("2025-12-29")] * 60,
                         "Code": [f"{i:06d}" for i in range(1, 61)]})

    def fake_load(year, refresh):
        return cur if year == 2026 else prev

    checked: list[str] = []

    def fake_usable(ticker, allow_fetch):
        checked.append(ticker)
        return True

    monkeypatch.setattr(bp, "load_marcap", fake_load)
    monkeypatch.setattr(bp, "price_usable", fake_usable)
    monkeypatch.setattr(bp, "UNIVERSE_LOCAL", tmp_path / "universe_forward.json")
    monkeypatch.setattr(bp, "EXP_DIR", tmp_path)
    res = bp.build_reference_pool(2027, screen_date="2026-12-30", refresh=False, allow_fetch=True)
    assert len(res["picks"]) == 30
    assert len(checked) == 30                          # 정원이 찬 뒤로는 묻지 않는다
    assert "000030" not in checked and "000056" not in checked
