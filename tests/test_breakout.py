"""변동성 돌파(매수 스톱) 주문과 당일 종가 청산 변형 단위 테스트 (EXP-2026-003).

주의: 트리거는 **당일 시가 + K × 전일 변동폭**이므로 정의상 항상 시가보다 높다.
따라서 "시가가 트리거를 갭으로 넘는" 분기는 수식상 발생하지 않는다. 이 사실 자체를
테스트로 고정한다(설계서 §4의 ① 분기가 도달 불가능함을 증명).
"""
from __future__ import annotations

from datetime import date, timedelta

from engine.execution import Bar, ExecutionContext, Order
from engine.portfolio import PortfolioEngine, TickerOrder

D0 = date(2022, 1, 3)
DAYS = [D0 + timedelta(days=i) for i in range(5)]
CTX = ExecutionContext(market="KOSPI", instrument="STOCK", slippage_rate=0.0)


def make_bars(prices: list[tuple[float, float, float, float]], ticker: str = "A") -> list[Bar]:
    out = []
    prev = None
    for i, (o, h, l, c) in enumerate(prices):
        out.append(Bar(DAYS[i], o, h, l, c, 100_000.0, prev_close=prev))
        prev = c
    return out


class Scripted:
    def __init__(self, script: dict[int, list[TickerOrder]]):
        self.script = script

    def decide(self, state):
        return self.script.get(state.index, [])


def stop_buy(ticker: str, budget: float, k: float = 0.5, exit_at_close: bool = False) -> TickerOrder:
    return TickerOrder(ticker, Order(
        "BUY", 10**9, "STOP", budget=budget, reason="ENTRY_BO", validity="DAY",
        min_lot_value=budget, range_factor=k, exit_at_close=exit_at_close,
    ))


def run_one(prices, script, cash=100_000.0, ticker="A"):
    engine = PortfolioEngine({ticker: make_bars(prices, ticker)}, DAYS, cash=cash, ctx={ticker: CTX})
    return engine.run(Scripted(script))


# 직전 봉 변동폭 40 → K=0.5 트리거 = 시가 + 20
BASE = [(500, 510, 470, 500)]


def test_intraday_touch_fills_at_trigger():
    """시가 505, 트리거 525. 고가가 525를 넘으면 525에 체결한다."""
    prices = BASE + [(505, 530, 500, 528), (528, 530, 526, 529), (529, 531, 527, 530), (530, 532, 528, 531)]
    result = run_one(prices, {0: [stop_buy("A", 10_000.0)]})
    fills = [f for f in result.fills if f["side"] == "BUY"]
    assert len(fills) == 1 and fills[0]["price"] == 525
    assert fills[0]["date"] == DAYS[1]


def test_gap_open_above_previous_high_does_not_fill():
    """시가가 전일 고가 위로 갭상승해도 트리거는 '시가+20'이라 체결되지 않는다(수식상 시가 돌파 불가)."""
    prices = BASE + [(540, 545, 535, 540), (540, 542, 538, 541), (541, 543, 539, 542), (542, 544, 540, 543)]
    result = run_one(prices, {0: [stop_buy("A", 10_000.0)]})
    assert not [f for f in result.fills if f["side"] == "BUY"]
    assert any(e["reason"] == "DAY_EXPIRED" for e in result.expired)


def test_exact_high_equals_trigger_fills():
    """고가가 트리거와 정확히 같아도 체결로 본다(spec 4장 'High ≥ Target')."""
    prices = BASE + [(505, 525, 500, 515), (515, 518, 512, 516), (516, 517, 515, 516), (516, 517, 515, 516)]
    result = run_one(prices, {0: [stop_buy("A", 10_000.0)]})
    fills = [f for f in result.fills if f["side"] == "BUY"]
    assert len(fills) == 1 and fills[0]["price"] == 525


def test_no_trigger_expires_day_order():
    """고가가 트리거에 못 미치면 체결 없이 그날 만료된다."""
    prices = BASE + [(505, 519, 500, 510), (510, 512, 508, 511), (511, 513, 509, 512), (512, 514, 510, 513)]
    result = run_one(prices, {0: [stop_buy("A", 10_000.0)]})
    assert not [f for f in result.fills if f["side"] == "BUY"]
    assert any(e["reason"] == "DAY_EXPIRED" for e in result.expired)


def test_trigger_scales_with_k_and_range():
    """트리거는 전일 변동폭에 비례한다(변동폭 40, K=0.25 → 시가 505 + 10 = 515)."""
    prices = BASE + [(505, 530, 500, 528), (528, 530, 526, 529), (529, 531, 527, 530), (530, 532, 528, 531)]
    result = run_one(prices, {0: [stop_buy("A", 10_000.0, k=0.25)]})
    fills = [f for f in result.fills if f["side"] == "BUY"]
    assert len(fills) == 1 and fills[0]["price"] == 515


def test_exit_at_close_flattens_same_bar():
    """원전형: 매수 체결 직후 같은 봉 종가에 전량 청산하고 포지션이 0이 된다."""
    prices = BASE + [(505, 530, 500, 528), (528, 530, 526, 529), (529, 531, 527, 530), (530, 532, 528, 531)]
    result = run_one(prices, {0: [stop_buy("A", 10_000.0, exit_at_close=True)]})
    day1 = [f for f in result.fills if f["date"] == DAYS[1]]
    assert [f["side"] for f in day1] == ["BUY", "SELL"]
    assert day1[0]["price"] == 525 and day1[1]["price"] == 528
    assert day1[1]["reason"] == "EXIT_CLOSE"
    assert result.daily[1]["position_qty"] == 0
    assert result.daily[1]["market_value"] == 0


def test_cash_shortfall_priority_by_ticker_code():
    """현금이 모자라면 종목코드 오름차순으로 체결되고 뒤 종목은 거절된다."""
    raw = BASE + [(505, 530, 500, 528), (528, 530, 526, 529), (529, 531, 527, 530), (530, 532, 528, 531)]
    a = make_bars(raw, "A")
    b = make_bars(raw, "B")
    script = {0: [stop_buy("B", 10_000.0), stop_buy("A", 10_000.0)]}
    engine = PortfolioEngine({"A": a, "B": b}, DAYS, cash=6_000.0, ctx={"A": CTX, "B": CTX})
    result = engine.run(Scripted(script))
    buys = [f for f in result.fills if f["side"] == "BUY"]
    assert len(buys) == 1 and buys[0]["ticker"] == "A"


def test_zero_range_prior_bar_is_rejected():
    """직전 봉이 거래정지(변동폭 0)면 신호를 만들 수 없어 주문 오류로 기록된다."""
    prices = [(500, 500, 500, 500), (505, 530, 500, 528), (528, 530, 526, 529), (529, 531, 527, 530), (530, 532, 528, 531)]
    result = run_one(prices, {0: [stop_buy("A", 10_000.0)]})
    assert not [f for f in result.fills if f["side"] == "BUY"]
    assert any(m["reason"] == "REJECTED_BAD_ORDER" for m in result.missed)


from engine.corporate_actions import CorporateAction


def test_split_day_uses_adjusted_previous_range():
    """권리락일에는 전일 변동폭을 분할비율로 나눠 목표가를 만든다(원주가 그대로 쓰면 목표가가 5배로 뛴다)."""
    # 전일: 10,000~9,000(변동폭 1,000, 분할 전). 당일 5:1 분할 → 조정 변동폭 200,
    # 시가 1,900 + 0.5×200 = 2,000. (조정하지 않으면 1,900+500=2,400이 되어 버린다.)
    prices = [(9_500, 10_000, 9_000, 9_500), (1_900, 2_500, 1_850, 2_450),
              (2_450, 2_500, 2_400, 2_460), (2_460, 2_480, 2_440, 2_470), (2_470, 2_490, 2_450, 2_480)]
    action = CorporateAction(date=DAYS[1], ticker="A", type="SPLIT", ratio=5.0, source="test")
    engine = PortfolioEngine({"A": make_bars(prices)}, DAYS, cash=100_000.0,
                             ctx={"A": ExecutionContext(market="KOSPI", instrument="STOCK", slippage_rate=0.0)},
                             corporate_actions=[action])
    result = engine.run(Scripted({0: [stop_buy("A", 10_000.0)]}))
    buys = [f for f in result.fills if f["side"] == "BUY"]
    assert len(buys) == 1 and buys[0]["price"] == 2_000


def test_trigger_rounds_up_to_tick():
    """목표가가 호가단위에 딱 맞지 않으면 올림한다(내림하면 이론가보다 싸게 사는 편향)."""
    # 전일 변동폭 41 → 시가 505 + 20.5 = 525.5 → 호가 1원 단위 올림 526.
    prices = [(500, 510, 469, 500), (505, 530, 500, 528), (528, 530, 526, 529), (529, 531, 527, 530), (530, 532, 528, 531)]
    result = run_one(prices, {0: [stop_buy("A", 10_000.0)]})
    buys = [f for f in result.fills if f["side"] == "BUY"]
    assert len(buys) == 1 and buys[0]["price"] == 526


def test_equity_reconciles_with_stop_and_close_exit():
    prices = BASE + [(505, 530, 500, 528), (528, 530, 526, 529), (529, 531, 527, 530), (530, 532, 528, 531)]
    result = run_one(prices, {0: [stop_buy("A", 10_000.0, exit_at_close=True)]}, cash=10_000.0)
    for row in result.daily:
        assert row["cash"] >= -1e-6
        assert abs(row["equity"] - (row["cash"] + row["market_value"])) < 1e-6
