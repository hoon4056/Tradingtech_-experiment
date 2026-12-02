"""거래비용·세금·호가 상수와 계산 (METHODOLOGY v1.0 §4).

모든 금액은 원(KRW) 단위 정수, 비율은 소수(0.00015 = 0.015%)로 표기한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from typing import Literal

Side = Literal["BUY", "SELL"]
Market = Literal["KOSPI", "KOSDAQ", "KONEX", "KOTC"]
Instrument = Literal["STOCK", "ETF", "ETN", "ELW"]

# ---------------------------------------------------------------------------
# 4.1 위탁수수료 — 매수·매도 각 0.015%, 원 미만 절사
# ---------------------------------------------------------------------------
COMMISSION_RATE = 0.00015

# ---------------------------------------------------------------------------
# 4.3 슬리피지 — 시장가 성격 주문(MOO·MOC)에만 적용, 편도
# ---------------------------------------------------------------------------
SLIPPAGE_TIERS: tuple[tuple[float, float, str], ...] = (
    (1_000e8, 0.0003, "A"),   # 1,000억 원 이상
    (300e8, 0.0005, "B"),     # 300억 ~ 1,000억 원
    (50e8, 0.0008, "C"),      # 50억 ~ 300억 원
    (0.0, 0.0015, "D"),       # 50억 원 미만
)
DEFAULT_SLIPPAGE_RATE = 0.0005

# ---------------------------------------------------------------------------
# 4.2 증권거래세 — 매도 체결일 기준.
# (거래세율, 농어촌특별세율)을 분리 보관한다. 코스닥·코넥스는 농특세 비과세.
# 2026년 인상분은 2025-12-29 체결분(2026-01-02 결제분)부터 적용.
# ---------------------------------------------------------------------------
TaxRates = tuple[float, float]  # (거래세, 농특세)
TAX_TABLE: tuple[tuple[date, date, dict[str, TaxRates]], ...] = (
    (date(2015, 1, 1), date(2019, 5, 30), {
        "KOSPI": (0.0015, 0.0015), "KOSDAQ": (0.0030, 0.0),
        "KONEX": (0.0030, 0.0), "KOTC": (0.0030, 0.0),
    }),
    (date(2019, 5, 30), date(2021, 1, 1), {
        "KOSPI": (0.0010, 0.0015), "KOSDAQ": (0.0025, 0.0),
        "KONEX": (0.0010, 0.0), "KOTC": (0.0025, 0.0),
    }),
    (date(2021, 1, 1), date(2023, 1, 1), {
        "KOSPI": (0.0008, 0.0015), "KOSDAQ": (0.0023, 0.0),
        "KONEX": (0.0010, 0.0), "KOTC": (0.0023, 0.0),
    }),
    (date(2023, 1, 1), date(2024, 1, 1), {
        "KOSPI": (0.0005, 0.0015), "KOSDAQ": (0.0020, 0.0),
        "KONEX": (0.0010, 0.0), "KOTC": (0.0020, 0.0),
    }),
    (date(2024, 1, 1), date(2025, 1, 1), {
        "KOSPI": (0.0003, 0.0015), "KOSDAQ": (0.0018, 0.0),
        "KONEX": (0.0010, 0.0), "KOTC": (0.0018, 0.0),
    }),
    (date(2025, 1, 1), date(2025, 12, 29), {
        "KOSPI": (0.0000, 0.0015), "KOSDAQ": (0.0015, 0.0),
        "KONEX": (0.0010, 0.0), "KOTC": (0.0015, 0.0),
    }),
    (date(2025, 12, 29), date(9999, 12, 31), {
        "KOSPI": (0.0005, 0.0015), "KOSDAQ": (0.0020, 0.0),
        "KONEX": (0.0010, 0.0), "KOTC": (0.0020, 0.0),
    }),
)
TAX_EXEMPT_INSTRUMENTS = frozenset({"ETF", "ETN", "ELW"})

DIVIDEND_TAX_RATE = 0.154  # 소득세 14% + 지방소득세 1.4%

# ---------------------------------------------------------------------------
# 3.6 / 4.6 가격제한폭·호가단위
# ---------------------------------------------------------------------------
PRICE_LIMIT_RATE = 0.30

# 2023-01-25부터 코스피·코스닥·코넥스 호가단위 통일
TICK_TABLE_UNIFIED: tuple[tuple[int, int], ...] = (
    (0, 1),
    (2_000, 5),
    (5_000, 10),
    (20_000, 50),
    (50_000, 100),
    (200_000, 500),
    (500_000, 1_000),
)
TICK_TABLE_LEGACY: dict[str, tuple[tuple[int, int], ...]] = {
    "KOSPI": (
        (0, 1),
        (1_000, 5),
        (5_000, 10),
        (10_000, 50),
        (50_000, 100),
        (100_000, 500),
        (500_000, 1_000),
    ),
    "KOSDAQ": (
        (0, 1),
        (1_000, 5),
        (5_000, 10),
        (10_000, 50),
        (50_000, 100),
        (100_000, 100),
        (500_000, 100),
    ),
}
TICK_TABLE_LEGACY["KONEX"] = TICK_TABLE_LEGACY["KOSDAQ"]
TICK_TABLE_LEGACY["KOTC"] = TICK_TABLE_LEGACY["KOSDAQ"]
UNIFIED_TICK_SINCE = date(2023, 1, 25)
ETP_TICK_SIZE = 5  # ETF·ETN·ELW는 가격대 무관 5원


def won(x: float) -> int:
    """원 단위 반올림(0.5원 이상 올림)."""
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def floor_won(x: float) -> int:
    """원 미만 절사 (수수료·세금 실무 기준)."""
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_FLOOR))


def _floor_product(amount: float, rate: float) -> int:
    """금액 × 비율을 10진수로 계산한 뒤 원 미만 절사(부동소수점 오차 방지)."""
    return int((Decimal(str(amount)) * Decimal(str(rate))).quantize(Decimal("1"), rounding=ROUND_FLOOR))


def _table_tick(price: int, table: tuple[tuple[int, int], ...]) -> int:
    tick = table[0][1]
    for lower, candidate in table:
        if price >= lower:
            tick = candidate
        else:
            break
    return tick


def tick_size(
    price: float,
    market: Market = "KOSPI",
    trade_date: date | None = None,
    instrument: Instrument = "STOCK",
) -> int:
    """가격대별 호가단위(원)."""
    p = int(price)
    if instrument in {"ETF", "ETN", "ELW"}:
        return ETP_TICK_SIZE
    if trade_date is not None and trade_date < UNIFIED_TICK_SINCE:
        return _table_tick(p, TICK_TABLE_LEGACY[market])
    return _table_tick(p, TICK_TABLE_UNIFIED)


def round_to_tick(price: float, tick: int, mode: Literal["nearest", "down", "up"] = "nearest") -> int:
    """호가단위에 맞춘 가격."""
    if tick <= 0:
        raise ValueError("tick must be positive")
    q = Decimal(str(price)) / Decimal(tick)
    if mode == "down":
        units = int(q.quantize(Decimal("1"), rounding=ROUND_FLOOR))
    elif mode == "up":
        units = int(q.quantize(Decimal("1"), rounding=ROUND_CEILING))
    else:
        units = int(q.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return units * tick


def price_limits(prev_close: float, tick: int) -> tuple[int, int]:
    """당일 하한가·상한가. 상한은 내림, 하한은 올림."""
    upper = round_to_tick(prev_close * (1 + PRICE_LIMIT_RATE), tick, "down")
    lower = round_to_tick(prev_close * (1 - PRICE_LIMIT_RATE), tick, "up")
    return lower, upper


# ---------------------------------------------------------------------------
# 계산 함수
# ---------------------------------------------------------------------------
def commission(gross_amount: float) -> int:
    """매수·매도 위탁수수료(원) — 원 미만 절사."""
    return _floor_product(gross_amount, COMMISSION_RATE)


@dataclass(frozen=True)
class TaxBreakdown:
    trade_rate: float
    special_rate: float
    amount: int

    @property
    def rate(self) -> float:
        return self.trade_rate + self.special_rate


def tax_rates(trade_date: date, market: Market = "KOSPI", instrument: Instrument = "STOCK") -> TaxRates:
    if instrument in TAX_EXEMPT_INSTRUMENTS:
        return (0.0, 0.0)
    for start, end, rates in TAX_TABLE:
        if start <= trade_date < end:
            return rates[market]
    raise ValueError(f"no tax rate for {trade_date} {market}")


def transaction_tax(
    trade_date: date,
    gross_amount: float,
    market: Market = "KOSPI",
    instrument: Instrument = "STOCK",
) -> TaxBreakdown:
    """매도 시 증권거래세(원). 세목별 원 미만 절사 후 합산."""
    trade_rate, special_rate = tax_rates(trade_date, market, instrument)
    amount = _floor_product(gross_amount, trade_rate) + _floor_product(gross_amount, special_rate)
    return TaxBreakdown(trade_rate=trade_rate, special_rate=special_rate, amount=amount)


def slippage_rate(avg_daily_value_krw: float | None = None) -> float:
    """20일 중위 일평균 거래대금 기준 슬리피지(편도)."""
    if avg_daily_value_krw is None:
        return DEFAULT_SLIPPAGE_RATE
    for threshold, rate, _grade in SLIPPAGE_TIERS:
        if avg_daily_value_krw >= threshold:
            return rate
    return DEFAULT_SLIPPAGE_RATE


def apply_slippage(
    price: float,
    side: Side,
    rate: float,
    tick: int,
    lower_limit: int | None = None,
    upper_limit: int | None = None,
) -> int:
    """시장가 체결 기준가에 불리한 방향으로 슬리피지를 적용하고 호가단위로 맞춘다."""
    if side == "BUY":
        filled = round_to_tick(price * (1 + rate), tick, "up")
        if upper_limit is not None:
            filled = min(filled, upper_limit)
    else:
        filled = round_to_tick(price * (1 - rate), tick, "down")
        if lower_limit is not None:
            filled = max(filled, lower_limit)
    return filled
