"""주문 1건의 비용 계산 (METHODOLOGY v1.0 §4)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from . import config


@dataclass(frozen=True)
class CostBreakdown:
    gross_amount: int
    commission: int
    tax: int
    total: int  # 매수: gross+commission, 매도: gross-commission-tax


def buy_cost(gross_amount: float, commission_rate: float = config.COMMISSION_RATE) -> CostBreakdown:
    """매수: 수수료만 부과한다."""
    gross = config.won(gross_amount)
    fee = config._floor_product(gross, commission_rate)
    return CostBreakdown(gross_amount=gross, commission=fee, tax=0, total=gross + fee)


def sell_cost(
    trade_date: date,
    gross_amount: float,
    market: config.Market = "KOSPI",
    instrument: config.Instrument = "STOCK",
    commission_rate: float = config.COMMISSION_RATE,
) -> CostBreakdown:
    """매도: 수수료 + 증권거래세(ETF·ETN·ELW 면제)."""
    gross = config.won(gross_amount)
    fee = config._floor_product(gross, commission_rate)
    tax = config.transaction_tax(trade_date, gross, market, instrument).amount
    return CostBreakdown(gross_amount=gross, commission=fee, tax=tax, total=gross - fee - tax)


def max_buyable_quantity(
    cash: float,
    price: float,
    commission_rate: float = config.COMMISSION_RATE,
) -> int:
    """현금으로 살 수 있는 최대 정수 주식 수."""
    if price <= 0:
        return 0
    unit_cost = price * (1 + commission_rate)
    return max(0, int(cash // unit_cost))
