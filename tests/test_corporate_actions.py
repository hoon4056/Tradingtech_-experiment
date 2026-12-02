from datetime import date

import pytest

from engine import config
from engine.corporate_actions import (
    CorporateAction,
    add_business_days,
    apply_share_action,
    default_payment_date,
    dividend_cash,
)


def test_split_adjusts_quantity():
    action = CorporateAction(date(2026, 3, 2), "005930", "SPLIT", ratio=2.0)
    adj = apply_share_action(10, action, ex_date_open=100_000)
    assert adj.applied is True
    assert adj.new_quantity == 20
    assert adj.cash_from_fraction == 0


def test_split_rounds_fraction_to_cash():
    action = CorporateAction(date(2026, 3, 2), "005930", "BONUS", ratio=1.5)
    adj = apply_share_action(101, action, ex_date_open=10_000)
    assert adj.new_quantity == 151
    assert adj.cash_from_fraction == 5_000  # 0.5주 × 10,000원


def test_dividend_after_tax():
    action = CorporateAction(date(2026, 12, 30), "005930", "DIVIDEND", cash_per_share=1_000)
    cash = dividend_cash(100, action)
    assert cash["gross"] == 100_000
    assert cash["tax"] == int(100_000 * config.DIVIDEND_TAX_RATE)
    assert cash["net"] == 100_000 - cash["tax"]


def test_business_days_skip_weekend():
    friday = date(2026, 1, 2)
    assert add_business_days(friday, 1) == date(2026, 1, 5)


def test_default_payment_date_december_uses_70_business_days():
    ex = date(2025, 12, 29)
    assert default_payment_date(ex) == add_business_days(ex, 70)


def test_default_payment_date_interim_uses_45_business_days():
    ex = date(2026, 6, 29)
    assert default_payment_date(ex) == add_business_days(ex, 45)


def test_invalid_action_rejected():
    with pytest.raises(ValueError):
        CorporateAction(date(2026, 1, 2), "005930", "SPLIT", ratio=0)
    with pytest.raises(ValueError):
        CorporateAction(date(2026, 1, 2), "005930", "DIVIDEND", cash_per_share=0)
