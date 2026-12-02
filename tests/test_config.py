from datetime import date

import pytest

from engine import config


def test_tick_size_unified_table():
    assert config.tick_size(1_999) == 1
    assert config.tick_size(2_000) == 5
    assert config.tick_size(4_999) == 5
    assert config.tick_size(5_000) == 10
    assert config.tick_size(19_999) == 10
    assert config.tick_size(20_000) == 50
    assert config.tick_size(49_999) == 50
    assert config.tick_size(50_000) == 100
    assert config.tick_size(199_999) == 100
    assert config.tick_size(200_000) == 500
    assert config.tick_size(499_999) == 500
    assert config.tick_size(500_000) == 1_000


def test_tick_size_legacy_before_2023():
    d = date(2023, 1, 24)
    assert config.tick_size(1_500, "KOSPI", d) == 5
    assert config.tick_size(1_500, "KOSDAQ", d) == 5
    assert config.tick_size(150_000, "KOSPI", d) == 500
    assert config.tick_size(150_000, "KOSDAQ", d) == 100


def test_etp_tick_is_flat_five():
    assert config.tick_size(900, instrument="ETF") == 5
    assert config.tick_size(12_345, instrument="ETF") == 5


def test_round_to_tick_modes():
    assert config.round_to_tick(10_004, 10, "down") == 10_000
    assert config.round_to_tick(10_004, 10, "up") == 10_010
    assert config.round_to_tick(10_005, 10, "nearest") == 10_010


def test_price_limits_samsung_example():
    # 전일 종가 52,700원, 호가 100원: 상한 68,500 / 하한 36,900
    lower, upper = config.price_limits(52_700, 100)
    assert upper == 68_500
    assert lower == 36_900


def test_commission_truncates_won():
    assert config.commission(10_000_000) == 1_500
    assert config.commission(1_000_001) == 150  # 150.00015원


def test_tax_2026_kospi_and_kosdaq():
    kospi = config.transaction_tax(date(2026, 1, 2), 10_400_000, "KOSPI")
    assert kospi.trade_rate == pytest.approx(0.0005)
    assert kospi.special_rate == pytest.approx(0.0015)
    assert kospi.amount == 20_800

    kosdaq = config.transaction_tax(date(2026, 1, 2), 10_400_000, "KOSDAQ")
    assert kosdaq.special_rate == 0.0
    assert kosdaq.amount == 20_800


def test_tax_2025_and_2024_and_2023():
    assert config.transaction_tax(date(2025, 6, 2), 10_000_000, "KOSPI").amount == 15_000
    assert config.transaction_tax(date(2024, 6, 3), 10_000_000, "KOSPI").amount == 18_000
    assert config.transaction_tax(date(2023, 6, 1), 10_000_000, "KOSPI").amount == 20_000
    assert config.transaction_tax(date(2022, 6, 1), 10_000_000, "KOSDAQ").amount == 23_000


def test_tax_boundary_2019_may_30():
    before = config.transaction_tax(date(2019, 5, 29), 10_000_000, "KOSPI")
    after = config.transaction_tax(date(2019, 5, 30), 10_000_000, "KOSPI")
    assert before.amount == 30_000
    assert after.amount == 25_000


def test_etf_tax_exempt():
    assert config.transaction_tax(date(2026, 5, 6), 10_000_000, "KOSPI", "ETF").amount == 0


def test_slippage_tiers():
    assert config.slippage_rate(2_000e8) == 0.0003
    assert config.slippage_rate(500e8) == 0.0005
    assert config.slippage_rate(100e8) == 0.0008
    assert config.slippage_rate(10e8) == 0.0015
    assert config.slippage_rate() == 0.0005
