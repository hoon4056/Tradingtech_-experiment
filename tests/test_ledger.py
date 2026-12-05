import json
from pathlib import Path

import pandas as pd
import pytest

from engine import ledger


def trade_row(**overrides):
    base = {
        "date": "2026-01-06",
        "exp_id": "EXP-2026-001",
        "seq": 1,
        "side": "BUY",
        "reason_tag": "ENTRY",
        "order_type": "MOO",
        "signal_date": "2026-01-05",
        "order_price": 11010,
        "fill_price": 11010,
        "quantity": 10,
        "gross_amount": 110100,
        "commission": 16,
        "tax": 0,
        "slippage_cost": 100,
        "net_cash_flow": -110116,
        "position_id": "P1",
        "lot_id": "L1",
        "cash_after": 9889884,
        "equity_after": 9999884,
        "note": "",
    }
    base.update(overrides)
    return base


def test_trade_log_schema_accepts_valid_row():
    ledger.validate_trade_log(pd.DataFrame([trade_row()]))


def test_trade_log_accepts_stop_order():
    """변동성 돌파(EXP-2026-003)의 매수 스톱 주문도 스키마를 통과한다."""
    ledger.validate_trade_log(pd.DataFrame([trade_row(order_type="STOP")]))


def test_trade_log_rejects_positive_buy_cash_flow():
    with pytest.raises(ledger.SchemaError):
        ledger.validate_trade_log(pd.DataFrame([trade_row(net_cash_flow=10)]))


def test_daily_equity_requires_balance():
    df = pd.DataFrame(
        [
            {
                "date": "2026-01-06",
                "exp_id": "EXP-2026-001",
                "cash": 9_889_884,
                "market_value": 110_100,
                "equity": 10_000_000,  # 불일치
                "nav_index": 1_000,
                "bench_index_nav": 1_000,
                "bh_equity": 10_000_000,
                "position_qty": 10,
                "close_price": 11_010,
                "cash_weight": 0.99,
                "note": "",
            }
        ]
    )
    with pytest.raises(ledger.SchemaError):
        ledger.validate_daily_equity(df)


def test_spec_freeze_writes_sha256(tmp_path: Path):
    spec = tmp_path / "spec.md"
    spec.write_text("# spec", encoding="utf-8")
    digest = ledger.freeze_spec(spec)
    lock = json.loads(spec.with_suffix(".lock").read_text())
    assert lock["sha256"] == digest
    assert len(digest) == 64
