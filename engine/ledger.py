"""로그 스키마 검증·스펙 해시 (METHODOLOGY v1.0 §9)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

TRADE_LOG_COLUMNS = [
    "date", "exp_id", "seq", "side", "reason_tag", "order_type", "signal_date",
    "order_price", "fill_price", "quantity", "gross_amount", "commission", "tax",
    "slippage_cost", "net_cash_flow", "position_id", "lot_id", "cash_after",
    "equity_after", "note",
]
DAILY_EQUITY_COLUMNS = [
    "date", "exp_id", "cash", "market_value", "equity", "nav_index",
    "bench_index_nav", "bh_equity", "position_qty", "close_price", "cash_weight", "note",
]
METRICS_KEYS = [
    "meta", "returns", "risk", "efficiency", "practicality", "benchmark", "statistics",
]


class SchemaError(ValueError):
    pass


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_spec(spec_path: str | Path, lock_path: str | Path | None = None) -> str:
    """spec.md 실행 전 동결: SHA-256을 spec.lock에 기록한다."""
    spec_path = Path(spec_path)
    if not spec_path.exists():
        raise FileNotFoundError(spec_path)
    digest = sha256_file(spec_path)
    lock = Path(lock_path) if lock_path else spec_path.with_suffix(".lock")
    lock.write_text(json.dumps({"spec": spec_path.name, "sha256": digest}, ensure_ascii=False, indent=2))
    return digest


def _require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing}")


def validate_trade_log(df: pd.DataFrame) -> None:
    _require_columns(df, TRADE_LOG_COLUMNS, "trade_log")
    if df.empty:
        return
    bad_side = df[~df["side"].isin(["BUY", "SELL"])]
    if not bad_side.empty:
        raise SchemaError(f"trade_log: invalid side rows {bad_side.index.tolist()}")
    bad_type = df[~df["order_type"].isin(["MOO", "LIMIT", "MOC", "STOP"])]
    if not bad_type.empty:
        raise SchemaError(f"trade_log: invalid order_type rows {bad_type.index.tolist()}")
    if (df["quantity"] <= 0).any():
        raise SchemaError("trade_log: quantity must be positive")
    if (df["fill_price"] <= 0).any():
        raise SchemaError("trade_log: fill_price must be positive")
    buys = df[df["side"] == "BUY"]
    if (buys["net_cash_flow"] > 0).any():
        raise SchemaError("trade_log: BUY net_cash_flow must be <= 0")
    sells = df[df["side"] == "SELL"]
    if (sells["net_cash_flow"] < 0).any():
        raise SchemaError("trade_log: SELL net_cash_flow must be >= 0")


def validate_daily_equity(df: pd.DataFrame) -> None:
    _require_columns(df, DAILY_EQUITY_COLUMNS, "daily_equity")
    if df.empty:
        return
    if (df["cash"] < 0).any():
        raise SchemaError("daily_equity: cash must not be negative")
    if not ((df["equity"] - (df["cash"] + df["market_value"])).abs() < 1).all():
        raise SchemaError("daily_equity: equity must equal cash + market_value")
    if (df["market_value"] < 0).any():
        raise SchemaError("daily_equity: market_value must not be negative")


def validate_metrics(metrics: dict) -> None:
    missing = [k for k in METRICS_KEYS if k not in metrics]
    if missing:
        raise SchemaError(f"metrics: missing keys {missing}")
    meta = metrics["meta"]
    for key in ("exp_id", "spec_sha256", "engine_commit", "data_manifest_sha256", "period", "seed", "universe"):
        if key not in meta:
            raise SchemaError(f"metrics.meta: missing {key}")
