from datetime import date

import pandas as pd

from engine.data import cross_check, data_quality_report


def make_df(closes):
    dates = pd.date_range("2026-01-01", periods=len(closes), freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": [1_000] * len(closes),
            "value": [1e9] * len(closes),
        }
    )


def test_split_day_excluded_from_jump_check():
    df = make_df([100_000, 20_000, 20_500])  # 5:1 분할로 -80%
    assert data_quality_report(df)["jumps_over_30pct"] == 1
    assert data_quality_report(df, corporate_action_dates=[date(2026, 1, 2)])["jumps_over_30pct"] == 0


def test_cross_check_flags_mismatch():
    a = make_df([10_000, 10_100])
    b = make_df([10_000, 10_500])
    flagged = cross_check(a, b, tolerance=0.001)
    assert len(flagged) == 1
