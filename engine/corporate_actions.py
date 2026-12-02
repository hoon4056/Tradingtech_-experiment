"""기업행위·배당 원장 적용 (METHODOLOGY v1.0 §2.2–2.3)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

ActionType = Literal[
    "SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER", "RIGHTS", "DIVIDEND", "DELISTING"
]


@dataclass(frozen=True)
class CorporateAction:
    date: date
    ticker: str
    type: ActionType
    ratio: float = 1.0          # 분할·병합·무상증자 비율(예: 2 = 1주→2주)
    cash_per_share: float = 0.0 # 배당금(주당, 세전)
    payment_date: date | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if self.type in {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"} and self.ratio <= 0:
            raise ValueError("ratio must be positive")
        if self.type == "DIVIDEND" and self.cash_per_share <= 0:
            raise ValueError("dividend requires cash_per_share > 0")


@dataclass
class ShareAdjustment:
    new_quantity: int
    cash_from_fraction: int
    applied: bool


def apply_share_action(quantity: int, action: CorporateAction, ex_date_open: float | None = None) -> ShareAdjustment:
    """권리락일에 보유 수량을 비율로 조정하고 단수주를 현금 정산한다."""
    if action.type not in {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"}:
        return ShareAdjustment(quantity, 0, False)
    raw = quantity * action.ratio
    new_qty = int(raw)
    fraction = raw - new_qty
    cash = 0
    if fraction > 0 and ex_date_open is not None:
        cash = int(round(fraction * ex_date_open))
    return ShareAdjustment(new_qty, cash, True)


def dividend_cash(quantity: int, action: CorporateAction, tax_rate: float = 0.154) -> dict:
    """배당 권리 수량에 대한 세후 현금. 권리 여부는 호출자가 판단한다."""
    if action.type != "DIVIDEND":
        return {"gross": 0, "tax": 0, "net": 0}
    gross = quantity * action.cash_per_share
    tax = int(gross * tax_rate)
    return {"gross": int(gross), "tax": tax, "net": int(gross) - tax}


def actions_on(actions: list[CorporateAction], day: date, ticker: str) -> list[CorporateAction]:
    return [a for a in actions if a.date == day and a.ticker == ticker]


def default_payment_date(ex_date: date) -> date:
    """지급일 미상 시 가정(§2.3). 12월 결산 정기배당 +70영업일, 그 외 +45영업일."""
    return add_business_days(ex_date, 70 if ex_date.month == 12 else 45)


def add_business_days(day: date, days: int) -> date:
    """주말을 제외한 영업일 더하기(공휴일 미반영, 지급일 가정용)."""
    current = day
    added = 0
    while added < days:
        current += timedelta(days=1)
        if current.weekday() < 5:
            added += 1
    return current
