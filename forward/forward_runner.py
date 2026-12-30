#!/usr/bin/env python3
"""EXP-2026-005-1(5-1호) 실시간 포워드 테스트 실행기 — METHODOLOGY §8.2.

무엇을 하는가
-------------
매 평일 장마감 뒤(15:45) 한 번 돌면서, **동결된 spec 그대로** 하루치 장부를 만든다.

1. 데이터 갱신 — 풀 30종목 원주가(Daum)·KOSPI/KOSDAQ 지수(네이버)·기업행위(Yahoo),
   필요한 종목의 과거 시계열까지 확보. 이미 기록된 값은 덮어쓰지 않고, 소급 정정이
   발견되면 `data_flags.csv` 에 남긴다(결정 시점에 알 수 있던 값을 증거로 보존).
2. 기업행위·배당 — 분할은 수량·평단 조정, 배당은 배당락일 보유 기준으로 세후(15.4%)
   현금을 지급일(배당락+70영업일)에 입금 예약.
3. 전일 신호로 만든 주문을 **오늘 시가(MOO)** 에 체결 기록 — 수수료 0.015%, 거래세
   (체결일·시장별), 슬리피지 0.05%, 유동성 한도(직전 20거래일 중위 거래량 1%),
   상·하한가, 1주 정수, 현금 음수 금지. 미체결은 DAY 만료(전략이 다음 날 재발행).
4. 종가 평가 — `daily_equity.csv` 1행 추가(NAV 지수 1,000 기준), 동일 유니버스 B&H
   가상 계좌와 복합지수 벤치마크도 같은 날 갱신.
5. 신호 계산 — 매일 12개월 총수익률 랭킹을 `signal_log.csv` 에 남기고, **월 마지막
   거래일**에만 리밸런싱 목표를 갱신해 다음 거래일 시가 주문(`pending_orders.json`)을 만든다.
6. 봉인 — 그날의 `daily_equity.csv`·`trade_log.csv` SHA-256을 OpenTimestamps 로 제출(`ots/`),
   Git 커밋·푸시. 금요일에는 주간 리포트(`report/weekly_*.md`).

사용
----
    python3 forward/forward_runner.py init --date 2026-12-08
    python3 forward/forward_runner.py run                # 오늘(KST) 기준, 밀린 날은 순서대로 복구
    python3 forward/forward_runner.py run --dry-run --no-fetch
    python3 forward/forward_runner.py status             # 현재 장부 요약
    python3 forward/forward_runner.py verify             # .ots 증명 로컬 검증

규칙을 바꾸지 않는다. 규칙 변경이 필요하면 새 버전·새 ID로 다시 시작한다(spec §8 동결).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FORWARD = ROOT / "forward"
BACKTEST = ROOT / "experiments" / "EXP-2026-005-1-dual-momentum-mcap-10y"
BACKTEST5 = ROOT / "experiments" / "EXP-2026-005-dual-momentum-10y"   # 전략 코드 원본(5호)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BACKTEST))
sys.path.insert(0, str(BACKTEST5))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import otstamp  # noqa: E402
import sources as S  # noqa: E402
from engine.corporate_actions import (  # noqa: E402
    CorporateAction, apply_share_action, default_payment_date, dividend_cash,
)
from engine.execution import Bar, ExecutionContext, Order, Position, fill_market_open  # noqa: E402
from engine.portfolio import PortfolioDayState  # noqa: E402
from strategy_dual_momentum_10y import (  # noqa: E402
    DualMomentumConfig, DualMomentumPIT, moment_12m, total_return_index,
)

EXP = "EXP-2026-005-1"
SEED = 100_000_000.0
TOP_N = 5
HURDLE = 0.0
LOOKBACK_DAYS = 365
SLIPPAGE = 0.0005
LIQ_PCT = 0.01
KST = ZoneInfo("Asia/Seoul")

EXP_DIR = FORWARD / EXP
DATA = EXP_DIR / "data"
PRICES = DATA / "prices"
INDICES = DATA / "index"
OTS_DIR = EXP_DIR / "ots"
REPORT_DIR = EXP_DIR / "report"
STATE_PATH = EXP_DIR / "state.json"
CONFIG_PATH = EXP_DIR / "config.json"
UNIVERSE_LOCAL = DATA / "universe_pit_forward.json"   # 2027+ 풀(연말 재선정 결과)
DAILY_CSV = EXP_DIR / "daily_equity.csv"
TRADE_CSV = EXP_DIR / "trade_log.csv"
MISSED_CSV = EXP_DIR / "missed_orders.csv"
PENDING_JSON = EXP_DIR / "pending_orders.json"
HOLDINGS_CSV = EXP_DIR / "holdings.csv"
SIGNAL_CSV = EXP_DIR / "signal_log.csv"
FLAGS_CSV = EXP_DIR / "data_flags.csv"
RUNLOG_JSONL = EXP_DIR / "run_log.jsonl"
OTS_MANIFEST = OTS_DIR / "manifest.json"
LIVE_ACTIONS = DATA / "corporate_actions_live.csv"
MARCAP_DIR = DATA / "marcap"
BACKTEST_ACTIONS = BACKTEST / "corporate_actions.csv"
BACKTEST_CANDIDATES = BACKTEST / "data" / "candidates.json"
BACKTEST_UNIVERSE = BACKTEST / "data" / "universe_pit_mcap.json"

DAILY_COLS = ["date", "exp_id", "cash", "market_value", "equity", "nav_index", "bench_index_nav",
              "bh_equity", "position_qty", "close_price", "cash_weight", "open_positions", "note"]
TRADE_COLS = ["date", "exp_id", "seq", "book", "ticker", "name", "side", "reason_tag", "order_type",
              "signal_date", "order_price", "fill_price", "quantity", "gross_amount", "commission",
              "tax", "slippage_cost", "net_cash_flow", "realized_pnl", "position_id", "lot_id",
              "cash_after", "equity_after", "note"]
MISSED_COLS = ["date", "book", "ticker", "side", "reason", "reason_tag", "detail"]
SIGNAL_COLS = ["date", "exp_id", "ticker", "name", "momentum_12m", "rank", "selected",
               "is_rebalance_signal", "pool_size"]
FLAG_COLS = ["date", "kind", "ticker", "detail"]
HOLDING_COLS = ["date", "book", "ticker", "name", "quantity", "average_price", "close",
                "market_value", "weight"]
MANIFEST_JSON = EXP_DIR / "manifest.json"

# KRX 휴장일 — **월말 신호 판정에만** 쓴다. 확정된 법정공휴일·연말 폐장만 넣는다.
# 임시공휴일이 월말에 생기면 다음 실행이 `MISSED_SIGNAL_RECOVERY` 로 잡아낸다.
KRX_CLOSED = {
    "2026-12-25",  # 성탄절
    "2026-12-31",  # 연말 폐장(KRX 마지막 거래일은 12-30)
    "2027-01-01",
    "2027-02-05", "2027-02-08", "2027-02-09",   # 설날 연휴·대체공휴일(설날 2/6 토)
    "2027-03-01",
    "2027-05-05",
    "2027-06-07",  # 현충일(6/6 일) 대체
    "2027-08-16",  # 광복절(8/15 일) 대체
    "2027-09-14", "2027-09-15", "2027-09-16",   # 추석
    "2027-10-04", "2027-10-11",                 # 개천절·한글날 대체
    "2027-12-25", "2027-12-31",
}


# --------------------------------------------------------------------------- util
def kst_today() -> date:
    return datetime.now(KST).date()


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path: Path, cols: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, dtype=str).fillna("")
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    return df[cols]


def append_rows(path: Path, cols: list[str], rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    df = df[cols]
    header = not path.exists() or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=header, index=False, encoding="utf-8")


def r2(x: float) -> float:
    return round(float(x), 2)


def parse_date(s: str | None) -> date | None:
    if not s:
        return None
    return date.fromisoformat(s)


# ------------------------------------------------------------------- reference data
def load_candidates() -> dict[str, dict]:
    """백테스트 후보 메타(코드·이름·시장·상태). 2027 풀의 신규 종목은 marcap 에서 보충한다."""
    raw = read_json(BACKTEST_CANDIDATES, [])
    out = {c["Code"]: {"name": c["Name"], "market": c["market"], "status": c["status"]} for c in raw}
    extra = read_json(UNIVERSE_LOCAL, {"pools": [], "audit": []})
    for p in extra.get("pools", []):
        for pick in p.get("picks", []):
            out.setdefault(pick["ticker"], {"name": pick["name"], "market": pick["market"],
                                            "status": "LISTED"})
    return out


def load_pools() -> dict[int, list[str]]:
    """연도 → 30종목 풀. 백테스트 2016~2026 + 포워드 전용 2027~."""
    pools: dict[int, list[str]] = {}
    for p in read_json(BACKTEST_UNIVERSE, []):
        pools[int(p["year"])] = [x["ticker"] for x in p["picks"]]
    for p in read_json(UNIVERSE_LOCAL, {"pools": []}).get("pools", []):
        pools[int(p["year"])] = [x["ticker"] for x in p["picks"]]
    return pools


def load_actions() -> list[CorporateAction]:
    """백테스트 원장 + 포워드 중 새로 생긴 기업행위(라이브 원장)."""
    out: list[CorporateAction] = []
    for path in (BACKTEST_ACTIONS, LIVE_ACTIONS):
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype=str).fillna("")
        for r in df.itertuples():
            if not r.date or not r.ticker:
                continue
            out.append(CorporateAction(
                date=pd.Timestamp(r.date).date(), ticker=str(r.ticker).zfill(6), type=r.type,
                ratio=float(r.ratio) if r.ratio else 1.0,
                cash_per_share=float(r.cash_per_share) if r.cash_per_share else 0.0,
                payment_date=pd.Timestamp(r.payment_date).date() if r.payment_date else None,
                source=getattr(r, "source", "") or "",
            ))
    out.sort(key=lambda a: (a.date, a.ticker, a.type))
    return out


# ------------------------------------------------------------------------ 데이터
def load_prices(ticker: str) -> pd.DataFrame:
    """포워드 기록 우선, 없으면 백테스트 캐시(raw5, 읽기 전용)로 대체."""
    path = PRICES / f"{ticker}.csv"
    if not path.exists():
        path = BACKTEST / "data" / "raw5" / f"{ticker}.csv"
        if not path.exists():
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "value"])
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    return df


def save_prices(ticker: str, df: pd.DataFrame) -> None:
    PRICES.mkdir(parents=True, exist_ok=True)
    df.to_csv(PRICES / f"{ticker}.csv", index=False)


def merge_new(stored: pd.DataFrame, fetched: pd.DataFrame, tol: float = 0.5) -> tuple[pd.DataFrame, list]:
    """기록된 값은 보존하고 새 날짜만 덧붙인다. 소급 정정은 (날짜, 기록값, 재수집값)으로 돌려준다."""
    if stored.empty:
        return fetched.sort_values("date").reset_index(drop=True), []
    s = stored.set_index("date")
    f = fetched.set_index("date")
    revisions = []
    common = s.index.intersection(f.index)
    for d in common:
        a, b = float(s.at[d, "close"]), float(f.at[d, "close"])
        if abs(a - b) > tol:
            revisions.append((d.date(), a, b))
    new = f.loc[f.index.difference(s.index)]
    merged = pd.concat([s, new]).sort_index().reset_index()
    return merged, revisions


def load_index(symbol: str) -> pd.DataFrame:
    path = INDICES / f"{symbol}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "open", "high", "low", "close"])
    return pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)


def refresh_data(tickers: list[str], until: date, flags: list[dict], fetch: bool = True,
                 events: bool = True) -> dict:
    """가격·지수·기업행위를 갱신한다. fetch=False 면 캐시만 쓴다(테스트·드라이런).

    포워드 파일이 없는 종목은 **이번 수집본으로 새로 시작**한다(백테스트 캐시와 섞지 않는다 —
    캐시의 마지막 봉이 장중 스냅샷일 수 있다). 이미 기록된 종목은 덮어쓰지 않는다.
    """
    from concurrent.futures import ThreadPoolExecutor

    stats = {"appended": 0, "revisions": 0, "failed": [], "events_added": 0, "events_failed": []}
    fetched: dict[str, pd.DataFrame] = {}
    rev_log: list[tuple] = []
    if fetch:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for t, got in zip(tickers, ex.map(S.fetch_daum_daily, tickers)):
                if got is not None:
                    fetched[t] = got
    for t in tickers:
        path = PRICES / f"{t}.csv"
        if not fetch:
            if not path.exists() and load_prices(t).empty:
                stats["failed"].append(t)
            continue
        got = fetched.get(t)
        if got is None:
            if not path.exists():
                stats["failed"].append(t)
                flags.append({"date": str(until), "kind": "PRICE_FETCH_FAILED", "ticker": t,
                              "detail": "Daum 수집 실패 — 포워드 파일도 없다"})
            continue
        if not path.exists():
            got = got.copy()
            got["source"] = "daum"
            save_prices(t, got)
            stats["appended"] += len(got)
            continue
        stored = load_prices(t)
        merged, revisions = merge_new(stored, got)
        for d, old, new in revisions:
            rev_log.append((d, t, old, new))
        stats["appended"] += int(len(merged) - len(stored))
        stats["revisions"] += len(revisions)
        if len(merged) != len(stored) or revisions:
            save_prices(t, merged)
    for sym in ("KOSPI", "KOSDAQ"):
        path = INDICES / f"{sym}.csv"
        if not fetch:
            continue
        got = S.fetch_naver_index(sym, "2014-01-01", str(until))
        if got is None:
            stats["failed"].append(f"IDX:{sym}")
            flags.append({"date": str(until), "kind": "INDEX_FETCH_FAILED", "ticker": sym,
                          "detail": "네이버 지수 수집 실패"})
            continue
        if not path.exists():
            INDICES.mkdir(parents=True, exist_ok=True)
            got.to_csv(path, index=False)
            stats["appended"] += len(got)
            continue
        stored = load_index(sym)
        merged, revisions = merge_new(stored, got, tol=0.01)
        for d, old, new in revisions:
            flags.append({"date": str(d), "kind": "INDEX_REVISED", "ticker": sym,
                          "detail": f"기록 {old:g} → 재수집 {new:g} (기록값 유지)"})
        stats["appended"] += int(len(merged) - len(stored))
        if len(merged) != len(stored) or revisions:
            merged.to_csv(INDICES / f"{sym}.csv", index=False)
    if rev_log:
        by_day: dict = {}
        for d, t, old, new in rev_log:
            by_day.setdefault(d, []).append((t, old, new))
        for d, items in sorted(by_day.items()):
            worst = max(items, key=lambda x: abs(x[2] - x[1]) / max(1.0, x[1]))
            flags.append({"date": str(d), "kind": "CLOSE_REVISED", "ticker": "",
                          "detail": f"{len(items)}종목 소급 변경(최대 {worst[0]} {worst[1]:g}→{worst[2]:g}, "
                                    f"{abs(worst[2] - worst[1]) / max(1.0, worst[1]):.2%}) — 기록값 유지"})
    if fetch and events:
        stats["events_added"] = refresh_events(tickers, until, stats, flags)
    return stats


def verify_day_close(tickers: list[str], day: date, flags: list[dict]) -> dict:
    """그 날 종가를 네이버(siseJson)와 대조한다 — Daum 봉이 장중 스냅샷이면 여기서 걸린다.

    두 소스가 다르면 공식 일별 데이터인 네이버 값을 가격 파일에 반영하고 남긴다.
    """
    from concurrent.futures import ThreadPoolExecutor

    out = {"checked": 0, "corrected": [], "failed": []}
    small: list[tuple] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        answers = list(ex.map(lambda t: (t, S.fetch_naver_index(t, str(day - timedelta(days=4)), str(day))), tickers))
    for t, got in answers:
        if got is None or got.empty:
            out["failed"].append(t)
            flags.append({"date": str(day), "kind": "CLOSE_CROSSCHECK_FAILED", "ticker": t,
                          "detail": "네이버 대조 실패"})
            continue
        out["checked"] += 1
        rows = got[got["date"].dt.date == day]
        if rows.empty:
            continue
        official = float(rows.iloc[-1]["close"])
        df = load_prices(t)
        if df.empty:
            continue
        mine = df[df["date"].dt.date == day]
        if mine.empty:
            continue
        recorded = float(mine.iloc[-1]["close"])
        diff = abs(recorded - official) / max(1.0, official)
        if diff > 0.01:
            # 1% 넘게 벌어지면 액면분할·배당락 미반영이나 시리즈 오염을 의심한다.
            # 값을 바꾸지 않고 남긴다 — 소스를 섞으면 시계열과 장부가 어긋난다.
            flags.append({"date": str(day), "kind": "CLOSE_SOURCE_MISMATCH", "ticker": t,
                          "detail": f"Daum {recorded:g} / 네이버 {official:g} ({diff:.2%}) — 확인 필요, 값은 Daum 유지"})
        elif abs(recorded - official) > max(1.0, official * 0.001):
            small.append((t, recorded, official))
    if small:
        flags.append({"date": str(day), "kind": "CLOSE_SOURCE_DIFF_SMALL", "ticker": "",
                      "detail": f"{len(small)}종목 호가단위 차이(최대 {small[0][0]} {small[0][1]:g}/{small[0][2]:g}) — Daum 유지"})
    return out


def refresh_events(tickers: list[str], until: date, stats: dict, flags: list[dict]) -> int:
    """Yahoo 이벤트에서 백테스트 원장 이후(2026-11-27 초과) 새 배당·분할만 라이브 원장에 추가."""
    historical_end = date(2026, 11, 27)
    if BACKTEST_ACTIONS.exists():
        df = pd.read_csv(BACKTEST_ACTIONS, dtype=str)
        if len(df):
            historical_end = pd.Timestamp(df["date"].max()).date()
    existing = read_csv(LIVE_ACTIONS, ["date", "ticker", "type", "ratio", "cash_per_share",
                                       "payment_date", "source"])
    seen = {(r.date, r.ticker, r.type) for r in existing.itertuples()}
    meta = load_candidates()
    rows = []
    for t in tickers:
        market = meta.get(t, {}).get("market")
        if not market:
            continue
        ev = S.fetch_yahoo_events(t, market, str(historical_end - timedelta(days=5)), str(until + timedelta(days=1)))
        if ev is None:
            stats["events_failed"].append(t)
            flags.append({"date": str(until), "kind": "EVENTS_FETCH_FAILED", "ticker": t,
                          "detail": "Yahoo 이벤트 수집 실패(다음 실행에서 재시도)"})
            continue
        for key, v in (ev.get("dividends") or {}).items():
            d = datetime.fromtimestamp(int(key), tz=timezone.utc).date()
            if d <= historical_end or d > until:
                continue
            if (str(d), t, "DIVIDEND") in seen:
                continue
            dps = float(v.get("amount") or 0)
            if dps <= 0:
                continue
            rows.append({"date": str(d), "ticker": t, "type": "DIVIDEND", "ratio": 1.0,
                         "cash_per_share": dps, "payment_date": "",
                         "source": "Yahoo dividend (포워드 라이브)"})
        for key, v in (ev.get("splits") or {}).items():
            d = datetime.fromtimestamp(int(key), tz=timezone.utc).date()
            if d <= historical_end or d > until:
                continue
            ratio = float(v["numerator"]) / float(v["denominator"])
            typ = "SPLIT" if ratio >= 1 else "REVERSE_SPLIT"
            if (str(d), t, typ) in seen:
                continue
            rows.append({"date": str(d), "ticker": t, "type": typ, "ratio": round(ratio, 6),
                         "cash_per_share": 0.0, "payment_date": "",
                         "source": f"Yahoo split {v.get('splitRatio')}"})
    if rows:
        append_rows(LIVE_ACTIONS, ["date", "ticker", "type", "ratio", "cash_per_share",
                                  "payment_date", "source"], rows)
    return len(rows)


# -------------------------------------------------------------------- 장부(book)
def new_book() -> dict:
    return {"cash": SEED, "positions": {}, "lots": {}, "pending": [], "dividends": [],
            "target": [], "entry_done_for": {}, "buy_year": None, "seq": 0}


def new_state(start: date) -> dict:
    return {"exp_id": EXP, "seed": SEED, "start_date": str(start), "last_processed_date": None,
            "last_signal_date": None, "last_signal_month": None, "pool_year": None,
            "books": {"STRATEGY": new_book(), "BH": new_book()},
            "bench": {"base_date": None, "nav": 1000.0, "prev": {}},
            "ots": {"last_upgrade": None}}


def positions_of(book: dict, tickers: list[str]) -> dict[str, Position]:
    out = {}
    for t in tickers:
        p = book["positions"].get(t, {})
        out[t] = Position(int(p.get("quantity", 0) or 0), float(p.get("average_price", 0.0) or 0.0))
    return out


def store_positions(book: dict, poss: dict[str, Position]) -> None:
    book["positions"] = {t: {"quantity": int(p.quantity), "average_price": round(float(p.average_price), 2)}
                         for t, p in poss.items() if p.quantity > 0}


def order_to_dict(ticker: str, order: Order) -> dict:
    return {"ticker": ticker, "side": order.side, "quantity": int(order.quantity),
            "order_type": order.order_type, "reason": order.reason,
            "signal_date": order.created_on.isoformat() if order.created_on else None,
            "validity": order.validity, "budget": order.budget, "qty_pct": order.qty_pct,
            "min_lot_value": order.min_lot_value}


def dict_to_order(d: dict) -> Order:
    return Order(side=d["side"], quantity=int(d["quantity"]), order_type=d.get("order_type", "MOO"),
                 reason=d.get("reason", ""), created_on=parse_date(d.get("signal_date")),
                 validity=d.get("validity", "DAY"), budget=d.get("budget"),
                 qty_pct=d.get("qty_pct"), min_lot_value=d.get("min_lot_value"))


# ------------------------------------------------------------------------ 시장
class Market:
    """하루치 시장 스냅샷(바·직전 종가·이름·시장구분)."""

    def __init__(self, tickers: list[str], meta: dict[str, dict]):
        self.tickers = tickers
        self.meta = meta
        self.series = {t: load_prices(t) for t in tickers}
        self.ctx = {t: ExecutionContext(market=meta.get(t, {}).get("market", "KOSPI"),
                                        instrument="STOCK", slippage_rate=SLIPPAGE)
                    for t in tickers}
        self.actions = load_actions()
        self._tr = None

    def ensure_tickers(self, tickers: list[str]) -> None:
        """연말 재선정으로 새로 들어온 종목을 즉시 편입한다(가격 이력이 없으면 빈 시리즈)."""
        added = [t for t in tickers if t not in self.series]
        for t in added:
            self.series[t] = load_prices(t)
            self.ctx[t] = ExecutionContext(market=self.meta.get(t, {}).get("market", "KOSPI"),
                                           instrument="STOCK", slippage_rate=SLIPPAGE)
        if added:
            self.tickers = sorted(set(self.tickers) | set(added))
            self._tr = None

    def name(self, t: str) -> str:
        return self.meta.get(t, {}).get("name", t)

    def bars(self, day: date) -> dict[str, Bar]:
        out: dict[str, Bar] = {}
        for t in self.tickers:
            df = self.series[t]
            if df.empty:
                continue
            upto = df[df["date"] <= pd.Timestamp(day)]
            if not len(upto):
                continue
            row = upto.iloc[-1]
            prev = df[df["date"] < pd.Timestamp(day)]
            prev_close = float(prev["close"].iloc[-1]) if len(prev) else None
            if row["date"].date() != day or float(row["volume"]) <= 0:
                ref = float(prev_close if prev_close is not None else row["close"])
                out[t] = Bar(day, ref, ref, ref, ref, 0.0, prev_close=prev_close, suspended=True)
            else:
                out[t] = Bar(day, float(row["open"]), float(row["high"]), float(row["low"]),
                             float(row["close"]), float(row["volume"]), prev_close=prev_close)
        return out

    def liquidity_caps(self, day: date) -> dict[str, int]:
        caps: dict[str, int] = {}
        for t in self.tickers:
            df = self.series[t]
            hist = df[(df["date"] < pd.Timestamp(day)) & (df["volume"] > 0)].tail(20)
            if len(hist):
                caps[t] = max(1, int(float(hist["volume"].median()) * LIQ_PCT))
        return caps

    def calendar(self) -> list[date]:
        if getattr(self, "_calendar", None) is None:
            idx = load_index("KOSPI")
            self._calendar = [d.date() for d in idx["date"]]
        return self._calendar

    def first_trading_days(self) -> dict[int, date]:
        """연도별 첫 거래일 — 동일 유니버스 B&H 의 연 1회 교체 시점(A13)."""
        out: dict[int, date] = {}
        for d in self.calendar():
            out.setdefault(d.year, d)
        return out

    def tr_index(self) -> dict[str, pd.Series]:
        if self._tr is not None:
            return self._tr
        splits: dict[str, dict[date, float]] = {t: {} for t in self.tickers}
        dividends: dict[str, dict[date, float]] = {t: {} for t in self.tickers}
        for a in self.actions:
            if a.ticker not in splits:
                continue
            if a.type in {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"} and a.ratio:
                splits[a.ticker][a.date] = a.ratio
            elif a.type == "DIVIDEND" and a.cash_per_share > 0:
                dividends[a.ticker][a.date] = a.cash_per_share
        out = {}
        for t in self.tickers:
            df = self.series[t]
            if df.empty:
                continue
            closes = pd.Series(df["close"].values, index=[d.date() for d in df["date"]], dtype=float)
            out[t] = total_return_index(closes, splits[t], dividends[t])
        self._tr = out
        return out


# ------------------------------------------------------------------ 신호·주문
def is_month_end_signal(day: date, closed: set[str] = KRX_CLOSED) -> bool:
    """그 달 **마지막 영업일**이면 신호일 — 남은 평일이 모두 휴장이면 오늘이 마지막이다."""
    if day.weekday() >= 5:
        return False
    last_day = (day.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    d = day + timedelta(days=1)
    while d <= last_day:
        if d.weekday() < 5 and d.isoformat() not in closed:
            return False
        d += timedelta(days=1)
    return True


def pool_for_signal(day: date, pools: dict[int, list[str]]) -> list[str]:
    """A16 — 신호일의 풀은 체결일(익월 첫 거래일)이 속한 해의 풀."""
    year = day.year + 1 if day.month == 12 else day.year
    return list(pools.get(year, []))


def log_signal(day: date, market: Market, pool: list[str], target: list[str],
               is_signal: bool) -> list[dict]:
    tr = market.tr_index()
    scores = {}
    for t in pool:
        if t in tr:
            s = moment_12m(tr[t], day)
            if s is not None:
                scores[t] = s
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    rows = []
    for rank, (t, s) in enumerate(ranked, 1):
        rows.append({"date": str(day), "exp_id": EXP, "ticker": t, "name": market.name(t),
                     "momentum_12m": round(float(s), 6), "rank": rank,
                     "selected": "Y" if t in target else "",
                     "is_rebalance_signal": "Y" if is_signal else "", "pool_size": len(pool)})
    return rows


# --------------------------------------------------------------------- 체결
def resolve_quantity(order: Order, position: Position) -> Order:
    """부분 매도(qty_pct)를 체결 직전 보유 수량 기준으로 확정(engine.portfolio 와 같은 규칙)."""
    if order.qty_pct is None or order.side != "SELL":
        return order
    held = max(0, int(position.quantity))
    if held <= 0:
        return Order(**{**order.__dict__, "quantity": 0})
    qty = held if order.qty_pct >= 1.0 else int(held * order.qty_pct)
    return Order(**{**order.__dict__, "quantity": qty})


def fill_book(book: dict, book_name: str, day: date, bars: dict[str, Bar], market: Market,
              caps: dict[str, int], poss: dict[str, Position]) -> tuple[list[dict], list[dict]]:
    """전일 신호 주문을 오늘 시가에 체결 기록. 매도 먼저, 그다음 매수."""
    fills: list[dict] = []
    missed: list[dict] = []
    pending = sorted(book["pending"], key=lambda d: (0 if d["side"] == "SELL" else 1, d["ticker"]))
    for d in pending:
        t = d["ticker"]
        bar = bars.get(t)
        position = poss[t]
        order = resolve_quantity(dict_to_order(d), position)
        if order.quantity <= 0:
            missed.append({"date": str(day), "book": book_name, "ticker": t, "side": d["side"],
                           "reason": "ZERO_QUANTITY", "reason_tag": d.get("reason", ""), "detail": ""})
            continue
        if bar is None or bar.suspended:
            missed.append({"date": str(day), "book": book_name, "ticker": t, "side": d["side"],
                           "reason": "SUSPENDED", "reason_tag": d.get("reason", ""),
                           "detail": "거래정지 — DAY 만료, 전략이 다음 날 재발행"})
            continue
        price = bar.open
        cap = caps.get(t)
        if cap is not None:
            if order.budget is not None and order.budget > cap * price:
                order = Order(**{**order.__dict__, "budget": cap * price})
                missed.append({"date": str(day), "book": book_name, "ticker": t, "side": d["side"],
                               "reason": "LIQUIDITY_CAPPED", "reason_tag": d.get("reason", ""),
                               "detail": f"예산 상한 {cap * price:,.0f}원(20일 중위 거래량 1%)"})
            elif order.side == "SELL" and order.quantity > cap:
                order = Order(**{**order.__dict__, "quantity": cap})
                missed.append({"date": str(day), "book": book_name, "ticker": t, "side": d["side"],
                               "reason": "LIQUIDITY_CAPPED", "reason_tag": d.get("reason", ""),
                               "detail": f"수량 상한 {cap}주(20일 중위 거래량 1%)"})
        outcome = fill_market_open(order, bar, book["cash"], position, market.ctx[t])
        if outcome.status != "FILLED" or outcome.fill is None:
            missed.append({"date": str(day), "book": book_name, "ticker": t, "side": d["side"],
                           "reason": outcome.status, "reason_tag": d.get("reason", ""),
                           "detail": outcome.note})
            continue
        f = outcome.fill
        book["cash"] += f.net_cash_flow
        realized = 0.0
        lots = book["lots"].setdefault(t, [])
        if f.side == "BUY":
            unit = (f.gross_amount + f.commission) / f.quantity
            position.apply_buy(f.quantity, unit)
            lots.append([f.quantity, unit, day.isoformat()])
            if d.get("signal_date"):
                book["entry_done_for"][t] = d["signal_date"]
        else:
            position.apply_sell(f.quantity)
            unit_net = (f.gross_amount - f.commission - f.tax) / f.quantity
            remaining = f.quantity
            while remaining > 0 and lots:
                lot = lots[0]
                take = min(remaining, lot[0])
                realized += (unit_net - lot[1]) * take
                lot[0] -= take
                remaining -= take
                if lot[0] == 0:
                    lots.pop(0)
        book["seq"] += 1
        fills.append({
            "date": str(day), "exp_id": EXP, "seq": book["seq"], "book": book_name, "ticker": t,
            "name": market.name(t), "side": f.side, "reason_tag": f.reason,
            "order_type": order.order_type,
            "signal_date": d.get("signal_date") or "", "order_price": order.limit_price or "",
            "fill_price": f.price, "quantity": f.quantity, "gross_amount": f.gross_amount,
            "commission": f.commission, "tax": f.tax, "slippage_cost": f.slippage_cost,
            "net_cash_flow": f.net_cash_flow, "realized_pnl": round(realized, 2),
            "position_id": f"{t}-P", "lot_id": f"{t}-L{len(lots)}" if lots else f"{t}-CLOSED",
            "cash_after": r2(book["cash"]), "equity_after": "",
            "note": "" if outcome.note.startswith("qty reduced") else outcome.note,
        })
    book["pending"] = []
    return fills, missed


def pay_dividends(book: dict, day: date, flags: list[dict]) -> list[dict]:
    rows = []
    keep = []
    for d in book["dividends"]:
        if parse_date(d["payment_date"]) <= day:
            book["cash"] += d["net"]
            rows.append(d)
        else:
            keep.append(d)
    book["dividends"] = keep
    return rows


def apply_actions(book: dict, day: date, bars: dict[str, Bar], market: Market,
                  poss: dict[str, Position], flags: list[dict]) -> list[dict]:
    """권리락일 분할·감자 수량 조정, 배당락일 배당 예약(세후 지급일 입금)."""
    events = []
    for a in market.actions:
        if a.date != day or a.ticker not in poss:
            continue
        position = poss[a.ticker]
        if position.quantity <= 0:
            continue
        if a.type in {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"}:
            bar = bars.get(a.ticker)
            adj = apply_share_action(position.quantity, a, bar.open if bar else None)
            if adj.applied:
                before = position.quantity
                position.quantity = adj.new_quantity
                if position.average_price:
                    position.average_price /= a.ratio
                if adj.cash_from_fraction:
                    book["cash"] += adj.cash_from_fraction
                events.append({"ticker": a.ticker, "type": a.type, "ratio": a.ratio,
                               "quantity": f"{before} → {adj.new_quantity}",
                               "cash_from_fraction": adj.cash_from_fraction})
        elif a.type == "DIVIDEND":
            cash = dividend_cash(position.quantity, a)
            if cash["net"] > 0:
                payment = a.payment_date or default_payment_date(day)
                book["dividends"].append({
                    "ex_date": str(day), "payment_date": str(payment), "ticker": a.ticker,
                    "gross": cash["gross"], "tax": cash["tax"], "net": cash["net"],
                    "source": a.source or "배당",
                })
                events.append({"ticker": a.ticker, "type": "DIVIDEND_SCHEDULED",
                               "quantity": position.quantity, "net": cash["net"],
                               "payment_date": str(payment)})
    return events


# ---------------------------------------------------------------------- 장부 처리
def run_one_day(state: dict, day: date, market: Market, pools: dict[int, list[str]],
                flags: list[dict]) -> dict:
    """하루치: 기업행위 → 배당 → 체결 → 평가 → 신호 → 다음날 주문."""
    all_tickers = sorted({t for pool in pools.values() for t in pool})
    bars = market.bars(day)
    caps = market.liquidity_caps(day)
    outcome = {"date": str(day), "fills": [], "missed": [], "actions": [], "dividends": [],
               "signal": None, "target": None, "orders": [], "flag_rows": []}
    poss_by_book = {b: positions_of(state["books"][b], all_tickers) for b in state["books"]}

    # ---- 기업행위·배당·전일 주문 체결
    for name in ("STRATEGY", "BH"):
        book = state["books"][name]
        outcome["actions"] += apply_actions(book, day, bars, market, poss_by_book[name], flags)
        outcome["dividends"] += [{"book": name, **d} for d in pay_dividends(book, day, flags)]
        fills, missed = fill_book(book, name, day, bars, market, caps, poss_by_book[name])
        outcome["fills"] += fills
        outcome["missed"] += missed
        store_positions(book, poss_by_book[name])

    closes = {t: (bars[t].close if t in bars else 0.0) for t in all_tickers}
    equity = {}
    for name in ("STRATEGY", "BH"):
        mv = sum(p.quantity * closes.get(t, 0.0) for t, p in poss_by_book[name].items())
        equity[name] = state["books"][name]["cash"] + mv

    # ---- 전략: 신호일이면 목표 갱신, 어느 날이든 목표와 보유의 차이만큼 주문(엔진과 동일)
    signal_day = is_month_end_signal(day)
    pool = pool_for_signal(day, pools)
    strat = DualMomentumPIT(
        DualMomentumConfig(seed=SEED, top_n=TOP_N, hurdle=HURDLE, use_absolute=True,
                           markets={t: market.meta.get(t, {}).get("market", "KOSPI")
                                    for t in all_tickers}),
        all_tickers, {day} if signal_day else set(), market.tr_index(),
        {day: pool} if signal_day else {})
    strat.target = list(state["books"]["STRATEGY"]["target"])
    for t, sd in state["books"]["STRATEGY"]["entry_done_for"].items():
        if t in strat.state:
            strat.state[t].entry_done_for = parse_date(sd)

    state_day = PortfolioDayState(
        date=day, index=0, cash=state["books"]["STRATEGY"]["cash"], equity=equity["STRATEGY"],
        positions=poss_by_book["STRATEGY"], closes=closes, wallets={},
        open_positions=sum(1 for p in poss_by_book["STRATEGY"].values() if p.quantity > 0),
        ranges={t: (bars[t].high - bars[t].low) if t in bars else 0.0 for t in all_tickers},
    )
    orders = strat.decide(state_day)
    if signal_day:
        state["last_signal_date"] = str(day)
        state["last_signal_month"] = f"{day.year:04d}-{day.month:02d}"
        state["books"]["STRATEGY"]["target"] = list(strat.target)
        outcome["signal"] = {"date": str(day), "target": list(strat.target), "pool": pool}
    state["books"]["STRATEGY"]["entry_done_for"] = {
        t: strat.state[t].entry_done_for.isoformat()
        for t in all_tickers if t in strat.state and strat.state[t].entry_done_for
    }
    state["books"]["STRATEGY"]["pending"] = [order_to_dict(o.ticker, o.order) for o in orders]
    target = state["books"]["STRATEGY"]["target"]
    outcome["target"] = target
    outcome["orders"] = state["books"]["STRATEGY"]["pending"]

    # ---- B&H 계좌: 그 해 첫 거래일에 그 해 풀 균등 매수(연 1회 교체, A13)
    bh = state["books"]["BH"]
    first_days = market.first_trading_days()
    if (first_days.get(day.year) == day and bh.get("buy_year") != day.year
            and day >= date.fromisoformat(state["start_date"])):
        pool = pools.get(day.year, [])
        if pool:
            bh_orders = []
            for t, p in poss_by_book["BH"].items():
                if p.quantity > 0:
                    bh_orders.append({"ticker": t, "side": "SELL", "quantity": p.quantity,
                                      "order_type": "MOO", "reason": "BH_REBAL_EXIT",
                                      "signal_date": str(day), "validity": "DAY", "budget": None,
                                      "qty_pct": 1.0, "min_lot_value": None})
            per = equity["BH"] / len(pool) * 0.995
            for t in pool:
                if closes.get(t, 0.0) > 0 and per >= closes[t]:
                    bh_orders.append({"ticker": t, "side": "BUY", "quantity": 10 ** 9,
                                      "order_type": "MOO", "reason": "BH_ENTRY",
                                      "signal_date": str(day), "validity": "DAY", "budget": per,
                                      "qty_pct": None, "min_lot_value": per})
            bh["pending"] = bh_orders
            bh["buy_year"] = day.year
            outcome["bh_orders"] = bh_orders
        else:
            flags.append({"date": str(day), "kind": "BH_POOL_MISSING", "ticker": "",
                          "detail": f"{day.year}년 풀이 없어 B&H 매수를 이연"})

    # ---- 복합지수 벤치마크(20/30 KOSPI + 10/30 KOSDAQ)
    bench = state["bench"]
    k = load_index("KOSPI")
    q = load_index("KOSDAQ")
    kc = k[k["date"] <= pd.Timestamp(day)]["close"]
    qc = q[q["date"] <= pd.Timestamp(day)]["close"]
    k_last = float(kc.iloc[-1]) if len(kc) else None
    q_last = float(qc.iloc[-1]) if len(qc) else None
    prev = bench.get("prev") or {}
    if bench["base_date"] is None:
        bench["base_date"] = str(day)
        bench["nav"] = 1000.0
    elif prev.get("KOSPI") and prev.get("KOSDAQ") and k_last and q_last:
        rk = k_last / prev["KOSPI"] - 1
        rq = q_last / prev["KOSDAQ"] - 1
        bench["nav"] *= (1 + (20 / 30) * rk + (10 / 30) * rq)
    bench["prev"] = {"KOSPI": k_last, "KOSDAQ": q_last}

    # ---- 신호 로그(매일 랭킹 기록) — 신호일에는 실제로 점수 매긴 풀(12월이면 체결 연도 풀, A16)
    pool_now = pool if signal_day else pools.get(day.year, [])
    signal_rows = log_signal(day, market, pool_now, target, signal_day)

    # ---- 미설명 점프 감시(분할 누락 조기 경보)
    for t in all_tickers:
        b = bars.get(t)
        if b is None or b.suspended or not b.prev_close:
            continue
        jump = b.close / b.prev_close - 1
        if abs(jump) > 0.315:
            explained = any(a.date == day and a.ticker == t for a in market.actions)
            kind = "JUMP_EXPLAINED" if explained else "UNEXPLAINED_JUMP"
            flags.append({"date": str(day), "kind": kind, "ticker": t,
                          "detail": f"종가 {b.prev_close:g} → {b.close:g} ({jump:+.1%})"})

    row = {
        "date": str(day), "exp_id": EXP,
        "cash": r2(state["books"]["STRATEGY"]["cash"]),
        "market_value": r2(equity["STRATEGY"] - state["books"]["STRATEGY"]["cash"]),
        "equity": r2(equity["STRATEGY"]),
        "nav_index": round(equity["STRATEGY"] / SEED * 1000, 4),
        "bench_index_nav": round(bench["nav"], 4),
        "bh_equity": r2(equity["BH"]),
        "position_qty": sum(p.quantity for p in poss_by_book["STRATEGY"].values()),
        "close_price": "",
        "cash_weight": round(state["books"]["STRATEGY"]["cash"] / equity["STRATEGY"], 6)
        if equity["STRATEGY"] else 0.0,
        "open_positions": sum(1 for p in poss_by_book["STRATEGY"].values() if p.quantity > 0),
        "note": "초기 기동 — 현금 100%(월말 신호 전)" if not state.get("last_signal_date")
        and not any(p.quantity for p in poss_by_book["STRATEGY"].values()) else "",
    }
    outcome["row"] = row
    outcome["signal_rows"] = signal_rows
    outcome["holdings"] = build_holdings(day, state, poss_by_book, closes, equity, market)
    outcome["equity"] = equity
    for f in outcome["fills"]:
        if f["book"] == "STRATEGY":
            f["equity_after"] = r2(equity["STRATEGY"])
        else:
            f["equity_after"] = r2(equity["BH"])
    state["last_processed_date"] = str(day)
    return outcome


def build_holdings(day: date, state: dict, poss_by_book: dict, closes: dict,
                   equity: dict, market: Market) -> list[dict]:
    rows = []
    for name, poss in poss_by_book.items():
        for t, p in poss.items():
            if p.quantity <= 0:
                continue
            mv = p.quantity * closes.get(t, 0.0)
            rows.append({"date": str(day), "book": name, "ticker": t, "name": market.name(t),
                         "quantity": p.quantity, "average_price": round(p.average_price, 2),
                         "close": closes.get(t, 0.0), "market_value": r2(mv),
                         "weight": round(mv / equity[name], 6) if equity[name] else 0.0})
    return rows


# ------------------------------------------------------------------------ 봉인·커밋
def write_manifest(day: date) -> dict:
    """그 시점 데이터 스냅샷의 해시 — 원본 CSV는 Git에 올리지 않고 해시만 남긴다(방법론 §2.8)."""
    import hashlib

    def entry(path: Path, extra: dict | None = None) -> dict:
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = sum(1 for _ in path.open("rb")) - 1
        out = {"sha256": h, "rows": rows, "bytes": path.stat().st_size}
        if extra:
            out.update(extra)
        return out

    daily = read_csv(DAILY_CSV, DAILY_COLS)
    files = {}
    for path in sorted(PRICES.glob("*.csv")):
        df = load_prices(path.stem)
        files[f"prices/{path.name}"] = entry(path, {
            "start": str(df["date"].min().date()) if len(df) else "",
            "end": str(df["date"].max().date()) if len(df) else ""})
    index = {f"index/{p.name}": entry(p) for p in sorted(INDICES.glob("*.csv"))}
    actions = {}
    for path in (BACKTEST_ACTIONS, LIVE_ACTIONS):
        if path.exists():
            actions[path.name] = entry(path)
    man = {"exp_id": EXP, "as_of": str(day),
           "generated_at": datetime.now(KST).isoformat(timespec="seconds"),
           "seed": SEED, "start_date": read_json(STATE_PATH, {}).get("start_date"),
           "daily_equity_rows": int(len(daily)),
           "price_files": files, "index_files": index, "corporate_actions": actions,
           "source": {"prices": "Daum 금융 API (adjusted=false)", "index": "네이버 금융 siseJson",
                      "actions": "Yahoo chart events + 백테스트 원장",
                      "close_crosscheck": "네이버 siseJson 종가 대조"}}
    write_json(MANIFEST_JSON, man)
    return {"files": len(files) + len(index) + len(actions), "as_of": str(day)}


def seal_day(day: date) -> dict:
    """그날의 daily_equity.csv·trade_log.csv 해시를 OTS 캘린더에 제출(변경 없으면 건너뜀)."""
    import hashlib
    OTS_DIR.mkdir(parents=True, exist_ok=True)
    man = read_json(OTS_MANIFEST, {"exp_id": EXP, "items": []})
    items = man.setdefault("items", [])
    by_name = {(i["date"], i["file"]): i for i in items}
    result = {"date": str(day), "sealed": [], "skipped": []}
    for path in (DAILY_CSV, TRADE_CSV, MANIFEST_JSON):
        if not path.exists():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        key = (str(day), path.name)
        prior = by_name.get(key)
        if prior and prior.get("sha256") == digest:
            result["skipped"].append(path.name)
            continue
        out = OTS_DIR / f"{day.isoformat()}.{path.name}.ots"
        try:
            info = otstamp.stamp_file(path, out)
            entry = {"date": str(day), "file": path.name, "sha256": digest,
                     "bytes": path.stat().st_size, "ots": str(out.relative_to(EXP_DIR)),
                     "status": "pending", "calendars": info["calendars"],
                     "stamped_at": datetime.now(KST).isoformat(timespec="seconds")}
            result["sealed"].append(entry)
        except Exception as exc:  # noqa: BLE001 — 캘린더 장애 시 봉인 실패를 남기고 계속
            entry = {"date": str(day), "file": path.name, "sha256": digest, "ots": "",
                     "status": f"failed: {type(exc).__name__}: {exc}",
                     "stamped_at": datetime.now(KST).isoformat(timespec="seconds")}
            result["sealed"].append(entry)
        items = [i for i in items if (i["date"], i["file"]) != key] + [entry]
        by_name = {(i["date"], i["file"]): i for i in items}
    man["items"] = sorted(items, key=lambda i: (i["date"], i["file"]))
    write_json(OTS_MANIFEST, man)
    return result


def upgrade(limit: int = 10) -> dict:
    """최근 .ots 증명을 비트코인 블록 어테스테이션으로 승격 시도(성공분만 파일 갱신)."""
    man = read_json(OTS_MANIFEST, {"items": []})
    targets = [i for i in man.get("items", []) if i.get("ots")][-limit:]
    out = []
    for i in targets:
        path = EXP_DIR / i["ots"]
        if not path.exists():
            continue
        try:
            res = otstamp.upgrade_file(path)
            blocks = [a for a in res["attestations"] if a.get("kind") == "block"]
            i["status"] = "bitcoin" if blocks else "pending"
            if blocks:
                i["bitcoin_block"] = blocks[0].get("block_height")
            out.append({"ots": i["ots"], "status": i["status"]})
        except Exception as exc:  # noqa: BLE001
            out.append({"ots": i["ots"], "status": f"error: {type(exc).__name__}: {exc}"})
    if out:
        write_json(OTS_MANIFEST, man)
    return {"upgraded": out}


def git_sync(message: str, push: bool = True) -> dict:
    """포워드 폴더·문서만 커밋하고 main 에 푸시."""
    def run(*cmd):
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)

    run("git", "add", "forward", "README.md", "CHANGELOG.md", ".gitignore")
    status = run("git", "status", "--porcelain")
    if not status.stdout.strip():
        head = run("git", "rev-parse", "HEAD").stdout.strip()
        return {"commit": head, "pushed": False, "note": "변경 없음"}
    commit = run("git", "commit", "-m", message)
    if commit.returncode != 0:
        return {"commit": "", "pushed": False, "error": (commit.stderr or commit.stdout).strip()[:500]}
    head = run("git", "rev-parse", "HEAD").stdout.strip()
    pushed, err = False, ""
    if push:
        res = run("git", "push", "origin", "HEAD:main")
        pushed = res.returncode == 0
        if not pushed:
            err = (res.stderr or res.stdout).strip()[:500]
    return {"commit": head, "pushed": pushed, "error": err}


# -------------------------------------------------------------------- 리포트
def write_weekly_report(state: dict, day: date, market: Market) -> Path | None:
    daily = read_csv(DAILY_CSV, DAILY_COLS)
    if daily.empty:
        return None
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date")
    cur = daily[daily["date"].dt.date == day]
    if cur.empty:
        return None
    row = cur.iloc[-1]
    trades = read_csv(TRADE_CSV, TRADE_COLS)
    week_start = day - timedelta(days=day.weekday())
    wk = trades[(pd.to_datetime(trades["date"]).dt.date >= week_start) & (pd.to_datetime(trades["date"]).dt.date <= day)] if len(trades) else trades
    missed = read_csv(MISSED_CSV, MISSED_COLS)
    mk = missed[pd.to_datetime(missed["date"]).dt.date >= week_start] if len(missed) else missed
    flags = read_csv(FLAGS_CSV, FLAG_COLS)
    fk = flags[pd.to_datetime(flags["date"]).dt.date >= week_start] if len(flags) else flags
    eq = float(row["equity"])
    bh = float(row["bh_equity"])
    nav = float(row["nav_index"])
    bench = float(row["bench_index_nav"])
    strat = state["books"]["STRATEGY"]
    # 신호 지연: 신호일 다음 거래일이 아니라 그 뒤에 체결된 건수(거래일 기준)
    cal = market.calendar()
    pos = {d.isoformat(): i for i, d in enumerate(cal)}
    lags = []
    for r in wk.itertuples():
        s, f = r.signal_date, r.date
        if s in pos and f in pos:
            lags.append(max(0, pos[f] - pos[s] - 1))
    lag_txt = f"{sum(1 for x in lags if x > 0)}건(최대 {max(lags) if lags else 0}거래일)" if lags else "체결 없음"
    held = ", ".join(f"{market.name(t)}({p['quantity']}주)" for t, p in strat["positions"].items()) or "없음"
    lines = [
        f"# 5-1호 포워드 주간 리포트 — {week_start.isoformat()} ~ {day.isoformat()}", "",
        f"- 평가일: {day.isoformat()} (KRX 확정 종가)",
        f"- 총자산: {eq:,.0f}원 / NAV 지수 {nav:,.2f} (기준 1,000)",
        f"- 누적 수익률: {eq / SEED - 1:+.2%}",
        f"- 복합지수 벤치마크: {bench:,.2f} ({bench / 1000 - 1:+.2%})",
        f"- B&H 가상계좌: {bh:,.0f}원 ({bh / SEED - 1:+.2%})",
        f"- B&H 대비: {(eq / SEED - 1) - (bh / SEED - 1):+.2%}",
        f"- 현금 비중: {float(row['cash_weight']):.1%} / 보유 {int(row['open_positions'])}종목",
        f"- 보유: {held}",
        f"- 이번 주 체결: {len(wk)}건 (매수 {len(wk[wk['side'] == 'BUY']) if len(wk) else 0}·매도 {len(wk[wk['side'] == 'SELL']) if len(wk) else 0})",
        f"- 이번 주 미체결·조정: {len(mk)}건",
        f"- 신호 지연: {lag_txt}",
        f"- 데이터 경고: {len(fk)}건" + (": " + "; ".join(sorted(set(fk['kind']))) if len(fk) else ""),
        "",
        "## 다음 예정",
        f"- 다음 리밸런싱 신호: {next_signal_hint(day)}",
        "",
        "> 규칙 위반·추적오차 3%p 초과(FORWARD_STOP) 시 중단하고 원인을 분석한다(METHODOLOGY §8.3).",
        "",
    ]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"weekly_{day.isoformat()}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def last_business_day(year: int, month: int, closed: set[str] = KRX_CLOSED) -> date:
    import calendar as _cal
    d = date(year, month, _cal.monthrange(year, month)[1])
    while d.weekday() >= 5 or d.isoformat() in closed:
        d -= timedelta(days=1)
    return d


def next_signal_hint(day: date) -> str:
    cand = last_business_day(day.year, day.month)
    if cand <= day:
        y, m = (day.year + 1, 1) if day.month == 12 else (day.year, day.month + 1)
        cand = last_business_day(y, m)
    return f"{cand.isoformat()} 종가 신호 → 다음 거래일 시가 체결"


# ------------------------------------------------------------------------ 실행
def load_runtime(until: date, state: dict | None = None, fetch: bool = True,
                 do_events: bool = True) -> tuple[Market, list[dict], dict]:
    """데이터 갱신 대상은 **지금 필요한 종목**뿐이다 — 올해·내년 풀, 보유·목표 종목.

    나머지 풀 종목은 백테스트 캐시(raw5)에서 읽어 전략의 전 종목 상태를 그대로 유지한다.
    """
    pools = load_pools()
    meta = load_candidates()
    all_pool_tickers = sorted({t for pool in pools.values() for t in pool})
    if state is None:
        active = all_pool_tickers
    else:
        year = until.year
        active = set(pools.get(year, [])) | set(pools.get(year + 1, []))
        for book in state["books"].values():
            active |= set(book.get("positions", {}))
            active |= set(book.get("target", []))
            active |= {o["ticker"] for o in book.get("pending", [])}
        active = sorted(active)
    flags: list[dict] = []
    stats = refresh_data(active, until, flags, fetch=fetch, events=do_events and fetch)
    if fetch and stats["appended"]:
        stats["crosscheck"] = verify_day_close(active, until, flags)
    market = Market(all_pool_tickers, meta)
    return market, flags, stats


def ensure_pool(day: date, pools: dict[int, list[str]], market: Market,
                flags: list[dict]) -> dict[int, list[str]]:
    """신호일의 체결 연도 풀이 없으면 그 자리에서 재선정한다(연말, A16).

    풀이 없으면 그 달 리밸런싱이 통째로 건너뛰어지므로 자동으로 만든다. 만든 결과·실패·
    기준일 지연은 `data_flags.csv` 에 남긴다.
    """
    year = day.year + 1 if day.month == 12 else day.year
    if pooling := pools.get(year):
        return pools
    try:
        import build_pool
        res = build_pool.build_reference_pool(year, screen_date=str(day) if day.month == 12 else None,
                                              refresh=True, allow_fetch=True)
    except Exception as exc:  # noqa: BLE001 — 실패는 기록하고 그날은 신호 없이 넘어간다
        flags.append({"date": str(day), "kind": "POOL_BUILD_FAILED", "ticker": "",
                      "detail": f"{year}년 풀 재선정 실패: {type(exc).__name__}: {exc}"})
        return pools
    summary = res["summary"]
    flags.append({"date": str(day), "kind": "POOL_BUILT", "ticker": "",
                  "detail": f"{year}년 풀 {len(res['picks'])}종목(기준일 {summary['screen_date']}, "
                            f"대체 {len(res['substituted'])}건)"})
    if summary.get("stale"):
        flags.append({"date": str(day), "kind": "POOL_SCREEN_DATE_STALE", "ticker": "",
                      "detail": f"marcap 이 {day} 스냅샷까지 갱신되지 않아 {summary['screen_date']} 기준으로 선정"})
    pools = load_pools()
    market.ensure_tickers(sorted({t for pool in pools.values() for t in pool}))
    # 새 풀 종목의 가격도 신호일 종가까지 맞춘다 — 풀에 새로 들어온 종목의 포워드 가격 파일이
    # 예전 날짜에서 멈춰 있으면 당일 12개월 모멘텀이 빠지거나 옛 종가로 계산된다(A16 풀 교체).
    new_pool = sorted(set(pools.get(year, [])))
    if new_pool:
        pstats = refresh_data(new_pool, day, flags, fetch=True, events=False)
        if pstats["appended"]:
            verify_day_close(new_pool, day, flags)
        for t in new_pool:
            market.series[t] = load_prices(t)
        market._tr = None
    return pools


def process(days: list[date], state: dict, market: Market, pools: dict, dry: bool) -> dict:
    flags: list[dict] = []
    out = {"days": [], "fills": [], "missed": [], "signals": [], "rows": [], "holdings": [],
           "flags": flags, "orders": None, "reports": [], "signal_rows": []}
    for day in days:
        if is_month_end_signal(day):
            pools = ensure_pool(day, pools, market, flags)
        res = run_one_day(state, day, market, pools, flags)
        out["days"].append(str(day))
        out["fills"] += res["fills"]
        out["missed"] += res["missed"]
        out["rows"].append(res["row"])
        out["holdings"] += res["holdings"]
        if res["signal"]:
            out["signals"].append(res["signal"])
        out["signal_rows"] = out.get("signal_rows", []) + res["signal_rows"]
        out["orders"] = res["orders"]
    return out


def append_flags(flags: list[dict]) -> int:
    """data_flags.csv 에 중복 없이 덧붙인다(같은 날 반복 실행해도 같은 경고를 쌓지 않는다)."""
    if not flags:
        return 0
    existing = read_csv(FLAGS_CSV, FLAG_COLS)
    seen = {(r.date, r.kind, r.ticker, r.detail) for r in existing.itertuples()} if len(existing) else set()
    rows = [f for f in flags
            if (f["date"], f["kind"], f.get("ticker", ""), f["detail"]) not in seen]
    append_rows(FLAGS_CSV, FLAG_COLS, rows)
    return len(rows)


def cmd_run(args) -> int:
    state = read_json(STATE_PATH)
    today = date.fromisoformat(args.date) if args.date else kst_today()
    if state is None:
        print("[오류] state.json 이 없다. 먼저 `init` 을 실행한다.", file=sys.stderr)
        return 2
    market, flags, stats = load_runtime(today, state, fetch=not args.no_fetch,
                                        do_events=not args.no_events)
    calendar = market.calendar()
    if not calendar:
        print("[오류] 지수 달력이 비었다(데이터 수집 실패).", file=sys.stderr)
        return 2
    last = parse_date(state.get("last_processed_date"))
    start = parse_date(state.get("start_date"))
    days = [d for d in calendar if d >= start and (last is None or d > last) and d <= today]
    if not days:
        if last is None:
            print(f"[오류] {today} 이후 처리할 거래일이 없다(기준일이 거래일이 아닌가?)", file=sys.stderr)
            return 2
        why = "휴장일(거래 없음)" if today not in calendar else "이미 기록된 날짜"
        print(f"[silent] {today} — 처리할 거래일 없음 ({why})")
        append_flags(flags)
        _write_runlog({"date": str(today), "mode": "run", "days": [], "note": why,
                       "stats": stats})
        return 0
    pools = load_pools()
    result = process(days, state, market, pools, dry=args.dry_run)
    # process 안에서 만든 경고(풀 재선정·신호일 점프 등)도 data_flags.csv 에 남긴다
    flags = list(flags) + list(result.get("flags", []))
    if args.dry_run:
        print(json.dumps({"days": result["days"], "rows": result["rows"],
                          "orders": result["orders"], "signals": result["signals"],
                          "flags": flags[:20]}, ensure_ascii=False, indent=2))
        return 0

    # ---- 기록
    existing = read_csv(DAILY_CSV, DAILY_COLS)
    have = set(existing["date"]) if len(existing) else set()
    append_rows(DAILY_CSV, DAILY_COLS, [r for r in result["rows"] if r["date"] not in have])
    append_rows(TRADE_CSV, TRADE_COLS, result["fills"])
    append_rows(MISSED_CSV, MISSED_COLS, result["missed"])
    append_rows(SIGNAL_CSV, SIGNAL_COLS, result.get("signal_rows", []))
    append_flags(flags)
    last_day = result["days"][-1]
    holdings = read_csv(HOLDINGS_CSV, HOLDING_COLS)
    if len(holdings):
        holdings = holdings[holdings["date"] != last_day]
    holdings.to_csv(HOLDINGS_CSV, index=False, encoding="utf-8") if len(holdings) else None
    append_rows(HOLDINGS_CSV, HOLDING_COLS, result["holdings"])
    for path, cols in ((TRADE_CSV, TRADE_COLS), (MISSED_CSV, MISSED_COLS),
                       (SIGNAL_CSV, SIGNAL_COLS), (FLAGS_CSV, FLAG_COLS)):
        if not path.exists():
            path.write_text(",".join(cols) + "\n", encoding="utf-8")
    write_json(PENDING_JSON, {
        "exp_id": EXP, "as_of": last_day, "signal_date": state.get("last_signal_date"),
        "target": state["books"]["STRATEGY"]["target"],
        "orders": state["books"]["STRATEGY"]["pending"],
        "note": "다음 거래일 09:00 시가(MOO) 체결 대기. DAY 주문 — 미체결 시 전략이 재발행.",
    })
    write_json(STATE_PATH, strip_state(state))
    write_manifest(date.fromisoformat(last_day))
    report = None
    if date.fromisoformat(last_day).weekday() == 4:
        report = write_weekly_report(state, date.fromisoformat(last_day), market)
    if report:
        try:
            runlog_report = str(report.relative_to(ROOT))
        except ValueError:
            runlog_report = str(report)
    else:
        runlog_report = None

    sealed: dict = {}
    if not args.no_seal:
        sealed = seal_day(date.fromisoformat(last_day))
        upgrade(limit=6)
    if not args.no_commit:
        msg = (f"forward(5-1호): {last_day} 일일 기록 — "
               f"NAV {result['rows'][-1]['nav_index']:,.2f}, 체결 {len(result['fills'])}건, "
               f"신호 {'있음' if result['signals'] else '없음'}")
        commit = git_sync(msg, push=not args.no_push)
    else:
        commit = {"commit": "", "pushed": False, "note": "--no-commit"}
    runlog = {"date": last_day, "mode": "init" if getattr(args, "init", False) else "run", "days": result["days"],
              "stats": stats, "fills": len(result["fills"]), "missed": len(result["missed"]),
              "flags": len(flags), "signals": result["signals"], "pending": len(result["orders"] or []),
              "sealed": sealed, "commit": commit, "report": runlog_report,
              "at": datetime.now(KST).isoformat(timespec="seconds")}
    _write_runlog(runlog)
    print(json.dumps({k: v for k, v in runlog.items() if k != "stats"}, ensure_ascii=False, indent=2))
    return 0


def _write_runlog(entry: dict) -> None:
    RUNLOG_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with RUNLOG_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def strip_state(state: dict) -> dict:
    return {k: v for k, v in state.items() if not k.startswith("_")}


def cmd_init(args) -> int:
    start = date.fromisoformat(args.date) if args.date else kst_today()
    if STATE_PATH.exists() and not args.force:
        print(f"[오류] 이미 기동됨({STATE_PATH}). 재초기화는 --force.", file=sys.stderr)
        return 2
    state = new_state(start)
    state["pool_year"] = start.year
    write_json(STATE_PATH, state)
    write_json(CONFIG_PATH, {
        "exp_id": EXP, "seed": SEED, "top_n": TOP_N, "hurdle": HURDLE, "use_absolute": True,
        "lookback_days": LOOKBACK_DAYS, "slippage": SLIPPAGE, "commission": 0.00015,
        "dividend_tax": 0.154, "liquidity_cap_pct": LIQ_PCT,
        "start_date": str(start), "rebalance": "month_end_signal_next_open",
        "benchmark_weights": {"KOSPI": 20 / 30, "KOSDAQ": 10 / 30},
        "spec_locked_by": "spec.lock (EXP-2026-005-1)", "created_at": str(start),
    })
    print(f"[init] {start} 기동 준비 — 데이터 수집·첫 기록을 진행한다.")
    args.init = True
    return cmd_run(args)


def cmd_seal(args) -> int:
    """이미 기록된 마지막 날짜를 (재)봉인하고 커밋한다 — 캘린더 장애·커밋 실패 복구용."""
    state = read_json(STATE_PATH)
    if state is None or not state.get("last_processed_date"):
        print("[오류] 기록된 날짜가 없다.", file=sys.stderr)
        return 2
    day = date.fromisoformat(args.date or state["last_processed_date"])
    write_manifest(day)
    sealed = seal_day(day)
    up = {} if args.no_seal else upgrade(limit=6)
    commit = {"commit": "", "pushed": False, "note": "--no-commit"} if args.no_commit else git_sync(
        f"forward(5-1호): {day} 봉인 — OTS {len(sealed['sealed'])}건",
        push=not args.no_push)
    print(json.dumps({"date": str(day), "sealed": sealed, "upgrade": up, "commit": commit},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_status(args) -> int:
    state = read_json(STATE_PATH)
    if state is None:
        print("state.json 없음(미기동)")
        return 1
    daily = read_csv(DAILY_CSV, DAILY_COLS)
    strat = state["books"]["STRATEGY"]
    print(json.dumps({
        "exp_id": EXP, "start_date": state["start_date"],
        "last_processed_date": state["last_processed_date"],
        "last_signal_date": state["last_signal_date"],
        "rows": len(daily) if len(daily) else 0,
        "cash": strat["cash"], "target": strat["target"],
        "positions": strat["positions"], "pending": strat["pending"],
        "bh_buy_year": state["books"]["BH"].get("buy_year"),
        "nav_index": daily["nav_index"].iloc[-1] if len(daily) else None,
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_verify(args) -> int:
    man = read_json(OTS_MANIFEST, {"items": []})
    bad = 0
    rows = []
    for i in man.get("items", []):
        path = EXP_DIR / i["file"]
        ots = EXP_DIR / i["ots"] if i.get("ots") else None
        if ots is None or not ots.exists():
            rows.append({"date": i["date"], "file": i["file"], "ok": False, "why": "ots 없음"})
            bad += 1
            continue
        res = otstamp.verify_file(path, ots)
        rows.append({"date": i["date"], "file": i["file"], "ok": res["ok"],
                     "bitcoin": res["bitcoin_attested"], "pending": len(res["pending"])})
        bad += 0 if res["ok"] else 1
    print(json.dumps({"items": rows[-20:], "failed": bad, "total": len(rows)}, ensure_ascii=False, indent=2))
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP-2026-005-1 실시간 포워드 테스트 실행기")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--date", default=None, help="기준일 YYYY-MM-DD (기본: 오늘 KST)")
        p.add_argument("--no-fetch", action="store_true", help="캐시 데이터만 사용")
        p.add_argument("--no-events", action="store_true", help="Yahoo 기업행위 수집 생략")
        p.add_argument("--no-seal", action="store_true", help="OTS 봉인 생략")
        p.add_argument("--no-commit", action="store_true", help="Git 커밋 생략")
        p.add_argument("--no-push", action="store_true", help="Git 푸시 생략")
        p.add_argument("--dry-run", action="store_true", help="파일을 쓰지 않고 결과만 출력")

    i = sub.add_parser("init", help="최초 기동(기준일 기록)")
    common(i)
    i.add_argument("--force", action="store_true")
    i.set_defaults(func=cmd_init)
    r = sub.add_parser("run", help="오늘(또는 밀린 거래일) 처리")
    common(r)
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("status", help="현재 장부 요약")
    s.set_defaults(func=cmd_status)
    v = sub.add_parser("verify", help=".ots 증명 검증")
    v.set_defaults(func=cmd_verify)
    s2 = sub.add_parser("seal", help="마지막 기록 날짜를 (재)봉인·커밋")
    s2.add_argument("--date", default=None)
    s2.add_argument("--no-seal", action="store_true")
    s2.add_argument("--no-commit", action="store_true")
    s2.add_argument("--no-push", action="store_true")
    s2.set_defaults(func=cmd_seal)
    a = ap.parse_args()
    return a.func(a)


# ─────────────────────────────────────────────────────────────
# career-archive(비공개 기록소) 수치 동기화 훅 — 2026-12-13
# 정산이 끝나면 기록소의 CASE.md AUTO 블록·MILESTONES 1줄·portfolio.html 을 갱신한다.
# 이 훅이 실패해도 정산 결과에는 영향을 주지 않는다(예외를 삼킨다).
def _career_archive_sync() -> None:
    try:
        import pathlib as _pl
        import subprocess as _sp
        for _up in list(_pl.Path(__file__).resolve().parents)[:5]:
            _script = _up / "career-archive" / "scripts" / "sync_metrics.py"
            if _script.exists():
                _sp.run([sys.executable, str(_script), "--commit"],
                        cwd=str(_script.parents[1]), capture_output=True,
                        timeout=150, check=False)
                return
    except Exception:
        pass


if __name__ == "__main__":
    _rc = main()
    if "--dry-run" not in sys.argv:
        _career_archive_sync()
    sys.exit(_rc)
