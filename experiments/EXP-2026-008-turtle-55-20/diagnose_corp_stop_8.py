"""EXP-2026-008 사후 진단 — 권리락일 2N 손절가 조정의 영향(판정 미사용).

동결 spec A3는 2N 손절을 "진입 체결가 기준 고정(이후 갱신 없음)"으로 적었다. 그런데
방법론 §2.4는 액면분할·무상증자 권리락일에 보유 수량 ×비율·평균단가 ÷비율로 조정하라고
한다. primary 구현은 손절가를 원주가 그대로 고정해, 보유 중 분할이 난 4건에서 권리락일
다음 날 '가짜 2N 손절'이 났다(056190 2017-06-14, 035720 2021-04-15, 096530 2021-04-23,
247540 2022-06-27 — 모두 실현손익 +). 이 스크립트는 손절가·N을 권리락 비율로 조정했을
때 IS 결과가 얼마나 달라지는지 **참고로만** 측정한다. 동결 규칙·판정·n_trials는 바꾸지
않는다.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import run_experiment_8 as R  # noqa: E402
from engine import metrics as M  # noqa: E402
from engine.execution import ExecutionContext  # noqa: E402
from engine.portfolio import PortfolioEngine  # noqa: E402
from strategy_turtle import TurtleConfig, TurtleDonchianPIT  # noqa: E402


def main() -> None:
    start, end = R.WINDOWS["IS"]
    calendar = R.load_calendar()
    prior = [d for d in calendar if d < start]
    signal_day = prior[-1]
    bars = {t: R.build_bars(t, calendar, signal_day, end) for t in R.ALL_TICKERS}
    ctx = {t: ExecutionContext(market=R.MARKETS[t], instrument="STOCK", slippage_rate=0.0005)
           for t in R.ALL_TICKERS}
    actions = R.load_actions()
    engine = PortfolioEngine(bars, calendar=[d for d in calendar if signal_day <= d <= end],
                             cash=R.SEED, ctx=ctx, mode="cash_pool", corporate_actions=actions,
                             liquidity_caps=R.liquidity_caps(bars))
    cfg = TurtleConfig(seed=R.SEED, fast=55, slow=20, top_n=10, atr_mult=2.0, channel="hl",
                       adjust_corp=True)
    feats = R.build_all_features(cfg)
    corp_ratios: dict[str, dict[date, float]] = {}
    for a in actions:
        if a.type in {"SPLIT", "BONUS", "REVERSE_SPLIT", "CAPITAL_REDUCTION", "MERGER"} and a.ratio:
            corp_ratios.setdefault(a.ticker, {})[a.date] = a.ratio
    strat = TurtleDonchianPIT(cfg, R.ALL_TICKERS, calendar, R.POOL_BY_YEAR, feats, corp_ratios)
    result = engine.run(strat)
    daily = pd.DataFrame(result.daily)
    dates = [d for d in daily["date"]]
    eq = daily["equity"].astype(float).tolist()
    trades = pd.DataFrame(result.fills)
    sell_reasons: dict[str, int] = {}
    for f in result.fills:
        if f["side"] == "SELL":
            sell_reasons[f["reason"]] = sell_reasons.get(f["reason"], 0) + 1
    bh = R.run_bh("IS")
    bh_eq = bh["equity"].astype(float).tolist()[-len(eq):]
    out = {
        "note": "사후 진단(판정 미사용): 권리락일 stop_price·pending_n ÷ ratio 조정",
        "total_return": M.total_return(eq), "cagr": M.cagr(eq, dates),
        "mdd": M.max_drawdown(eq)["mdd"], "sharpe": M.sharpe(M.daily_returns(eq)),
        "trades": int(len(trades[trades["side"] == "SELL"])) if not trades.empty else 0,
        "reasons": sell_reasons,
        "bh_cagr": M.cagr(bh_eq, dates), "bh_sharpe": M.sharpe(M.daily_returns(bh_eq)),
        "bh_mdd": M.max_drawdown(bh_eq)["mdd"],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    (HERE / "diagnostic_corp_stop_IS.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")


if __name__ == "__main__":
    main()
