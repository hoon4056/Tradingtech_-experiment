"""EXP-2026-011 52주 신고가 근접도 모멘텀(11호) — 동결 전 데이터·신호 점검(수익률 미확인).

수익률·성과는 일절 계산하지 않고, 월별 적격 종목 수·예상 교체 건수·동률·중첩률 진단만 확인한다.
- F1(기술적 정지 예외) 반영 전/후 적격 종목 수 비교
- F2 동률(1차 T일 거래대금 → 2차 252일 수익률 → 3차 코드) 반영 컷오프 동률 월 수
- 배당락 진단: 가격지수 NTH vs 총수익(배당 반영) NTH 상위 10 중첩률 (판정 미사용)
사용: python3 experiments/EXP-2026-011-52w-high-momentum/precheck_11.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import run_experiment_11 as R  # noqa: E402

CAL = R.load_calendar()
POS = {d: i for i, d in enumerate(CAL)}
FEATS = R.build_all_features()
POOL_BY_YEAR = R.POOL_BY_YEAR
CAND = R.CAND

sig_days = [CAL[i] for i in range(len(CAL) - 1)
            if (CAL[i + 1].year, CAL[i + 1].month) != (CAL[i].year, CAL[i].month)]
is_sig = [d for d in sig_days if date(2016, 11, 1) <= d <= date(2025, 10, 31)]
oos_sig = [d for d in sig_days if date(2025, 11, 1) <= d <= date(2026, 10, 31)]
print(f"신호일 IS {len(is_sig)} ({is_sig[0]}~{is_sig[-1]}) OOS {len(oos_sig)} ({oos_sig[0]}~{oos_sig[-1]})")


def rank(pool, i, window=252, high_source="close", abs_mom=False):
    key = "nth_high" if high_source == "high" else "nth"
    out = []
    for t in pool:
        f = FEATS[t]
        if not bool(f["traded"][i]):
            continue
        s = float(f[f"{key}_{window}"][i])
        if not np.isfinite(s):
            continue
        if abs_mom:
            r = float(f[f"ret_{window}"][i])
            if not np.isfinite(r) or r <= 0:
                continue
        v = float(f["value"][i])
        v = v if np.isfinite(v) else 0.0
        r = float(f[f"ret_{window}"][i])
        r = r if np.isfinite(r) else -np.inf
        out.append((t, s, v, r))
    out.sort(key=lambda x: (-round(x[1], 9), -x[2], -round(x[3], 9), x[0]))
    return out


def month_stats(days, top_n=10, window=252, high_source="close", abs_mom=False):
    elig, ties, cutoff_ties, exits, targets = [], [], [], 0, []
    prev = None
    first = None
    for d in days:
        i = POS[d]
        pool = POOL_BY_YEAR[CAL[i + 1].year]
        rk = rank(pool, i, window, high_source, abs_mom)
        elig.append(len(rk))
        if sum(1 for x in rk if abs(x[1] - 1.0) < 1e-12) >= 2:
            ties.append(d)
        if len(rk) > top_n and round(rk[top_n - 1][1], 9) == round(rk[top_n][1], 9):
            cutoff_ties.append(d)
        tgt = [x[0] for x in rk[:top_n]]
        targets.append(len(tgt))
        if first is None:
            first = [(t, CAND[t]["Name"], round(s, 4)) for t, s, v, r in rk[:top_n]]
        if prev is not None:
            exits += len(set(prev) - set(tgt))
        prev = tgt
    return {"n": len(days), "elig_min": min(elig), "elig_max": max(elig),
            "elig_avg": round(float(np.mean(elig)), 1),
            "tie_ge2_months": len(ties), "cutoff_tie_months": len(cutoff_ties),
            "expected_exits": exits, "first": first}


for label, days in (("IS", is_sig), ("OOS", oos_sig)):
    st = month_stats(days)
    print(f"[P {label}]", json.dumps(st, ensure_ascii=False))
    print(f"  첫 신호 목표 10: " + ", ".join(f"{n}({s})" for _, n, s in st["first"]))

# 민감도별 IS 예상 이탈
for code, kw in (("S1_n5", dict(top_n=5)), ("S2_n15", dict(top_n=15)),
                 ("S3_high252", dict(high_source="high")),
                 ("S4_window126", dict(window=126)),
                 ("S5_absmom", dict(abs_mom=True))):
    st = month_stats(is_sig, **kw)
    print(f"[{code} IS] elig {st['elig_min']}~{st['elig_max']} cutoff_ties {st['cutoff_tie_months']} "
          f"expected_exits {st['expected_exits']}")

# F1 적용 전(거래정지 0일 strict)과 적용 후 적격 수 비교: 기술적 정지가 창에 걸린 (월,종목) 수
tech = {t: FEATS[t]["technical_halt"] for t in FEATS if FEATS[t]["technical_halt"].any()}
print("기술적 정지 마스크 종목:", {t: int(m.sum()) for t, m in tech.items()})
# 전(strict) 계산: 별도로 raw volume>0 전수 조건을 창에 만족하는 종목 수
raw_cache = {}
for t in FEATS:
    raw = R.load_raw(t)
    vb = {d.date(): v for d, v in zip(raw["date"], raw["volume"])}
    raw_cache[t] = np.array([vb.get(d, np.nan) for d in CAL], dtype=float)
diffs = []
for d in is_sig:
    i = POS[d]
    pool = POOL_BY_YEAR[CAL[i + 1].year]
    n_new = n_old = 0
    for t in pool:
        f = FEATS[t]
        if not bool(f["traded"][i]):
            continue
        vv = raw_cache[t][i - 251: i + 1]
        ok_old = bool(np.isfinite(vv).all() and (vv > 0).all())
        ok_new = bool(np.isfinite(f["nth_252"][i]))
        n_old += ok_old
        n_new += ok_new
    if n_new != n_old:
        diffs.append((str(d), n_old, n_new))
print("F1 전/후 적격 수가 달라진 신호 월 수:", len(diffs), "예:", diffs[:8])

# 배당락 진단: 총수익(배당 재투자 가정) 기준 NTH와 가격 NTH 상위 10 중첩률 (IS, 판정 미사용)
ca = pd.read_csv(HERE / "corporate_actions.csv", dtype=str).fillna("")
div = defaultdict(dict)
for r in ca.itertuples():
    if r.type == "DIVIDEND" and r.cash_per_share:
        div[r.ticker][pd.Timestamp(r.date).date()] = float(r.cash_per_share)
tr_nth = {}
for t in FEATS:
    raw = R.load_raw(t)
    px = FEATS[t]["px_close"].copy()
    # 분할조정 가격지수에 배당을 배당락일 종가 기준으로 재투자한 총수익 지수(진단용)
    dv = div.get(t, {})
    tr = np.full(len(CAL), np.nan)
    ratio = 1.0
    prev_raw = None
    by_day = {d.date(): c for d, c in zip(raw["date"], raw["close"])}
    s = pd.Series(px)
    tr = s.copy()
    # px_close는 분할만 조정. 배당락 하락을 보정: 일별 수익률에 배당수익률(배당/전일종가) 가산
    vals = px.copy()
    fac = vals / np.array([by_day.get(d, np.nan) for d in CAL], dtype=float)
    for k in range(1, len(CAL)):
        d = CAL[k]
        if d in dv and np.isfinite(vals[k - 1]) and np.isfinite(fac[k]):
            div_adj = dv[d] * fac[k]  # 분할조정 단위 배당
            if vals[k - 1] > 0:
                vals[k] = vals[k] + div_adj if False else vals[k]
    # simpler: build TR from returns
    r = np.full(len(CAL), np.nan)
    for k in range(1, len(CAL)):
        if not (np.isfinite(px[k]) and np.isfinite(px[k - 1]) and px[k - 1] > 0):
            continue
        rr = px[k] / px[k - 1] - 1.0
        d = CAL[k]
        if d in dv and np.isfinite(fac[k]):
            rr += dv[d] * fac[k] / px[k - 1]
        r[k] = rr
    tr = np.full(len(CAL), np.nan)
    run = 1.0
    first = np.argmax(np.isfinite(px))
    tr[first] = 1.0
    for k in range(first + 1, len(CAL)):
        if np.isfinite(r[k]):
            run *= (1 + r[k])
        tr[k] = run
    tr_nth[t] = tr

ov = []
for d in is_sig:
    i = POS[d]
    pool = POOL_BY_YEAR[CAL[i + 1].year]
    a = [x[0] for x in rank(pool, i)[:10]]
    rr = []
    for t in pool:
        if not bool(FEATS[t]["traded"][i]):
            continue
        tr = tr_nth[t]
        seg = tr[i - 251: i + 1]
        if not np.isfinite(seg).all() or not np.isfinite(tr[i]):
            continue
        rr.append((t, tr[i] / np.max(seg)))
    rr.sort(key=lambda x: (-round(x[1], 9), x[0]))
    b = [x[0] for x in rr[:10]]
    ov.append(len(set(a) & set(b)) / max(1, min(len(a), len(b))))
print(f"배당락 진단: 가격 vs 총수익 NTH 상위10 평균 중첩률 {np.mean(ov)*100:.1f}% (최소 {np.min(ov)*100:.0f}%)")
