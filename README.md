# Trading Strategy Lab

한국 증시(KOSPI·KOSDAQ)에서 실존하는 주식 매매기법을 **원형 그대로** 백테스트하고, 통과한 기법만 실시간 포워드 테스트로 승격해 검증하는 공개 실험실입니다.

- 모든 실험은 [`METHODOLOGY.md`](METHODOLOGY.md)(v1.0.2)를 따릅니다.
- 모든 실험은 결과 원장인 `report.md`와 함께, **논문처럼 줄글로 풀어 쓴 해설 리포트 `research_report.md`**를 남깁니다.
- 백테스트와 포워드 기록은 코드·데이터 해시·OpenTimestamps로 사후 조작을 차단합니다.
- 실패한 실험도 [`MASTER_COMPARISON.md`](MASTER_COMPARISON.md)에 남깁니다.
- 같은 기법의 유니버스·파라미터·기간만 바꾼 변형 실험은 원 실험 ID 뒤에 하이픈 번호를 붙입니다 — `EXP-2026-005-1`(**5-1호**), `5-2
호` … (방법론 §7).

## 상태

| 항목 | 값 |
|---|---|
| 방법론 | v1.0.3 (2026-12-07, 변형 실험 명명 규칙 `5-1` 추가 — 설계·판정 기준 불변) |
| 진행 중 실험 | 없음 (백테스트) · **포워드 운영 중: 5-1호** |
| 1호 실험 | EXP-2026-001 후지모토 시게루 분할 매수·매도 — **기각**(§8.1 조건 1·3·7 미달) · [해설 리포트](experiments/EXP-2026-001-fujimoto-split/research_report.md) · [기술 보고서](experiments/EXP-2026-001-fujimoto-split/report.md) |
| 1호 변형 | EXP-2026-001R 재진입 허용 — **기각** · 같은 해설 리포트 9·10장 |
| 2호 실험 | EXP-2026-002 후지모토 분할매매 — 공용 현금풀·30종목 — **기각**(IS CAGR −1.76% < B&H −0.01%) · [해설 리포트](experiments/EXP-2026-002-fujimoto-pool/research_report.md) · [기술 보고서](experiments/EXP-2026-002-fujimoto-pool/report.md) |
| 3호 실험 | EXP-2026-003 래리 윌리엄스 변동성 돌파(K=0.5)·30종목 — **기각**(IS CAGR −23.61% < B&H −0.01%, 원인은 비용: 신호 +0.10%/거래 vs 비용 0.52%/거래) · [해설 리포트](experiments/EXP-2026-003-williams-breakout/research_report.md) · [기술 보고서](experiments/EXP-2026-003-williams-breakout/report.md) |
| 4호 실험 | EXP-2026-004 게리 안토니오 듀얼 모멘텀 — 30종목 상위 5·월 1회 교체 — **기각**(IS CAGR +12.83% > B&H −0.01%·지수 +5.30%, MDD −53.41%, **청산 45건 < 60건**으로 §8.1-3 미달) · [해설 리포트](experiments/EXP-2026-004-dual-momentum/research_report.md) · [기술 보고서](experiments/EXP-2026-004-dual-momentum/report.md) |
| 5호 실험 | EXP-2026-005 게리 안토니오 듀얼 모멘텀 — **10년 확장·연 1회 PIT 유니버스**(146종목) — **기각**(IS CAGR −3.86% < B&H +5.01%·지수 +7.11%, MDD −88.33%, 청산 155건으로 표본은 충족. 봉인 OOS −27.33%) · [해설 리포트](experiments/EXP-2026-005-dual-momentum-10y/research_report.md) · [기술 보고서](experiments/EXP-2026-005-dual-momentum-10y/report.md) |
| 5-1호 실험 | EXP-2026-005-1 게리 안토니오 듀얼 모멘텀 — **10년·시가총액 상위 PIT 유니버스**(85종목) — **승격**(IS CAGR +13.17% > B&H +7.61%·지수 +7.11%, MDD −63.68%·Calmar 0.207 > B&H 0.161, 청산 124건. 봉인 OOS −12.09% — §8.1-6은 구조만 보므로 성과와 별개로 공시) · [해설 리포트](experiments/EXP-2026-005-1-dual-momentum-mcap-10y/research_report.md) · [기술 보고서](experiments/EXP-2026-005-1-dual-momentum-mcap-10y/report.md) |
| 6호 실험 | EXP-2026-006 IBS 되돌림(Internal Bar Strength) — 200일선 위·IBS≤0.20 매수, IBS≥0.80/5거래일 청산·10슬롯 — **기각**(IS CAGR −2.67% < B&H +7.11%·지수 +5.30%, MDD −42.45% > B&H −30.72%로 §8.1-1·2 미달. 거래당 원시 기대 +0.420% vs 비용 0.478%→순 −0.054%. 봉인 OOS +5.47%는 참고) · [해설 리포트](experiments/EXP-2026-006-ibs-mean-reversion/research_report.md) · [기술 보고서](experiments/EXP-2026-006-ibs-mean-reversion/report.md) |
| 7호 실험 | EXP-2026-007 월말·월초 수급 효과(Turn of the Month) — −1일 시가 매수·+4일 시가 매도·30종목 균등·달력 신호 — **기각**(IS CAGR −2.03% < B&H +7.11%·지수 +5.30%, Sharpe −0.14 < 0.43로 §8.1-1 미달. 창당 원시 +0.360% < 비용 0.502% → 순 −0.142%·t −0.34. MDD −15.93%로 §8.1-2는 충족. 봉인 OOS −1.70%는 참고) · [해설 리포트](experiments/EXP-2026-007-turn-of-the-month/research_report.md) · [기술 보고서](experiments/EXP-2026-007-turn-of-the-month/report.md) |
| 8호 실험 | EXP-2026-008 **터틀 55/20 돈치안 돌파**(Turtle System 2) — 55일 고가 돌파 매수·20일 저가/2N 손절·10슬롯·연 1회 PIT 시총 상위 30 — **기각**(IS CAGR +2.11% < B&H +7.61%·지수 +7.11%, Sharpe 0.209 < 0.471로 §8.1-1 미달. MDD −32.82% ≤ B&H −47.31%로 §8.1-2 충족·청산 421건. 손절 227건 −170.4M vs 20일 저가 186건 +152.8M. 봉인 OOS +19.25%는 참고. **2026-12-25 NotebookLM 1차 설계 감사·3차 결과 감사 회수·공식 기록 적재 완료** — `audit.md` §10) · [해설 리포트](experiments/EXP-2026-008-turtle-55-20/research_report.md) · [기술 보고서](experiments/EXP-2026-008-turtle-55-20/report.md) |
| 9호 실험 | EXP-2026-009 **댄 쟁거식 하락 추세선 돌파 + 절반 익절(A/B 비교)** — 고점 2개를 이은 하락 추세선을 거래량(20일 평균 1.5배)과 함께 종가 돌파→T+1 시가 매수, **A** 상승 추세선 이탈 전량 vs **B** +5.8% 절반 익절 + 잔여 추세선 이탈, 공통 −8% 손절·10슬롯·8호와 동일 PIT 시총 상위 30 — **Exit A·Exit B 모두 기각**(§8.1-1 미달: A IS CAGR +1.38%·Sharpe 0.175, B +0.53%·0.105 vs B&H +7.61%·0.471. 진입 540/540 완전 동일. 승률은 로트 33.0%→50.6%·포지션 33.6%→39.3%로 올랐으나 거래당 기대값 +1,071원→−4,853원 — **승률은 올랐고 돈은 줄었다**. 청산 538·540건, 총비용 29.4·28.6M(시드의 29%), 봉인 OOS A +4.39%·B −1.20%는 참고) · [해설 리포트](experiments/EXP-2026-009-zanger-trendline-ab/research_report.md) · [기술 보고서](experiments/EXP-2026-009-zanger-trendline-ab/report.md) |
| 10호 실험 | EXP-2026-010 **저변동성 이상현상(Low Volatility Anomaly)** — 직전 252거래일 실현변동성 하위 10종목·월 1회 리밸런싱·교체만·5-1·8·9호와 동일 PIT 시총 상위 30 — **기각**(§8.1-1 미달: IS CAGR +6.22%·Sharpe 0.433 < B&H +7.61%·0.471. IS MDD −45.50% ≤ −47.31%·청산 67건·실행실패 1.88%·비용 4.69%. 봉인(관측) OOS +32.17%는 참고. 민감도 6종 중 126일 창 Sharpe 0.520·60일 창 0.498만 B&H를 소폭 상회) · [해설 리포트](experiments/EXP-2026-010-low-volatility/research_report.md) · [기술 보고서](experiments/EXP-2026-010-low-volatility/report.md) |
| 11호 실험 | EXP-2026-011 **52주 신고가 근접도 모멘텀(Nearness to 52-Week High)** — George & Hwang (2004, JF): 직전 252거래일 최고가 대비 현재 종가 근접도(NTH) 상위 10종목·월 1회 리밸런싱·교체만·5-1·8·9·10호와 동일 PIT 시총 상위 30 — **기각**(§8.1-2 미달: IS MDD −52.69% > B&H −47.31%·Calmar 0.158 < B&H 0.161. **§8.1-1은 충족**: IS CAGR +8.32% > B&H +7.61%·Sharpe 0.488 > 0.471, 총 +105.23%. 청산 302건·실행실패 0.48%·비용 20.24%. 봉인(관측) OOS −6.53%(B&H −11.65%)는 참고. 민감도 중 126일 창 S4 CAGR +11.23%·Sharpe 0.618·Calmar 0.231) · [해설 리포트](experiments/EXP-2026-011-52w-high-momentum/research_report.md) · [기술 보고서](experiments/EXP-2026-011-52w-high-momentum/report.md) |
| 엔진 | `engine/` (단위 테스트 206개 통과 — IBS 되돌림 15개·TOM 12개·터틀 12개·쟁거 13개·저변동성 12개·52주 신고가 17개 포함. 날짜별 유동성 슬리피지 `slippage_schedule` 옵션 추가, 기존 동작 불변) |
| 포워드 테스트 | **5-1호** 실시간 운용 — 2026-12-08 기동, 가상 시드 1억 원 · 월말 신호·익일 시가 체결 · 매일 OpenTimestamps 봉인 · [일별 장부](forward/EXP-2026-005-1/daily_equity.csv) · [운영 규칙](forward/README.md) |

## 읽는 순서

숫자와 용어가 낯설다면 **해설 리포트**부터 읽으세요. 실험 하나를 논문 한 편처럼 배경부터 결론까지 줄글로 풀어 쓴 글입니다.

1. [EXP-2026-011 해설 리포트](experiments/EXP-2026-011-52w-high-momentum/research_report.md) — **신고가 문턱에 오래 서 있는 종목**(52주 신고가 근접도 모멘텀 10년 시험·11호)
2. [EXP-2026-010 해설 리포트](experiments/EXP-2026-010-low-volatility/research_report.md) — **조용한 종목이 오래 버티는가**(저변동성 이상현상 10년 시험·10호)
3. [EXP-2026-009 해설 리포트](experiments/EXP-2026-009-zanger-trendline-ab/research_report.md) — **추세선을 넘은 뒤, 절반만 먼저 챙기면**(댄 쟁거식 하락 추세선 돌파 + 절반 익절 A/B·9호)
4. [EXP-2026-008 해설 리포트](experiments/EXP-2026-008-turtle-55-20/research_report.md) — **55일 고점의 깃발을 넘으면 따라오르고, 20일 저점을 밟으면 내려온다**(터틀 추세추종·8호)
5. [EXP-2026-007 해설 리포트](experiments/EXP-2026-007-turn-of-the-month/research_report.md) — **달력이 넘어가는 나흘의 프리미엄은 비용의 벽을 넘지 못한 기록**(월말·월초 수급 효과·7호)
6. [EXP-2026-006 해설 리포트](experiments/EXP-2026-006-ibs-mean-reversion/research_report.md) — **하루의 되돌림은 있었지만 세금과 슬리피지가 먼저 가져간 기록**(IBS 되돌림·6호)
7. [EXP-2026-005-1 해설 리포트](experiments/EXP-2026-005-1-dual-momentum-mcap-10y/research_report.md) — **유니버스만 바꿨더니 기법이 살아난 기록**(5호의 기각이 기법 탓인지 유니버스 탓인지에 대한 직접 답)
8. [EXP-2026-005 해설 리포트](experiments/EXP-2026-005-dual-momentum-10y/research_report.md) — 4호의 성공이 표본의 운이었음을 10년으로 늘려 밝힌 기록 (요약·목차 포함)
9. [EXP-2026-004 해설 리포트](experiments/EXP-2026-004-dual-momentum/research_report.md) — 한 달에 한 번 손대는 모멘텀이 어디서 이기고 어디서 무너졌는지 (요약·목차 포함)
10. [EXP-2026-003 해설 리포트](experiments/EXP-2026-003-williams-breakout/research_report.md) — 하루 한 번 사고파는 단타가 비용에 어떻게 잡아먹히는지 (요약·목차 포함)
11. [EXP-2026-002 해설 리포트](experiments/EXP-2026-002-fujimoto-pool/research_report.md) — 30종목·공용 현금풀로 넓혀도 왜 지수를 못 이겼는지 (요약·목차 포함)
12. [EXP-2026-001 해설 리포트](experiments/EXP-2026-001-fujimoto-split/research_report.md) — 후지모토 기법을 7종목에 적용한 첫 기록
13. [EXP-2026-011 기술 보고서](experiments/EXP-2026-011-52w-high-momentum/report.md) · [EXP-2026-010 기술 보고서](experiments/EXP-2026-010-low-volatility/report.md) · [EXP-2026-009 기술 보고서](experiments/EXP-2026-009-zanger-trendline-ab/report.md) · [EXP-2026-008 기술 보고서](experiments/EXP-2026-008-turtle-55-20/report.md) · [EXP-2026-007 기술 보고서](experiments/EXP-2026-007-turn-of-the-month/report.md) · [EXP-2026-006 기술 보고서](experiments/EXP-2026-006-ibs-mean-reversion/report.md) · [EXP-2026-005-1 기술 보고서](experiments/EXP-2026-005-1-dual-momentum-mcap-10y/report.md) · [EXP-2026-005 기술 보고서](experiments/EXP-2026-005-dual-momentum-10y/report.md) · [EXP-2026-004 기술 보고서](experiments/EXP-2026-004-dual-momentum/report.md) · [EXP-2026-003 기술 보고서](experiments/EXP-2026-003-williams-breakout/report.md) · [EXP-2026-002 기술 보고서](experiments/EXP-2026-002-fujimoto-pool/report.md) · [EXP-2026-001 기술 보고서](experiments/EXP-2026-001-fujimoto-split/report.md) — 표·수치·감사 기록의 원장
14. [방법론](METHODOLOGY.md) — 모든 실험이 따르는 규칙(헌장)

## 구조

```
METHODOLOGY.md          실험 헌장
MASTER_COMPARISON.md    모든 실험의 단일 비교표
AUDIT.md                방법론 감사 기록(제미나이 Pro 3회)
templates/              실험 설계서·기술 보고서·해설 리포트·노트북 템플릿
engine/                 공통 비용·체결·지표·데이터 엔진
tests/                  엔진 단위 테스트
experiments/{EXP-ID}/   실험별 설계서·로그·지표·기술 보고서(report.md)·해설 리포트(research_report.md)
forward/                포워드 테스트 운영 도구(실행기·유니버스 재선정·OTS) + forward/{EXP-ID}/ 일별 기록
docs/                   데이터 사전·지표 정의
```

## 빠른 시작

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest -q

# 데이터 확인(예: 삼성전자 원주가)
python3 -c "from engine.data import fetch_ohlcv; print(fetch_ohlcv('005930','20260102','20260110').tail())"
```

## 실시간 포워드 테스트

백테스트를 통과해 승격한 기법만 실시간으로 돌립니다. 지금은 **5-1호**(`EXP-2026-005-1`) 하나입니다.

- **2026-12-08 기동**, 가상 시드 1억 원, NAV 지수 1,000 기준. 초기 상태는 현금 100% — 이 기법은
  월 마지막 거래일에만 신호를 내므로 첫 신호는 **2026-12-30 종가**, 첫 체결은 **2027-01-04 시가**입니다.
- 평일 15:45에 그날 확정 종가로 신호·평가를 계산하고 다음 거래일 시가 주문을 만듭니다.
- 매일 `daily_equity.csv`·`trade_log.csv`·`manifest.json`을 **OpenTimestamps**로 봉인하고 Git에 커밋합니다.
  사후에 숫자를 고치면 해시가 깨져 드러납니다.
- 운영 규칙·파일 구조·한계: [`forward/README.md`](forward/README.md)

## 새 실험 절차

1. `experiments/EXP-YYYY-NNN-slug/spec.md`를 `templates/SPEC_TEMPLATE.md`로 작성한다.
2. `python3 -c "from engine.ledger import freeze_spec; print(freeze_spec('experiments/EXP-YYYY-NNN-slug/spec.md'))"`로 스펙을 동결한다.
3. 데이터 스냅샷·매니페스트를 만든다.
4. 백테스트를 실행하고 `trade_log.csv`·`daily_equity.csv`·`metrics.json`을 만든다.
5. `report.md`(기술 보고서)와 `research_report.md`(논문형 줄글 해설)를 함께 쓰고 `MASTER_COMPARISON.md`에 1행을 추가한다.
6. 봉인 OOS를 1회만 열어 승격 여부를 판정한다.

## 비용·체결 기준 요약

- 위탁수수료 0.015%(편도, 원 미만 절사)
- 증권거래세: 체결일·시장별 법정 세율(2026년 코스피 0.20%, 코스닥 0.20%)
- 슬리피지: 시장가 주문에 0.03~0.15%(유동성 등급)
- 체결: T일 종가 신호 → T+1일 시가. 장중 지정가는 보수적 관통 체결
- 1주 정수, 현금 음수 불가, 롱 온리

## 면책

본 저장소는 투자 자문이 아니며, 과거 성과는 미래를 보장하지 않습니다. 모든 수치는 명시된 가정과 데이터에 기반한 연구 결과입니다.
