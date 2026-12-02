# 데이터 사전

## 1. 일봉 원본 (`data/{EXP-ID}/{ticker}.csv`)

| 컬럼 | 타입 | 설명 |
|---|---|---|
| date | YYYY-MM-DD | 거래일 |
| open | int | 시가(원, 원주가) |
| high | int | 고가 |
| low | int | 저가 |
| close | int | 종가 |
| volume | int | 거래량(주) |
| value | int | 거래대금(원) |

- 체결·평가에는 **원주가**를 쓴다.
- 지표 연속성이 필요한 경우 `{ticker}.adjusted.csv`(수정주가)를 별도로 둔다. 이 파일은 신호 계산에만 쓰고 체결가로 쓰지 않는다.

## 2. 기업행위 원장 (`corporate_actions.csv`)

| 컬럼 | 값 | 설명 |
|---|---|---|
| date | YYYY-MM-DD | 권리락일(ex-date) |
| ticker | 6자리 | 종목코드 |
| type | SPLIT/BONUS/REVERSE_SPLIT/CAPITAL_REDUCTION/MERGER/RIGHTS/DIVIDEND/DELISTING | 사건 유형 |
| | | RIGHTS(유상증자)는 수량 변경 없이 원장에만 기록하고, 신주인수권 가치는 0으로 본다(방법론 §2.4) |
| ratio | float | 분할·병합·무상증자 비율(1주→n주) |
| cash_per_share | int | 주당 배당금(세전) |
| payment_date | YYYY-MM-DD | 배당 지급일(없으면 12월 결산 +70영업일, 분기·반기 +45영업일 가정) |
| source | URL/문서 | 출처 |
| note | text | 비고 |

## 3. 체결 로그 (`trade_log.csv`)

| 컬럼 | 설명 |
|---|---|
| date | 체결일 |
| exp_id | 실험 ID |
| seq | 체결 순번 |
| side | BUY/SELL |
| reason_tag | ENTRY/ADD/TAKE_PROFIT_1/STOP/EXIT 등 원전 규칙명 |
| order_type | MOO/LIMIT/MOC |
| signal_date | 신호일(T) |
| order_price | 주문 기준가(지정가 또는 신호가) |
| fill_price | 실제 체결가(호가단위·슬리피지 반영) |
| quantity | 체결 수량(정수) |
| gross_amount | 체결가×수량 |
| commission | 수수료(원 미만 절사) |
| tax | 증권거래세(매도만) |
| slippage_cost | 슬리피지 금액(양수) |
| net_cash_flow | 매수 음수, 매도 양수 |
| position_id | 포지션 식별자 |
| lot_id | FIFO 로트 식별자 |
| cash_after | 체결 후 현금 |
| equity_after | 체결 후 평가자산 |
| note | 사유·이월·수량 축소 등 |

## 4. 현금흐름 (`cash_flows.csv`)

| 컬럼 | 설명 |
|---|---|
| date | 유입일 |
| exp_id | 실험 ID |
| type | DIVIDEND/SPLIT_CASH/DELISTING_WRITE_OFF |
| amount | 세후 금액 |
| tax_withheld | 원천징수액 |
| note | 비고 |

## 5. 일별 자산 (`daily_equity.csv`)

| 컬럼 | 설명 |
|---|---|
| date | 거래일 |
| exp_id | 실험 ID |
| cash | 현금 |
| market_value | 보유주식 평가액(원주가×수량) |
| equity | cash + market_value |
| nav_index | 시작 1,000 기준 지수 |
| bench_index_nav | 시장지수 1,000 기준 |
| bh_equity | 동일 종목 B&H 평가액 |
| position_qty | 보유 수량 |
| close_price | 평가 종가 |
| cash_weight | cash/equity |
| note | 거래정지·단일가 등 |

## 6. 무위험수익률 (`data/rates/cd91.csv`)

| 컬럼 | 설명 |
|---|---|
| date | 적용일 |
| rate | CD 91일물 연율(소수) |

- 없으면 한국은행 기준금리, 그것도 없으면 0%로 두고 `metrics.meta.rf_source`에 `cd91`/`bok_base`/`fallback_zero`를 기록한다.

## 7. 실험 산출물 파일 규칙 (EXP-2026-001 이후)

| 파일 | 내용 |
|---|---|
| `trade_log.csv` / `daily_equity.csv` / `cash_flows.csv` / `metrics.json` | **전체 기간(IS+OOS 연속)** 실행 결과 |
| `*_is.csv` / `*_oos.csv` / `*_full.csv` | 구간별 실행 결과(IS 4년 / 봉인 OOS 1년 / 전체 5년) |
| `*_reentry_*.csv` | 변형(`EXP-2026-001R`, 재진입) 실행 결과 |
| `metrics_*.json` | 구간별 지표(집계 + 종목별 + 국면별 + 민감도) |

- **종목코드는 CSV에서 `A005930` 형식(KRX 단축코드)** 으로 적는다. `005930`으로 적으면 스프레드시트가 앞자리 0을 지워 5930으로 읽기 때문이다. JSON·보고서에서는 6자리 코드를 쓴다.
- 파일 인코딩은 UTF-8(BOM)이며 금액 단위는 원이다.
