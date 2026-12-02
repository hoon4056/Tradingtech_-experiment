# 실험 폴더

실험 1건은 `experiments/{EXP-ID}/`에 다음 파일을 둔다.

```
spec.md          설계서(동결 대상)
spec.lock        SHA-256
trade_log.csv    체결 1건당 1행
cash_flows.csv   배당·기업행위 현금
daily_equity.csv 일별 자산
metrics.json     표준 지표
report.md        보고서
audit.md         제미나이 감사 지적·조치
notebook.ipynb   재현용 노트북
data/            원본 CSV(비공개, 매니페스트만 커밋)
```

- ID 규칙: `EXP-YYYY-NNN-{slug}` (예: `EXP-2026-001-fujimoto-scale-in-out`)
- 번호는 실험실 전체에서 증가한다. 폐기 실험의 번호도 재사용하지 않는다.
