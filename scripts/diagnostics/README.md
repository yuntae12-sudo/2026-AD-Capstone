# 진단 스크립트

**특정 실패 원인이나 실험 조건을 점검하고, 그 근거를 만드는 실행기와 보조 코드**를 둔다.
현재 실행용 모델·설정 선택은 `python -m scripts catalog show preppo-20261202`를 따른다.
이 폴더에 있다는 이유로 최신 기본 실험이나 학습이 허용된 설정이라는 뜻은 아니다.

| 확인할 내용 | 파일 묶음 |
| --- | --- |
| 현재 5행동·PD·실제 도로 문제 | `diagnose_sac_replanning`, `diagnose_sac_pd_replanning`, `validate_sac_*`, `inspect_sac_*` |
| 저장된 수집 기록·경험 재생 검증 | `audit_sac_*`, `verify_sac_*`, `reconstruct_sac_diagnostic_replay` |
| Q값·Bellman·실제 수익 차이 | `diagnose_sac_*q*`, `diagnose_sac_*returns`, `diagnose_sac_*bellman*`, `summarize_sac_q_audit` |
| 과거 제한 예산 학습 비교 | `diagnose_sac_*refresh`, `diagnose_sac_*retention`, `continue_sac_*`, `fork_sac_warmup`, `run_sac_initial*` |
| 실행 관찰 | `monitor_sac_continuation`, `monitor_sac_training`, `sac_five_behavior_composition` |
| 위 실험 전용 보조 기능 | `sac_*sampling`, `sac_*refresh`, `sac_*reconstruction`, `sac_*diagnostic_audit` 등 |
| 데이터·기존 ITS 점검 | `audit_merge_*`, `audit_womd_*`, `benchmark_womd_control`, `compare_womd_checker`, `smoke_womd_control` 등 |

표의 이름 뒤에는 `.py`를 붙인다. 예를 들어:

```bash
python scripts/diagnostics/diagnose_sac_online_updates.py --help
python scripts/diagnostics/audit_sac_collection.py --help
python scripts/diagnostics/monitor_sac_continuation.py --help
```

`diagnose` 이름의 일부 실행기는 실제 학습 업데이트나 시뮬레이션을 수행한다.
읽기 전용 여부는 파일 설명과 인자를 확인한다. helper는 독립 CLI로 실행하지 않는다.
파일 이름의 `early_moving`, `provider_protected`, `successor`, `terminal` 등은 서로 다른
수집·샘플링 비교 조건이다. 비슷한 코드라도 과거 실험의 원인·조건을 구분하므로
각 조건의 audit와 수집 차이를 유지한다. 동일 branch Q/soft return 계산은
`src/autonav/evaluation/sac/policy_diagnostics.py`로 통합했다. 과거 전용 실행기22개는
복원 검증 후 제거했으며 `python -m scripts catalog history`에서 당시 소스를 찾는다.

[실험 목록](../../experiments/README.md),
[루트151개 검토·이동표](../../docs/architecture/scripts-root-moves-20261204.json)를 참고한다.
이동표의 참조 목록은 조사 시점의 경로다. 과거 기록의 명령·소스 해시는 원본 기준으로
보존하며, 원본 재현은 `python -m scripts legacy --help`의 복원 절차를 따른다.
