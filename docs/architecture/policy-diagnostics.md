# 고정 정책 진단의 정식 구현

> **2026-12-05 상태 구분:** 아래 내용은 해당 작성 시점의 설계·실험·구현 기록이다.
> 현재 팀 PPO best021은 5행동 PPO→SAC→PD 경로에 통합돼 있으며 성능 합격은 별도다.
> 종료한 ITS·KEEP/FOLLOW 전용 명령과 제거된 설정은 현재 실행 안내로 사용하지 않는다.
> 현재 수정 위치는 [Framework](framework.md), 실행·모델 전달은
> [PPO 인계 안내](../onboarding/ppo-best021-handoff.md), 과거 소스는
> [복원 안내](current-and-historical.md)를 따른다. 아래 당시 결과·제약은 보존한다.

## 당시 기록

Q값과 실제 주행 보상을 비교하는 진단은 모델을 학습하는 기능과 구분한다.
같은 계산을 실험 이름별 Python 파일에 복사하지 않고 아래 구현을 수정한다.

| 수정할 기능 | 정식 위치 |
| --- | --- |
| 실제 실패 분기에서 저장 행동·평균·표본 행동의 Q/보상 비교 | `src/autonav/evaluation/sac/policy_diagnostics.py::main_branch_q` |
| 고정 평균 첫 행동과 확률적 후속 행동의 누적 보상 비교 | `src/autonav/evaluation/sac/policy_diagnostics.py::main_soft_returns` |
| Q를 보기 전 사례 선정, 실제 분기 이력 복원, 환경 복사, 관측 해시, 할인 보상 | `src/autonav/evaluation/sac/diagnostics.py` |
| 실험별 저장 기록의 출처·수집 계약 검증 | 해당 `sac_*_diagnostic_audit.py`와 실제 replay 검사 |
| 사용자 명령과 해당 실험의 검사 선택 | 해당 `diagnose_sac_*_branch_q.py`, `diagnose_sac_*_soft_returns.py` |

`successor`, `provider_protected`, `early_moving`, `refresh_context`의 두 종류 실행기,
총 8개가 공통 구현을 호출한다. 실행기는 환경 변수 기본값과 원래 CLI 설명을 유지하고,
자기 실험의 `audit` 함수와 파일 경로를 전달한다. 공통 구현은 `scripts`를 import하지 않는다.
출처 검사 실패는 모델 복원 전에 전파하며 다른 실험의 검사를 대신 사용하지 않는다.

현재 작업 트리의 실행기 위치는 `scripts/diagnostics/`다. 앞선 폴더 이동은 미커밋으로
남아 있으므로 이 단계의 독립 커밋에서는 기존 추적 위치 `scripts/`의 동일 실행기를
공통 구현으로 전환한다. 폴더 이동 변경은 보존하며 새 버전 구현을 두 위치에 만들지 않는다.
폴더 이동 반영 전후 모두 같은 `src/autonav/evaluation/sac/` 구현을 사용한다.

## 유지하는 계산과 실행 조건

- branch Q는 실제 종료 실패 분기를 먼저 선택한다. 같은 시각의 main 행동으로 바꾸지
  않고 실제 parent/branch 이력을 복원한다. 대안 행동이 실제 종료됐을 때만 Q−보상을
  terminal error로 기록한다.
- 누적 보상은 첫 평균 행동에 entropy를 넣지 않는다. 후속 행동의 기존 `ell`, 할인율,
  표본 seed, 실제 한 tick 계약과 종료 조건을 유지한다. 작은 반복 표본을 독립 장면이나
  정확한 기대 Q값으로 취급하지 않는다.
- 원래 관측·mask·보상·bootstrap 재생 대조, source/version/모델/replay 해시 검사,
  부모 환경 보존 검사와 가중치 직렬화 동일성 검사를 유지한다.
- 기존 출력이 있으면 덮어쓰지 않는다. 실행 중 예외는 FAILED로 기록하고 다시 발생시킨다.
  실제 CLI는 기존처럼 GPU 장치를 요구한다. CPU 모의 검사가 GPU 실행을 입증하지 않는다.

`refresh`, `terminal`, `stratified`, `rejection` 등의 다른 진단과 수집·학습 비교 실행기는
이 단계에서 합치지 않았다. 입력 이력·복원 기준·기능이 같다는 근거 없이 이름만으로
통합하거나 해당 실험의 감사 규칙을 공용 규칙으로 바꾸지 않는다.

## 보고서와 소스 복원

기존 `script_sha256`은 호출한 실행기, `collection_audit_adapter_sha256`은 실제 선택한
검사 파일을 가리킨다. branch Q의 `reconstruction_sha256`도 기존 helper 경로를 유지한다.
실제 계산이 공용 파일로 이동했으므로 새 보고서에 다음 출처 정보를 추가한다.

- `diagnostic_core_sha256`: `policy_diagnostics.py`의 실제 SHA256.
- `diagnostic_helpers_sha256`: `diagnostics.py`의 실제 SHA256.

기존 보고서를 다시 쓰거나 과거 해시를 새 코드의 해시로 바꾸지 않는다. 공용 소스는
이미 SAC provenance의 `evaluation/sac` 범위에 포함되므로 전체 runtime 해시도 바뀐다.
과거 체크포인트를 현재 코드로 그대로 실행할 수 있다는 뜻이 아니며 당시 소스 복원과
모델 이관은 계속 구분한다.

기존 결과 필드·상태·주행 분모·재개 명령은 바뀌지 않는다. 웹 소비자는 새 출처 필드를
표시할 필수 값으로 요구하지 않으며 기존 보고서와 함께 읽는다. 실제 웹 테스트로
호환성을 확인하고, 이 변경만으로 웹 서버를 재시작하지 않는다.

검증 진입점은 `tests/training/test_sac_policy_diagnostics.py`다. 모든 8개 CLI의 출처 검사,
모의 실행 보고서, 실패/덮어쓰기 방지와 할인 계산을 검사한다. 실제 환경 복사/부모 보존은
`test_sac_q_diagnostic.py`, 분기 이력 오류는 `test_sac_branch_reconstruction.py`에서 검사한다.
명령과 이번 검증 범위는 [3단계 기록](../records/diagnostic-consolidation-20261204.md)을 따른다.
