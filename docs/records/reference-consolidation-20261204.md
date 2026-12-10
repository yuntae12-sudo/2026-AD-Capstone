# 정식 구현 통합 2단계 — 명령 경로 생성기

2026-12-04 KST. 사용자 승인에 따라 2단계만 수행한다.
브랜치 `refactor/yuntae_261203`, 시작 HEAD `af034f0da09ac9a26bf076a5fdd8affa0d2b67ba`.
시작 시 기존 미커밋489항목을 보존하고, 해당 상태를 포함한 원본 소스를 로컬
`outputs/reference_consolidation_20261204/original/`에 고정했다.
1단계의 전체 작업 트리 tar/Git bundle/모델 보관본도 유지한다.

## 변경과 이유

현재 인계 후보의 경로 생성은 `KeepForecastReference`에서38클래스의 상속을 따라
구현을 찾는 구조였다. 현재 기능을 수정할 때 이전 버전 파일과 최종 재정의를 모두
추적해야 했으므로 **실제 사용하는 동작을 기능별 정식 구현으로 통합**했다.

| 정식 위치 (`src/autonav/planning/references/`) | 책임 |
| --- | --- |
| `command_reference.py::CommandReference` | 생성 순서·상태·정지 경계 보정·정렬 재시도·기록 |
| `longitudinal.py` | 목표 속도·거리 프로파일·앞뒤 차량 및 PD 응답 제약 |
| `lateral.py` | XY 형상·저속 정렬·차로 변경/회피·공간 잔차 |
| `stop.py` | 정지 목표 거리·뒤차 여유·경로/가상 PD의 STOP 경계 초과 |

현재 설정의 `pd_map_bounded_avoid_v1` + `checker_forecast_v1` 조합은 정식 본체를 선택한다.
본체 클래스38→1, 새 프로세스에서 현재 selector 구성 시 옛 버전 reference 모듈 로딩0.
설정 파일·출력 식별자·7후보·modifier 순서·실제 공개 hook 동작은 유지한다.
단순 class 이름 변경이나 버전 클래스 연결을 감춘 wrapper가 아니다.

원본 계산 함수17개는 함수 본문 AST가 동일한 상태로 정식 파일에 이동했다.
기존 이름을 통한 import는 재노출하며 과거 비교 옵션도 같은 공용 계산을 사용한다.
현재 수정 위치와 실제 재정의 관계는 [구조 안내](../architecture/command-reference.md),
소스 폴더의 [README](../../src/autonav/planning/references/README.md)에 정리했다.

과거 버전 클래스와 registry의 별도 비교 옵션은 이번에 삭제하지 않았다.
4단계 현재/과거 분리 및5단계 호환 정리에서 소비자·복원 기준을 확인하고 처리한다.
이번 통합의 완료 기준은 현재 실행 경로에서 버전별 상속 의존을 제거하고 동작을 보존하는 것이다.

## 검증 기준과 결과

기존 its-merge 환경, CPU, `JAX_ENABLE_X64=true`, 새 학습0.
기본30틱 기준은 1단계 산출물을 그대로 사용했다. 구현 변경 전 추가로
`tests/reference_edge_cases.py`의111개 기록을 확보했다.

- 5행동 × 6속도 × 3교통 상태 = **90개 고정 상태**. KEEP/FOLLOW의 차로 변경 이후
  연속 상태도 각 해당 입력에서 함께 확인한다. 독립 WOMD 장면 수가 아니다.
- 기록된 STOP 경계 초과1개 + 다음 anchor 입력3개 = **4개 기록 입력**.
- 실제 합성 환경에서 STOP 유지·해제·KEEP 재출발 **17틱**.

기본30틱 및 추가111기록은 이전 출력과 **정확히 일치**한다. 관측 마스크·경로·7후보·
안전 판정·PD 제어·상태를 비교하며 UUID와 실제 소요시간만 기존 규칙에 따라 정규화한다.
수치 허용 오차를 추가하거나 기준 출력을 새 결과로 덮어쓰지 않았다.

`test_current_reference.py`는 정식/과거 본체의111기록을 직접 비교하며,
기록된 지도 끝 재출발 입력도 zero/고정 난수 잔차2조건에서 전체 selector 후보·판정을 비교한다.
이 테스트의 과거 클래스는 비교용이다. 현재 실행 경로의 의존성 검사와 구분한다.

| 검사 | 결과 |
| --- | --- |
| 관련 five_behavior/planning/control 및 환경 검사 | 515 passed, 87.32초 |
| 정식 구현 직접 비교 및 기록된 지도 끝 재출발 | 3 passed, 52.85초 |
| 새 STOP 명령이 이전 정지 유지 상태를 해제하는지 확인 | 1 passed |
| 기본30틱 고정 출력 | EXACT_MATCH, SHA256 `784c4e5475eb742965086f74cb56ebc267d14ca95fc360071f7b8115d99cf604` |
| 추가111기록 전후 출력 | EXACT_MATCH |
| 공용 함수 본문 | 17개 AST 동일 |
| 웹 단위 검사 | 48 passed |
| catalog 파일 무결성 | 40 MATCH |
| 기존 체크포인트 당시 소스 복원 | prepare-only 통과, 원본 메타데이터 유지 |
| 전체 일반 회귀 | 1972 passed, 기존 PPO 실패1, slow3 deselected, 1307.62초 |

515검사는 초기 통합 상태의 검사다. 이후 목표 속도·거리 메서드 본문을 `longitudinal.py`로
정리한 최종 상태에서 기본30틱, 직접 비교3검사 및 전체 회귀를 실행했다.
직접 비교3검사 중 지도 끝2검사는 전체 회귀 수집 이후 추가되어 별도로 검증했다.
이후 새 STOP 목표의 정지 유지 상태 해제 검사1개도 별도로 실행했다.

전체 회귀의 실패는 `tests/training/test_run_training.py::test_run_training_action_stats_only_count_policy_mask_one_rows`다.
기대 정렬 비율 `[0,0,0,1]`, 실제 `[0,0,0.25,0.75]`로,
[이전 원본 재현 기록](scripts-root-cleanup-20261204.md)의 기존 실패와 같다.
추가 실패는 없지만 전체 검사가 모두 통과한 상태는 아니다. PPO 코드나 기대값을 수정하지 않았다.

최초 추가 입력 생성은 검증용 proposal에서 raw_u/xy 역변환을 누락해 계약 오류로 실패했다.
실제 `proposal_from_world`를 사용하도록 검증 도구를 수정한 뒤 원본 입력을 확보했다.
제품 계약·안전 기준은 변경하지 않았다. 집중 pytest의 첫 명령은 존재하지 않는
`tests/safety` 경로 때문에 수집 없이 실패했고 실제 경로로 재실행했다. 실패 로그는 보존한다.

## 실행 명령

저장소 루트에서 기존 its-merge의 Python을 사용했다. 로컬 결과는 Git에 넣지 않는다.
출력 파일은 기존 증거를 보존하도록 새 경로로 실행한다.

```bash
export PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=true JAX_PLATFORMS=cpu WANDB_MODE=offline
python -B -m tests.reference_edge_cases \
  --output outputs/reference_consolidation_20261204/edges-before.json
# 위 원본 캡처는 제품 코드 변경 전에 실행했다.
python -B -m tests.reference_edge_cases \
  --output outputs/reference_consolidation_20261204/edges-after.json \
  --compare outputs/reference_consolidation_20261204/edges-before.json
python -B -m tests.reference_baseline \
  --output outputs/reference_consolidation_20261204/behavior-final.json \
  --compare outputs/canonical_refactor_baseline_20261204/behavior-before.json
python -B -m pytest tests/five_behavior tests/planning tests/control \
  tests/environment/test_womd_control.py tests/environment/test_womd_control_validation.py \
  -q -p no:cacheprovider --junitxml=outputs/reference_consolidation_20261204/focused.xml
python -B -m pytest tests/five_behavior/test_current_reference.py \
  -q -p no:cacheprovider --junitxml=outputs/reference_consolidation_20261204/current-reference.xml
python -B -m pytest tests/five_behavior/test_current_reference.py -k new_stop_goal \
  -q -p no:cacheprovider --junitxml=outputs/reference_consolidation_20261204/stop-lifecycle.xml
python -B -m pytest tests/ -m 'not slow' -q -p no:cacheprovider \
  --junitxml=outputs/reference_consolidation_20261204/full.xml
node --test tests/web/*.cjs
python -B -m scripts catalog verify --require-local
python -B scripts/compat/legacy_runtime.py \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000 \
  --source-files outputs/sac_integration_trials_20261201/source-after --prepare-only
git diff --check
```

로컬 기록은 `outputs/reference_consolidation_20261204/`의 `before.json`,
`helper-equivalence.json`, `runtime-dependencies.json`, `equivalence.json`과 각 로그/XML이다.
고정한 원본 코드·설정·테스트는 `original/`에 있으며 data/outputs는 기존 로컬 자료로
연결한 symlink다. 완전히 독립적인 데이터 백업으로 간주하지 않는다.

## 보존 범위와 다음 작업

PPO/SAC/PD, 신경망, 보상, 행동/관측, 예측, 검사 한계, 모델/데이터/연구 결과는
변경하지 않았다. 현재 후보는 성능 합격 모델이 아니며 새 구조로의 모델 이관도 수행하지 않았다.
새 학습·실제 팀원 PPO 연결·독립 test 성능 평가는 미실행이다.
실행기/결과 형식/웹 표시 동작은 변경하지 않았고 사용자 서버를 재시작하지 않았다.

2단계 검증·커밋·푸시 결과 보고 후 **3단계 진단 코드/공통 기능 통합은 사용자 승인을 기다린다.**
