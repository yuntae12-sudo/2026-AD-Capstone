# 정식 구현 통합 1단계 — 비교 기준 확보

2026-12-04 KST. 사용자 요청에 따라 후속 리팩토링의 **1단계만** 수행했다.
기준 브랜치 `refactor/yuntae_261203`, 시작 HEAD
`cf172a39038f0a610b0526c37f4984480c5f4f57` + 기존 미커밋 상태489항목이다.
기존 변경의 사전 커밋·푸시는 생략하되 단계별 작업·AGENTS 수정은 진행한다는 사용자
답변을 적용했다. 이번 단계 커밋에 이전489항목을 포함하지 않는다.

## 변경과 이유

- [협업 규칙](../onboarding/collaboration.md#8-정식-구현과-실험-이력-관리)에 정식 구현
  수정, 기능별 파일 분리, Git 이력 관리, 설정/실험 기록 분리와 동등성 검증을 명시했다.
  로컬 `AGENTS.md`에도 같은 원칙을 반영했다. 이 파일은 기존 `.git/info/exclude`의
  `/AGENTS.md` 규칙으로 비추적이며 강제 추가하지 않았다. 팀에 공유되는 규칙은 협업 문서다.
- [고정 입력 검증 도구](../../tests/reference_baseline.py)는 현재 후보 설정으로 5행동의
  합성 장면을 각6틱 실행한다. seed0, 짝수틱 zero/홀수틱 표준편차0.001 정규분포로
  미리 정한 raw action을 사용한다. 학습된 Actor 출력으로 주행하는 성능 평가는 아니다.
- 관측 feature/field mask/item mask, 원시 행동, 원래/제출 경로,7후보, 검사·선택·거절,
  PD 제어, 메모리·명령·피드백, fallback 시도·이벤트·종료·다음 관측을 저장한다.
  비교 시 난수 episode UID만 표준화하고 실제 소요시간 `check_s`,
  `residual_projection_seconds`만 제외한다. 수치 허용 오차 없이 JSON 값 전체를 비교한다.
  기존 출력 파일 덮어쓰기를 거절하며 불일치 시 실패한다.
- [기준 목록](../../experiments/canonical-refactor-baseline-20261204.json)에 원본 설정·모델과
  로컬 보관본·검증 결과의 SHA256을 연결했다. 알고리즘·실행기·대시보드 동작은 변경하지 않았다.

## 세 종류의 코드 기준

| 구분 | 기준과 보관 |
| --- | --- |
| 현재 개발 코드 | 시작 HEAD + 미커밋489항목. `worktree-before.tar.gz`와 파일별 해시로 보존 |
| 모델 학습 당시 소스 | 기존 manifest의135파일과 정확히 일치하는 복원 환경, `training-source.tar.gz` |
| PPO 인계 당시 소스 | handoff의136파일과 Git `7bdb0cbb7926d5868f246b4369dcecbc25acf589` 대조, `handoff-source.tar.gz` |

로컬 보관 위치는 `outputs/canonical_refactor_baseline_20261204/`다.
`history.bundle`에는 시작 브랜치의 커밋 이력이, tar에는 당시 작업 트리의 실존 파일1226개
(비추적 AGENTS 포함)가 있다. 목록1377항목에는 기존 삭제151항목도 포함한다.
원본 파일을 tar에서 다시 읽어 해시 일치를 확인했고 `git bundle verify`를 통과했다.
원시 데이터셋·모든 무시된 outputs를 복사한 백업은 아니다. 이들은 기존 위치에 보존한다.
복원이 필요하면 현재 트리에 덮어쓰지 말고 별도 폴더에서 bundle로 clone한 뒤 tar를 적용하고,
`worktree-before.json`의 missing 항목까지 반영해 파일별 해시를 확인한다.

현재 기준은 `preppo-20261202`이며 **성능 합격·전역 기본 채택이 아니다**.

- 설정: `configs/experiments/sac_five_behavior_preppo_candidate_20261202.json`
- 환경: `configs/experiments/sac_five_behavior_ordered_follow_20261201.json`
- selector: `configs/experiments/sac_fan_keep_avoid_safety_compare_20261202.json`
- 모델: `outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000/`
- 모델 learner SHA256: `d624af1e333147e20219358919c6cd3626bfee67f42dcef3707053c659e10699`
- 초기 Actor: `outputs/sac_five_behavior_mapped1000_20261130_resumed/checkpoints/episode-000057-update-0001000/`
- 데이터 manifest: `outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json`

현재 모델과 초기 Actor의 learner/manifest를 `protected-inputs/` 아래 별도로 복사·해시
확인했다. 학습 설정의 selector와 인계 설정의 selector를 서로 바꾸지 않았다.
현재 reference 본체는 `KeepForecastReference`이고 MRO38클래스 및 별도 modifier가 있다.
이 계보를 최신 파일 하나로 대체하면 기능이 누락될 수 있으므로 2단계에서 기능별로 풀어야 한다.

## 이번 검증

기존 `its-merge` 환경에서 실행했다. 아래 `python`은 해당 환경의 Python3.10.21이며
새 환경 설치·패키지 갱신은 하지 않았다. 버전/환경은 로컬 `environment.json`, `pip-freeze.txt`에 있다.

```bash
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true WANDB_MODE=offline
python -B -m tests.reference_baseline \
  --output outputs/canonical_refactor_baseline_20261204/behavior-before.json
python -B -m tests.reference_baseline \
  --output outputs/canonical_refactor_baseline_20261204/behavior-repeat.json \
  --compare outputs/canonical_refactor_baseline_20261204/behavior-before.json

python -B -m pytest -q -p no:cacheprovider \
  tests/five_behavior/test_keep_forecast_reference.py \
  tests/five_behavior/test_pd_reference.py \
  tests/five_behavior/test_conditional_next.py tests/five_behavior/test_next_anchor.py \
  tests/five_behavior/test_stop_reference_refinement.py \
  tests/five_behavior/test_stop_threshold_reference.py tests/five_behavior/test_integration.py \
  tests/five_behavior/test_ppo_sac_bridge.py tests/planning/test_sac_fan.py \
  tests/five_behavior/test_follow_continuity.py tests/five_behavior/test_follow_residual_safety.py \
  tests/five_behavior/test_residual_kinematics.py tests/five_behavior/test_stop_corridor.py \
  tests/five_behavior/test_finite_map_launch.py \
  --junitxml=outputs/canonical_refactor_baseline_20261204/focused.xml

python -B -m scripts catalog verify --require-local
python -B scripts/compat/legacy_runtime.py \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000 \
  --source-files outputs/sac_integration_trials_20261201/source-after --prepare-only
git bundle verify outputs/canonical_refactor_baseline_20261204/history.bundle
git diff --check
```

- 집중 회귀 **88 passed / 27.30초**. STOP HOLD/해제·재출발, 기록된 STOP 경계·다음 anchor,
  KEEP 뒤차와 map 충돌, FOLLOW 연속성, 잔차 안전 검사,5행동 환경 및 PPO 인터페이스 포함.
- 합성 **5행동×6틱=30틱**, 독립 프로세스 재실행 출력 **정확히 일치**.
  최종 `behavior-before.json` SHA256은
  `784c4e5475eb742965086f74cb56ebc267d14ca95fc360071f7b8115d99cf604`.
- 최초 반복 비교는 소요시간 필드24곳 때문에 실패했다. 두 초기 출력은 보존했고,
  차이가 모두 `residual_projection_seconds`임을 확인 후 시간만 제외했다. 관측 마스크도
  저장하도록 보완한 최종 도구로 새 출력을 두 번 생성했다. 이전 임시 출력과 구분한다.
- catalog 등록40항목 모두 MATCH. 학습 소스135/인계 소스136파일 해시 일치.
- **당시 소스 환경**에서 기존 strict versions/learner 검사와 복원을 수행하고 고정된
  관측30개의 Actor 평균 및 seed0 표본 출력을 `historical-actor.json`에 저장했다.
  updates1000/BC0인 기존 상태를 읽었으며 학습 업데이트·새 replay 수집은 하지 않았다.
  로컬 `capture_historical_actor.py`가 재현 도구다. 학습 소스 복원 환경으로 이동해
  `PYTHONPATH=.`를 지정하고 이 도구에 위 보관 폴더의 절대경로를 전달해 실행했다.
  기존 결과 파일은 덮어쓰지 않으므로 재실행은 별도 보관 폴더를 사용한다.
- 시작 목록1377항목 중 이번 수정 대상 AGENTS/협업 문서를 제외한1375항목의
  파일 해시·삭제·링크 상태가 그대로임을 확인했다.

전체 일반 회귀·웹 검사는 이번 미실행이다. 이번 변경은 기준 기록/검증 도구/규칙이며
제품 실행 경로를 변경하지 않았다. 이전 전체 결과 **1971통과/기존PPO실패1/slow3제외**, 웹48통과는
[앞선 기록](scripts-root-cleanup-20261204.md)의 결과이고 이번 결과로 재사용하지 않는다.
새 강화학습·WOMD 성능 평가·실제 팀원 PPO 통합·새 패키지 모델 이관은 미실행이다.
실행 중인 사용자 웹 서버는 시작·종료·재시작하지 않았다.

## 다음 단계와 승인 경계

**2단계는 아직 시작하지 않았다.** 사용자 승인 후 reference의 기능과 modifier 순서를
정리하고 작은 단위로 통합한다. 각 묶음 변경 전에 보존된 원본에서 기록된 실패 장면·
HOLD/전환·후방 차량·유한 지도 끝 조건의 차등 출력을 추가 확보한다. 현재30틱은
그 모든 분기를 덮는 검증이 아니다. 원본/새 구현의 경로·거절·fallback·PD·상태 차이가
없음을 확인한 묶음만 전환하며, 모델의 새 구조 이관은 별도로 검증한다.

현재 버전 파일·과거 실험 코드·호환 wrapper는 이번에 삭제하지 않았다. 앞으로
현재 코드에서 제거할 때 복원 commit/보관본과 소비자 전환 검증을 먼저 확인한다.
