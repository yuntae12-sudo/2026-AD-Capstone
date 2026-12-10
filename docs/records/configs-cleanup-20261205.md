# 설정 책임·이름 정리 (2026-12-05)

사용자가 JSON 전체의 역할과 불필요한 내용을 재검토하고 실제 정리하도록 승인했다.
기준 브랜치는 `refactor/yuntae_261203`, HEAD는
`759a421b4cb02ccf593f548038dd93c1811e7991`이며 기존 미커밋 변경을 보존했다.
이번 작업도 미커밋이다. 커밋·푸시·학습·실제 주행 평가·서버 시작/종료는 하지 않았다.

## 결과와 현재 시작점

`configs/` JSON12개를 모두 읽고 scalar/list 항목620개를 정리 전후 대조했다.
현재 JSON은10개다. 과거 인계 설정1개를 제거하고 장면 등록부1개를 data로 이동했다.
나머지10개는 책임별 이름으로 변경했다. 사용되지 않는 설명·과거 상태26항목을 제거했다.
제거 수에는 중첩 설명 객체가 포함되며 scalar 개수와 같은 단위가 아니다.
현재 실제 평가의 입구는 `configs/evaluation/ppo_sac.json`이다.

| 이전 경로 — configs/ 기준 | 현재 경로 — 저장소 기준 |
| --- | --- |
| `experiments/ppo_sac_development.json` | `configs/evaluation/ppo_sac.json` |
| `experiments/ppo_sac_behavior_diagnostic.json` | `configs/evaluation/behavior_comparison.json` |
| `experiments/sac_five_behavior_joint_v1.json` | `configs/training/sac.json` |
| `experiments/sac_five_behavior_actor_transfer_v1.json` | `configs/training/sac_actor_transfer.json` |
| `experiments/sac_five_behavior_v1.json` | `configs/environment/five_behavior_base.json` |
| `experiments/sac_five_behavior_ordered_follow_20261201.json` | `configs/environment/five_behavior_development.json` |
| `experiments/sac_fan_adaptive_v5.json` | `configs/planning/adaptive_fan.json` |
| `experiments/sac_fan_keep_avoid_safety_compare_20261202.json` | `configs/planning/command_fan.json` |
| `ppo/five_behavior_inference.json` | `configs/ppo/model_identity.json` |
| `contracts/planning_v3.json` | `configs/contracts/driving.json` |
| `datasets/sac_supplemental_evaluation_v1.json` | `data/manifests/supplemental_evaluation_registry.json` — 바이트 동일 |
| `experiments/sac_five_behavior_preppo_candidate_20261202.json` | 현재 개발 경로에서 제거. Git 원본·과거 인계 기록으로 연결 |

## 제거·유지 판단

- preppo에는 당시 학습 설정 형식·초기 Actor 출처·PPO 미연결 상태·승인/한계가 섞여 있었다.
  현재 실제 PPO 평가가 사용하지 않으며, `tests/reference_baseline.py`의 환경/selector 선택은
  현재 평가 설정으로 연결했다. 모델·당시 결과·원본 해시는 보존했다.
- 설정8개의 `note`, 환경2개의 상위 `status`/`observation_semantics`, 현재 환경의 승인 설명3개와
  `follow_binding_note`, 생성기2개의 `scope`/`deployment_status`, 평가/PPO 식별의
  `performance_qualified`를 제거했다. 승인 내용은 기존 날짜별 계약·실험 기록에 보존한다.
  환경의 observation 의미는 실제 계약·replay 코드가 정의하며 사용되지 않는 중복 표기만 제거했다.
- 공통 계약의 `roles`, `release_policy`, `status`, `learning.initial_supported_modes`를 제거했다.
  담당·변경 승인 원칙은 협업 규칙과 `docs/contracts/planning.md`에 명시하고,
  초기2행동·당시 구현 상태는 과거 기록으로 구분했다. 실제 5행동 enum을 바꾸지 않았다.
- 실행에서 검사하는 `training_permitted`, `experimental_*.status`, `version`, 모델/데이터 hash와
  모든 수치·입출력 계약은 유지했다. selector의 안전/보상 수치는 SAC loader가 고정 검증하므로 보존했다.
- 두 환경은 기록 재생과 현재 개발 평가의 예측·교통/제어 옵션이 다르고, 두 생성기도 별개 기능이다.
  두 SAC 학습 설정은 fresh/actor-only 초기화를 독립적으로 실행한다. 파일 수를 위해 합치거나
  공통 설정 상속·새로운 동적 설정 프레임워크를 도입하지 않았다.

`contracts/driving.json`의 learning/control은 수치 규약이지 자동 적용되는 튜닝 설정이 아니다.
learner/PD 숫자를 외부화하거나 고정 허용 범위를 바꾸지 않았다. PPO 학습 루프 이관도 미완료다.
현재 형식은 JSON을 유지한다. YAML 변환은 이번 역할 정리의 완료 조건이 아니다.

## 실행·기록·웹 연결

평가 CLI에 직접 들어 있던 checkpoint2개·manifest 기본 경로를 평가 JSON으로 모았다.
`--manifest`, `--ppo-checkpoint`, `--sac-checkpoint`는 실행별 override로 유지한다.
설정 안의 상대 경로는 저장소 기준, 명시 CLI override는 호출 위치 기준이다.
잘못된 모델·데이터 해시를 허용하지 않는다. 누락 입력은 모델/주행 전에 차단한다.

catalog의 기존 artifacts와 canonical baseline은 당시 경로·해시를 유지하고 `storage=git`으로
원본 복원 커밋을 연결했다. `preppo-20261202`를 과거 인계 기준으로 분류하고,
현재 통합 record의 `runtime.configuration`으로 새 평가 설정을 연결했다.
`inventory`와 대시보드에도 현재 설정10개·평가 시작 파일을 반영했다.
과거 실행 결과·영상·실패·분모·모델 성능 상태는 변경하지 않았다.

## 복원과 검증 근거

로컬 작업 산출물: `outputs/configs_cleanup_20261205/`.
기존 미커밋을 포함한 소스584파일의 `source-before.tar.gz`를 먼저 저장했다.
SHA256: `c8fe34c74ed65fd43689c5ad627630cf599928155bcacfbafd5ab959e1b9edbb`.
설정12개의 정리 전 바이트가 위 HEAD의 Git 원본과 모두 같은지 확인한 뒤 변경했다.
이 커밋은 복원 가능한 개발 소스 기준이며 과거 모델 학습 당시 커밋과 혼동하지 않는다.

```bash
python -m scripts catalog verify --require-local
python -m scripts catalog verify-history configs-cleanup-20261205 --require-local
python -m scripts catalog restore configs-cleanup-20261205 --output /tmp/autonav-configs-cleanup-git-20261205
python -m scripts catalog restore configs-cleanup-20261205 --snapshot --output /tmp/autonav-configs-cleanup-worktree-20261205
```

Git913파일·로컬 보관본584파일을 각각 새 임시 경로에 실제 복원해 검사했다. 모델 실행은 하지 않았다.
항목별 판정은 `field-review.json`, 제거 내용은 `removed-fields.json`, 경로 대응은 `mapping.json`이다.

정리 전후 `python -m tests.reference_baseline --output <새 파일>`을 실행했다.
환경/설정 경로·바이트 해시는 의도적으로 바뀌므로 이를 제외한 **모든 보고 값과5행동30틱 출력이 정확히 동일**했다.
기준 데이터나 허용 오차는 변경하지 않았다. PPO9관측/297입력 텐서·SAC30관측/60출력/48매개변수 leaf는
원본 고정 입력과 정확히 일치했다. 비교 결과는 `equivalence.json`, `inference-before.json`, `inference-after.json`이다.
이는 합성 회귀와 고정 관측 추론 검증이며 실제 WOMD 주행 성능 평가가 아니다.

## 최종 검증과 적용 상태

기존 `its-merge` Python 환경, CPU에서 실행했다.

| 실제 실행 | 결과 |
| --- | --- |
| `python -m pytest tests/ -m 'not slow' -q -p no:cacheprovider` | 최종903통과, 실패/skip0, 기존 NumPy/JAX 경고14 |
| `/home/autonav/.vscode-server/bin/8a14f0cc1b08d531eb83255ea3764ae22aa932b5/node --test tests/web/*.cjs` | 51통과 |
| 고정 관측 모델 비교·합성5행동30틱 | 정리 전후 정확히 동일, 수치 허용 오차 변경0 |
| `python -m scripts ppo-sac prepare --limit 3 --output outputs/configs_cleanup_20261205/prepared` | 3조건 입력 확인, `PREPARED_NOT_RUN` |
| `python -m scripts ppo-sac prepare --diagnostic-plan configs/evaluation/behavior_comparison.json --output outputs/configs_cleanup_20261205/prepared-diagnostic` | 고유4장면/4조건·9회 계획 입력 확인, `PREPARED_NOT_RUN` |
| `catalog verify --require-local` | 원본 artifact47개 일치·누락0 |
| `catalog verify-history configs-cleanup-20261205 --require-local`와 두 복원 명령 | 원본12설정·보관본 검사 및 Git/작업 트리 복원 성공 |
| 보존 자산 재검사 | 이전 보존 목록의 data205·outputs30·results37·paper376 =648파일 SHA256 동일 |
| 항목 대조·문서 링크·diff | 620항목 분류/값·자료형 대조, 현행 안내 링크87개 유효, `git diff --check` 통과 |

첫 전체 검사는902통과·1실패였다. 실패는 대시보드 검사에 남은 설정 수12 기대값이었다.
현재10개와 실제 평가 파일 연결을 검사하도록 고친 뒤 전체903개를 다시 실행했다.
앞선 관련49통과와 후속28통과는 전체903개에 중복 합산하지 않는다.
처음 `node`는 PATH에서 발견되지 않아 실행 실패했고, 이미 설치된 위 Node 실행 파일로
웹51개를 실제 실행해 통과했다. 새 패키지는 설치하지 않았다.

보존 자산의 기준은 `outputs/structural_cleanup_20261205/baseline.json`이며 이번에 다시 해시를 계산했다.
정리 중 의도적으로 변경한 설정과 갱신 가능한 웹 상태 파일은 이 자산 검사와 구분한다.
현재 보충 장면 등록부의 바이트도 이전 manifest에 기록된 원본과 동일하다.
HEAD와 staged diff는 작업 전과 같고 이전 로컬 커밋·미커밋 변경은 보존했다.

`AGENTS.md`에도 역할별 정식 설정 수정·과거 원본 해시 보존 원칙을 반영했다.
이 파일은 기존 `.git/info/exclude`에 따라 로컬 규칙으로 관리 중이며 이번에 강제 stage하지 않았다.
정리 전후 사본은 로컬 `AGENTS-before.md`/`AGENTS-after.md`로 보관했고,
정리 전 사본은 앞선 조사 시 확인한 SHA256과 일치한다.

웹 상태 JSON은 `python -m scripts.web.update_sac_dashboard`로 갱신했다.
실행 중인 서버에는 backend 변경이 남아 있을 수 있으므로 사용자 웹 터미널에서
서버를 종료하고 `python -m scripts web`으로 다시 실행한 뒤 브라우저를 새로고침한다.
이번에는 서버 시작/중단과 실제 브라우저 확인을 하지 않았다.

이번 설정 정리는 완료했다. 현재 모델·안전 기준·수치 동작은 보존했으며,
PPO 학습 이관·하이퍼파라미터 외부화·독립 test 주행 성능 평가는 수행하지 않았다.

노션 [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
[02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802),
[04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)을 갱신했다.
저장 후3페이지를 다시 읽어 수치·상태·기존 기록 보존과 중복 삽입 없음을 확인했다.
