# Framework 책임 정리와 PPO 개발 위치 확인 — 2026-12-05

기준: `refactor/yuntae_261203`, HEAD `759a421b4cb02ccf593f548038dd93c1811e7991` 위 **미커밋**.
작업 시작 03:34 KST, 검증·정리 기록 03:51 KST. 기존 미커밋 변경과 로컬5커밋을 보존했다.
이번 커밋·푸시·main 변경·새 학습 실험·WOMD 성능 평가·서버 실행은 없다.

## 초기 설계와 대조한 결과

사용자가 제공한 초기 Framework 설계와 `docs/architecture/framework.md`, 협업 규약을
현재 작업 트리와 대조했다. 상위 폴더와 `src/autonav/`의 계약/데이터/환경/결정/경로/제어/
안전/통합/학습/평가/시각화 역할은 유지한다. 새 상위 폴더나 버전별 Python 구현은 만들지 않았다.

| 범위 | 확인과 이번 조치 |
| --- | --- |
| `.github/`, 루트 설치·의존성 | 협업/설치 역할 유지. 목적이 다른 환경 파일을 무리하게 합치지 않음 |
| `configs/` | 현재 설정12개 바이트 보존. 조건·계약·모델 식별 관리 역할 유지 |
| `data/` | 원본 데이터·선정 근거 보존. 공용 장면 처리 구현은 `src/autonav/scenarios/` |
| `src/autonav/` | 공용 목록·상태·진단·장면 처리 기능을 정식 책임으로 이동. 경로 계산 순환 제거 |
| `scripts/` | CLI 사이의 공용 함수 의존을 제거. 웹 내부 조율·명령 목록 조회는 유지 |
| `tests/` | 동작 보존 검사 유지. reference 순환·CLI 역참조 방지 검사 추가 |
| `docs/`, `experiments/` | PPO 수정 위치·이관 범위 정정. 제거/이동 소스의 Git·로컬 복원 기록 갱신 |
| `web/` | 기존 화면·결과 보존. 공용 판독 import와 현재 상태 JSON 갱신 |
| `outputs/`, `results/`, `paper/`, `wandb/` | 모델·실행 결과·연구/발표 자료·로그 보존. 이번 복원본/검증 출력만 추가 |

앞선 전체 파일 조사에서 남긴 책임 검토36개를 모두 다시 분류했다. 현재 개발 Python335개를
AST로 읽었고 구문 오류0이다. 이번에 대형 데이터/모델 내부를 전수 분석하거나 보관본 수만 개를
다시 파싱한 것은 아니다. 그 범위는 이전 `full-structure-classification-20261205.md`와
`structural-cleanup-20261205.md`의 조사/보존 근거를 따른다.

## 변경과 이유

- `CurrentRouteView`의 중복 구현을 `planning/references/sac_predictive_progress.py`에 통합했다.
  `longitudinal`, `stop_feasibility`, `current_lane_progress`, `keep_progress_trial`이 공용 구현을 쓴다.
- `pd_viability`, `conditional_next`, `next_anchor`가 상위 `longitudinal` solver를 역으로 import하지
  않고 호출자가 같은 solver 함수를 인자로 전달한다. 수식·제약·ContextVar 상태·안전 기준은 유지한다.
  기존6모듈 순환을 제거했으며 reference24모듈 정적 그래프에서 순환0을 확인했다.
- 목록/복원은 `autonav.catalog`, 평가 진행 판독은 `evaluation/progress.py`,
  공용 학습 상태 판독은 `evaluation/sac/run_status.py`, 두 replay audit는
  `evaluation/sac/replay_audit.py`로 옮겼다. CLI는 기존 인자와 파일 입출력을 유지한다.
- checkpoint 포인터 해석을 `training/sac/checkpoint.py`로 옮겼다. 학습 CLI는 플랫폼 환경변수를
  설정한 뒤 import해 수치 라이브러리 초기화 순서를 유지한다.
- 장면 split/prefilter/validation locator/track 배열은 기존 `scenarios/womd20.py`,
  JSON 저장은 `io.py`, 선정 소스 해시는 `provenance.py`를 공유한다. JSON의 Unicode 표현·
  비유한 값 거부·부모 폴더 생성 여부를 기존 호출별로 유지했다.
- 과거 전용 `analyze_sac_restart.py`, `monitor_sac_training.py`, `monitor_sac_continuation.py`를 제거했다.
  continuation에서 현재 웹이 쓰는 판독은 먼저 보존했다. 진입점이 아니었던
  `scripts/evaluation/sac_evaluation_progress.py`도 공용 모듈로 이동해 옛 위치를 제거했다.
  따라서 이번 사라진 경로4개 중3개는 옛 CLI, 1개는 공용 모듈 이동이다.
- 호출부의 불필요한 import와 이동 뒤 빈 공간을 정리했다. `src→scripts` import0,
  scripts 간 연결20→6이다. 남은5개는 웹 내부 조율, 1개는 inventory가 CLI 메뉴를 읽는 연결이다.

파일/심볼 대응은 `experiments/historical.json`의 `framework-responsibilities-20261205`와
로컬 `outputs/framework_responsibilities_20261205/symbol-moves.json`에 있다.
새 audit의 `reviewer_sha256`는 옮긴 정식 모듈을 가리킨다. screen 소스 지문에도 옮긴
prefilter 구현이 포함된다. 이는 코드 위치 변경을 기록하는 차이이며 과거 보고서의 해시를 덮어쓰지 않는다.

## PPO 위치와 실제 이관 범위

[수정 목적별 코드 안내](../onboarding/code-navigation.md)를 README/HANDOFF/Framework에 연결했다.
현재5행동 PPO는 `src/autonav/decision/ppo/{policy,networks}.py`, 관측은
`environment/five_behavior/observation.py`, 연결은 `integration/ppo_sac.py`,
평가 조율은 `evaluation/ppo_sac.py`다. 모델 식별은 `configs/ppo/five_behavior_inference.json`이다.

가중치는 로컬 `outputs/deliveries/ppo_best021_20261204/package/checkpoint/`에 있고,
전달 전체 원본은 같은 delivery의 `frozen-source/`에 있다. 원본 PPO learner/rollout은
`frozen-source/src/training/ppo_womd/`, 실행기는 `frozen-source/scripts/train_ppo_womd.py`다.
**PPO 추론·SAC 연결은 이관됐지만 PPO 학습 루프는 현재 Framework로 이관되지 않았다.**
원본 학습은 `FiveBehaviorFrenetTeacher`를 사용하므로 PPO+SAC 공동 학습 코드로 볼 수 없다.
이 기능이 필요하면 별도의 계약 대조·이관이 필요하며 이번 구조 정리에서 임의로 만들지 않았다.

`ppo-best021-handoff.md`의 ITS4행동 PPO 유지 설명과 실제 WOMD 주행 미실행 설명은 현재 코드/
보고서와 달라 정정했다. 과거 사용자 실행은 01:18:30 KST 종료, 4조건/4원본 반복9episode,
1058틱·ROUTE_GOAL7/TASK_LOST2, 성능 미합격이다. **이번 재실행 결과가 아니다.**

## 추가 검토36개의 최종 처리

공용 기능/의존 정리17, 과거 전용 제거2, 공용 기능 이동 후 옛 위치 제거2,
웹 조율 유지1, 독립 비교 기능/검사 유지13, 관련 순환 해소 후 기능 유지1이다.
유지13개는 참조가 있다는 이유만으로 남긴 것이 아니다. 관측 감속·추세·가속·위치·속도 추정,
STOP 목적 등 서로 다른 계산 가정을 갖는다. 현재 기본 설정 선택과 비교 기능 지원을 구분하고,
PPO/SAC/PD·관측·행동·안전 기준 불변 제약에 따라 기본값은 바꾸지 않았다.
설정/보고서의 `_v1` 식별자는 버전별 Python 복사본과 구분한다.

| 파일 | 처리 | 근거 |
| --- | --- | --- |
| `scripts/project_catalog.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `scripts/dataset/discover_womd_onramp_review.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `scripts/dataset/reselect_sac_five_behavior.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `scripts/dataset/screen_womd_training.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `scripts/diagnostics/analyze_sac_restart.py` | 과거 전용 실행기 제거 | 과거 고정 실험 전용 실행기로 현재 통합 실행과 무관; Git/로컬 소스와 결과 보존 |
| `scripts/diagnostics/audit_sac_fixed_policy_continuation.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `scripts/diagnostics/audit_sac_fixed_policy_critic.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `scripts/diagnostics/monitor_sac_continuation.py` | 공용 기능 이동 후 옛 파일 제거 | 현재 소비 기능은 src/autonav로 이동하고 옛 실행부/위치는 복원 기록으로 분리 |
| `scripts/diagnostics/monitor_sac_training.py` | 과거 전용 실행기 제거 | 과거 고정 실험 전용 실행기로 현재 통합 실행과 무관; Git/로컬 소스와 결과 보존 |
| `scripts/diagnostics/validate_womd_physical_merge_sample.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `scripts/evaluation/sac_evaluation_progress.py` | 공용 기능 이동 후 옛 파일 제거 | 현재 소비 기능은 src/autonav로 이동하고 옛 실행부/위치는 복원 기록으로 분리 |
| `scripts/training/train_sac_five_behavior.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `scripts/visualization/render_womd_gt_merge_rollouts.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `scripts/web/sac_dashboard_data.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `scripts/web/sac_five_behavior_dashboard.py` | 웹 조율 기능 유지 | 웹 내 실행 상태/화면 조율은 실행 계층에 유지; 공용 판독은 run_status로 분리 |
| `scripts/web/update_sac_dashboard.py` | 공용 기능/의존 정리 | 다른 CLI에서 가져오던 공용 기능을 src/autonav로 이동/직접 참조; 기존 실행 인자와 책임 유지 |
| `src/autonav/environment/five_behavior/environment.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `src/autonav/environment/five_behavior/prediction.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `src/autonav/environment/five_behavior/prediction_acceleration.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `src/autonav/environment/five_behavior/prediction_position.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `src/autonav/environment/five_behavior/prediction_trend.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `src/autonav/environment/five_behavior/prediction_velocity.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `src/autonav/evaluation/sac/keep_progress_trial.py` | 공용 기능/의존 정리 | CurrentRouteView 중복을 공용 모듈로 통합하거나 solver 입력을 명시해 순환 의존 제거; 수식 유지 |
| `src/autonav/planning/fan/configuration.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `src/autonav/planning/references/longitudinal.py` | 공용 기능/의존 정리 | CurrentRouteView 중복을 공용 모듈로 통합하거나 solver 입력을 명시해 순환 의존 제거; 수식 유지 |
| `src/autonav/planning/references/sac_conditional_next.py` | 공용 기능/의존 정리 | CurrentRouteView 중복을 공용 모듈로 통합하거나 solver 입력을 명시해 순환 의존 제거; 수식 유지 |
| `src/autonav/planning/references/sac_current_lane_progress.py` | 공용 기능/의존 정리 | CurrentRouteView 중복을 공용 모듈로 통합하거나 solver 입력을 명시해 순환 의존 제거; 수식 유지 |
| `src/autonav/planning/references/sac_finite_map_reference.py` | 기능 유지·관련 순환 해소 | 유한 지도 경계 경로 기능 유지; 이 모듈에서 시작되던 순환은 solver 의존 역전으로 제거 |
| `src/autonav/planning/references/sac_next_anchor.py` | 공용 기능/의존 정리 | CurrentRouteView 중복을 공용 모듈로 통합하거나 solver 입력을 명시해 순환 의존 제거; 수식 유지 |
| `src/autonav/planning/references/sac_pd_viability.py` | 공용 기능/의존 정리 | CurrentRouteView 중복을 공용 모듈로 통합하거나 solver 입력을 명시해 순환 의존 제거; 수식 유지 |
| `src/autonav/planning/references/sac_stop_approach.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `tests/five_behavior/test_configured_stop_approach.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `tests/five_behavior/test_prediction_acceleration.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `tests/five_behavior/test_prediction_position.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `tests/five_behavior/test_prediction_trial.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |
| `tests/five_behavior/test_prediction_velocity.py` | 독립 비교 기능/검사 유지 | 서로 다른 예측/제약 가정의 비교 기능과 검증; 현재 기본값을 바꾸지 않으며 버전 복사본으로 취급하지 않음 |

## 복원과 검증

정리 직전 소스529파일을 로컬 `outputs/framework_responsibilities_20261205/source-before.tar.gz`에
보존했다. SHA256 `4dffe127d78d20f0c6e3189e7898d18b8ea5cac49ae7e5ce34fcebdad388af85`.
복원 가능한 Git HEAD와 미커밋 보관본을 구분하고 제거4파일의 양쪽 해시를 확인했다.
Git913파일·로컬529파일 실제 복원도 성공했다. 소스만 복원했으며 실행/학습하지 않았다.

실행 환경은 기존 `its-merge`, CPU/x64, `PYTHONDONTWRITEBYTECODE=1`, `WANDB_MODE=offline`이다.

| 실제 검증 | 결과·범위 |
| --- | --- |
| `python -m pytest tests/ -m 'not slow' -q -p no:cacheprovider` | **899통과**, 실패/skip0, 기존 NumPy/JAX 경고14. 단위 검사의 합성 update는 새 학습 실험과 구분 |
| 마지막 import 정리 후 architecture/목록/복원/장면/영상/패키징 집중 검사 | **66통과**, 경고5. 전체899와 중복 합산하지 않음 |
| `node --test tests/web/*.cjs` | **51통과**, 실패/skip0 |
| 고정 PPO 추론 전후·동결 원본 비교 | 9관측/297입력텐서, logits/value/행동 정확히 동일 |
| 고정 SAC 추론 전후·동결 원본 비교 | 30관측/60출력·48파라미터 leaf 동일, 최대 오차0 |
| 합성5행동 고정30틱 | 변경 전후 JSON의 경로/검사/제어/상태가 완전히 동일 |
| 이동 helper 비교 | 7개 함수 AST 동일, 장면 split1004개 동일, JSON2방식 바이트/오류 처리 동일 |
| 현재 Python335개 정적 검사 | 구문 오류0, core→CLI0, reference24모듈 순환0, scripts 간 연결6 |
| clean source로 wheel 생성/격리 import | Python212파일 바이트 일치, 새 모듈4개 포함/옛 위치4개 없음, PPO CLI help 성공 |
| `catalog verify --require-local` | 모델/설정/결과 등 등록 자산47항목 일치, 누락0 |
| `catalog verify-history framework-responsibilities-20261205 --require-local` 및 `catalog restore` | Git 원본·로컬 보관본 검사/양쪽 복원 성공 |
| 현재 설정·PPO/계약/PD/안전 소스 | 보호 목록29파일 바이트 동일(현재 설정12개 포함) |
| `git diff --check` | 통과. HEAD·staged 내용 불변, 커밋/푸시0 |

초기 집중 검사54통과/4실패는 split 이동 중 `hashlib` import 누락이었다. import를 복구하고
위 전체899와 마지막66검사를 실행했다. 잘못된 파일명을 지정한 첫 명령은 수집0으로 종료해
통과 수에 넣지 않는다. 정적 검증 보조 스크립트는 Git index 파일 바이트를 불변으로 가정해
한 번 중단했다. 상태 조회로 변할 수 있는 index 메타데이터와 staging 내용을 구분하도록 수정했고,
시작 전 `index-before.patch`와 현재 `git diff --cached --binary`의 동일성을 확인했다.
제품의 호환성·검사 기준을 낮춘 것이 아니다.

검증 로그/JSON·wheel·복원본은 모두 로컬 `outputs/framework_responsibilities_20261205/`에 있다.
대형 데이터/연구 산출물655파일 전체 해시 검사는 앞선 단계의 결과이며 이번에 재실행한 것으로
표시하지 않는다. 실제 WOMD 성능 평가·독립 test·GPU·새 학습 실험·실제 브라우저 검사는 미실행이다.

## 현재 상태와 다음 작업

이번에 확인한 공용 책임·순환·옛 CLI·PPO 안내 불일치는 정리했다. 별개의 비교 알고리즘은
유지 사유를 남겼다. 테스트 통과를 PPO 학습 이관이나 주행 성능 해결로 확대하지 않는다.
개발할 때 `code-navigation.md`에서 기능을 고르고 정식 파일을 수정하면 된다.

웹 backend의 import 경로와 `outputs/sac_dashboard_project/current.json`은 갱신했다.
현재 실행 중인 서버에는 사용자가 기존 웹 터미널에서 종료 후 `python -m scripts web`으로
재시작해야 새 backend가 반영된다. 서버를 자동 재시작하지 않았다.

노션 기존 [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
[02. 시스템 구조와 코드 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802),
[04. 다음 작업과 재현·출처](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)에 반영했다.
저장 후 세 페이지를 다시 읽어 새 상태·검증·PPO 학습 이관 한계와 기존 본문의 동일성을
확인했다. 새 절 중복0이며 과거 실험·실패 기록은 보존했다. Git 미커밋 상태이고 기존 로컬
커밋/사용자 변경을 임의로 재작성하지 않았다.
