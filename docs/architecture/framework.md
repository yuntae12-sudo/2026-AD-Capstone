# 프로젝트 Framework — 정식 구현과 실행 경로

## 2026-12-05 ITS 개발 종료 반영

현재 정식 구현은 5행동 PPO·SAC·PD다. ITS 전용 구현과 이를 사용하는 과거 실행 경로는
Git/로컬 보관본으로 복원하고 현재 패키지·메뉴에서는 제거했다. 데이터·체크포인트·결과는 보존한다.
현재 사용 기능을 찾는 위치는 아래 「현재 배치」와 [실행 안내](../../scripts/README.md)를 따른다.
퇴역 파일·검증·복원 명령은 [작업 기록](../records/its-retirement-20261205.md)에 있다.
과거 reference 계보와 남은 중복 진단 정리는 아직 완료되지 않았다.

## 2026-12-04 실제 PPO와 SAC 추론 통합

5행동 PPO는 `src/autonav/decision/ppo/{networks,policy}.py`의 정식 구현을 수정한다.
모델별 이름은 `configs/ppo/five_behavior_inference.json`에서 선택한다. 기존 ITS4행동
PPO는 통합 당시 별도 `its_merge/`에 두었고, 2026-12-05 개발 종료에 따라 제거했다. 실행은 `python -m scripts ppo-check`,
`python -m scripts ppo-sac prepare/run`, 공용 조율은 `src/autonav/evaluation/ppo_sac.py`다.
PPO→새 token→SAC→7후보→PD 연결은 기존 `integration/ppo_sac.py`를 그대로 사용한다.

SAC의 원본 소스 복원/학습 재개와 현재 추론 이관은 별개다.
`planning/sac/inference_checkpoint.py`는 명시한 원본 manifest·가중치와 현재 추론
소스 hash/파라미터 구조를 확인한다. 이관 근거는 `experiments/sac-inference-migration.json`에
있으며 현재 구현이 바뀌면 원본과의 출력 비교를 다시 수행한다. 원본 해시를 덮어쓰지 않는다.
[모델 위치·실행·검증 범위](../onboarding/ppo-best021-handoff.md)를 따른다.
아래 파일 수와 미통합 표기는 각 작업 당시의 이력이다.

## 2026-12-04 scripts 루트 연구 코드 배치

후속 사용자 요청으로 루트 비호환151개를 전수 분류했다. 패키지·명령 진입점3개는 남기고
148개를 기존 역할별 폴더로 이동했다(진단132/학습7/평가6/데이터2/웹1).
이 이동 당시 루트 Python은221→73개, scripts 전체는304개였다. 이후4단계에서
과거 실행기22개,5단계에서 루트 호환70개를 제거해 현재는 루트3개/전체212개다.
148개 이동 때 루트 연결 파일을 추가하지 않았으며 현재 호출은 역할별 경로를 사용한다.
[이동표와 시작 시점 참조](scripts-root-moves-20261204.json),
[실행 위치 안내](../../scripts/README.md)를 따른다.

`autonav.paths.script_path`는 이름으로 현재 실행 경로를 찾는다. 실험 launcher의 하위 명령,
웹의 프로세스 발견, 소스 지문 검사가 새 구현을 참조한다. 실행 기록의 과거 경로와 해시는
보존하며, 과거 소스 재현은 기존 legacy 복원을 사용한다. 연구 알고리즘·기본 설정 채택을
바꾼 작업이 아니다. 아래 기록의 파일 수·경로는 각 단계 당시 기준이다.

## 2026-12-04 scripts 내부 책임 정리

`scripts/training/sac_experiment_runtime.py`는 특정 실험의 gate·runner 지문·재개 trace를
관리한다. 공용 로딩·KEEP/FOLLOW 평가는 `evaluation/sac/legacy_runtime.py`,
Actor 추론은 `planning/sac/legacy_inference.py`로 분리했다(`src/autonav/` 기준).
평가 함수는 호출자가 전달한 runner 지문을 기록하며 scripts를 import하지 않는다.

웹·영상이 쓰는 표 집계와 곡선 계산은 `evaluation/sac/report_metrics.py`로 공유한다.
표준 라이브러리만 사용하는 모듈이라 웹 import가 학습 라이브러리를 초기화하지 않는다.
두 웹 report 모듈 간 양방향 import와 영상→웹 통계 의존성을 제거했다.
진행 표시의 실제 구현은 `scripts/evaluation/sac_evaluation_progress.py`다.
두 이전 루트 호환 파일은5단계에서 제거했다. 실제 구현을 직접 import한다.

새 runner·영상 지문은 실제 계산 구현을 포함한다. 이전 모델/보고서의 hash는 바꾸지 않는다.
학습·평가가 공유하는 collection/initialization/preflight의 추가 분리는 후속 범위다.

## 2026-12-04 추가 파일 배치

사용자 요청에 따라 실행기·웹 보조39개를 `scripts`의 역할별 하위폴더로,
공용 계산·보고서5개를 `src/autonav`로 옮겼다.
[정확한 이전/새 경로](framework-file-moves-20261204.json)와
[변경·검증 기록](../records/framework-file-moves-20261204.md)을 참고한다.
이동 당시 만든 이전 경로44개의 호환 파일도5단계에서 제거했다. 새 위치를 직접 사용한다.
알고리즘·임계값·학습 규약은 바꾸지 않았다. 소스 경로와 바이트가 바뀌므로
과거 checkpoint의 해시를 현재 구현에 맞춰 다시 쓰지 않는다.

발표·포스터 제작4묶음은 로컬 `paper/poster`, `paper/presentation`으로 옮겼다.
기존 전달물·실험 기록의 과거 경로는 이동표로 해석하며 원본 해시는 보존한다.
locator 실행 manifest·진행 JSONL은 `outputs/merge_v2_locator/scan_20260922_20260924/`에
보관하고, 기존 `data/manifests/v2/`의 두 경로는 과거 재개를 위한 상대 symlink로 유지한다.
이 보관 폴더명은 이번 새 실험 실행 ID가 아니다.

실패 분석의 역방향 의존성을 제거하기 위해 `sac_experiment_runtime.py`의
`summarize_episodes` 함수만 `evaluation/sac/legacy_metrics.py`로 그대로 옮기고
기존 위치에서 호환 export한다. 이 파일 배치 단계에서 보류했던 runtime 책임 분리와
`sac_evaluation_progress.py` 이동은 위의 후속 scripts 정리에서 완료했다.
삭제 후보 정리는 별도이며 이번 scripts 정리에서도 추가 삭제하지 않았다.

2026-12-03, `refactor/yuntae_261203`. Phase 1의 패키징 기준은
`8bb698bb92a66e518da5cb375e1537a2724bbb98`이다. Phase 2에서는 그 위에서 함수·클래스의
책임과 의존 관계를 나눴다. 알고리즘·설정·연구 원본은 유지한다.
Phase 3는 `44b6e1d0b5ca382da112c231b5b3786c219ce786`을 기준으로 실험 연결·실행 명령·삭제 후보를
정리했다. 현재 인계와 과거 학습의 설정·소스 지문을 구분하며 연구 원본은 같은 위치에 보존한다.

## 현재 배치

```text
src/autonav/
├── contracts/                       # 관측·행동·경로 및 Ego/PD 상태 계약
├── scenarios/                       # WOMD·manifest·도로 기하, ITS merge/vendor
├── environment/
│   ├── womd_control/                 # 제어 환경·관측·검증 연결
│   └── five_behavior/                # Capstone 5행동 환경
├── decision/ppo/                    # 현재 5행동 PPO networks/policy
├── planning/                        # trajectory/interpolation, SAC 추론·신경망
│   └── {fan,references}/             # Seven-Fan / 정식 경로 및 정리할 과거 reference
├── control/                         # pd.py / vehicle_model.py / tracking.py
├── integration/                     # 외부 PPO와 SAC 연결 계약
├── training/sac/                    # SAC 학습 상태·update·runner·preflight
├── visualization/
├── safety/                          # 경로 검사·검사 결과
├── evaluation/sac/                  # 평가 실행·metrics·진단 사례 선택
├── io.py                            # JSON/JSONL 입출력
└── provenance.py                    # 파일 해시·SAC 소스 범위
scripts/{training,dataset,diagnostics,evaluation,visualization,web,compat}/
scripts/__main__.py                  # python -m scripts 공통 진입점
experiments/                         # catalog / 전체 설정·스크립트 inventory
configs/  tests/  data/  outputs/  docs/  web/  results/  paper/
```

Phase 1에서 원래 `src/` 206개 Python 파일과 주요 CLI 20개를 이동했다.
[파일별 정확한 이동표](phase1-file-map.json)를 기준으로 찾는다. `src/__init__.py`는
이전 import의 클래스·모듈 정체성을 유지하는 호환 진입점이다. 새 코드에서는
`from autonav...`를 사용한다. 수치 라이브러리는 패키지 import 시 초기화하지 않는다.

Phase 2의 정확한 함수·클래스 위치는 [책임 분리표](phase2-symbol-map.json),
실행한 검사와 한계는 [Phase 2 기록](../records/framework-phase2-20261203.md)에 있다.

`experiments/`는 주요 기록5개의 설정·모델·manifest·결과·보관 소스를 연결하고,
2026-12-05 작업 트리의 설정224개/스크립트103개를 목록화한다. [실험 목록과 갱신 방법](../../experiments/README.md)을 따른다.
기존 config와 결과는 이동하지 않는다. `tests/`는 기존 분류·테스트 식별자를 유지하고
각 테스트의 import를 이동표에 맞게 수정했다. 전후 회귀 비교를 위해 물리적인
테스트 재분류는 보류했다. `tests/test_packaging.py`는 새 패키징·실행 호환성을 검증한다.

## 어떤 코드를 어디서 수정하나

아래 경로는 `src/autonav/` 기준이다. 기존 파일은 호환 export로 남지만 새 코드는
실제 구현 모듈을 import한다. 검사 함수를 계측하거나 monkeypatch할 때도 실제 소유
모듈인 `safety.trajectory`를 대상으로 한다.

| 수정할 내용 | 구현 위치 |
| --- | --- |
| 자차 상태·PD 메모리·추종 오차 자료형 | `contracts/control.py` |
| 경로 보간과 미분·샘플링 | `planning/trajectory.py`, `planning/interpolation.py` |
| PD 제어·비상제동 / 차량 상태 예측 | `control/pd.py` / `control/vehicle_model.py` |
| 충돌·도로·속도·추종 가능성 검사 | `safety/trajectory.py`, `safety/types.py` |
| SAC 정책·공유 신경망·모델 선택 | `planning/sac/{policy,networks,actor_factory,critic_factory}.py` |
| SAC 학습·평가 | `training/sac/five_behavior_runner.py` / `evaluation/sac/five_behavior.py` |
| 에피소드 지표·로그 | `evaluation/sac/metrics.py` |
| ITS PPO 추론 / 학습 상태·loss | `decision/ppo/its_merge/` / `training/ppo/{state,loss}.py` |
| manifest·데이터 선택 / 실행 설정·사전 확인 | `scenarios/five_behavior_manifest.py` / `training/sac/{configuration,preflight}.py` |
| 실행 지문·파일 해시 | `training/sac/provenance.py`, `provenance.py` |
| 현재 명령 경로 생성 본체 | `planning/references/command_reference.py` |
| 속도·거리 / XY 형상 / 정지 경계 | `planning/references/{longitudinal,lateral,stop}.py` |
| 과거 비교 옵션 선택·후처리 순서 | `planning/references/registry.py`, `planning/fan/configuration.py` |

SAC/PPO 추론 모듈은 학습·CLI 모듈을 import하지 않는다. 학습은 추론의 공통 신경망을
사용한다. 평가기는 학습 runner에 의존하지 않지만 기존 collection·초기화·preflight
함수는 공유한다. 이를 학습 패키지와 완전히 독립된 평가기로 표현하지 않는다.
`src/autonav → scripts` import는 제거했다. 의존 관계 검사는 정적 직접 import 범위이며
호환 alias와 함수 안의 지연 import까지 모두 없앴다는 뜻은 아니다.

## 행동별 Reference를 찾는 순서

현재 인계 후보는 `planning/fan/configuration.py`에서 정식 `CommandReference`를 선택한다.
현재 기능을 수정할 때는 위 네 정식 파일을 먼저 본다. `registry.py`의 등록 이름은
과거 비교 옵션을 유지하며, 그 옵션에서 사용하는 기존 클래스 계보는 보존한다.
추가 옵션의 적용 순서는 `planning/fan/configuration.py`에 있다. 아래 표는 과거 비교
구현과 독립 보정 기능을 추적할 때의 위치다. 현재 기본 구현의 수정 위치와 구분한다.

| 행동 | `planning/references/`에서 찾을 파일·키워드 |
| --- | --- |
| KEEP | `sac_keep_forecast_reference.py`, `sac_current_lane_progress.py` |
| FOLLOW | `sac_pd_reference*.py`, `sac_residual_kinematics.py`의 FOLLOW 옵션 |
| MERGE | `sac_maneuver_lateral.py`, `sac_lateral_*.py`, `sac_pd_reference*.py` |
| AVOID | `sac_predictive_avoid_reference.py`, `sac_residual_kinematics.py`의 AVOID 옵션 |
| STOP | `sac_stop_*.py`, `sac_finite_stop_objective.py`, `sac_stationary_suffix.py` |

9개 진단 스크립트의 동일 `select_cases`는 `evaluation/sac/diagnostics.py`로 통합했고,
`planning/references/sac_residual_speed.py`를 직접 사용한다.
비슷해 보이지만 검증 조건·전역 의존성이 다른 audit 함수는 합치지 않았다.

## 설치와 실행

기존 환경에서 저장소 루트 기준으로 설치한다.

```bash
python -m pip install -e . --no-deps --no-build-isolation
python -m scripts
python -m scripts catalog list
python scripts/training/train_sac_five_behavior.py --help
python scripts/training/train_ppo.py --help
python scripts/evaluation/check_ppo_sac_handoff.py --help
python scripts/web/serve_sac_dashboard.py --help
```

현재 `python -m scripts ppo ...` 또는 `python scripts/training/train_ppo.py ...`를 사용한다. 루트 호환 명령은 종료했다.
일반 import에 `PYTHONPATH=.`는 필요 없다. config와 output의 상대 CLI 인자는
기존처럼 실행 디렉터리 기준이므로 작업 명령은 저장소 루트에서 실행한다.
editable 설치는 저장소 리소스를 자동으로 찾는다. 별도 wheel 설치에서는
`AUTONAV_PROJECT_ROOT`를 config/data/outputs가 있는 checkout으로 지정해야 한다.

## 과거 체크포인트와 실행

파일 경로·import 변경은 소스 SHA-256을 바꾼다. 기존 strict loader의 해시 비교,
버전 일치, replay 검사 기준은 유지한다. 과거 metadata를 새 코드의 것으로 재작성하거나
과거 결과를 새 구현에서 측정한 결과로 표시하지 않는다.

과거 실행은 당시 Git 소스를 **새 로컬 폴더**에 복원해 수행한다.

```bash
python scripts/compat/legacy_runtime.py --prepare-only
python scripts/compat/legacy_runtime.py \
  --entry scripts/check_ppo_sac_handoff.py -- \
  --configuration configs/experiments/sac_five_behavior_preppo_candidate_20261202.json \
  --manifest outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/latest-checkpoint.json \
  --output outputs/my_original_handoff_check
```

기본 소스는 패키징 전 `7bdb0cbb7926d5868f246b4369dcecbc25acf589`이며,
`--source-ref <commit>`으로 명시할 수 있다.
`outputs/compatibility/<commit>/`에 Git 원본을 검증하고 실행한다. outputs와 로컬 데이터·locator는 기존 위치에 연결하고, Git에 동결된 manifest는
당시 바이트를 유지한다. 복원 폴더의 Git HEAD도 당시 커밋으로 고정한다. 모델·manifest·결과 원본은 변경하지 않는다. 출력은 새 경로를 지정한다.

최종 SAC checkpoint의 학습 당시 소스는 기준 커밋보다 이전이다. 학습 당시와 다른
`src/planning/sac_command_reference.py` 1개와 나중에 추가된
`src/planning/sac_keep_forecast_reference.py` 1개가 확인됐다. 정확한 학습 재개를 위한
소스 준비는 아래와 같다. **이 명령은 학습을 시작하지 않는다.**

```bash
python scripts/compat/legacy_runtime.py \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/latest-checkpoint.json \
  --source-files outputs/sac_integration_trials_20261201/source-after \
  --prepare-only
```

도구는 checkpoint에 기록된 135개 소스 해시와 맞는 바이트만 받아들인다.
보관본이 없거나 다르면 실패한다. 원래 소스 지문에 없던 파일은 새로 만든 복원 폴더에서만
제외한다. 원본 연구 파일은 유지한다. 복원 내역은 그 폴더의
`source-reconstruction.json`에 남는다. 다른 컴퓨터에는 Git 외에 해당 로컬 checkpoint,
원본 소스 보관본, 데이터가 필요하다.

실행할 경우 같은 옵션에 `--entry scripts/train_sac_five_behavior.py -- ...`를 붙인다.
학습 시 사용한 config는 `configs/experiments/sac_five_behavior_integration_candidate1000_20261201.json`이다.
인계용 `preppo_candidate` config와 구분한다. 새 학습·재개는 이번 단계에서 실행하지 않았다.

이것은 **기존 소스의 복원**이다. 새 패키지로 checkpoint를 이관하는 기능은 구현하지 않았다.
새 패키지의 strict 복원에서 과거 source/factory 해시 불일치가 발생하는 것은 의도된 검증이다.
정식 CLI도 이 검사를 우회하지 않는다.

Phase 2의 소스 지문은 새 control/safety/추론/평가 구현을 포함한다. 경로만 바뀐
호환 파일을 해시하고 실제 구현 변경을 놓치지 않도록 `sac_source_paths()`를 공용으로 쓴다.
공유 planning/scenarios/control 하위 경로를 넓게 포함하므로 ITS 공유 코드의 변경도
지문을 바꿀 수 있다. 이는 보수적인 불일치 탐지이며 과거 해시를 번역하지 않는다.
패키징 이후 커밋을 복원할 때도 복원 폴더의 `src/`와 config를 우선 사용한다.

## 웹과 과도기 파일

웹 명령은 새 주요 CLI 경로를 가리킨다. 프로세스 확인은 이전·새 CLI 및 원본 소스
복원 폴더의 정확한 경로를 인식한다. PID·시작 시점·output 식별 검사는 유지한다.
과거 보고서의 소스와 현재 코드가 다르면 불일치를 계속 표시한다.
서버는 사용자가 직접 재시작해야 Python 변경이 반영된다. 기존 실행과 영상을 보존한다.

웹의 구현 존재 검사에도 새 모듈을 반영했다. 영상의 공통 runtime 증거 검사에서는
분리된 PD/차량/경로/안전 파일의 해시를 함께 검사한다. 과거 기록은 그 당시 파일 집합을
유지하고, 새로운 기록의 분리 모듈 누락·변경을 허용하지 않는다.

Phase 3에서는 현재 설정과 과거 학습·비교를 목록으로 구분하고 공통 명령을 추가했다.
실제 계산 코드251파일의 내용은 Phase 2와 같다. `python -m scripts`는 명시적으로 고른
기존 스크립트로 프로세스를 교체하며 인자·CWD·PID/신호 의미를 유지한다.
[명령별 대응표](../../scripts/README.md)를 참고한다.

0바이트 placeholder4개만 제거했고 버전별 reference, 진단 helper, 과거 실행 스크립트는 유지했다.
이를 미사용 또는 삭제 가능으로 단정하지 않는다. 캐시·소스 미확인 pyc·개인 부가정보는
[정리 판단표](../records/framework-cleanup-20261203.md), 실제 검증과 미검증 범위는
[Phase 3 기록](../records/framework-phase3-20261203.md)에 있다.

## 정식 경로 생성기 통합 — 2026-12-04

현재 SAC 인계 후보의 경로 생성 본체는 `planning/references/command_reference.py`의
`CommandReference`다. 38개 버전 클래스의 상속을 현재 실행 경로에서 제거하고,
목표 속도·거리 계산은 `longitudinal.py`, XY 형상은 `lateral.py`, 정지 경계 계산은
`stop.py`로 모았다. 후보 보정 순서·설정·안전 기준과 과거 비교 옵션은 유지한다.
이후 현재 기능 개선은 정식 파일을 수정한다.5단계에서 공통 계산 소비자를 직접 연결했고,
비교 설정·직접 클래스 검사에 쓰는 과거 계보39파일은 유지했다. [수정 위치와 실행 순서](command-reference.md)를 참고한다.


## 고정 정책 진단 공통화 — 2026-12-04

Q/누적 보상 진단의 공통 실행은 `src/autonav/evaluation/sac/policy_diagnostics.py`,
사례·이력·환경 복사·할인 계산은 같은 폴더 `diagnostics.py`를 수정한다.
실험별 실행기는 출처 검사를 선택하는 진입점이며 같은 계산을 복사하지 않는다.
범위·기존 미커밋 이동과의 관계·재현은 [진단 구조 안내](policy-diagnostics.md)를 따른다.


## 현재·과거 개발 경로 분리 — 2026-12-04

현재 설정과 공통 명령은 `python -m scripts catalog inventory`로 먼저 찾는다.
과거 전용 실행기22개는 복원 소스·해시 확보 후 제거했고 `catalog history`에서 찾는다.
모델·데이터·결과와 참조가 남은 비교 옵션은 보존한다.
[현재/과거 구분 및 소스 복원](current-and-historical.md)을 따른다.

## 호환 연결 정리 — 2026-12-04

루트 wrapper70개를 제거해 scripts 루트 Python은 공통 진입점3개만 남겼다.
호출자·테스트·실행 안내는 실제 구현 위치를 사용한다. Phase1~3의 과거 호환 유지 기록과 구분하며 현재 CLI 지원 범위는 [scripts 안내](../../scripts/README.md)를 따른다.
`src.*` 모듈 정체성/직렬화 호환, 원본 소스 복원, 기존 실행 중 프로세스 식별은 유지한다.
과거 reference39개는 비교 옵션과 직접 클래스 검사의 소비자가 있어 보존한다. 공용 계산만
필요한22개 호출 파일은 정식 longitudinal/lateral/stop을 직접 참조한다.
[종료/유지 판단과 검증](../records/compatibility-cleanup-20261204.md)을 참고한다.
