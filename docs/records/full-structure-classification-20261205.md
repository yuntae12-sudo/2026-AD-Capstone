# 전체 폴더·파일 역할 재분류 — 2026-12-05

> **최신 판단은 아래 「18:43 더블체크 — 분류 수정과 실제 검증」 절이다.**
> 18:23 초안의 일부 개명·테스트 배치·삭제 후보 강도를 정정했다. 현재 CSV는547행/검토173행이다.
> 앞부분의 02:42 조사와18:23 초안은 당시 기록이며 현재 삭제·이동 확정 목록으로 사용하지 않는다.

사용자 요청은 configs를 예로 든 **전체 프로젝트 재분류**다. 삭제·이동·리팩토링 실행·커밋·푸시는 하지 않는다. 기존 미커밋 변경을 유지한다.
기준 브랜치 `refactor/yuntae_261203`, HEAD `759a421b4cb02ccf593f548038dd93c1811e7991`. 조사 기준 기록 시각 `2026-12-05T02:42:23.545327+09:00`. 이번 조사 전 상태는 수정66·삭제272·미추적26개다. 기존 삭제272개를 이번 삭제로 집계하지 않는다.

## 결과를 보는 순서

- 로컬 필터형 전체 개발 분류표: [index.html](../../outputs/full_structure_review_20261205/index.html). 서버 없이 HTML을 열고 상위 폴더/분류/파일명으로 필터링한다.
- [개발·설정·테스트·문서 614개 CSV](../../outputs/full_structure_review_20261205/development-files.csv): 파일별 역할, 판단 근거, 제안 처리, 제품/테스트 소비자.
- [전체 파일 CSV](../../outputs/full_structure_review_20261205/all-files.csv): Git 내부·로컬/비추적·원본·산출물까지 포함한 55,010개 경로.
- [정리 후보 CSV](../../outputs/full_structure_review_20261205/cleanup-candidates.csv): 삭제 후보, 분리/통합/문서 정정, 재생성물, 추가 확인을 구분한다.
- [조사 전 삭제 상태](../../outputs/full_structure_review_20261205/preexisting-deletions.json): 앞선 작업으로 이미 없는272개. 복원이나 추가 삭제하지 않았다.

개발 파일614개는 **유지359 / 기록 보존108 / 검사 후 정리89 / 삭제 후보58**로 분류했다. 89개는 파일 전체를 지우자는 뜻이 아니다. 공용 함수 분리, 유효한 테스트 이관, 과거 옵션 정리, 문서 정정 등이 포함된다. 파일 수는 완료 기준이 아니다.

## 상위 폴더별 역할과 실제 상태

아래 수는 조사 시점의 파일·symlink다. 디렉터리는 별도로 집계했고, symlink 대상은 따라가 중복 집계하지 않았다. 이번 보고서/분석 산출물은 조사 대상에 소급 추가하지 않았다.

| 상위 위치 | Framework 역할 | 유지 | 기록 보존 | 검사 후 정리 | 삭제 후보 | 캐시/부가정보 | 추가 확인 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(root)` | 설치·의존성·실행 안내·협업 지침과 저장소 운영 설정 | 9 | 0 | 0 | 0 | 0 | 0 |
| `.git` | Git 이력과 브랜치·인덱스 등 저장소 내부 상태 | 2780 | 0 | 0 | 0 | 0 | 0 |
| `.github` | GitHub 협업 설정과 양식 | 1 | 0 | 0 | 0 | 0 | 0 |
| `configs` | 현재 학습·평가·데이터 처리의 조건·하이퍼파라미터·공통 계약 | 13 | 0 | 5 | 6 | 0 | 0 |
| `data` | 원본 주행 데이터와 장면·분할·선정 근거 | 0 | 207 | 0 | 0 | 0 | 0 |
| `docs` | 설계·계약·실행 안내·협업 규칙과 날짜별 기술 기록 | 10 | 100 | 11 | 0 | 0 | 0 |
| `experiments` | 설정·코드·모델·데이터·결과·복원 근거를 연결하는 목록 | 0 | 8 | 2 | 0 | 0 | 0 |
| `src` | 핵심 알고리즘과 재사용 가능한 기능 | 131 | 0 | 32 | 16 | 27 | 0 |
| `scripts` | 학습·평가·데이터 처리·진단·시각화·웹 실행 진입점 | 48 | 0 | 23 | 23 | 5 | 0 |
| `tests` | 현재 기능·계약·출력·패키징·화면의 회귀 검사와 기준 입력 | 143 | 0 | 20 | 13 | 0 | 0 |
| `web` | 실험 상태·결과·영상·실패 기록을 표시하는 화면 | 4 | 0 | 0 | 0 | 0 | 0 |
| `outputs` | 실행별 모델·로그·보고서·영상·동결 소스 등 로컬 산출물 | 0 | 36175 | 32 | 0 | 1000 | 13621 |
| `results` | 공유할 비교 결과·지표·그림 | 0 | 37 | 0 | 0 | 0 | 0 |
| `paper` | 논문·발표·포스터·참고 자료와 묶음 재생성 도구 | 0 | 374 | 0 | 0 | 2 | 0 |
| `wandb` | W&B 로컬 실행 기록·로그·메타데이터 | 0 | 132 | 0 | 0 | 0 | 0 |

원본·연구 결과는 현재 프로그램이 직접 쓰지 않아도 보존한다. 그렇다고 그 결과를 만든 옛 Python을 현재 개발 경로에 모두 남겨야 하는 것은 아니다. 과거 소스는 Git/검증된 동결본으로 연결한다. `outputs` 추가 확인13,621개는 복원·패키징 검사용 사본으로 보이는 파일이며, 자동 삭제 확정 수가 아니다.

## 현재 남길 중심 실행 경로

| 기능 | 먼저 확인할 파일 |
| --- | --- |
| 실제 5행동 PPO | `src/autonav/decision/ppo/{networks,policy}.py`, `configs/ppo/five_behavior_inference.json` |
| PPO→SAC 결합 | `src/autonav/integration/ppo_sac.py`, `src/autonav/evaluation/ppo_sac.py`, `scripts/evaluation/evaluate_ppo_sac.py` |
| SAC 추론/학습 | `planning/sac/{networks,policy,inference_checkpoint}.py`, `training/sac/{learner,checkpoint,five_behavior_runner}.py` (src/autonav 아래) |
| 정식 경로 생성 | `src/autonav/planning/references/{command_reference,longitudinal,lateral,stop}.py`와 현재 선택되는 기능 모듈 |
| 현재 데이터 | `scenarios/{womd20,womd20_index,five_behavior_manifest,five_behavior_selection}.py` (src/autonav 아래), `scripts/dataset/reselect_sac_five_behavior.py` |
| 차량·안전·상태 | `src/autonav/{contracts,control,safety,environment}/`의 현재 구현 |
| 웹·영상 | `web/sac_dashboard/`, 역할별 실행기, 공용 보고/영상 함수. 과거 결과 열람 기능과 현재 주행 실행은 구분 |

현재 인계 후보는 성능 합격 모델이 아니다. 별도 SAC 학습 설정과 독립 모형/비교 기능의 존재를 전역 기본 채택이나 새 학습 허가로 해석하지 않는다.

## 폴더를 옮기기만 해서는 해결되지 않은 문제

### 1. 종료한 ITS 데이터 구축 묶음

`configs`의 YAML6개뿐 아니라 `scripts/dataset`의 옛 추출·tier/동결 처리13개와 셸3개, 옛 TFExample loader/추출 모듈7개가 연결돼 있다. 현재 native 5행동 데이터 경로와 구분해 한 묶음으로 정리할 대상이다. 연결된 전용 테스트도 같은 분류표에 기록했다.
`scenario_proto_loader.py`와 `merge_v2.py`는 protobuf 읽기·자료형과 과거 판정이 섞여 있으므로 일괄 삭제하지 않는다. `lane_geometry.py`, `physical_merge_validation.py`의 지도 투영/물리 검토 기능도 보존한다.

### 2. 정식 실행 없이 테스트/옛 별칭만 남은 모듈

- `evaluation/sac/{critic_initialization,initial_state_capture,target_components,successor_reconstruction,terminal_retention_exposure,fixed_policy_critic}.py`: 현재 src/scripts 실행 소비자 없이 전용 테스트만 있다. 과거 실험 helper를 유지하려고 테스트를 남기는 순환을 끊되, 현재 학습기에 유효한 검증 성질은 이관한다.
- `planning/references/{sac_corridor_lateral,sac_maneuver_lateral}.py`: 현재 함수/정적 import 소비자가 없고 옛 alias만 남아 있다. 현재 사용하는 `sac_pd_corridor_lateral.py`와 구분한다.
- `visualization/sac_failure_report.py`: 현재 개발 경로에 소비자가 없는 과거 보고서 생성기. 원본 보고서는 보존한다.
- `environment/five_behavior/reference.py`: 현재는 통합 테스트의 기준 제안 생성기로 쓰인다. 기능을 없애기보다 테스트 helper 배치 대상으로 분류했다.
- `tests/{control,policies,rewards,tracking}/__init__.py`: 실제 검사 없이 남은 빈 패키지4개다.

이는 개발 경로 소비 분석 결과다. 동결 소스나 로컬 분석 스크립트의 사용은 별도 원본/복원 관계로 다루며, 삭제 실행 전 동적 import·checkpoint 복원 근거를 확인해야 한다.

### 3. 현재 기능과 과거 옵션이 같은 모듈에 혼재

`sac_current_lane_progress.py`의 `CurrentRouteView`는 현재 `longitudinal.py`와 `sac_stop_feasibility.py`가 사용한다. 반면 `CurrentLaneProgress` wrapper의 옵션은 남은 설정에서 선택하지 않는다. 따라서 파일 전체 삭제가 아니라 공용 view를 남기고 과거 wrapper를 구분해야 한다. `evaluation/sac/keep_progress_trial.py`에도 같은 역할의 view가 중복된다.
현재 인계 환경은 `prediction_window.py`의 창 기반 예측을 선택한다. `prediction.py`, `prediction_trend.py`, `prediction_acceleration.py`, `prediction_position.py`, `prediction_velocity.py`는 별도 비교 분기/테스트로 남아 있다. 서로 다른 모형을 숫자 이름만으로 합치지 않고, 독립 지원 필요성과 종료할 비교 옵션을 확인할 대상으로 분류했다.
`FiveBehaviorEnvironment`와 fan `configuration.py`는 정식 파일로 유지하면서 위 옵션 dispatch를 정리할 대상이다. 현재 안전·보상·행동/관측 기준을 바꾸는 제안이 아니다.

### 4. 현재 경로 생성의 순환 의존

정적 모듈 그래프에서 다음6개가 하나의 순환 의존 묶음이다. 일부가 함수 내부에서 import되므로 이 결과만으로 런타임 import 오류를 주장하지 않는다.

`longitudinal.py` ↔ `sac_current_lane_progress.py` / `sac_pd_viability.py` / `sac_next_anchor.py` / `sac_conditional_next.py` / `sac_finite_map_reference.py`.
공용 자료형·수치 계산과 이를 선택/확장하는 wrapper의 의존 방향을 정리할 대상이다. 현재 활성 계산이므로 삭제가 아니라 동일 입력의 출력·상태를 보존하는 통합 검토다. 함수 내부 import를 파일 위로 올리기만 하는 수정은 제안하지 않는다.

### 5. scripts에 남은 재사용 기능

현재 `src`→`scripts`의 정적 Python import는0개지만, scripts 사이의 import 연결은28개다. 모두 잘못된 연결이라는 뜻은 아니다. 재사용 책임이 실행기에 섞인 사례를 별도로 분류했다.

- `scripts/web/sac_dashboard_data.py`가 옛 `monitor_sac_continuation.py`의 `SCOPES/latest_update/live`를 사용한다. 웹의 기존 결과 열람을 유지하면서 판독 기능을 분리해야 한다.
- `scripts/project_catalog.py`의 목록 요약은 웹이 사용하고, `screen_womd_training.py`의 장면 함수는 여러 제어 진단에서 import한다.
- `audit_sac_fixed_policy_{critic,continuation}.py`의 계산은 여러 평가 CLI가 공유한다. CLI를 없애는 것과 공용 계산을 src로 옮기는 것을 구분한다.
- `figures/capstone_midterm/`는 옛 PPO 결과의 발표 그림 생성용이다. paper 자료 묶음/당시 Git과 연결할 대상으로, 현재 모델 실행기와 구분했다.

### 6. 문서와 실험 목록의 현재 상태 불일치

- `docs/architecture/policy-diagnostics.md`는 이미 없는 `evaluation/sac/policy_diagnostics.py`와 테스트를 정식 위치로 안내한다.
- `ppo-sac-integration-quickstart.md`는 팀 PPO가 전달 전이라고 안내한다. `ppo-sac-five-behavior-interface.md`에도 연결 미확인인 과거 상태가 남아 있다.
- `five-behavior-training.md`에는11/30 재개 대기가 현재 상태로, `sac-evaluation-protocol.md`에는 KEEP/FOLLOW가 현재 범위로 남아 있다.
- `scripts/README.md`의 전체 구조 정리 이후 문구, `experiments/README.md`/`inventory.json`의 현재 개발 설정23개 해석은 이번 전체 분류에 맞춰 정정할 대상이다.
날짜별 실패·실험 기록을 지우자는 뜻이 아니다. 현재 실행 안내와 과거 시점의 설명을 구분해야 한다. 이번에는 해당 기존 문서를 수정하지 않았다.

## 데이터·모델·로컬 산출물 분류

- `data/`207개는 원본 WOMD와 동결 장면/분할/선정 근거로 보존한다. 옛 ITS용이라는 사실이 데이터 삭제 허가는 아니다.
- 현재 실행 입력 일부도 `outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json` 등 실행별 산출물에 있다. 이동만으로 경로/해시를 바꾸지 않고 `experiments/catalog.json`의 연결과 원본을 보존한다.
- `outputs/test_build/`2,097개는 옛 TEST 데이터 구축 증거/검토 이미지다. 이름의 build를 보고 설치 캐시로 분류하지 않았다.
- `outputs/.../{restore-proof,restored-git,restored-worktree,commit-tree,wheel-source,wheel-unpacked}/`는 사본 정리 검토 대상이다. 원본 archive/Git 바이트 일치, 유일한 미커밋 소스 여부, 사용 중 여부를 확인하기 전 삭제하지 않는다.
- `src`의 egg-info4개와 산출물 안 egg-info32개는 설치 상태와 관계가 있어 검사 후 정리로 분류했다. 현재 editable 설치의 메타데이터를 캐시와 함께 지우지 않는다.
- 캐시/부가정보1,034개 중1,032개는 Python 캐시,2개는 원본 PPTX가 있는 RVContext 부가정보다. 대부분의 캐시는 과거 복원본 내부에 있다. 전체 정리 완료를 이 숫자로 판단하지 않는다.
- `paper/`의 제작용 Python15개는 발표 자료·근거와 상대경로로 연결된 묶음이다. 제품 코드 버전 복제와 구분해 보존한다.
- `results/`37개와 `wandb/`132개는 과거 연구 결과·로그다. 새 PPO 결과로 재분류하거나 단순 생성 캐시로 삭제하지 않는다.

## 복원·호환 제약

`src/autonav/provenance.py::sac_source_paths()`는 scenarios/evaluation 등의 폴더 전체를 hash한다. 실제 실행되지 않는 옛 파일도 hash에 들어갈 수 있다. 이 해시 의존은 현재 기능에 필요하다는 근거가 아니며, 파일 정리 후 원본 checkpoint가 현재 소스를 거절할 수 있다는 복원/이관 제약이다. 원본 해시를 고쳐 통과시키지 않는다.
옛 filter YAML은 현재 바이트와 당시 freeze SHA가 다르다. Git `ef2d55d39c56dd9f233da7c3ef8e98c10f225dbf`의 해당 파일은 동결 SHA와 일치한다. 차이는 증거 경로4개이며 전체 실험의 소스 커밋 확정은 아니다. [설정 재점검 기록](configs-role-review-20261205.md)에 상세가 있다.
`_legacy_modules.json`, `legacy_imports.py`, `src/__init__.py`, `environment/womd_control/control.py`는 직렬화/옛 import 사용 근거를 확인한 뒤 축소할 대상으로 분류했다. 현재 모델 추론 이관과 당시 학습 재개를 구분한다.

## 파일별 삭제 후보58개

아래는 **실행 전 검토 제안**이다. 해당 파일의 공용 기능·전용 검사·alias·문서·패키징을 함께 처리하고 복원 근거를 확보해야 한다. 이번에는 한 개도 삭제하지 않았다.

| 파일 | 근거 묶음 |
| --- | --- |
| `configs/dataset.yaml` | `OLD_DATA_PIPELINE` |
| `configs/dataset_test.yaml` | `OLD_DATA_PIPELINE` |
| `configs/dataset_validation.yaml` | `OLD_DATA_PIPELINE` |
| `configs/merge.yaml` | `OLD_DATA_PIPELINE` |
| `configs/merge_v2.yaml` | `OLD_DATA_PIPELINE` |
| `configs/merge_v2_decision_filter.yaml` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/apply_merge_v2_frozen_criteria_to_validation.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/assign_merge_v2_decision_tiers.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/augment_merge_v2_source_front_evidence.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/build_merge_decision_canonical_manifest_v2.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/build_merge_manifest.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/build_test_dataset.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/build_v2_target_scenario_ids.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/classify_merge_v2_context_eligibility.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/extract_merge_scenes.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/extract_merge_v2_evidence.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/freeze_test_dataset.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/recompute_merge_v2_kfm_discriminability.py` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/run_merge_v2_full_evidence.sh` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/run_womd_proto_locator_fullscan.sh` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/run_womd_proto_shard_download.sh` | `OLD_DATA_PIPELINE` |
| `scripts/dataset/summarize_required_proto_shards.py` | `OLD_DATA_PIPELINE` |
| `scripts/diagnostics/analyze_wandb_training_history.py` | `OLD_ITS_DIAGNOSTICS` |
| `scripts/diagnostics/audit_merge_v2_decision_relevance.py` | `OLD_ITS_DIAGNOSTICS` |
| `scripts/diagnostics/audit_merge_v2_safety_geometry.py` | `OLD_ITS_DIAGNOSTICS` |
| `scripts/diagnostics/audit_womd_gt_merge_v3_decision.py` | `OLD_ITS_DIAGNOSTICS` |
| `scripts/diagnostics/freeze_gate_analysis.py` | `OLD_ITS_DIAGNOSTICS` |
| `scripts/diagnostics/migrate_sac_stationary_rear_checkpoint.py` | `ONE_OFF_MIGRATION` |
| `scripts/diagnostics/retrain_progression_analysis.py` | `OLD_ITS_DIAGNOSTICS` |
| `src/autonav/evaluation/sac/critic_initialization.py` | `ORPHAN_DIAGNOSTIC` |
| `src/autonav/evaluation/sac/fixed_policy_critic.py` | `ORPHAN_DIAGNOSTIC` |
| `src/autonav/evaluation/sac/initial_state_capture.py` | `ORPHAN_DIAGNOSTIC` |
| `src/autonav/evaluation/sac/successor_reconstruction.py` | `ORPHAN_DIAGNOSTIC` |
| `src/autonav/evaluation/sac/target_components.py` | `ORPHAN_DIAGNOSTIC` |
| `src/autonav/evaluation/sac/terminal_retention_exposure.py` | `ORPHAN_DIAGNOSTIC` |
| `src/autonav/planning/references/sac_corridor_lateral.py` | `ORPHAN_REFERENCE` |
| `src/autonav/planning/references/sac_maneuver_lateral.py` | `ORPHAN_REFERENCE` |
| `src/autonav/scenarios/scenario_loader.py` | `OLD_DATA_PIPELINE` |
| `src/autonav/scenarios/merge/dataset_builder.py` | `OLD_DATA_PIPELINE` |
| `src/autonav/scenarios/merge/interaction_evidence.py` | `OLD_DATA_PIPELINE` |
| `src/autonav/scenarios/merge/lane_assignment.py` | `OLD_DATA_PIPELINE` |
| `src/autonav/scenarios/merge/merge_detector.py` | `OLD_DATA_PIPELINE` |
| `src/autonav/scenarios/merge/scenario_features.py` | `OLD_DATA_PIPELINE` |
| `src/autonav/scenarios/merge/v2_review_viz.py` | `OLD_DATA_PIPELINE` |
| `src/autonav/visualization/sac_failure_report.py` | `ORPHAN_DIAGNOSTIC` |
| `tests/control/__init__.py` | `EMPTY_TEST_PACKAGE` |
| `tests/policies/__init__.py` | `EMPTY_TEST_PACKAGE` |
| `tests/rewards/__init__.py` | `EMPTY_TEST_PACKAGE` |
| `tests/scenarios/test_build_merge_manifest.py` | `OLD_DATA_TEST` |
| `tests/scenarios/test_dataset_builder.py` | `OLD_DATA_TEST` |
| `tests/scenarios/test_extract_merge_scenes_cli.py` | `OLD_DATA_TEST` |
| `tests/scenarios/test_extract_merge_v2_evidence_resume.py` | `OLD_DATA_TEST` |
| `tests/scenarios/test_extract_merge_v2_evidence_scan.py` | `OLD_DATA_TEST` |
| `tests/scenarios/test_lane_assignment.py` | `OLD_DATA_TEST` |
| `tests/scenarios/test_merge_detector.py` | `OLD_DATA_TEST` |
| `tests/scenarios/test_scenario_features.py` | `OLD_DATA_TEST` |
| `tests/scenarios/test_scenario_loader.py` | `OLD_DATA_TEST` |
| `tests/tracking/__init__.py` | `EMPTY_TEST_PACKAGE` |

## 검사 범위와 보존 확인

- 모든 상위 위치를 순회해 파일/링크55,010개(Git 내부2,780개 포함), 디렉터리5,150개를 목록화했다. 순회 오류0. Git 외52,230개 중 개발/설정/문서614개를 별도 표로 제공한다.
- 개발 경로 Python407개(src173/scripts86/tests148)의 전체 AST·import·함수/클래스·설정 상수·동적 호출 지점을 조사했다. 논문 제작 Python15개도 전체 AST와 묶음 목적을 확인했다. 쟁점 파일은 본문과 소비자를 추가 추적했다.
- 보관 경로까지 포함한 Python은 총21,108개이며 전부 내용을 읽고 AST로 파싱했다. `outputs/`20,686개는 바이트가 같은 사본을 묶으면2,927종이다. 디렉터리 목적에 따른 보조 분류는 동결/복원 소스19,324개·로컬 분석/실험1,362개다. 이것을 현재 정식 구현 수로 합산하지 않는다. 과거 사본을 한 줄씩 수동 리뷰하거나 모두 실행했다는 뜻은 아니다.
- 보관 Python 파싱 오류0. `archived-python.json`에 파일별 해시·모듈 설명·import를 남겼다. 로컬 분석/실험으로 분류한 파일에서 이번 삭제 후보의 현재 모듈명·등록된 옛 alias를 직접 import하는 경우는0개였다. 동적 실행과 옛 소스 복원은 별도로 확인해야 한다.
- 셸5개는 본문·실행 대상/입출력 경로를 읽었다. web4개와 CJS 검사8개는 화면/API/검사 역할을 확인했다. 이번에는 셸·서버·학습·주행을 실행하지 않았다.
- Python 파싱 오류0, src→scripts 정적 import0, scripts 교차 import28, 현재 경로 생성의 순환 의존 묶음1개(6모듈). 이는 정적 조사이며 모든 동적 실행 경로에 대한 증명은 아니다.
- `render_sac_evaluation.py`가 없는 `training/sac/teacher.py` 경로를 언급하는 것은 원본 source 검증/보관본 요구 로직이다. 잘못된 현재 import나 삭제 실패로 분류하지 않았다.
- `__init__.py`13개의 내용이 동일하지만 서로 다른 패키지 표식이므로 중복 코드 삭제 대상으로 삼지 않았다.
- 기존 추적 파일·조사한 개발 텍스트·paper 소스 해시 변화0, HEAD/기존 diff/인덱스 변화0을 확인했다. 분류표 경로 누락/중복0, CSV55,010행 확인, `git diff --check` 및 분류 HTML의 JavaScript 구문 검사 통과.
- 제품 코드 변경이 없으므로 pytest/이전1107개 회귀·51개 웹 검사를 재실행하지 않았다. 과거 결과를 이번 새 검증으로 인용하지 않는다. 전체 주행 성능·학습·checkpoint 텐서·대용량 원본 payload·ZIP/tar 내부 전수 검사는 하지 않았다.
- symlink 대상과 저장소 밖 외부 데이터 디스크를 재귀 조사하지 않았다. 보존 분류는 데이터의 품질/중복 여부를 전부 검증했다는 뜻이 아니다. 실행되지 않는 frozen 소스와 현재 개발 소스를 구분한다.

실제 명령과 기계 판독 근거는 로컬 `outputs/full_structure_review_20261205/`의 `scan.py`, `classify.py`, `verify.py`, `source-analysis.json`, `structural-findings.json`, `verification.json`에서 확인한다. 분석 프로그램은 이 폴더의 산출물만 작성하고 프로젝트 실행 모듈을 import하지 않는다.

## 이후 실행할 경우의 순서 — 이번에는 미실행

1. 사용자가 분류를 검토한 뒤 허용한 삭제/분리 범위를 확정한다.
2. 현재 미커밋 소스까지 복원 가능한 기준을 확보한다.
3. 옛 데이터 구축 묶음과 고립된 진단/경로 생성기부터 소비자·검사·alias와 함께 정리한다.
4. 공용 기능/테스트 입력·현재 옵션과 과거 옵션·순환 의존·scripts 공용 계산을 정식 책임에 맞춘다.
5. 문서/목록/패키징/웹 상태를 맞추고 동일 입력 비교·회귀를 수행한다. 전체 완료 전 중간 커밋·푸시하지 않는다.

## 노션 기록과 최종 보존 확인

2026-12-05 02:55 KST 다음 기존 페이지를 갱신하고 다시 읽었다. 현재 상태는
**전체 분류 완료 / 삭제·구조 수정 미실행**이다. 614개 분류 수치, 분석 범위와 이전 결과 보존을 확인했고
새 절의 중복이 없었다. 기존 설정 재점검과 이전 회귀/실패 기록은 보존했다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 전체 범위·분류 결과·미실행 상태.
- [02. 시스템 구조와 코드 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): 파일 분류·혼합 책임·순환 의존·문서 불일치·검사 근거.
- [04. 다음 작업과 재현·출처](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): 분류 검토 후 허용된 범위만 정리하며 현재는 삭제하지 않는다는 제약.

Git 상태 비교에서 이번 추가는 이 새 보고서1개뿐이다. 기존 수정66·삭제272·미추적26개는 그대로이며,
분석 도구/CSV/HTML/JSON은 Git에서 제외된 로컬 `outputs/full_structure_review_20261205/`에만 추가했다.
기존 개발 파일이나 설정, AGENTS, 기존 안내 문서는 이번에 수정하지 않았다.

## 18:23 재점검 — 이름·책임·문서·삭제 후보

> 이 절은 초안이다. 아래18:43 더블체크에서20행의 판단/검증 근거를 수정했다.
> 연결된 CSV는 최신판이므로 이 절의176개·6개 일괄 분리·테스트 전체 이동 제안보다 최신 정정을 우선한다.

### 범위와 현재 상태

2026-12-05 18:23 KST 분석 기록. 사용자 요청은 전체 파일의 역할·의존 관계·이름과
Markdown 문서를 재점검하고 삭제 후보를 분류하는 것이다. **아래는 제안이며 이름 변경,
이동, 삭제, 구현 수정은 하지 않았다.** 이 기존 기록에 결과만 추가하고 별도 분석 산출물을 저장한다.
브랜치 `refactor/yuntae_261203`, 기준 HEAD `759a421b4cb02ccf593f548038dd93c1811e7991`,
현재 대규모 미커밋 변경 위에서 조사했다. 앞선 삭제365개를 이번 후보 수에 포함하지 않았다.

`outputs/ppo_sac_training_run/report.json`의 PID605892가 실행 중이다. 학습 시작 시
기록한 소스163개·입력 해시를 종료 때 다시 비교하며, 이후 평가→결과 비교→웹 상태 저장이
`outputs/ppo_sac_training_pipeline/run.sh`에 연결되어 있다. 실제 코드·설정 변경을 원본에
반영하는 시점은 수집 한 묶음 종료가 아니라 **이 전체 실행이 끝난 뒤**다.

결론: 상위 Framework 배치는 상당 부분 맞지만, **현재/과거 지원 범위, 공유 기능의 위치,
파일 이름, 현재 문서와 이력의 분리까지 끝난 상태는 아니다.** 테스트 통과 여부나
옛 v번호 파일 제거만으로 구조 정리 완료라고 판단하지 않는다.

### 파일별 근거

- [개발 파일547개 분류표](../../outputs/structure_audit_20261205_1819/development-files.csv):
  파일별 역할, 모듈 설명, 제안 처리, 제안 경로, 판단 근거, 정적 소비자/테스트, 주요 symbol·행 번호·해시.
- [이름·위치·내용·지원 범위 검토176개](../../outputs/structure_audit_20261205_1819/review-items.csv):
  삭제176개라는 뜻이 아니다. 개명·이동·문서 정정·검증 보완·조건부 검토를 포함한다.
- [전체 로컬 경로56,959개](../../outputs/structure_audit_20261205_1819/all-paths.csv):
  Git 내부 제외, symlink를 따라가지 않은 파일/링크 목록. 실행 중 outputs는 변하므로 조사 시점 목록이다.
- [정적 검사 결과](../../outputs/structure_audit_20261205_1819/static-checks.json),
  [의존 관계](../../outputs/structure_audit_20261205_1819/edges.json),
  [분류 수량](../../outputs/structure_audit_20261205_1819/classification-stats.json).

개발547개는 유지268개·연구/모델 기록 보존103개·추가 정리 검토176개다.
유지는 영구적으로 삭제 불가라는 뜻이 아니라, 이번 조사에서 해당 기능을 없앨 근거를
확보하지 못했다는 뜻이다. 조건 분기·동적 import·과거 모델 복원은 정적 참조만으로 사용 여부를 확정하지 않는다.

| 위치 | 현재 개발 파일 수 | Framework 역할 | 이번 판단 |
| --- | ---: | --- | --- |
| `configs/` | 12: JSON11 + README | 실행 조건·하이퍼파라미터·모델 식별·고정 계약 | JSON11개 역할 유지. 상대적 이름과 학습 주체 표현을 정리 |
| `experiments/` | 11 | 실험·소스·모델·결과·복원 근거 연결 | catalog/inventory/복원/이관 근거 유지. 단계별 이력5개는 현재 목록과 구분 |
| `scripts/` | 66 | 사용자 실행 진입점·운영 명령 | 과거 전용6개 제거 후보, 공용 계산 분리, 루트 도구·이름 정리 |
| `src/` | 164 | 정식 알고리즘·공용 구현 | 실험 wrapper/공유 책임 재검토. 모델·안전·보상 동작은 유지 |
| `tests/` | 154 | 기능·계약·고정 출력·웹 검사 | 검사 대상별 재배치. 과거 이동 사건별 검사3개는 통합 후 원본 제거 검토 |
| `web/` | 4 | 프로젝트 상태·결과·영상 화면 | SAC 전용 명칭과 실제 PPO/SAC 기능 불일치. 재생 기능 경계 정리 |
| `docs/` | 126 | 현재 설계·안내·기술/연구 기록 | 현재 안내·과거 기록 혼재. 기존 문서 통합·이력 분리 우선 |
| 루트 / `.github/` | 9 / 1 | 설치·협업·진입 안내 / PR 양식 | 유지. 패키징 누락은 우선 수정 필요 |

`data`208·`results`37·`paper`376·`wandb`132개와 outputs의 모델·결과·동결본은 보존 대상으로
목록화했다. 대용량 payload의 중복/품질 검사는 이번 범위 밖이다. Python 캐시와 설치
메타데이터는 개발 파일 수에서 제외했다. `.git/` 내부를 정리 대상으로 삼지 않았다.

### 1. 이름보다 먼저 해결할 확인된 불일치

1. **배포 패키지 누락:** `pyproject.toml`의 명시적 package 목록에
   `autonav.training.ppo`가 없다. editable 설치에서 실행되는 것과 wheel에 포함되는 것은
   별개다. 새 package 포함과 격리 wheel import 검증이 필요하다. 이번에는 빌드하지 않았다.
2. **CLI 의존 규칙 충돌:** `scripts/web/update_sac_dashboard.py:46`은
   `scripts.__main__.COMMANDS`를 읽는다. `tests/test_architecture.py`는 이 의존을
   maintenance inventory에만 허용한다. 동일 AST 기준으로 위반1개를 확인했다.
   의존 기준을 느슨하게 바꿔 숨기지 않고 CLI 등록 자료의 소유 위치를 정해야 한다.
3. **문서의 현재 값 불일치:** `experiments/README.md`는 설정10개,
   `docs/architecture/current-and-historical.md`는12개지만 현재11개다.
   `code-navigation.md`는 삭제된 `ppo_sac_behavior_diagnostic.json`을 안내한다.
4. **패키지 설명 잔존:** `decision/__init__.py`, `training/__init__.py`는 삭제된
   `docs/ppo/PPO_PLAN.md`, ITS 구현, 옛 Phase skeleton을 설명한다. 패키지를 지울 일이
   아니라 설명을 현재 책임으로 고칠 일이다.

### 2. 설정 이름과 실제 책임

아래 이름은 이해를 돕기 위한 **개명 제안**이다. 아직 채택/변경하지 않았다.
내용과 지원 기능을 먼저 확정하고, 모든 소비자·문서·inventory를 함께 바꿔야 한다.

| 현재 | 제안 | 이유 |
| --- | --- | --- |
| `training/ppo_sac.json` | `training/ppo_with_frozen_sac.json` | SAC를 고정하고 PPO만 학습한다는 사실을 이름으로 표현 |
| `training/sac.json` | `training/sac_from_scratch.json` | Actor 이전과 새 초기화를 구분 |
| `environment/five_behavior_base.json` | `environment/recorded_traffic.json` | base보다 로그 교통 재생 조건을 표현 |
| `environment/five_behavior_development.json` | `environment/mapped_traffic.json` | 지도 기반 반응형 교통 조합을 표현; PD/예측/보간 조합도 설명에 명시 |
| `planning/adaptive_fan.json` | `planning/sac_fan.json` | 원시 SAC 경로 주변 후보와 command 기준 경로를 구분 |
| `evaluation/behavior_comparison.json` | `evaluation/behavior_cases.json` | 비교 결과가 아니라 실행할 사례/공급자 목록임을 표현 |

`evaluation/ppo_sac.json`, `planning/command_fan.json`, `training/sac_actor_transfer.json`,
`ppo/model_identity.json`, `contracts/driving.json`은 책임이 비교적 분명하므로 유지한다.
기본 환경/개발 환경, SAC fan/command fan, 새 초기화/Actor 이전은 서로 다른 동작이다.
내용이 일부 같다는 이유만으로 하나로 합치거나 기본값을 바꾸지 않는다.
`driving.json`은 고정 계약이며 단순 튜닝 입력이 아니다. 새 PPO 준비 코드는 계약과 학습
하이퍼파라미터의 일치도 검사한다. 계약 변경 없이 조절할 수 있는 값과 구분해야 한다.
JSON/YAML 전환은 이번 이름·책임 정리와 분리한다.

### 3. 현재 개발 경로에서 제거할 근거가 있는 실행기6개

| 파일 | 확인한 과거 전용 결합 |
| --- | --- |
| `scripts/evaluation/evaluate_sac_bounded_returns.py` | 과거 fixed-policy replay·고정 전이 분모와 저장된 Q/return 자료형 |
| `scripts/evaluation/evaluate_sac_critic_precision.py` | 947틱·21개 완료 궤적 등 특정 과거 집합을 assert |
| `scripts/evaluation/evaluate_sac_fixed_critic_snapshots.py` | 같은947틱·21궤적을 여러 critic snapshot에 재사용 |
| `scripts/dataset/discover_womd_onramp_review.py` | 20261010 audit·옛 v2 locator·고정 출력/보고서 날짜 |
| `scripts/diagnostics/validate_womd_physical_merge_sample.py` | 같은 audit 폴더·고정16장면·수동 검토 자료 |
| `scripts/visualization/render_womd_gt_merge_rollouts.py` | 같은 audit·옛 evidence·고정 candidate 기본값의 GT 검토 영상 |

현재 PPO/SAC 정식 실행은 이6개를 호출하지 않는다. generic한 이름으로 현재 평가/데이터
도구처럼 보이지만 실제로는 당시 연구 재현에 결합돼 있다. **삭제 승인은 아직 없으며**
각 파일의 현 미커밋 바이트까지 복원할 수 있는 Git/동결본을 확보한 뒤 제거할 후보다.
원본 장면·결과·검토 이미지·checkpoint를 지우는 제안이 아니다. 공통 WOMD 로딩·지도
기하/물리 검증은 유지한다. 앞으로 일반 데이터 검토에 필요한 기능은 정식 구현으로
추출할지 별도로 결정하며, 이 고정 실험 실행기를 그대로 유지할 근거로 삼지 않는다.

별도로 과거 replay 감사/집계 지원15개, 현재 설정이 선택하지 않는 경로 wrapper2개는
**지원 종료 여부를 확인한 뒤 제거할 후보**다. 이름과 목록은 review-items.csv의
`HISTORICAL_AUDIT_SUPPORT`, `REFERENCE_OPTIONS` 그룹에 있다. 통째로 지워도 된다고
확정하지 않았다. 예측 옵션5개도 서로 다른 알고리즘이므로 선택/비교 지원 범위를 먼저 정한다.
`sample_recent` 같은 학습 보조 함수와 보고서 audit에 필요한 fingerprint/정적 계약을
같은 이유로 제거하지 않는다.

루트 셸2개는 E 드라이브 복사·마운트 운영 도구다. 로컬 ignored 파일이며 재부팅 후
복구/마운트 운영에서 필요한지 확인하기 전 삭제하지 않는다. 필요하면 maintenance로
이동하고, 완료한 일회성 절차라면 로컬 보관 대상으로 분리한다.

### 4. src/scripts 책임 정리

- `planning/fan/configuration.py`는 현재 command reference 위에 residual/STOP/지도/다음
  anchor 보정들을 순서대로 감싼다. 현재 동작의 순서·fallback·상태 복원까지 기록한 뒤
  조립을 단순화한다. 버전별 파일이 없어졌다고 이 중첩 구조까지 정리된 것은 아니다.
- `sac_residual_kinematics.py`의 `StopResidualKinematics`는 STOP 외 KEEP/FOLLOW/AVOID도
  처리한다. `residual_constraints.py` 등 기능 범위가 드러나는 명칭을 제안한다.
- `evaluation/sac/keep_progress_trial.py`는 실제로 KEEP/FOLLOW 경로 생성기를 수정한다.
  현재 실행에 사용되므로 삭제할 파일이 아니다. `planning/references/current_lane_bounds.py`
  같은 책임 위치가 적절하다. 이번 실행 중에는 이동하지 않는다.
- lateral 계산6개는 solver가 공통 trajectory/행렬을 갖고 다른 제약 파일이 그 private
  helper를 읽는 구조다. 공통 계산 책임을 모으되 서로 다른 제약값·solver는 유지한다.
  import 순환은 이번 AST 검사에서 없었다. 순환 오류가 있다는 뜻으로 보고하지 않는다.
- PPO 학습이 `evaluation/ppo_sac.py`의 모델 준비/selector와
  `training/sac/five_behavior.py`의 공통 tick 보상을 읽는다. 재사용 사실에 맞게 공통
  실행 준비와 보상의 위치를 정리할 대상이다. 수식·안전·할인/종료 동작은 변경하지 않는다.
- PPO encoder가 `planning/sac/networks.py`를 공유하는 관계도 개발 안내에 드러내야 한다.
  신경망을 복사하거나 model ID별 구현을 추가하지 않는다.
- 데이터 CLI의 탐색/검증/재생, 일부 진단 CLI의 집계·기하 계산은 src로 분리할 후보다.
  `scripts/maintenance/update_inventory.py`는 import 시 argparse/쓰기까지 실행하므로
  `main()` 경계가 필요하다. 모든 작은 CLI를 무조건 쪼개지는 않는다.
- `src.*` alias와 `womd_control/control.py`의 재수출은 직렬화/자료형 정체성 계약을
  별도로 검사한다. 현재 정적 import가 없다는 이유로 지우지 않는다.

### 5. tests/web 배치

`tests/training/`의 웹 서버·대시보드 검사8개는 `tests/web/`로,
평가/진단 검사9개는 `tests/evaluation/` 또는 과거 전용 검사 분리 대상으로 제안한다.
`tests/five_behavior/`의 경로 생성 import가 있는29개는 planning 책임 검토 대상이다.
혼합 통합 검사는 본문을 추가 대조해 통째로 이동할지 assertion만 옮길지 결정한다.
테스트 수나 실행된다는 사실은 지원 종료한 기능을 남겨 둘 이유가 아니다.

`test_framework_moves.py`, `test_scripts_cleanup.py`, `test_scripts_root_moves.py`는
과거 정리 사건별 이름이다. 유효한 CLI·패키징·의존 검사와 중복을 현재 책임 검사로
통합한 뒤 기존 파일3개를 없앨 수 있다. 검사 기능을 버리는 제안이 아니다.

fixture의 장면 ID, `planning_v3.json`의 schema 버전은 의미가 있으므로 유지한다.
단순 문자열 검색에서 누락된 restart fixture2개는 f-string으로 읽고 있었고,
`avoid738_next_anchor_lp.json`은 사용 중인 NPZ의 출처 메모였다. 모두 삭제 후보에서 제외했다.

`web/sac_dashboard/`는 지금 PPO 학습/평가와 SAC/과거 실험까지 표시하므로
`web/dashboard/` 명칭을 제안한다. `app.js`는 화면 진입/갱신을 유지하고,
`five_behavior.js`의 trace 계산·재생을 `trace_player.js` 등으로 분리할지 검토한다.
과거 결과 adapter는 기존 영상/실패 기록 열람에 필요하므로 삭제하지 않는다.
웹 backend의 보고서 판독은 src의 공용 구현, scripts는 서버·저장 진입점으로 정리한다.
이 이름 변경은 HTTP route·정적 자원·CJS/Python 검사·문서까지 함께 검증해야 한다.

### 6. Markdown129개 정리 방향

개발 경로의 Markdown129개(30,482줄)를 읽어 제목·절·링크·경로와 중복 문단을 조사했다.
모든 줄의 과학적 주장/실험 수치를 재검증한 것은 아니다. docs/records100개는 고유
실험·실패·작업 기록이므로 날짜가 붙었다는 이유로 삭제하지 않는다.

| 대상 | 제안 |
| --- | --- |
| README / HANDOFF / code-navigation / scripts README | 소개·준비·수정 위치·명령 역할을 나누고 같은 상세 설명을 복제하지 않음 |
| architecture의 환경/학습/평가/인터페이스 문서6개 | 현재 설계만 정식 안내로 재작성, 날짜별 상태·실험은 기존 records와 연결 |
| policy-diagnostics / ppo-sac-integration-quickstart / sac-avoid-training-conditions / sac-mean-basis-experiment | 고유 이력을 관련 기존 records와 대조·통합한 뒤 architecture의 원래 문서4개 제거 후보 |
| docs/sac-experiments.md | 최신 실행 안내와 과거 기록을 이관한 뒤 원래 문서 제거 후보 |
| contracts/planning.md | 현재 계약과 과거 승인/변경 경위를 분리. 원래 규약·원본 hash는 보존 |
| models/ppo-best021.* | 모델별 원본 식별/평가/출처이므로 그대로 보존 |
| architecture의 파일/symbol 이동표 JSON4개 | 설계 안내가 아닌 역사 자료. experiments/history로 이동 제안; 읽는 테스트도 함께 정리 |
| experiments의 날짜별 단계 기록 JSON5개 | experiments/history에 원래 사건 이름으로 구분. catalog·이관 검증 JSON은 현재 위치 유지 |

상위 폴더를 바꾸자는 제안이 아니다. 현재 문서 안에 과거 상태 주의문만 붙이는 것으로
끝내지 않고, 실제 개발 안내에서 오래된 경로/미구현 상태를 제거해야 한다.
기존 Markdown 상대 링크5개가 깨져 있었다: contracts2개, 과거 architecture2개,
당시 records1개. 현재 안내는 고치고 역사 기록은 당시 커밋 복원 링크로 연결한다.
옛 결과를 새 결과로 덮어쓰거나 과거 경로 문자열을 일괄 치환하지 않는다.

### 7. 적용 순서와 검증 조건

1. 사용자와 후보의 지원 종료/개명 범위를 확정한다. 이번 결과는 분석이지 삭제 승인 아님.
2. 코드 작업을 병행하려면 **현재 미커밋 파일까지 담은 별도 사본**을 준비한다.
   HEAD만으로 worktree를 만들면 현재 PPO 학습과 미커밋 리팩토링이 빠질 수 있다.
3. 현재 안내·코드 수정 위치를 정리하고 확정한 과거 전용 CLI/문서/전용 검사부터 분리한다.
   고유 내용과 현재 기능 검사를 먼저 이관하고 Git/동결본 복원 근거를 확보한다.
4. 공통 실행 준비·웹 집계·경로 계산 책임을 정리한다. 개명은 관련 import·등록·해시 근거와
   함께 처리한다. 원본 모델/과거 결과 hash를 새 코드 값으로 덮어쓰지 않는다.
5. 고정 입력 경로·행동·상태/판정 비교, 관련/전체 회귀, wheel·CLI·웹·복원 검사를 한다.
   실행 중 원본에는 반영하지 않으며 전체 작업/검증 종료 후 한 번에 커밋·푸시한다.

이번 검사: Python350개 AST·JSON47개 파싱 오류0, core→CLI 정적 import0,
Python 정적 모듈 순환0, scripts 교차 import8개 중 현 경계 규칙 충돌1개,
명시 package 등록 누락1개, Markdown 상대 링크 누락5개. 분석 도구는 프로젝트 실행
모듈을 import하지 않았다. pytest·wheel·학습·평가·웹 실행은 **미실행**이며 과거
903/911개 회귀 등의 결과를 이번 검증 통과로 인용하지 않는다.

보존 확인: 분류547행의 누락/중복0, 추가 검토176행, 조사 대상 기존 파일의 변경은
이 분석 기록1개뿐이며 파일 삭제0이다. HEAD와 Git 상태 목록은 조사 전과 동일하다.
실행 중 소스163개는 실행 계획의 해시와 모두 같고 PID605892는 계속 RUNNING이다.
`git diff --check`도 통과했다. 모델·데이터·기존 실행 산출물에는 쓰지 않았다.
분석 CSV/JSON/분석 도구만 별도 로컬 output 폴더에 추가했다.

18:27 KST 노션 저장 후 다시 읽어 새 절1개씩, 주요 수량·미실행 상태·기존 절 보존과
04의 실행 중 Goal 안내가 그대로인 것을 확인했다.

- [02. 시스템 구조와 코드 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802):
  이번 분류·확인된 불일치·삭제/이동/통합 제안과 검증 한계.
- [04. 다음 작업과 재현·출처](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32):
  후보 검토→복원 근거→격리 작업/실행 종료→동작 보존 검증 순서. 삭제·구현 적용은 미실행.

## 18:43 더블체크 — 분류 수정과 실제 검증

2026-12-05 사용자 요청에 따라18:23 초안을 반증하는 방향으로 검토했다.
**전체 목록·정적 의존 조사와 파일별 최종 정리 결정은 다르다. 초안의 일부 판단은 너무
넓었고 그대로 일괄 이동·삭제 목록으로 사용할 수 없었다.** 코드·설정·테스트·모델은
수정하지 않고 이 기록과 로컬 분석 산출물만 정정했다. 브랜치/HEAD는 위와 같다.

### 실제로 재현한 문제

- **패키징 누락:** 현재 미커밋 소스를 `/tmp/capstone-wheel-audit-hfarwflr/source`에
  복사해 네트워크·의존성 설치 없이 wheel을 빌드했다(exit0). 생성 wheel에 PPO 추론
  파일3개와 학습 CLI는 있지만 `autonav/training/ppo/` 파일은0개다. 빌드 성공은
  패키지 완전성을 의미하지 않는다. 원본 환경 설치·wheel import·학습 실행은 하지 않았다.
- **CLI 의존 경계:** `tests/test_architecture.py`의 core→CLI·reference 순환·CLI 간
  import 검사3개를 실제 실행했다. **2통과/1실패**이며 실패 위치는
  `scripts/web/update_sac_dashboard.py:46`의 `scripts.__main__` import다.
  원본 구현/기준을 수정하거나 예외를 늘리지 않았다. 전체 회귀 통과라는 뜻이 아니다.
- 설정 수10/12개 대 실제11개, 삭제된 비교 JSON 안내, 패키지의 ITS/옛 PPO_PLAN
  설명도 본문에서 다시 확인했다. 오래된 과거 기록과 현재 안내의 오류는 구분한다.

재현 명령과 결과는 [wheel-check.json](../../outputs/structure_audit_20261205_1819/recheck/wheel-check.json),
[wheel-build.log](../../outputs/structure_audit_20261205_1819/recheck/wheel-build.log),
[architecture.xml](../../outputs/structure_audit_20261205_1819/recheck/architecture.xml)에 있다.
pytest는 `PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 환경에서
`test_package_does_not_import_cli_scripts`, `test_reference_module_dependencies_have_no_cycles`,
`test_cli_consumers_use_core_helpers_instead_of_other_clis`만 `-q -p no:cacheprovider`로 실행했다.

### 앞선 분류에서 바꾼 판단

| 대상 | 정정 |
| --- | --- |
| 환경 설정2개·adaptive_fan 개명 | 철회. 환경 파일은 교통뿐 아니라 PD/예측/STOP 등의 조합이며 adaptive_fan은 속도 적응형 기능을 표현한다. 단일 조건 이름이 더 명확하다고 볼 수 없다. |
| 과거 평가 실행기3개 | 고정 실험 조건에 묶인 분리 후보 유지. 승인·복원본·현 기능/검사 보존 후 처리한다. |
| 과거 데이터 검토 실행기3개 | 별도 조건부 검토. 현재 학습의 미호출만으로 데이터 검토·물리 검증·GT 시각화 지원을 종료하지 않는다. 고정 조사 실행기와 필요한 공용 기능을 구분한다. |
| bellman_trace / soft_return_bounds | 특정947틱/21궤적 전용이 아닌 독립 수치 진단이다. 과거 CLI 삭제에 자동으로 묶지 않는다. 학습 필수라는 주장도 하지 않는다. 과거 감사지원 묶음은15개에서13개로 정정. |
| test_obstruction_binding |7개 중 앞5개 환경 검사와 마지막2개 STOP reference 검사를 구분. 파일 전체 planning 이동 철회. |
| test_traffic_projection | references 전용이 아닌 교통 투영 검사. 제안 위치를 tests/planning 바로 아래로 정정. |
| test_sac_five_behavior_composition |8개 집계 검사와1개 HTTP 검사 분리 검토. 전체 tests/web 이동 철회. |
| test_sac_five_behavior_timing |8개 로그·시간·통계 검사와1개 publish 검사를 구분. diagnostics 이동 제안과 일치하도록 정정. |
| goal/terminal_retention_sampling 테스트2개 | import 위치가 아닌 replay·샘플링·보상 계약으로 분류. sampler 종료 시에도 유효 계약 검사는 따로 판단. |
| 이름·배치 제안 일반 | 기능 결함과 분리한다. 명명 선호만으로 현재 파일이 잘못됐거나 삭제 가능하다고 확정하지 않는다. |

삭제 검토 실행기6개 모두 HEAD에는 존재하지만 **현 미커밋 바이트와 HEAD가 다르다.**
`outputs/configs_cleanup_20261205/source-before.tar.gz`의 해당6개 member는 현재 파일과
SHA256이 모두 같다. 원본 데이터/모델을 지우거나 보관본을 수정하지 않고 메모리에서
대조했다. 복원 시 HEAD만으로는 현재 내용을 복원할 수 없고 이 정확한 로컬 보관본도
필요하다. [파일별 해시·대조 결과](../../outputs/structure_audit_20261205_1819/recheck/candidate-restoration.json).
이 확인은 삭제 승인이 아니다.

### 수정한 표와 검증 범위

- [전체547행](../../outputs/structure_audit_20261205_1819/development-files.csv),
  [검토173행](../../outputs/structure_audit_20261205_1819/review-items.csv): 기존20행의 판단/검증
  근거를 수정하고 모든 행에 `finding_kind`, `priority`, `decision_gate`를 추가했다.
  유지271·연구/모델 기록103·검토173이다.173개를 반드시 변경/삭제한다는 뜻이 아니다.
- [수정 전후20행](../../outputs/structure_audit_20261205_1819/recheck/classification-corrections.json),
  [초안 보존본](../../outputs/structure_audit_20261205_1819/recheck/initial-classification.json),
  [정정 재생성 도구](../../outputs/structure_audit_20261205_1819/recheck/revise_classification.py).
  상위 `classify.py`는 첫 정적 분류이며 최신표는 정정 도구를 이어 적용한 결과다.
- 전체547개에 대한 목록/파싱/참조 조사는 수행했지만 모든 함수의 동작·모든 Markdown의
  사실관계·동적 사용처를 증명한 것은 아니다. 나머지 planning 테스트27개 등 정적 후보는
  함수별 배치·유효 assertion 확인 전 이동 확정으로 해석하지 않는다.

다음 구현 시 우선순위는 패키징/CLI 경계 불일치 → 현재 안내 → 지원 종료 범위 확정 →
공통 책임 정리 → 필요한 개명이다. 현재 실행과 자동 후속 평가가 끝나기 전 원본에
반영하지 않는다. 삭제는 사용자 승인을 받으며 중간 커밋·푸시는 하지 않는다.

18:45 KST 보존 검사: 조사 대상547개 중 변경은 이 기존 기록1개, 누락/삭제0,
HEAD/Git 상태 동일, `git diff --check` 통과. 실행 소스163개·입력39개 해시 일치,
PID605892 RUNNING을 확인했다. [대조 결과](../../outputs/structure_audit_20261205_1819/recheck/verification.json).
18:46 KST 노션02/04를 갱신한 뒤 다시 읽어 새 절1개씩, 주요 수량·실패 결과·복원 조건,
기존 기록 전체와04의 진행 중 Goal 안내 보존을 확인했다.

- [02. 시스템 구조와 코드 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802):
  실제 재현 결과와 초안의 과도한 분류 정정.
- [04. 다음 작업과 재현·출처](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32):
  수정한 우선순위·지원 범위 결정·복원/실행 보존 조건. 기존 초안은 이력으로 표시했다.
