# 구조 정리와 재분석 — 2026-12-05

사용자 승인: 확인된 파일을 실제로 정리한 뒤 전체 구조를 다시 분석하고 기존 동작에 영향이 없는지 검증한다.
브랜치 `refactor/yuntae_261203`, 기준 HEAD `759a421b4cb02ccf593f548038dd93c1811e7991` 위 **미커밋**.
기존 수정66·삭제272·미추적27개와 로컬5커밋을 보존하며, 이번 커밋·푸시·이력 재작성·main 변경은 없다.

## 처리 결과

| 구분 | 이번 처리 | 유지한 기능/근거 |
| --- | --- | --- |
| configs | YAML6개·테스트 전용 실험 JSON5개 제거; 23→12개 | 현재 통합/진단/인계6개, 독립 SAC 학습 규격과 의존4개, 공통2개 바이트 유지 |
| scripts | 옛 ITS 데이터 구축 Python13·셸3, 과거 진단7, 발표 패키지4 =27파일 제거 | native 데이터 준비·일반 샤드 검색/다운로드·현재 평가·웹·복원 도구 유지 |
| src | 과거 전용 구현24파일 제거 | 공통 Scenario iterator는 womd20으로, 테스트 고정 입력은 tests로 기존 본문 그대로 이전 |
| tests | 종료한 구현 전용 검사/빈 패키지25파일 제거 | 공통 protobuf 회귀2개 이전; 교통 모형·학습 허용·STOP 기능 검사는 명시적 임시 설정으로 유지 |
| 연결/배포 | 삭제된 모듈 alias13개·옛 script 위치24개·발표 패키지 배포 선언 제거 | 현재 직렬화 자료형의 호환 연결·src facade 유지 |
| 안내/웹 | 현재 목록·역할·AGENTS 갱신; 상세 문서10개에 당시 기록 범위 표시 | 이전 실패/실험 내용 보존, 현재 실행 안내와 구분 |

개발 파일 **87개**를 제거했다. 별도로 현재 개발 폴더의 재생성 bytecode32개·빈 폴더19개를 정리했다.
이전에 삭제돼 있던272개를 이번 실적으로 중복 집계하지 않는다. 보관본 내부 캐시와 설치 egg-info는 건드리지 않았다.
이 작업은 수치 알고리즘·신경망·보상·관측·행동·안전 기준을 변경하지 않는다.

## 복원 기준

- 정리 직전 현재 소스615파일: 로컬 `outputs/structural_cleanup_20261205/source-before.tar.gz`.
- SHA256: `3d8bc29d74f3ddb19b37bf5ed279db067c0a2ace9d98ed6e03d20a471dddb6ad`.
- `experiments/historical.json`의 `structural-cleanup-20261205`는 각 파일의 현재 사본 SHA와 Git 당시 경로/SHA를 따로 기록한다.
  앞서 이동해 미추적이었던 소스도 현재 바이트는 보관본, 이전 바이트는 기준 HEAD의 실제 원래 경로로 복원한다.
- Git 소스913파일/로컬 보관본615파일을 별도 폴더에 실제 복원하고 제거 대상87개의 해시를 확인했다. 복원본 실행·설치는 하지 않았다.
- `mapped1000-bootstrap`의 환경 설정 연결은 `storage=git`로 변경했다. 기존 설정 해시는 유지했고 해당 Git 원본 바이트가 일치함을 확인했다.
- `data/manifests/freeze.json`의 필터 SHA와 현재 사본 SHA는 원래 다르다. 당시 필터 원본은
  `ef2d55d39c56dd9f233da7c3ef8e98c10f225dbf:configs/merge_v2_decision_filter.yaml`이다.
  동결 manifest·원본 데이터를 현재 기준으로 다시 쓰지 않았다. 상세 차이는 [설정 재점검](configs-role-review-20261205.md)에 보존했다.
- 소스 정리로 provenance의 전체 파일 집합/해시가 달라진다. **원본 checkpoint의 strict 학습 재개와 현재 구조의 추론 이관은 별도**다.
  과거 checkpoint 검사를 통과시키려고 원본 source hash나 모델 hash를 변경하지 않았다.

```bash
python -m scripts catalog history structural-cleanup-20261205
python -m scripts catalog verify-history structural-cleanup-20261205 --require-local
python -m scripts catalog restore structural-cleanup-20261205 --snapshot --output outputs/recovered-structural-local
```

출력은 새 폴더여야 한다. 복원 명령은 학습/주행을 실행하지 않는다.

## 이번 검증

환경: `its-merge`의 Python3.10, `PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true WANDB_MODE=offline`.
실제 명령/로그·JSON은 로컬 `outputs/structural_cleanup_20261205/`에 있다.

| 검증 | 결과/범위 |
| --- | --- |
| 정리 전후 고정 입력 | 합성5행동30tick의 출력·판정·상태 완전 일치; reference SHA `784c4e5475eb742965086f74cb56ebc267d14ca95fc360071f7b8115d99cf604` |
| 현재 고정 모델 추론 | PPO9관측/입력297텐서·logits/value/action, SAC30관측/출력60·파라미터48leaf가 정리 전 및 원본 기준과 동일; 최대 오차0 |
| 이전한 공통 함수 | Scenario iterator 및 테스트 경로 함수2개의 AST가 정리 전과 동일 |
| 집중 검사 | 최초95통과/실패1: 삭제 설정을 가리키던 과거 catalog 연결을 동일 Git 바이트로 수정 |
| 첫 전체 회귀 | 897통과/실패1: 웹 목록의 이전 파일 수135 기대값. 현재162로 정정, 화면 용어도 실행기 개수가 아닌 scripts 파일 수로 정정 |
| 최종 전체 회귀 | **898통과**, 기존 NumPy/JAX 경고14개; `regression-final.log`/`regression-final.xml` 참조 |
| 웹 | 수정 후 Node 검사51통과; 실제 브라우저 화면 검사는 미실행 |
| 배포/CLI | 격리 wheel Python212모듈의 원본 바이트 및 현재 경로 대조; /tmp에서 wheel import/구 자료형 identity/자원 경로/삭제 모듈 부재 확인 |
| 셸 | 남은 로컬 저장장치 관리 셸2개 `bash -n` 통과; 실제 복사·재마운트 미실행 |
| 원본 보존 | 데이터·발표·공유 결과·catalog 자산 655파일 SHA 동일; 현재 설정12개 바이트 동일, HEAD/인덱스 불변 |

검사 수가 줄어든 것은 종료한 전용 구현/검사 제거에 따른다. 현재 기능 검사를 단순히 실패해서 삭제한 것이 아니다.
실행 명령:

```bash
python -m tests.reference_baseline --output outputs/structural_cleanup_20261205/reference-before.json
python -m tests.reference_baseline --output outputs/structural_cleanup_20261205/reference-after.json --compare outputs/structural_cleanup_20261205/reference-before.json
python outputs/structural_cleanup_20261205/check_frozen_parity_after.py
python -m pytest tests/ -m 'not slow' -q -p no:cacheprovider --junitxml=outputs/structural_cleanup_20261205/regression-final.xml
node --test tests/web/*.cjs
```

기존 출력은 덮어쓰지 않는다. reference 재실행 시 새 출력 경로를 사용한다. 작은 합성 update/재개 단위 검사는 실제 학습 실험과 구분한다.
**새 강화학습·실제 WOMD 성능 평가·데이터 재구축·서버 시작/중단/재시작은 하지 않았다.**
현재 인계 모델의 성능 미합격 상태와 기존 주행 실패는 이 구조 정리로 해결됐다고 주장하지 않는다.

## 정리 후 다시 확인한 구조와 남은 일

정리 후 현재 Python335개(src149/scripts63/tests123)를 AST로 재분석했다. 파싱 오류0, src→scripts 직접 import0,
scripts 사이 import는28→20연결이다. 상위 폴더의 역할은 [Framework](../architecture/framework.md)를 유지했다.
현재 실행/지원 경로에서 정적 소비자가 없는 src 구현은 직렬화 자료형용 `environment/womd_control/control.py` 하나다.
이 파일의 동적 import·자료형 identity는 패키징 검사에서 확인하므로 미사용 구현으로 삭제하지 않는다.
정적 소비자 여부 자체가 모든 선택 옵션의 필요성을 보증하지도 않는다.

| 남은 항목 | 실제 상태와 다음 조치 |
| --- | --- |
| 현재 경로 생성의 순환 의존 | longitudinal, sac_current_lane_progress, sac_pd_viability, sac_next_anchor, sac_conditional_next, sac_finite_map_reference의6모듈 순환이 유지됨. 일부 지연 import이며 런타임 오류 확인은 아님. 공용 수치 계산과 wrapper의 의존 방향을 출력 보존 조건으로 정리할 대상 |
| 공통 route view 중복 | sac_current_lane_progress의 CurrentRouteView는 현재 longitudinal/stop에서 사용. keep_progress_trial에도 view가 있음. 동일성/상태 위임을 대조한 후 하나의 책임으로 통합할 대상; 파일 통째 삭제하면 현재 동작에 영향 |
| scripts의 재사용 기능 | 웹이 monitor_sac_continuation의 SCOPES/latest_update/live를 사용. screen/audit/catalog 함수도 다른 CLI가 소비. 과거 CLI 제거와 공용 결과 판독 기능 분리를 구분해 src로 책임을 옮길 대상 |
| 선택적 비교 알고리즘 | 현재 prediction_window 외 모형, fan wrapper의 일부 옵션은 독립 비교/검사가 소비. 기본 미사용과 기술적 불필요는 다름. 지원 범위/당시 비교 이력을 확인하고 종료할 옵션만 dispatch·전용 검사와 함께 정리할 대상 |
| 산출물 사본 | outputs 안 복원·wheel 사본은 원본 동일성/고유 미커밋 내용/프로세스 사용을 확인한 뒤 별도 정리. 모델·원본 데이터·보고서·W&B·paper 제작 묶음을 파일 수 때문에 삭제하지 않음 |

따라서 **확정한 과거 전용 묶음 정리는 완료했지만, 전체 Framework 리팩토링 완료는 아니다.**
현재 알고리즘이 섞인 책임/의존 정리를 다음 대상으로 명확히 남긴다. 이 작업에서 공용 함수들을 단순히 한 파일로 합치거나
현재 선택 옵션의 동작을 바꾸는 수정은 하지 않았다. 상세 설계10개는 현재/당시 범위를 표시했지만 모든 역사적 설명을 새 규약으로 재작성한 것은 아니다.

정리 전 전체 분류는 [원래 조사 기록](full-structure-classification-20261205.md)에 보존한다.
정리 후 목록은 로컬 `outputs/structural_cleanup_20261205/after-audit/`의 `index.html`,
`development-files.csv`, `all-files.csv`, `cleanup-candidates.csv`, `source-analysis.json`, `structural-findings.json`을 따른다.
남은 개발·설정·문서529개는 유지383·기록110·추가 책임/옵션 검토36으로 분류했다.
36개는 삭제 확정 목록이 아니라 현재 기능을 보존하며 책임을 정리할 검토 목록이다.
이번에 만든 복원/검증 폴더는 재분석 census에서 제외한다. 과거 산출물 내부 Python은 앞선 전수 AST 조사와 보존 정책을 따르며 이번에 재실행하지 않았다.

## 웹과 기록

`experiments/inventory.json`과 웹 current.json에 현재 설정12개/소스 이력을 반영했다.
화면의 누적 scripts 파일 수162는 이번 제거27개만의 개수가 아니며 package 표시·README도 포함한다.
`python -m scripts.web.update_sac_dashboard`만 실행했고 서버 시작·재시작은 하지 않았다.
기존 웹은 상태 자동 갱신과 브라우저 새로고침으로 최신 데이터/문구를 읽는다. 실제 사용자 브라우저 반영 여부는 미확인이다.

노션 [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802)에 단계 결과를 저장·재확인했다.
[첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
[04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)에도 최신 상태/다음 작업을 저장하고 재조회했다. 이전 본문 보존·898/655 수치·HEAD·잔여 순환 의존을 확인했다. 로컬 `notion-sync.json`에 저장 확인 결과를 남겼다.

## 이번에 제거한 개발 파일87개

각 파일의 SHA·Git 원래 경로·제거 이유는 `experiments/historical.json`과 로컬 `removal-plan.json`에서 확인한다.

| 파일 | 처리 근거 |
| --- | --- |
| `configs/dataset.yaml` | 옛 ITS 데이터 구축·선정 설정. merge_v2.yaml은 설명문만, filter는 과거 freeze 해시 근거 |
| `configs/dataset_test.yaml` | 옛 ITS 데이터 구축·선정 설정. merge_v2.yaml은 설명문만, filter는 과거 freeze 해시 근거 |
| `configs/dataset_validation.yaml` | 옛 ITS 데이터 구축·선정 설정. merge_v2.yaml은 설명문만, filter는 과거 freeze 해시 근거 |
| `configs/merge.yaml` | 옛 ITS 데이터 구축·선정 설정. merge_v2.yaml은 설명문만, filter는 과거 freeze 해시 근거 |
| `configs/merge_v2.yaml` | 옛 ITS 데이터 구축·선정 설정. merge_v2.yaml은 설명문만, filter는 과거 freeze 해시 근거 |
| `configs/merge_v2_decision_filter.yaml` | 옛 ITS 데이터 구축·선정 설정. merge_v2.yaml은 설명문만, filter는 과거 freeze 해시 근거 |
| `scripts/dataset/apply_merge_v2_frozen_criteria_to_validation.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/assign_merge_v2_decision_tiers.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/augment_merge_v2_source_front_evidence.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/build_merge_decision_canonical_manifest_v2.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/build_merge_manifest.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/build_test_dataset.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/build_v2_target_scenario_ids.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/classify_merge_v2_context_eligibility.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/extract_merge_scenes.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/extract_merge_v2_evidence.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/freeze_test_dataset.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/recompute_merge_v2_kfm_discriminability.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/dataset/run_merge_v2_full_evidence.sh` | 옛 MERGE v2 target/required-shard 경로를 고정한 배치 셸 |
| `scripts/dataset/run_womd_proto_locator_fullscan.sh` | 옛 MERGE v2 target/required-shard 경로를 고정한 배치 셸 |
| `scripts/dataset/run_womd_proto_shard_download.sh` | 옛 MERGE v2 target/required-shard 경로를 고정한 배치 셸 |
| `scripts/dataset/summarize_required_proto_shards.py` | 옛 ITS TFExample/MERGE v1·v2/tier 데이터 구축. 현재 native 5행동 데이터 준비와 별도 |
| `scripts/diagnostics/analyze_wandb_training_history.py` | 종료한 ITS/MERGE 또는 fixed TRAIN64·step36 PPO 결과에 묶인 분석 |
| `scripts/diagnostics/audit_merge_v2_decision_relevance.py` | 종료한 ITS/MERGE 또는 fixed TRAIN64·step36 PPO 결과에 묶인 분석 |
| `scripts/diagnostics/audit_merge_v2_safety_geometry.py` | 종료한 ITS/MERGE 또는 fixed TRAIN64·step36 PPO 결과에 묶인 분석 |
| `scripts/diagnostics/audit_womd_gt_merge_v3_decision.py` | 종료한 ITS/MERGE 또는 fixed TRAIN64·step36 PPO 결과에 묶인 분석 |
| `scripts/diagnostics/freeze_gate_analysis.py` | 종료한 ITS/MERGE 또는 fixed TRAIN64·step36 PPO 결과에 묶인 분석 |
| `scripts/diagnostics/migrate_sac_stationary_rear_checkpoint.py` | 11/30 뒤차 초기화 수정의 두 source SHA만 허용하는 일회성 checkpoint 이관 |
| `scripts/diagnostics/retrain_progression_analysis.py` | 종료한 ITS/MERGE 또는 fixed TRAIN64·step36 PPO 결과에 묶인 분석 |
| `src/autonav/evaluation/sac/critic_initialization.py` | 현재 제품 코드/CLI 소비자 없이 전용 테스트에서만 호출하는 옛 진단 helper |
| `src/autonav/evaluation/sac/fixed_policy_critic.py` | 현재 제품 코드/CLI 소비자 없이 전용 테스트에서만 호출하는 옛 진단 helper |
| `src/autonav/evaluation/sac/initial_state_capture.py` | 현재 제품 코드/CLI 소비자 없이 전용 테스트에서만 호출하는 옛 진단 helper |
| `src/autonav/evaluation/sac/successor_reconstruction.py` | 현재 제품 코드/CLI 소비자 없이 전용 테스트에서만 호출하는 옛 진단 helper |
| `src/autonav/evaluation/sac/target_components.py` | 현재 제품 코드/CLI 소비자 없이 전용 테스트에서만 호출하는 옛 진단 helper |
| `src/autonav/evaluation/sac/terminal_retention_exposure.py` | 현재 제품 코드/CLI 소비자 없이 전용 테스트에서만 호출하는 옛 진단 helper |
| `src/autonav/planning/references/sac_corridor_lateral.py` | 현재 src/scripts/tests의 함수·정적 import 소비자 없음; 옛 alias 표에는 남음. 현재 PD corridor 구현은 별도 |
| `src/autonav/planning/references/sac_maneuver_lateral.py` | 현재 src/scripts/tests의 함수·정적 import 소비자 없음; 옛 alias 표에는 남음. 현재 PD corridor 구현은 별도 |
| `src/autonav/scenarios/scenario_loader.py` | 옛 TFExample/Waymax expansion loader; 현재 NativeScenes는 womd20 사용 |
| `src/autonav/scenarios/merge/dataset_builder.py` | 현재 사용자가 종료한 ITS/MERGE 데이터 추출·검토 전용 소비 묶음 |
| `src/autonav/scenarios/merge/interaction_evidence.py` | 현재 사용자가 종료한 ITS/MERGE 데이터 추출·검토 전용 소비 묶음 |
| `src/autonav/scenarios/merge/lane_assignment.py` | 현재 사용자가 종료한 ITS/MERGE 데이터 추출·검토 전용 소비 묶음 |
| `src/autonav/scenarios/merge/merge_detector.py` | 현재 사용자가 종료한 ITS/MERGE 데이터 추출·검토 전용 소비 묶음 |
| `src/autonav/scenarios/merge/scenario_features.py` | 현재 사용자가 종료한 ITS/MERGE 데이터 추출·검토 전용 소비 묶음 |
| `src/autonav/scenarios/merge/v2_review_viz.py` | 현재 사용자가 종료한 ITS/MERGE 데이터 추출·검토 전용 소비 묶음 |
| `src/autonav/visualization/sac_failure_report.py` | 현재 src/scripts/tests에서 import 소비자 없는 옛 failure_analysis 보고서 작성기 |
| `tests/control/__init__.py` | __init__.py만 남고 실제 검사 파일이 없는 빈 테스트 패키지 |
| `tests/policies/__init__.py` | __init__.py만 남고 실제 검사 파일이 없는 빈 테스트 패키지 |
| `tests/rewards/__init__.py` | __init__.py만 남고 실제 검사 파일이 없는 빈 테스트 패키지 |
| `tests/scenarios/test_build_merge_manifest.py` | 옛 TFExample/MERGE 추출/loader 전용 검증 |
| `tests/scenarios/test_dataset_builder.py` | 옛 TFExample/MERGE 추출/loader 전용 검증 |
| `tests/scenarios/test_extract_merge_scenes_cli.py` | 옛 TFExample/MERGE 추출/loader 전용 검증 |
| `tests/scenarios/test_extract_merge_v2_evidence_resume.py` | 옛 TFExample/MERGE 추출/loader 전용 검증 |
| `tests/scenarios/test_extract_merge_v2_evidence_scan.py` | 옛 TFExample/MERGE 추출/loader 전용 검증 |
| `tests/scenarios/test_lane_assignment.py` | 옛 TFExample/MERGE 추출/loader 전용 검증 |
| `tests/scenarios/test_merge_detector.py` | 옛 TFExample/MERGE 추출/loader 전용 검증 |
| `tests/scenarios/test_scenario_features.py` | 옛 TFExample/MERGE 추출/loader 전용 검증 |
| `tests/scenarios/test_scenario_loader.py` | 옛 TFExample/MERGE 추출/loader 전용 검증 |
| `tests/tracking/__init__.py` | __init__.py만 남고 실제 검사 파일이 없는 빈 테스트 패키지 |
| `configs/experiments/sac_five_behavior_mapped_rear_environment_v1.json` | 과거 실험 JSON은 복원 기록으로 이동. 현재 기능 검사는 명시적 임시 설정으로 유지. |
| `configs/experiments/sac_five_behavior_mapped_rear_training_v1.json` | 과거 실험 JSON은 복원 기록으로 이동. 현재 기능 검사는 명시적 임시 설정으로 유지. |
| `configs/experiments/sac_five_behavior_reactive_training_environment_v1.json` | 과거 실험 JSON은 복원 기록으로 이동. 현재 기능 검사는 명시적 임시 설정으로 유지. |
| `configs/experiments/sac_five_behavior_reactive_visible_trial.json` | 과거 실험 JSON은 복원 기록으로 이동. 현재 기능 검사는 명시적 임시 설정으로 유지. |
| `configs/experiments/sac_five_behavior_obstruction_v3.json` | 과거 실험 JSON은 복원 기록으로 이동. 현재 기능 검사는 명시적 임시 설정으로 유지. |
| `tests/training/test_sac_critic_initialization.py` | 종료한 전용 진단 helper 검사. 현재 learner·재개·샘플링 검사는 별도로 유지. |
| `tests/training/test_sac_fixed_policy_critic.py` | 종료한 전용 진단 helper 검사. 현재 learner·재개·샘플링 검사는 별도로 유지. |
| `tests/training/test_sac_initial_state_capture.py` | 종료한 전용 진단 helper 검사. 현재 learner·재개·샘플링 검사는 별도로 유지. |
| `tests/training/test_sac_successor_reconstruction.py` | 종료한 전용 진단 helper 검사. 현재 learner·재개·샘플링 검사는 별도로 유지. |
| `tests/training/test_sac_target_components.py` | 종료한 전용 진단 helper 검사. 현재 learner·재개·샘플링 검사는 별도로 유지. |
| `tests/training/test_sac_terminal_retention_exposure.py` | 종료한 전용 진단 helper 검사. 현재 learner·재개·샘플링 검사는 별도로 유지. |
| `tests/five_behavior/test_stationary_checkpoint_migration.py` | 종료한 일회성 이관/ITS 데이터 구축 실행기의 전용 검사. |
| `tests/scripts/test_summarize_required_proto_shards.py` | 종료한 일회성 이관/ITS 데이터 구축 실행기의 전용 검사. |
| `src/autonav/scenarios/scenario_proto_loader.py` | 옛 ITS topology 분류 제거. 공통 Scenario iterator와 해당 회귀 검사는 womd20 정식 경로로 이전. |
| `src/autonav/scenarios/merge/merge_v2.py` | 옛 ITS topology 분류 제거. 공통 Scenario iterator와 해당 회귀 검사는 womd20 정식 경로로 이전. |
| `tests/scenarios/test_merge_v2.py` | 옛 ITS topology 분류 제거. 공통 Scenario iterator와 해당 회귀 검사는 womd20 정식 경로로 이전. |
| `src/autonav/evaluation/sac/failure_analysis.py` | 현재 실행기 소비자가 없는 과거 KEEP/FOLLOW 진단 묶음. 기존 보고서·원본 실행 소스 보존. |
| `src/autonav/evaluation/sac/failure_replay.py` | 현재 실행기 소비자가 없는 과거 KEEP/FOLLOW 진단 묶음. 기존 보고서·원본 실행 소스 보존. |
| `src/autonav/evaluation/sac/legacy_metrics.py` | 현재 실행기 소비자가 없는 과거 KEEP/FOLLOW 진단 묶음. 기존 보고서·원본 실행 소스 보존. |
| `src/autonav/evaluation/sac/diagnostics.py` | 현재 실행기 소비자가 없는 과거 KEEP/FOLLOW 진단 묶음. 기존 보고서·원본 실행 소스 보존. |
| `tests/training/test_sac_failure_analysis.py` | 현재 실행기 소비자가 없는 과거 KEEP/FOLLOW 진단 묶음. 기존 보고서·원본 실행 소스 보존. |
| `tests/training/test_sac_branch_reconstruction.py` | 현재 실행기 소비자가 없는 과거 KEEP/FOLLOW 진단 묶음. 기존 보고서·원본 실행 소스 보존. |
| `src/autonav/training/sac/gates.py` | 종료한 BC KEEP/FOLLOW 게이트 전용 구현. 현재 5행동 학습 허용 및 공통 안전 검사는 유지. |
| `tests/training/test_sac_gates.py` | 종료한 BC KEEP/FOLLOW 게이트 전용 구현. 현재 5행동 학습 허용 및 공통 안전 검사는 유지. |
| `src/autonav/environment/five_behavior/reference.py` | 통합 테스트만 사용하는 고정 입력 생성기를 기존 테스트 지원 파일로 이동. |
| `scripts/figures/__init__.py` | 종료한 중간발표 ITS PPO 그래프 생성기. paper 원본/그림/분석 결과는 보존. |
| `scripts/figures/capstone_midterm/README.md` | 종료한 중간발표 ITS PPO 그래프 생성기. paper 원본/그림/분석 결과는 보존. |
| `scripts/figures/capstone_midterm/__init__.py` | 종료한 중간발표 ITS PPO 그래프 생성기. paper 원본/그림/분석 결과는 보존. |
| `scripts/figures/capstone_midterm/fig03_ppo_training.py` | 종료한 중간발표 ITS PPO 그래프 생성기. paper 원본/그림/분석 결과는 보존. |
