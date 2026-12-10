# configs 역할 재점검 — 2026-12-05

기준: `refactor/yuntae_261203`, HEAD `759a421b4cb02ccf593f548038dd93c1811e7991` 위 미커밋 작업 트리.
사용자가 남은 YAML을 지적해, 이전의 “구조 정리 완료 / 설정 23개 유지” 판단을 재검사했다.
이번에는 실행 코드·설정·테스트를 수정하거나 삭제하지 않았다. 분류와 완료 상태를 문서/AGENTS/노션에서 정정한다.
기존 미커밋 변경과 로컬 5커밋은 보존하며 커밋·푸시·이력 재작성은 하지 않는다.

## 결론과 이전 판단의 오류

남은 23개 중 현재 통합·진단·인계 설정 6개, 별도 SAC 학습 지원 설정 4개, 공통 규약 2개는
실제 소비 경로가 있다. 옛 데이터 구축 YAML 6개와 테스트 전용 실험 JSON 5개는 추가 정리 대상이다.
“소비 코드가 남아 있다”와 “현재 유지할 기능이 사용한다”를 혼동했다.
앞선 1107개 일반 회귀 통과는 부분 리팩토링의 검사 결과이지 전체 파일의 필요성이나 구조 정리 완료의 근거가 아니다.

## YAML 6개

| 파일 | 실제 역할과 근거 | 판단 |
| --- | --- | --- |
| `configs/dataset.yaml` | TFExample training 00000–00009. `extract_merge_scenes.py`, `build_merge_manifest.py`, `augment_merge_v2_source_front_evidence.py`, `audit_merge_v2_safety_geometry.py`, 옛 loader 테스트가 사용 | 옛 ITS 데이터 구축 코드와 함께 정리 |
| `configs/dataset_validation.yaml` | TFExample validation 00000–00005. 과거 증거 보강 스크립트와 full-evidence 셸이 사용 | 위와 함께 정리 |
| `configs/dataset_test.yaml` | TFExample validation 00006–00011을 옛 독립 test로 지정. `freeze_test_dataset.py`가 provenance 경로를 기록 | 위와 함께 정리. 현재 5행동의 hash 기반 split과 다름 |
| `configs/merge.yaml` | 옛 추출기의 차선 배정·합류 감지·상호작용 기준. `extract_merge_v2_evidence.py` 등의 입력 | 옛 추출기와 함께 정리. 현재 안전 기준 삭제로 해석하지 않음 |
| `configs/merge_v2.yaml` | calibration pending인 옛 규약. 남은 소스에서 3개 설명문만 확인, 실제 파일 읽기 없음 | Git 복원 근거를 남긴 뒤 현재 사본 삭제 대상 |
| `configs/merge_v2_decision_filter.yaml` | 옛 KEEP/FOLLOW/MERGE의 eligibility·tier 선정 근거. `freeze_test_dataset.py`가 바이트 해시를 읽음 | 당시 해시와 일치하는 원본을 연결하고 옛 동결 코드와 함께 정리 |

단독 삭제하면 옛 도구가 깨지는 파일도 있다. 이를 현재 실행에 필요하다는 이유로 유지하는 대신,
종료한 실행기·전용 테스트·import를 함께 제거한다. 기존 원본 데이터·manifest·결과는 보존한다.

현재 실행은 `scripts/evaluation/evaluate_ppo_sac.py` → `src/autonav/evaluation/ppo_sac.py`,
`scenarios/five_behavior_manifest.py`의 `NativeScenes` → `scenarios/womd20.py`의 native Scenario protobuf를 사용한다.
현재 장면 선정 CLI는 `scripts/dataset/reselect_sac_five_behavior.py`다.
이 경로의 five-behavior manifest와 hash split을 위 TFExample 설정과 혼동하지 않는다.

## JSON 5개

현재 `src/`, `scripts/`, 남은 설정에서 파일명 참조가 없고 아래 테스트에서만 읽는다.
검증하려는 동작은 유지하고 해당 조건을 명시한 테스트 입력/override로 분리한 후 설정 사본을 정리할 대상이다.

| `configs/experiments/` 아래 파일 | 남은 검사 |
| --- | --- |
| `sac_five_behavior_mapped_rear_environment_v1.json` | `tests/five_behavior/test_reactive_training.py`: 진단용 교통 모형 학습 금지 |
| `sac_five_behavior_mapped_rear_training_v1.json` | 같은 파일: mapped traffic protocol 명시 요구 |
| `sac_five_behavior_reactive_training_environment_v1.json` | 같은 파일: bounded traffic protocol 명시 요구 |
| `sac_five_behavior_reactive_visible_trial.json` | `tests/five_behavior/test_reactive_rear.py`: guard 생략으로 학습 허용 우회 금지 |
| `sac_five_behavior_obstruction_v3.json` | `tests/five_behavior/test_integration.py`: 움직이는 자차 뒤 장애물로 STOP 후보를 잘못 생성하지 않음 |

독립 교통 모형이나 위 안전/학습 허용 검사를 삭제하자는 뜻이 아니다.
현재 통합 환경 `sac_five_behavior_ordered_follow_20261201.json`에도 해당 기능의 설정이 포함돼 있다.
구형 실험 파일 자체를 유지하지 않고도 검사의 입력 조건을 명시할 수 있다.

## 나머지 12개 분류

| 역할 | 파일 |
| --- | --- |
| 현재 통합·진단·인계 6개 | `experiments/ppo_sac_development.json`, `ppo_sac_behavior_diagnostic.json`, `sac_five_behavior_preppo_candidate_20261202.json`, `sac_five_behavior_ordered_follow_20261201.json`, `sac_fan_keep_avoid_safety_compare_20261202.json`, `ppo/five_behavior_inference.json` |
| 별도 SAC 학습 실행 지원 4개 | `experiments/sac_five_behavior_joint_v1.json`, `sac_five_behavior_actor_transfer_v1.json`, `sac_five_behavior_v1.json`, `sac_fan_adaptive_v5.json` |
| 공통 규약 2개 | `contracts/planning_v3.json`, `datasets/sac_supplemental_evaluation_v1.json` |

위 경로는 `configs/` 기준이며 첫 두 행에서 생략한 실험 파일의 디렉터리는 `experiments/`다.
별도 학습 지원은 현재 통합 기본값/성능 채택과 구분한다. 새 학습은 하지 않는다.
12개라는 수 자체가 최종 목표는 아니며, 이름·중복 내용·필요한 독립 실행은 후속 정리에서 검토한다.

## 동결 설정 원본 확인

`data/manifests/freeze.json`의 filter SHA는
`a5c9b67a19cbc518df0fd4ef90d225426910d7847531644f14d45d8995b99e53`다.
현재 `configs/merge_v2_decision_filter.yaml` SHA
`538c40d6594493ffb3ab40164145f71ab0ba4977edde4c7b64e7d65b97d24375`와 다르다.
Git `ef2d55d39c56dd9f233da7c3ef8e98c10f225dbf`의 해당 파일이 동결 SHA와 정확히 일치한다.
YAML 값 비교 결과 차이는 `source_evidence`의 경로 4개다. 선정 임계값 변경으로 단정하지 않는다.
freeze에 적힌 `e4c44c9e1466007db7d986eb63b7ee8a587a7753`에는 해당 YAML 경로가 없다.
이 사실은 해당 filter 파일의 복원 근거이며 전체 실험 소스의 정확한 커밋을 확정했다는 뜻이 아니다.
기존 freeze와 결과 해시는 고치지 않는다. 현재 사본을 남겨 두는 것만으로 당시 바이트가 보존되는 것도 아니다.

```bash
git show ef2d55d39c56dd9f233da7c3ef8e98c10f225dbf:configs/merge_v2_decision_filter.yaml
```

## 코드와 셸에서 함께 정리할 범위

직접 소비자인 `extract_merge_scenes.py`, `build_merge_manifest.py`,
`extract_merge_v2_evidence.py`, `augment_merge_v2_source_front_evidence.py`,
`freeze_test_dataset.py`와 `scripts/dataset/run_merge_v2_full_evidence.sh`를 먼저 묶어 검사한다.
`build_test_dataset.py`는 분류/재계산/tier/canonical manifest 스크립트를 import하므로 그 관계까지 추적한다.
`audit_merge_v2_safety_geometry.py` 등 옛 전용 진단과 `scenario_loader.py`의 TFExample 경로도 같은 범위다.

`src/autonav/scenarios/merge/` 전체를 삭제하는 방식은 부적절하다.
`lane_geometry.py`, `physical_merge_validation.py`는 native 주행 검토 도구도 사용한다.
`scenario_proto_loader.py`의 공용 protobuf iterator는 locator/시각화가 사용하지만,
동시에 옛 `merge_v2.TopologyEvidence`를 import한다. 공용 읽기와 옛 합류 증거 의존을 분리할 지점이다.
파일 이름의 v2/v3만 보지 않고 남길 기능과 종료한 소비자를 구분한다.

## 검사와 한계

로컬 근거: `outputs/configs_role_review_20261205/analysis.json`, `yaml-references.txt`.
`analyze.py`는 Python AST와 설정 본문을 조사한 분석용 로컬 산출물이다.

```bash
python -B outputs/configs_role_review_20261205/analyze.py
rg -n 'dataset(_validation|_test)?\.ya?ml|merge(_v2(_decision_filter)?)?\.ya?ml|safe_load|yaml\.load' src scripts tests -g '*.py' -g '*.sh'
```

- 지정한 현재 실행/데이터 준비 진입점 10개의 절대 import 연결 117개에서 해당 YAML 직접 경로 상수 0개.
  상대 import/동적 로딩을 완전히 추적한 실행 증명은 아니므로 loader, 셸과 파일명 전체 검색을 함께 확인했다.
- 남은 JSON/YAML 23개의 내용을 읽고 파일 간 참조를 분류했다. 입력 TFExample 22개는 로컬에 존재한다.
  존재 여부가 현재 사용 근거는 아니다. 원본 TFRecord 데이터는 다시 처리하지 않았다.
- 동결 filter의 Git 바이트 SHA 일치와 현재 YAML과의 구조적 값 차이 4개를 확인했다.
  시스템 Python에는 PyYAML이 없어 첫 비교가 실패했고 기존 its-merge Python으로 재실행했다.
- 이번에는 제품 코드·설정·검사 변경이 없어 pytest와 출력 동일성 검사는 재실행하지 않았다.
  앞선 1107/51 통과를 이번 새 실행 결과로 기록하지 않는다. 실제 주행·학습·서버 실행도 하지 않았다.
- 남은 설정 23개는 기준 HEAD와 바이트 일치, YAML 6개는 조사 시작 시 해시와 일치했다.
  `git diff --check` 통과, HEAD·브랜치 불변을 확인했다.

다음 작업은 현재 변경을 복원 가능하게 확보하고, 위 YAML과 옛 소비 코드를 함께 분리하며,
JSON 5개의 유효한 검사를 과거 실험 파일에서 독립시키는 것이다. 이후 현재 실행의 동일 입력 비교,
회귀·패키징·목록·문서/웹 상태를 확인한다. 전체 정리가 끝나기 전에 커밋·푸시하지 않는다.

## 노션 반영

2026-12-05 02:32 KST 기록을 아래 기존 페이지에 저장하고 다시 읽었다.
전체 완료 판단 정정, 설정 23개/정리 대상 11개, 미커밋과 다음 작업을 확인했다.
기존 하위 기록은 보존했으며 새 제목 중복이 없음을 확인했다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 전체 정리 미완료로 현재 상태 정정.
- [02. 시스템 구조와 코드 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): 설정 분류·소비 코드·복원 근거와 이번 검사 범위 추가, 이전 회귀 결과 보존.
- [04. 다음 작업과 재현·출처](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): Git 반영보다 옛 설정/소비 코드와 테스트 의존 정리가 먼저임을 정정.
