# Phase 3 파일 정리와 삭제 판단 — 2026-12-03

기준 `refactor/yuntae_261203` / `44b6e1d0b5ca382da112c231b5b3786c219ce786`.
이번 실행의 실제 삭제는 아래 빈 표시 파일 4개뿐이다. 연구 자료·모델·설정 본문·결과·개인 자료는
삭제하거나 archive로 옮기지 않았다. 전체 실험 파일을 미사용이라고 판단하지 않는다.

## 제거한 파일

| 파일 | 이유 | 영향/복원 |
| --- | --- | --- |
| `configs/.gitkeep` | 설정229개가 있어 빈 폴더가 아님 | 런타임 입력 아님, Git에서 복원 가능 |
| `data/.gitkeep` | 추적 중인 동결 manifest 하위 폴더가 있음 | 데이터 내용과 경로 유지 |
| `data/manifests/.gitkeep` | 추적된 동결 파일이 있음 | manifest 내용과 추적 규칙 유지 |
| `tests/.gitkeep` | 실제 테스트가 있음 | 테스트 수집·검증 범위 유지 |

`.gitignore`에서 제거한 data placeholder 2개의 예외만 함께 지웠다.
`outputs/`, paper/results의 placeholder는 로컬 산출물 폴더와 기존 연구 구조를 표시하므로 유지했다.
이 4개는 모두 0바이트였고 소스·실행·설정 참조가 없음을 확인했다. 폴더 자체는 삭제하지 않았다.

복원이 필요하면 먼저 현재 diff를 검토하고 아래 4개 파일만 되돌린다. data의 두 파일을 다시
추적하려면 이번에 제거한 `.gitignore` 예외도 복원한다.

```bash
git restore --source=44b6e1d0b5ca382da112c231b5b3786c219ce786 -- \
  configs/.gitkeep data/.gitkeep data/manifests/.gitkeep tests/.gitkeep
```

## 정리 가능한 생성물과 보류 파일

아래 수량은 Phase 3 검사 도중의 스냅샷이다. 테스트/빌드가 캐시를 다시 만들 수 있다.
범위는 src/scripts/tests/configs/data/docs/paper/results/web 및 루트 cache/build다.
outputs 안의 보관 소스·모델·결과, 외부 데이터 symlink 대상, 다른 worktree는 이 삭제 후보 조사에서 제외했다.

| 종류 | 수량 | 논리 바이트 합계 | 판단 |
| --- | ---: | ---: | --- |
| 소스 미확인 pyc | 51 | 384,210 | 삭제 보류. Git/보관 소스와 실제 필요성 추가 확인 |
| 원본 소스가 있는 pyc | 732 | 5,974,238 | 재생성 가능. 실행 종료 뒤 정리 가능하나 이번에는 유지 |
| build/ 및 egg-info/ | 2 | 3,841,569 | 빌드 생성물. editable 설치 메타데이터 제거 시 재설치 필요 |
| Zone.Identifier/RVContext | 11 | 345 | 개인 문서 부가정보. 원본 보존·사용자 필요성 확인 전 유지 |
| pytest 캐시 | 1 | 226,823 | 재생성 가능. 실행 중인 검사의 캐시는 건드리지 않음 |
| Phase 1 이동표에서 새 소스를 찾은 pyc | 213 | 1,283,431 | 옛 위치의 생성 캐시. 이동 대응을 확인했으며 이번에는 유지 |

원본이 있는 pyc는 다음 import, pytest cache는 다음 pytest 실행에서 다시 만들어진다.
빌드 생성물은 `python -m pip wheel . --no-deps --no-build-isolation`로, editable 메타데이터는
`python -m pip install -e . --no-deps --no-build-isolation`로 재생성한다.

개별 파일·크기·대응 소스 목록은 로컬
`outputs/refactor_phase3_20261203/cleanup-inventory.json`에 있다. 개인 파일명 목록은 Git에 넣지 않았다.
중첩 데이터 폴더를 symlink로 따라가지 않았으므로 외부 WOMD 전체 조사로 해석하지 않는다.

## 삭제 또는 archive 대상으로 제안하지 않은 자료

- Reference46종·실험 설정208개: 현재 인계 목록에 없더라도 config 선택·상속·재현 의존성이 있다.
- 기존 ITS 코드·CLI wrapper: 기존 4행동 PPO와 import/pickle/명령 호환성 유지에 사용한다.
- checkpoint/replay/manifest: 모델 실행·재개·분모 확인에 필요하다. 초기 Actor 원본도 loader의 의존성이다.
- outputs의 source 보관본·비교 archive·실패 결과·W&B 기록: 같은 코드처럼 보여도 당시 provenance의 증거다.
- vendor protobuf·원본 데이터·개인 논문/발표 자료: 미사용 또는 재생성 가능하다고 판단할 근거가 없다.

[실험 연결 목록](../../experiments/README.md)에서 현재/과거 기록을 논리적으로 구분했다.
연구 파일의 물리적 archive 이전·삭제는 경로, 참조, 복원 방법을 확정한 별도 제안과 승인이 필요하다.
이번 Phase 3를 완료하기 위해 해당 자료를 삭제할 필요는 없다.

## 소스 미확인 바이트코드

아래는 삭제 보류 목록이다. `__pycache__`에 있다는 사실만으로 유일한 복원 단서를 없애지 않는다.

- `src/scenarios/__pycache__/validation_viz.cpython-310.pyc`
- `src/scenarios/__pycache__/v2_manifest.cpython-310.pyc`
- `src/planning/__pycache__/sac_pd_safe_profile.cpython-310.pyc`
- `scripts/figures/__pycache__/fig1_womd_scene.cpython-310.pyc`
- `scripts/figures/__pycache__/_style.cpython-310.pyc`
- `scripts/figures/__pycache__/fig3_planner_tracking.cpython-310.pyc`
- `scripts/figures/__pycache__/fig_optional_legacy_vs_frenet_mpc.cpython-310.pyc`
- `scripts/figures/__pycache__/fig7_decision_timeline.cpython-310.pyc`
- `scripts/figures/__pycache__/fig2_rollout_sequence.cpython-310.pyc`
- `scripts/figures/__pycache__/fig6_dataset_split.cpython-310.pyc`
- `scripts/figures/__pycache__/fig_failure_man0071.cpython-310.pyc`
- `scripts/figures/__pycache__/fig_failure_man0107.cpython-310.pyc`
- `scripts/figures/__pycache__/fig4_robustness_audit.cpython-310.pyc`
- `scripts/figures/__pycache__/fig5_intervention_analysis.cpython-310.pyc`
- `scripts/figures/__pycache__/_rollout.cpython-310.pyc`
- `scripts/__pycache__/render_merge_v2_human_review_rollouts.cpython-310.pyc`
- `scripts/__pycache__/sac_diagnostic_precision.cpython-310.pyc`
- `scripts/__pycache__/audit_phase3_robustness.cpython-310.pyc`
- `scripts/__pycache__/audit_phase3_reference_geometry.cpython-310.pyc`
- `scripts/__pycache__/evaluate_v2_baselines.cpython-310.pyc`
- `scripts/__pycache__/analyze_train_gap_ttc_distribution.cpython-310.pyc`
- `scripts/__pycache__/render_merge_validation.cpython-310.pyc`
- `scripts/__pycache__/inspect_ego_lane_sequence.cpython-310.pyc`
- `scripts/__pycache__/audit_phase3_performance_and_legacy_comparison.cpython-310.pyc`
- `scripts/__pycache__/smoke_train_ppo.cpython-310.pyc`
- `scripts/__pycache__/run_scene.cpython-310.pyc`
- `scripts/__pycache__/diagnose_merge_v2_trivial_policy_sanity.cpython-310.pyc`
- `scripts/__pycache__/audit_phase3_frenet_transform.cpython-310.pyc`
- `scripts/__pycache__/audit_phase3_action_discriminability.cpython-310.pyc`
- `scripts/__pycache__/apply_phase2_difficulty_tags.cpython-310.pyc`
- `scripts/__pycache__/build_phase2_dataset_descriptors.cpython-310.pyc`
- `scripts/__pycache__/build_merge_v2_manifest.cpython-310.pyc`
- `scripts/__pycache__/inspect_merge_candidate.cpython-310.pyc`
- `scripts/__pycache__/inspect_scenarios.cpython-310.pyc`
- `scripts/__pycache__/run_rollout.cpython-310.pyc`
- `scripts/__pycache__/inspect_lane_geometry.cpython-310.pyc`
- `tests/rewards/__pycache__/test_merge_reward_v1.cpython-310-pytest-9.1.1.pyc`
- `tests/environment/__pycache__/test_dataset_split.cpython-310.pyc`
- `tests/environment/__pycache__/test_dataset_split.cpython-310-pytest-9.1.1.pyc`
- `tests/environment/__pycache__/test_maneuver_schema_v2.cpython-310-pytest-9.1.1.pyc`
- `tests/environment/__pycache__/test_dataset_difficulty.cpython-310-pytest-9.1.1.pyc`
- `tests/environment/__pycache__/test_split_label_compatibility.cpython-310-pytest-9.1.1.pyc`
- `tests/environment/__pycache__/test_dataset_difficulty.cpython-310.pyc`
- `tests/environment/__pycache__/test_maneuver_schema_v2.cpython-310.pyc`
- `tests/training/__pycache__/test_sac_diagnostic_precision.cpython-310-pytest-9.1.1.pyc`
- `tests/training/__pycache__/test_dataset_schema_version.cpython-310.pyc`
- `tests/training/__pycache__/test_dataset_schema_version.cpython-310-pytest-9.1.1.pyc`
- `tests/scenarios/__pycache__/test_v2_manifest.cpython-310.pyc`
- `tests/scenarios/__pycache__/test_validation_viz.cpython-310-pytest-9.1.1.pyc`
- `tests/scenarios/__pycache__/test_v2_manifest.cpython-310-pytest-9.1.1.pyc`
- `tests/scenarios/__pycache__/test_validation_viz.cpython-310.pyc`
