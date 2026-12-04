# scripts 루트 연구 코드 정리 — 2026-12-04

구현·집중검증 기록 시각: 2026-12-04 01:34 KST.
전체 회귀 완료·최종 기록 갱신: 2026-12-04 01:49 KST.
사용자가 앞선 제안의 루트 비호환151개 정리를 요청했다.
브랜치 `refactor/yuntae_261203`, 기준 HEAD
`cf172a39038f0a610b0526c37f4984480c5f4f57` 위 **미커밋** 변경이다.
앞선 파일 이동·공용 책임 분리 및 실험 JSON3개 삭제 상태를 보존했다.

## 변경과 이유

루트 Python221개 중 기존 호환70개를 유지하고 비호환151개를 전수 확인했다.
실험별 코드·테스트·문서 참조, 모듈 설명, CLI guard, 소스 지문 경로를 조사했다.
내용이 완전히 동일한 연구 파일은 없었으며 참조 미발견만으로 삭제하지 않았다.

| 처리 | 수 | 역할 |
| --- | ---: | --- |
| `scripts/diagnostics/` 이동 | 132 | 과거 비교 실험·진단·기록 검증·전용 helper·진행 관찰 |
| `scripts/training/` 이동 | 7 | 학습 pipeline·실험 launcher·pure SAC 규약 보조 |
| `scripts/evaluation/` 이동 | 6 | 모델·수익 평가·BC/탐색 검증·근거 재검증 |
| `scripts/dataset/` 이동 | 2 | 후보 장면 탐색·manifest 재검증 |
| `scripts/web/` 이동 | 1 | 기존 웹/실행 로그 시간 관찰 |
| 루트 유지 | 3 | `__init__.py`, `__main__.py`, `project_catalog.py` |

**루트 Python221→73개, 전체 scripts Python304개 유지, 연구 구현 폐기0.**
루트에는 Python 외 shell5개·README1개도 남는다. 이번 검토는 앞서 지정한 Python151개다.
151개 각각의 이전/새 경로·설명·조사 시점 참조는
`docs/architecture/scripts-root-moves-20261204.json`에 기록했다.
참조 목록은 이동 전 시점의 근거이며 모든 과거 outputs의 사용 여부를 증명하는 목록은 아니다.

148개는 실제 이동이며 새 루트 wrapper를 만들지 않았다. 현재 import·하위 프로세스 명령·
테스트·웹 구현 검사·소스 지문 경로를 새 위치로 수정했다.
`autonav.paths.script_path(root, name)`가 launcher의 동적 실행 경로를 결정하고
`entrypoint_paths`가 새 위치를 웹 프로세스 탐지에 포함한다.
서로 다른 폴더로 간 소스 파일의 `Path(__file__).with_name(...)` 참조도 보정했다.

## 호환성·현재 안내

- 기존70개 루트 호환 파일과 공통명령14개는 유지한다.
- 이번148개의 이전 루트 CLI·import 경로는 새 위치로 바꿔 사용한다.
  예: `python scripts/diagnostics/diagnose_sac_online_updates.py --help`.
- 과거 실험 기록·설정·checkpoint·보고서 해시는 그대로다. 과거 명령 기록을 현재 경로로
  다시 쓰지 않았다. 현재 코드 사용은 이동표, 당시 코드 재현은 기존 `scripts/compat/legacy_runtime.py`
  복원 절차를 따른다. 과거 checkpoint가 새 소스와 호환된다는 주장은 아니다.
- README·Framework·현재 HANDOFF 명령과 inventory를 갱신했다. 진단 폴더 helper를 CLI로
  오해하지 않도록 inventory는 실행 guard가 있을 때만 진단 진입점으로 분류한다.
  현재 공통14/호환70/진단109/연구53/helper58, configs226개다.
- `scripts/diagnostics/README.md`에 진단·경험 재생·Q/수익·제한 예산 비교·관찰·helper
  묶음의 의미를 적었다. 일부 diagnose 실행기는 실제 업데이트를 수행하며 읽기 전용이 아니다.

## 검증

저장소 루트, 기존 `its-merge` 환경에서 실행했다.

```bash
PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu WANDB_MODE=offline \
/home/autonav/miniconda3/envs/its-merge/bin/python -B -m pytest tests/ -m 'not slow' \
 -q -p no:cacheprovider --junitxml=outputs/scripts_root_cleanup_20261204/pytest.xml

PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu WANDB_MODE=offline \
/home/autonav/miniconda3/envs/its-merge/bin/python -B -m pytest -q -p no:cacheprovider \
 tests/test_scripts_root_moves.py tests/test_scripts_cleanup.py tests/test_framework_moves.py \
 tests/test_packaging.py tests/scripts/test_project_catalog.py \
 tests/training/test_sac_dashboard.py tests/training/test_sac_dashboard_startup.py \
 tests/training/test_sac_five_behavior_dashboard.py tests/training/test_sac_hybrid_dashboard.py \
 tests/training/test_sac_early_moving_diagnostics.py tests/training/test_sac_provider_protected_diagnostics.py \
 tests/training/test_sac_refresh_context_diagnostics.py tests/training/test_sac_early_moving_refresh.py \
 tests/training/test_sac_provider_protected_refresh.py \
 --junitxml=outputs/scripts_root_cleanup_20261204/focused.xml

/home/autonav/.vscode-server/bin/8a14f0cc1b08d531eb83255ea3764ae22aa932b5/node \
 --test tests/web/*.cjs

PYTHONDONTWRITEBYTECODE=1 /home/autonav/miniconda3/envs/its-merge/bin/python -B \
 -m scripts catalog verify --require-local

PYTHONDONTWRITEBYTECODE=1 /home/autonav/miniconda3/envs/its-merge/bin/python -B \
 -m scripts web-status

git diff --check
```

- 집중 검사 **187 passed / 7.60초**, 웹 **48 passed**. 전체 검사에서 느린 기존 환경
  검증이 진행되는 동안 이동·launcher·웹 경로의 오류를 일찍 확인하기 위해 별도로 실행했다.
- 전체 일반 회귀: **1971 passed / 기존 PPO 실패1 / slow3 deselected**,
  1261.75초(21분1초), warnings256개. 실패는
  `tests/training/test_run_training.py::test_run_training_action_stats_only_count_policy_mask_one_rows`다.
  기대 정렬 비율 `[0,0,0,1]`, 실제 `[0,0,0.25,0.75]`로 직전 작업에서 원래 HEAD에서도
  재현했던 동일 실패다(`framework-file-moves-20261204.md` 참조). 이번에 원래 HEAD 검사를
  다시 실행한 것은 아니다. 테스트 기준을 완화하거나 PPO 코드를 수정하지 않았다.
  이번 회귀에서 추가 실패는 발견되지 않았다.
- 등록된 artifact40항목 해시 일치·누락0. 파일 무결성만 확인한다.
- 이동148개 모두 import/경로/동적 경로 선택 변경을 정규화한 AST가 이전과 동일했다.
  설정·데이터·결과·catalog 보호 파일278개 시작 해시 일치. Python791개 구문 분석 완료.
- 초기 `pytest --collect-only`에서 대상 폴더를 빠뜨린 탐색은 중단하고 `tests/`로 제한해
  재실행했다(당시1968개 수집, 이후 이번 경로 검사7개 추가). 이 중단을 테스트 통과로 세지 않는다.
- 실제 새 학습·주행 성능 평가·팀원 PPO 통합은 **미실행**이다.

로그·시작 해시·원본 코드 복사·정규화 비교·파일 무결성 근거는 로컬
`outputs/scripts_root_cleanup_20261204/`에 있다. 특히 `baseline.json`, `audit.json`,
`ast-equivalence.json`, `verification.json`, `focused.xml`, `pytest.xml`, `web-tests.log`,
`catalog-verify.json`을 참고한다. 테스트 결과는 이전 작업의1955/180통과 기록과 별개다.

## 웹·남은 작업

웹 개발 상태 `outputs/sac_dashboard_project/current.json`을 새 파일 위치로 갱신했다.
기존 사용자 서버 PID352998은 유지했다. 새 backend를 적용하려면 사용자 웹 터미널에서
서버 종료 후 저장소 루트에서 `python -m scripts web`을 실행한다.
새 학습·평가·운영 웹 서버를 시작하거나 기존 실행을 중단하지 않았다.

루트151개 정리는 이번 범위에서 완료했다. collection/initialization/preflight의 공통 책임
추가 분리·기존 PPO 행동 통계 실패 수정·실제 팀원 PPO 수령/통합·독립 성능 평가는 별도다.
기존70개 호환 파일은 사용 근거 확인 없이 삭제할 대상이 아니다.
commit/push/PR/main 반영은 이번에 수행하지 않았다.

## 노션 기록

대상: [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
[02 시스템 구조](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802),
[04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32).
저장 상태: 세 페이지의 구현·집중검증 및 최종 전체 회귀 결과를 저장 후 다시 읽어 확인했다.
02/04 기존 본문 전체 보존·새 기록 중복0, 첫 화면의 지정 문장 외 본문 보존,
1971통과/기존실패1·루트221→73·미커밋 및 실제 학습/평가 미실행 상태를 확인했다.

## 후속 상태 — 호환 정리5단계

위 기록은 당시 미커밋 구현과 검증 결과다. 해당 코드·import·명령 이동은
[5단계 호환 정리](compatibility-cleanup-20261204.md)에서 루트 연결을 종료하는 데
필요한 의존 변경으로 함께 커밋했다. 이전 결과를 이번 재실행 결과로 바꾸지 않는다.
루트 wrapper70개는 이제 존재하지 않으며 실제 구현의 역할별 경로를 사용한다.
발표 자료/데이터 실행 기록의 로컬 이동과 별도 config3개 삭제는 이 코드 커밋 범위와 구분한다.
