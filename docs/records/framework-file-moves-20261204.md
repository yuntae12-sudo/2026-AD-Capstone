# Framework 파일 배치 — 2026-12-04

## 요청과 기준

사용자는 12/03 전체 구조 분석 후 12/04 초기 Framework 역할에 맞춘 파일 이동을
요청했다. `refactor/yuntae_261203`, 기준 HEAD는
`cf172a39038f0a610b0526c37f4984480c5f4f57`이며 이번 변경은 미커밋이다.
시작 시 이미 있던 실험 JSON3개 삭제·inventory 변경은 보존했다.
새 삭제 작업, 학습·평가·서버 시작/중단, commit/push/main 병합은 수행하지 않았다.

## 변경과 이유

- 실행기·웹 보조39개: dataset15, diagnostics15, evaluation3, visualization3, web3.
- 공용 모듈5개: evaluation/sac4, visualization1.
- 실패 분석의 `src → scripts` 의존성을 막기 위해 `summarize_episodes` 함수도
  `evaluation/sac/legacy_metrics.py`로 옮겼다. 함수 AST는 원본과 동일하고,
  `sac_experiment_runtime`에서는 호환 export한다. 나머지 runtime 분리는 보류했다.
- 이전 코드 경로44개는 짧은 호환 파일이다. 새 코드의 import와 실행 명령은 실제
  구현을 참조하며 old/new import는 동일 모듈을 반환한다. 루트 파일 개수 자체가
  줄어드는 정리는 아니며, 구현 위치와 과거 호출 호환성을 분리한 것이다.
- 공통 diagnose 명령, shell 실행기, 웹 import·정확한 프로세스 경로 등록,
  진단 소스 해시가 새 구현을 가리키도록 수정했다. runner hash도 이동한 실제 평가
  구현·집계 함수를 포함한다. 과거 source/checkpoint 해시는 변환하거나 덮어쓰지 않았다.
- 발표·포스터4묶음362파일을 `paper/`로 옮겼다. 부가정보 sidecar도 삭제하지 않고
  함께 옮겼다. 361파일은 바이트가 동일하고, `write_handoff.py` 한 파일의 다른
  제작 묶음 참조 경로만 수정했다. 원본 생성기는 로컬 before 보관본에 남겼다.
- locator 실행 manifest·진행 JSONL2개는
  `outputs/merge_v2_locator/scan_20260922_20260924/`로 이동했다. 파일 내용은 그대로이고,
  기존 data 경로는 상대 symlink다. launcher와 locator 기본값은 새 경로를 사용한다.
  서로 다른 파일시스템이어서 rename이 거절된 후 복사·이동하고 SHA256을 대조했다.
- `.git/info/exclude`에 새 개인 발표 경로를 등록했다. 자료는 로컬 전용이며 공개
  Git 파일로 추가하지 않았다. data의 README 수정도 현재 로컬 비추적 문서 변경이다.
- inventory는 configs226개 항목을 그대로 유지하며 scripts302개로 갱신했다.
  생성기가 미커밋 삭제 파일을 읽지 않도록 현존 파일만 수집한다. diagnostics에
  ITS·Capstone이 함께 있으므로 탐색 분류를 `DIAGNOSTIC_ENTRYPOINT`로 명시했다.
- 현재 사용 안내·이동표를 갱신했다. 과거 Phase 기록·실험 보고서의 당시 경로와
  숫자는 보존하고 이동표로 현재 위치를 찾도록 했다.

[코드·자료 이동표](../architecture/framework-file-moves-20261204.json),
[현재 구조](../architecture/framework.md), [발표 자료 안내](../../paper/README.md).

## 검증

아래 명령은 저장소 루트, 기존 `its-merge` 환경에서 실행했다.
`PYTHONDONTWRITEBYTECODE=1`과 `-B`, pytest `-p no:cacheprovider`로 새 캐시 생성을 피했다.

```bash
JAX_PLATFORMS=cpu WANDB_MODE=offline python -B -m pytest -q -p no:cacheprovider \
  tests/test_framework_moves.py tests/test_packaging.py tests/scripts/test_project_catalog.py \
  tests/training/test_sac_failure_analysis.py tests/training/test_sac_experiment.py
JAX_PLATFORMS=cpu WANDB_MODE=offline PYTHONPATH=. python -B -m pytest tests/ \
  -m 'not slow' -q -p no:cacheprovider \
  --junitxml=outputs/framework_move_20261204/pytest.xml
node --test tests/web/*.cjs
python -B -m scripts catalog verify --require-local
python -B scripts/web/update_sac_dashboard.py
git diff --check
```

- 이동 직후 관련70검사 통과. 집계 함수 추가 분리 후 관련83검사 통과.
- 웹48검사 통과. Node는 PATH에 없어 기존 VS Code Server 번들 실행 파일을 사용했다.
- catalog40항목 해시 일치, 로컬 누락0. 바이트 검증이며 모델 성능/실행 검증은 아니다.
- Python 구문 검사 성공, 직접 `src/autonav → scripts` import0, shell5개 구문 검사 통과.
- 임시 소스 복사본에서 wheel 빌드 성공. 실제 구현44개·호환 파일44개·집계 함수 포함 확인.
- 원래 추적 중인 설정·동결 데이터·results와 catalog 원본 보존 확인.
- 첫 전체 회귀는 의존성 수정 필요를 확인해 114통과/slow3제외 시점에 중단했고,
  수정 후 다시 실행했다. 중단 로그를 보존했다.
- 최종 전체 회귀: **1955통과 / 기존 PPO 실패1 / slow3제외**, 1221.67초.
  실패는 아래 기존 행동 통계 테스트 한 건이며 이번 이동의 신규 회귀는 발견되지 않았다.
- 기존 `test_run_training_action_stats_only_count_policy_mask_one_rows`는
  `JAX_ENABLE_X64=true`로 별도 실행해도 실패했다(27.33초). 이동 전 HEAD를
  `outputs/compatibility/cf172a39038f0a610b0526c37f4984480c5f4f57/`에 엄격 복원하고
  해당 소스·설정에서 같은 명령을 실행해 같은 실패를 재현했다(27.08초).
  기대 비율 `[0,0,0,1]`, 실제 정렬 비율 `[0,0,0.25,0.75]`다.
  이번 파일 이동의 신규 회귀와 구분하며 원인은 이 작업에서 수정하지 않았다.
  x64 설정만으로 해결된다고 단정하지 않는다. 복원·baseline 로그를 보존했다.

## 웹 적용과 남은 범위

새 경로를 사용하는 backend와 `outputs/sac_dashboard_project/current.json`을 갱신했다.
기존 사용자 웹 프로세스는 그대로 유지했다. 새 Python backend 적용이 필요하면
사용자가 기존 웹 터미널에서 종료 후 다음 명령으로 재시작한다.

```bash
python -m scripts web
```

실제 팀원 PPO 통합, 새 학습, 주행 성능 재평가, GPU, slow 전체 데이터 검증은 미실행이다.
`sac_evaluation_progress.py` 추가 이동과 runtime의 나머지 책임 분리, 삭제 후보는 남겨둔다.
과거 모델은 기존 `scripts/compat/legacy_runtime.py` 절차로 당시 소스에서 실행한다.

## 로컬 근거와 되돌리기

로컬 `outputs/framework_move_20261204/`의 `baseline.json`, `before/`, `all-moves.json`,
`integrity.json`, `targeted-final.log`, `pytest.log/xml`, `web-tests.log`,
`catalog-verify.json`, `dashboard-update.log`를 확인한다.
이전 경로별 코드·자료 바이트는 before에 보관했다. 되돌릴 때는 해당 이동표를 역으로
적용하고 호출자·문서·로컬 exclude를 함께 복원한다. 시작부터 있던 JSON3삭제·inventory
정리는 별개이므로 저장소 전체 reset으로 되돌리지 않는다.

노션 02·04·첫 화면에 구현 범위와 검증을 기록했다. 최종 전체 회귀1955통과·기존실패1과
이동 전 HEAD에서의 동일 실패 재현을 반영하고 재조회해 보존·반영을 확인했다.

## 후속 상태 — 호환 정리5단계

위 기록은 당시 미커밋 구현과 검증 결과다. 해당 코드·import·명령 이동은
[5단계 호환 정리](compatibility-cleanup-20261204.md)에서 루트 연결을 종료하는 데
필요한 의존 변경으로 함께 커밋했다. 이전 결과를 이번 재실행 결과로 바꾸지 않는다.
루트 wrapper70개는 이제 존재하지 않으며 실제 구현의 역할별 경로를 사용한다.
발표 자료/데이터 실행 기록의 로컬 이동과 별도 config3개 삭제는 이 코드 커밋 범위와 구분한다.
