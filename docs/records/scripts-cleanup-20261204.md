# scripts 공용 책임 분리 — 2026-12-04

작업·기록 시각: 2026-12-04 01:17 KST. 사용자 요청에 따라 직전 점검의
runtime 분리·웹 통계 분리·현재 안내 수정과 progress helper 이동을 구현했다.
브랜치 `refactor/yuntae_261203`, 기준 HEAD
`cf172a39038f0a610b0526c37f4984480c5f4f57`. 이번 변경과 앞선 파일 이동은 **미커밋**이다.

## 변경과 이유

| 책임 | 실제 구현 위치 |
| --- | --- |
| 실험 gate·runner 지문·재개 trace | `scripts/training/sac_experiment_runtime.py` |
| 모델 로딩·KEEP/FOLLOW 공용 평가 | `src/autonav/evaluation/sac/legacy_runtime.py` |
| Actor 추론 | `src/autonav/planning/sac/legacy_inference.py` |
| 웹·영상 공용 보고서 집계·곡선 | `src/autonav/evaluation/sac/report_metrics.py` |
| 평가 진행 표시 | `scripts/evaluation/sac_evaluation_progress.py` |

루트 runtime/progress 파일은 각각 6줄의 호환 import다. 기존 import의 모듈 동일성과
monkeypatch 연결을 유지한다. 새 소비 코드는 실제 구현을 import한다.
평가 본체에는 runner 지문을 인자로 전달하여 src가 scripts에 의존하지 않도록 했다.
새 runner/영상 지문은 이동한 실제 구현을 포함하며 과거 checkpoint·보고서 해시는
갱신하지 않는다. 과거 실행 호환 여부와 파일 무결성 검사는 별개다.

영상→웹 통계 의존성과 웹 보고서 두 모듈의 양방향 import를 제거했다.
읽기 전용 timing 관찰 스크립트의 웹 상태 helper 사용은 이번 범위가 아니다.
`scripts/README.md`에 역할별 탐색표를 추가하고 `docs/HANDOFF.md`의 outputs 입력·설치 안내,
`docs/architecture/framework.md`, 실험 inventory를 갱신했다.

## 검증

아래 명령을 저장소 루트에서 실행했다. Python은 `its-merge` 환경이다.

```bash
PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu WANDB_MODE=offline \
/home/autonav/miniconda3/envs/its-merge/bin/python -B -m pytest -q -p no:cacheprovider \
 tests/test_scripts_cleanup.py tests/test_framework_moves.py tests/test_packaging.py \
 tests/scripts/test_project_catalog.py tests/training/test_sac_experiment.py \
 tests/training/test_pure_sac_protocol.py tests/training/test_sac_failure_analysis.py \
 tests/training/test_sac_dashboard.py tests/training/test_sac_five_behavior_dashboard.py \
 tests/training/test_sac_hybrid_dashboard.py tests/training/test_sac_dashboard_startup.py \
 tests/training/test_sac_evaluation_progress.py tests/training/test_sac_evidence_compatibility.py \
 tests/training/test_sac_hybrid_pilot_plan.py tests/training/test_sac_hybrid_pilot_readiness.py \
 tests/training/test_sac_replanning_diagnostic.py \
 --junitxml=outputs/scripts_cleanup_20261204/pytest.xml

/home/autonav/.vscode-server/bin/8a14f0cc1b08d531eb83255ea3764ae22aa932b5/node \
 --test tests/web/*.cjs

PYTHONDONTWRITEBYTECODE=1 /home/autonav/miniconda3/envs/its-merge/bin/python -B \
 -m scripts catalog verify --require-local

git diff --check
```

- 관련 Python **180 passed**, 웹 **48 passed**. 최초 Python 실행은 177 passed/3 failed였다.
  웹의 `math` import 누락 2건을 복구하고, 의도한 학습·시각화 경계를 넘어 timing 관찰까지
  금지했던 신규 검사 1건의 범위를 바로잡은 뒤 Python 전체 대상 180개를 재실행했다.
- 원본 catalog 40항목 해시 일치, 누락0. 성능·실행 호환성 입증으로 해석하지 않는다.
- Python791개 AST 파싱, 직접 src→scripts import0, planning/sac·decision→training import0.
- 옮긴 7함수 AST 동일, progress 구현 바이트 동일. 평가 본체는 runner 지문 인자 전달을
  정규화한 뒤 AST 동일. 시작 시점의 configs/data/results 및 catalog 바이트 보존 확인.
- 전체 회귀·새 학습·실제 주행 평가는 **이번에 미실행**. 변경 경계 검사와 정적 동등성에
  집중했다. 직전 작업의 전체1955통과·기존PPO실패1·slow3제외는 이번 결과가 아니다.
  기존 PPO 통계 실패는 원래 HEAD에서도 재현된 별도 문제로 남는다.

검증 로그·시작 시점 파일 해시·이동 동등성 근거는 로컬
`outputs/scripts_cleanup_20261204/`에 있다. `verification.json`, `movement-checks.json`,
`pytest.xml`, `web-tests.log`, `catalog-verify.json`을 참고한다.

## 현재 상태와 다음 작업

scripts 전체 Python304개, 루트221개. 루트의 호환 파일은 68→70개이며 파일 수 자체를
줄인 작업은 아니다. 기존 사용 경로를 보존하면서 구현 책임을 분리했다. 추가 삭제0.
루트 비호환151개는 실험별 사용·보존 근거를 확인한 뒤 묶음별 이동/삭제를 검토해야 한다.
학습·평가 공통 collection/initialization/preflight 분리는 추가 검토 사항이다.
실제 팀원 PPO 수령·통합 및 기존 PPO 통계 실패 수정은 이번 범위에 포함하지 않았다.

웹 개발 상태 `outputs/sac_dashboard_project/current.json` 갱신 완료.
기존 서버 PID352998은 중단하지 않았다. 새 backend 반영은 사용자 웹 터미널에서 기존
서버를 종료한 뒤 저장소 루트에서 `python -m scripts web`을 실행해야 한다.
학습·평가·웹 프로세스를 이번 작업에서 시작하지 않았다.

## 노션 기록

대상은 기존 [02 시스템 구조](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802),
[04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32),
[첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4)이다.
기록 상태: 세 페이지 갱신 후 다시 읽어 반영을 확인했다. 02/04의 기존 전체 본문 보존과
새 기록 중복0, 첫 화면의 지정 문장만 변경됨을 확인했다. 코드 기준·검사 수치와
미커밋/미실행 상태도 재확인했다.

## 후속 상태 — 호환 정리5단계

위 기록은 당시 미커밋 구현과 검증 결과다. 해당 코드·import·명령 이동은
[5단계 호환 정리](compatibility-cleanup-20261204.md)에서 루트 연결을 종료하는 데
필요한 의존 변경으로 함께 커밋했다. 이전 결과를 이번 재실행 결과로 바꾸지 않는다.
루트 wrapper70개는 이제 존재하지 않으며 실제 구현의 역할별 경로를 사용한다.
발표 자료/데이터 실행 기록의 로컬 이동과 별도 config3개 삭제는 이 코드 커밋 범위와 구분한다.
