# 실행 명령

## 2026-12-04 호환 연결 정리

루트 Python 파일은 `__init__.py`, `__main__.py`, `project_catalog.py` **3개**다.
호환 연결70개를 제거했다. 실제 기능은 역할별 하위 폴더와 `src/autonav/`에 남아 있다.
현재 실행은 아래 공통 명령 또는 역할별 파일을 사용한다. 예:
`python -m scripts ppo-sac --help`,
`python scripts/evaluation/evaluate_ppo_sac.py --help`.
이전 `scripts/<파일>.py` 실행과 `scripts.<파일>` import는 더 이상 지원하지 않는다.
`python -m scripts catalog history root-compatibility-20261204`에 파일별 새 위치와
정리 직전 Git/로컬 소스의 복원 근거가 있다.

과거 실험 문서에 있는 명령은 당시 경로다. 현재 코드를 쓰려면 이동표를 따르고,
과거 checkpoint·보고서를 같은 소스로 재현하려면 `python -m scripts legacy --help`의
원본 복원 절차를 사용한다. 현재 코드에 맞춰 과거 소스 해시를 바꾸지 않는다.

## 파일을 찾는 순서

| 하려는 작업 | 먼저 볼 위치 |
| --- | --- |
| 학습·실험 실행 조건 검사 | `training/` |
| 장면 추출·데이터 목록 생성 | `dataset/` |
| 모델 평가·진행 상태 표시 | `evaluation/` |
| 실패 원인·주행 진단 | `diagnostics/` |
| 영상·그림 생성 | `visualization/` |
| 대시보드 제공·상태 발행 | `web/` |
| 과거 소스 복원 | `compat/` |

공용 모델 로딩·평가 계산은 `src/autonav/evaluation/sac/`, 정책 추론은
`src/autonav/planning/sac/`에 있다. 현재 결합 실행 조율은 `src/autonav/evaluation/ppo_sac.py`, SAC 학습 실행은
`src/autonav/training/sac/five_behavior_runner.py`에 있다. 저장된 과거 평가 진행 보고는
`src/autonav/evaluation/progress.py`로 읽는다.
실험별 진단은 [diagnostics 안내](diagnostics/README.md)와 실험 목록에서 찾는다.
새 코드는 실제 구현 위치를 직접 import한다.

저장된 통합 평가 비교는 `python -m scripts ppo-compare --help`를 사용한다.
`--left`와 `--right`는 각각 `report.json`, `ticks.jsonl`, `decisions.jsonl`이 있는
완료 실행 폴더이며 `--output`은 새 폴더다. `--axis ppo`는 PPO 모델만 바뀌었는지,
`--axis generator`는 고정 모델에서 전후방 제약 옵션만 바뀌었는지 검사한다.
조건이나 기록된 실행 코드가 다르면 `DESCRIPTIVE_ONLY`로 차이와 제한을 함께 기록한다.
누락 장면을 조용히 제외하거나 예산 종료를 주행 성공으로 세지 않는다. 이 분석은 새 주행이나
학습을 시작하지 않으며, 기존 `compare`의 지정 과제 SAC/Rule 경로 평가와 구분한다.

## 현재 실행 위치

2026-12-04 추가 이동: 데이터 처리15개, 진단15개, 평가3개, 시각화3개,
웹 발행·보조3개의 실제 구현을 각각 `dataset/`, `diagnostics/`, `evaluation/`,
`visualization/`, `web/`로 옮겼다. 공용 계산·보고서5개는 `src/autonav/`에 있다.
[파일별 새 위치](../docs/architecture/framework-file-moves-20261204.json)를 따른다.
이 이동 당시의 루트 호환 파일은 이번5단계에서 제거했다.
새 코드에서는 실제 구현을 import한다. 2026-12-05 옛 ITS와 그 실행부에 의존하는
과거 SAC 실행기를 퇴역 처리했다. `catalog history its-retirement-20261205`로 복원한다.

기존 환경에서 `python -m pip install -e . --no-deps --no-build-isolation`로 설치한다.
저장소 루트에서 `python -m scripts`로 명령 목록을 확인한다. 인자·환경 변수·작업 디렉터리와
종료 신호는 기존 CLI와 같다. 공통 진입점은 별도 장기 프로세스를 만들지 않고 실제
스크립트로 프로세스를 교체하므로 웹의 PID/실행 감지도 그대로 사용한다.

| 공통 명령 | 기존 진입점 | 용도 |
| --- | --- | --- |
| `catalog` | `scripts/project_catalog.py` | 기록 목록·파일 hash 검사 (읽기 전용) |
| `sac` | `scripts/training/train_sac_five_behavior.py` | 5행동 학습·평가·상태 |
| `handoff` | `scripts/evaluation/check_ppo_sac_handoff.py` | 임시 PPO 공급기 연결 검사 |
| `ppo-check` | `scripts/evaluation/check_ppo_policy.py` | 실제5행동 PPO 단일 관측 추론 |
| `ppo-sac` | `scripts/evaluation/evaluate_ppo_sac.py` | 고정 PPO+SAC 개발 평가 준비/실행 |
| `ppo-train` | `scripts/training/train_ppo_sac.py` | SAC 고정 PPO 입력 준비/수집 속도 측정/학습 |
| `ppo-compare` | `scripts/diagnostics/compare_ppo_sac_reports.py` | 저장된 PPO/SAC 보고서·로그 짝비교, 새 주행 없음 |
| `compare` | `scripts/evaluation/evaluate_sac_policy_comparison.py` | SAC/Rule 고정 모델 개발평가 |
| `render` | `scripts/visualization/render_sac_policy_comparison.py` | 비교 평가 시각화 |
| `render-evaluation` | `scripts/visualization/render_sac_evaluation.py` | 기존 hybrid 평가 영상 |
| `dataset` | `scripts/dataset/reselect_sac_five_behavior.py` | 데이터 재선정 |
| `legacy` | `scripts/compat/legacy_runtime.py` | 과거 소스 복원·실행 |
| `web`, `web-status` | `scripts/web/{serve_sac_dashboard,update_sac_dashboard}.py` | 서버 직접 실행·개발 상태 저장 |

각 행은 `python -m scripts <명령> <기존 인자>` 형식이다. 예를 들어:

```bash
python -m scripts sac --help
python -m scripts sac status --output outputs/sac_five_behavior_integration_candidate1000_20261201
python -m scripts catalog show preppo-20261202
python -m scripts catalog verify preppo-20261202 --require-local
python -m scripts compare --help
python -m scripts ppo-check --help
python -m scripts render --help
```

`--help`, catalog, `sac status`는 새 학습을 시작하지 않는다. 나머지 실행 명령은 각 도구의
기존 동작을 수행하므로 목적·입력·출력 경로를 확인한 뒤 사용자가 직접 실행한다.
공통 진입점은 새로운 학습 허가나 과거 모델의 source 검증 우회 수단이 아니다.

## 과거 모델

현재 인계 모델은 당시 source/factory hash를 엄격히 검사한다. 새 코드에서 곧바로
`python -m scripts sac resume ...`를 실행하면 불일치로 거절될 수 있다.
당시 소스135개를 준비하는 예시는 다음과 같다. **학습 시작 명령이 아니다.**

```bash
python -m scripts legacy \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/latest-checkpoint.json \
  --source-files outputs/sac_integration_trials_20261201/source-after \
  --prepare-only
```

실행 단계에는 `--entry scripts/train_sac_five_behavior.py -- <당시 CLI 인자>`를 명시한다.
학습 재개에는 학습 당시 config를 사용한다. 인계 config는 평가 전용이다.
[원본 실행 안내](../docs/architecture/framework.md#과거-체크포인트와-실행)의 구분을 따른다.

## 나머지 스크립트와 새 코드

모든 진단 스크립트를 공통 메뉴에 무리하게 넣지 않았다.
[전체 스크립트 분류](../experiments/inventory.json)에서 기존 경로를 찾고 직접 호출할 수 있다.
루트 CLI wrapper는 제거했다. 과거 소스는 복원 기록으로 찾고, `src.*` 자료형 호환은 별도로 유지한다.
과거 연구 코드를 이동/삭제하려면 import·설정·실행 명령·hash 의존성과 복원 경로를 먼저 확인한다.

새 일반 실행기는 목적에 맞는 `training/`, `dataset/`, `evaluation/`, `visualization/`, `web/`에 둔다.
현재 진단과 과거 복원 실행을 구분한다. 버전별 Python 복사본을 추가하지 않는다.
재사용 계산은 `src/autonav/`에 두고 그 패키지에서 scripts를 import하지 않는다.
목록·복원은 `autonav.catalog`, replay 검사는 `autonav.evaluation.sac.replay_audit`,
웹 공용 상태 판독은 `autonav.evaluation.sac.run_status`를 사용한다.
장면 분할·사전 필터·validation locator·track 배열은 `autonav.scenarios.womd20`,
JSON 저장과 출처 수집은 `autonav.io`, `autonav.provenance`에 있다.
기능 수정은 [코드 안내](../docs/onboarding/code-navigation.md)에서 시작한다.
새 주요 진입점은 `scripts/__main__.py`의 명시적 목록과 필요시
`autonav.paths.ENTRYPOINT_GROUPS` 및 프로세스 감지 검사를 함께 갱신한다.

웹은 사용자가 기존 웹 터미널에서 직접 재시작한다.

```bash
python -m scripts web
```

기존 `python scripts/web/serve_sac_dashboard.py`도 동일하다. 같은 포트에 서버를 중복 시작하지 않는다.

## 종료한 ITS 데이터 구축·발표 도구

옛 merge 후보 추출·분할·동결 배치와 셸 3개, 중간 발표용 PPO 그래프 생성기는
현재 실행 경로에서 제거했다. 원본 데이터·동결 manifest·발표 결과는 보존한다.
`python -m scripts catalog history structural-cleanup-20261205`로 소스를 복원할 수 있다.
공통 Scenario 읽기·샤드 위치 검색·다운로드 도구와 현재 native 20초 데이터 처리는 유지한다.

## 전체 구조 정리 이후 (2026-12-05)

공용 진단 계산은 `src/autonav/evaluation/sac/`에 있다. `scripts/diagnostics/sac_*.py`의
옛 helper를 다시 만들지 않고 실제 구현을 import한다. 수집 구성 조회 CLI만
`sac_five_behavior_composition.py`에 남아 공용 집계를 호출한다.
두 branch audit는 `audit_sac_branch_replay.py` 하나로 통합했고, terminal-retention
검사는 `--terminal-retention`을 명시한다. 저장된 결과를 검사하는 기능과 재학습은 다르다.

종료한 ITS 데이터 구축 셸3개는 위 복원 기록으로 이전했다.
데이터 재생성·다운로드는 이번 리팩토링에서 실행하지 않았다.
로컬 비추적 `scripts/{copy,activate}_sac_storage_*`2개는 저장장치 복사/재마운트 도구이며
이 PC에서 보존한다. 일반 학습·평가 명령이나 배포 패키지에 포함시키지 않는다.
목록 갱신은 `scripts/maintenance/update_inventory.py`를 사용한다.
