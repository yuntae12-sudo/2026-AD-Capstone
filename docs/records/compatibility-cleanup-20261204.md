# 정식 구현 통합 5단계 — 호환 연결 정리

2026-12-04 (Asia/Seoul). 사용자가 4단계 설명과 5단계 진행을 승인했다.
브랜치 `refactor/yuntae_261203`, 시작 HEAD
`b1eb367cedebab6f1dc074f1c1b394df999daee2`, 기존 미커밋 상태445항목.
아래 검증을 완료했으며 이 단계의 변경 단위를 커밋·푸시한다. 다음6단계는 별도 승인을 받는다.

## 변경과 이유

- `scripts/` 루트 호환 파일70개를 제거했다. 실제 기능은 역할별 CLI와
  `src/autonav/`에 보존했다. 루트 Python73→3, scripts 전체282→212.
  남은 루트 파일은 `__init__.py`, `__main__.py`, `project_catalog.py`다.
- 실행·테스트·셸의 호출을 실제 구현으로 연결했다. 특히 평가기의
  `ResidualSpeedBudget`는 정식 모듈에서 직접 가져온다. 새 보고서는 해당 구현의
  `residual_speed_trial_source`와 해시를 기록한다. 과거 보고서의 해시를 바꾸지 않았다.
- 공통 계산을 옛 reference의 재수출로 가져오던22개 소비 파일을
  `planning/references/{longitudinal,lateral,stop}.py`로 직접 연결했다.
  함수 본체·수치·판정 기준과 과거 클래스를 직접 비교하는 검사는 그대로다.
- 원래 미커밋이던 실행기 이동·공용 runtime 분리·관련 import/소스 경로 변경은
  호환 파일 없이도 커밋 자체가 실행되도록 필요한 의존 범위로 함께 포함했다.
  이전 변경을 먼저 일괄 커밋한 것은 아니다. 독립 export/설치 환경으로 확인했다.
- README, HANDOFF, scripts 안내, Framework 안내, 실험 목록을 정식 실행 경로로 맞췄다.
  앞선 작업 기록3개는 당시 이력을 보존하고 이번 커밋에 포함된 범위를 덧붙였다.
  공유 협업 규약과 로컬 `AGENTS.md`에도 루트 wrapper 재생성 금지, 정식 helper 직접
  참조, 모델/자료형 호환을 별도로 판단하는 원칙을 반영했다. AGENTS는 기존처럼 로컬 전용이다.

## 유지한 연결과 이유

| 대상 | 판단 |
| --- | --- |
| `src/__init__.py`, `autonav/legacy_imports.py`, `_legacy_modules.json` | 옛 자료형·모듈 정체성/직렬화 호환이므로 유지 |
| `scripts/compat/legacy_runtime.py` | 모델 당시 정확한 소스 복원과 해시 검증 유지 |
| `entrypoint_paths()`의 옛 경로 | 이미 실행 중인 프로세스·복원 실행의 식별용. 삭제한 CLI를 다시 제공하는 기능이 아님 |
| 과거 reference39파일 | registry 비교 옵션과 직접 클래스 회귀 검사의 소비자가 있어 유지. 현재 인계 본체는 CommandReference |
| 설정226개·모델·데이터·결과 | 변경·삭제하지 않음. 인계 후보는 성능 합격 모델이 아님 |

알고리즘 회귀 기대값을 완화하지 않았다. 종료한 CLI 호환 계약의 검사만 정식 구현
위치·남은 소비자 없음 검사로 바꿨다. 제거 경로를 동적 문자열로 참조하는 현재 Python
상수는 프로세스 식별 검사의3곳만 남는다. 과거 기록/동결 소스는 당시 경로를 유지한다.

## 복원 근거

`experiments/historical.json`의 `root-compatibility-20261204`에70개 각각의
정식 대체 경로, 시작 Git 소스 해시와 미커밋 포함 로컬 소스 해시를 따로 기록했다.
두 소스 상태를 동일하다고 주장하지 않는다. 제거 전 Git1169파일과 작업 소스1208파일을
각각 복원했고, 작업 소스1208파일 전부가 원래 해시와 일치했다.
Git bundle도 verify했다. 로컬 소스 보관본은
`outputs/compatibility_cleanup_20261204/worktree-before.tar.gz`다.

```bash
python -m scripts catalog history root-compatibility-20261204
python -m scripts catalog verify-history --require-local
python -m scripts catalog restore root-compatibility-20261204 --output outputs/recovered-compatibility-git
python -m scripts catalog restore root-compatibility-20261204 --snapshot --output outputs/recovered-compatibility-worktree
```

복원 대상은 새 폴더여야 한다. 이 명령은 개발 소스를 복원할 뿐 설치/실험을 실행하지 않는다.
과거 checkpoint의 정확한 소스 복원과 새 구조로의 모델 이관은 계속 별도다.

## 검증

최종 관련 검사는1568통과/8오류였고, 오류8개는 하나의 시각화 fixture가 삭제한 루트
파일을 직접 여는 문제였다. 정식 모듈 import로 수정한 뒤 해당8개가 작업 트리와 독립
설치 환경 모두 통과했다. 따라서 관련1576개를 확인했으며, 처음부터 전체가 통과한
단일 실행으로 보고하지 않는다. 제품 코드·기대값 수정 없이 호출 fixture만 수정했으므로
통과한1568개를 반복 실행하지 않았다. slow3개는 제외했다. 로컬 근거 폴더는
`outputs/compatibility_cleanup_20261204/`이며 저장소에 모델·원본 결과를 추가하지 않는다.

- 정식 경로58개 `--help` 성공, 정리 전 루트 실행과 stdout58개 전부 일치.
- 초기64개 검사 중6개 데이터 처리기는 원래 `--help`를 처리하지 않아 `/tmp`에서
  입력 파일 부재로 실패했다. 원본 데이터 처리/재생성은 수행하지 않았다. 도움말 통과로
  세지 않으며 인자가 없는 처리기 목록을 scripts 안내에 명시했다. 입력 실패 전에
  일부 처리기가 /tmp 아래 빈 출력 폴더를 만들었으며 저장소 원본 결과는 건드리지 않았다.
- 첫 회귀 수집에서 테스트의 bare `from extract_merge_scenes`가 남아 실패했다.
  호출자를 `scripts.dataset.extract_merge_scenes`로 바꾸고 불필요한 sys.path 삽입을 제거했다.
  첫 수정이 실제 from 구문에 적용되지 않은 재수집 실패도 로그에 보존했다.
- 첫 index export 검사197통과/2실패: Git 정보 없는 export와 기존 editable 설치의
  원래 checkout 참조가 원인이었다. 테스트/제품 기준을 바꾸지 않고 export에 독립 임시 Git
  저장소와 별도 venv editable 설치를 구성했다. 외부 CWD에서도 export 소스 import를 확인한
  최종 검사199개 통과(29.51초). 전체2008개 수집 성공. 이후 bare import까지 포함한
  소비자 검사 보강3개도 작업 트리/독립 설치 양쪽 통과했다. 최종 인덱스와 export의
  Python/셸713개 바이트 일치 확인. wheel에서도 정식 대체 경로70개 존재·옛 wrapper0개·
  src 자료형 호환 포함을 확인했다.
- 5행동×6틱 고정 입력 비교 EXACT_MATCH. 관측·후보·안전 판정·PD 제어·상태/종료를 비교하며
  UUID와 시간 측정값만 기존 규칙대로 정규화한다. SHA-256
  `784c4e5475eb742965086f74cb56ebc267d14ca95fc360071f7b8115d99cf604`.
- catalog의 원본40항목, 역사 소스92개+로컬 소스 tar2개 MATCH.
  체크포인트 소스135개 prepare-only도 `ORIGINAL_SOURCE_NOT_MIGRATED`로 성공했다.
- 웹49검사 통과. 실제 새 상태 JSON의 `experiment_catalog`를 화면 설명 함수에 전달해
  과거 실행기22개와 호환70개가 서로 구분되는 것을 확인했다.

실행 명령(기존 its-merge 환경, `PYTHONDONTWRITEBYTECODE=1`, CPU/x64, WANDB offline):

```bash
python -B -m pytest tests/scripts tests/test_architecture.py tests/test_framework_moves.py tests/test_scripts_cleanup.py tests/test_scripts_root_moves.py tests/test_packaging.py tests/five_behavior tests/environment tests/training/test_sac*.py tests/training/test_pure_sac_protocol.py tests/visualization tests/scenarios -q -m 'not slow' -p no:cacheprovider
python -B -m tests.reference_baseline --output outputs/compatibility_cleanup_20261204/behavior-after.json --compare outputs/canonical_refactor_baseline_20261204/behavior-before.json
node --test tests/web/*.cjs
python -m scripts catalog verify --require-local
python -m scripts catalog verify-history --require-local
python -B scripts/compat/legacy_runtime.py --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000 --source-files outputs/sac_integration_trials_20261201/source-after --prepare-only
```

## 남은 적용과 다음 단계

웹 코드와 상태 JSON은 갱신했다. 실행 중8765 서버의 `/api/project`에는
`experiment_catalog`가 없어 새 backend는 미반영이다. 사용자 웹 터미널에서 기존 서버를
종료한 뒤 `python -m scripts web`로 재시작해야 한다. 에이전트는 서버를 중단/시작하지 않았다.

새 강화학습·실제 팀 PPO 연결·모델 이관·독립 성능 평가는 미실행이다.
6단계에서는 전체 일반 회귀와 기술 문서 최종 정합성을 확인한다. 기존 PPO 행동 통계
실패 `test_run_training_action_stats_only_count_policy_mask_one_rows`는 이번 수정 대상이
아니며 해결됐다고 보고하지 않는다. 이번 광범위 관련 검사는 전체 일반 회귀와 구분한다.
별도로 남겨둔 기존 변경은 config3개 삭제·그에 따른 inventory 차이와 `paper/README.md`다.
