# Framework Phase 1 — 구조 변경 및 검증 기록

## 범위와 기준

- 작업일: 2026-12-03 KST. 사용자가 첨부한 Framework 리팩토링 요청의 Phase 1만 수행.
- 브랜치: `refactor/yuntae_261203`. 시작 HEAD 및 당시 origin/main:
  `7bdb0cbb7926d5868f246b4369dcecbc25acf589`.
- 시작 작업트리는 깨끗했다. fetch, main fast-forward 확인 후 지정 브랜치를 생성했다.
  main 병합·PR 생성·Phase 2 착수는 하지 않는다.
- 협업 기준: `docs/onboarding/collaboration.md`, `CONTRIBUTING.md`, PR 템플릿,
  `docs/HANDOFF.md`, 개인 AGENTS, `.gitignore`, `.git/info/exclude`.
  사용자의 이번 지시에 따라 단계별 commit/push를 같은 브랜치에 누적하고 최종 PR은 보류한다.
- 이 문서와 함께 커밋되는 변경이 Phase 1 구현이다. 과거 실험의 실행 커밋은 아래 모델
  metadata에 보존하며 이번 리팩토링 커밋과 혼동하지 않는다.

## 변경과 이유

206개 소스 파일을 `src/autonav/` 아래 기능별로 옮기고 주요 CLI 20개를 분류했다.
[현재 구조](../architecture/framework.md)와 [정확한 이동표](../architecture/phase1-file-map.json)를 참조한다.

| 이전 | 이후 |
| --- | --- |
| `src/policies/ppo/` | `src/autonav/decision/ppo/its_merge/` |
| `src/environment/`의 ITS 환경·보상 | `src/autonav/environment/its_merge/` |
| `src/environment/{womd_control,five_behavior}/` | `src/autonav/environment/{womd_control,five_behavior}/` |
| `src/planning/` | `src/autonav/planning/{frenet,fan,references}/` 및 공통 모듈 |
| `src/control/` | `src/autonav/control/mpc/` |
| `src/training/`, `src/tracking/` | `src/autonav/training/{ppo,sac,common}/` |
| 주요 `scripts/*.py` | `scripts/{training,dataset,evaluation,visualization,web}/` |

- `pyproject.toml`을 추가해 editable 설치를 지원한다. Python 3.10.21 및 기존 수치
  라이브러리 버전을 유지했다. pip freeze 차이는 이 저장소의 editable 패키지 추가뿐이다.
- 새 import는 `autonav.*`. 이전 `src.*`는 모듈·클래스를 복제하지 않는 호환 계층으로
  연결한다. 옛 부모 패키지의 자식 이름이 새 패키지를 덮어쓰지 않도록 부모는 별도 proxy를 쓴다.
  기존 ITS pickle의 옛 클래스 경로도 복원한다.
- 기존 주요 루트 CLI는 호환 wrapper로 남긴다. 설치 후 불필요한 sys.path 주입을 제거하고
  저장소 리소스 경로는 `autonav.paths.repository_root()`에서 찾는다.
- 코드 지문 수집은 새 실제 경로와 중첩 폴더를 포함한다. 해시 비교·검증 기준은 유지한다.
- 웹은 새 명령·프로세스 경로를 반영한다. 과거 report와 새 코드의 해시가 다르면 계속
  `MISMATCH`로 표시한다. 기존 서버/학습/평가 프로세스를 중단하거나 재시작하지 않았다.
- README/HANDOFF와 outputs 보존 설명을 고쳤다. ITS 연구 설명·결과는 보존한다.
- 테스트 import는 이동표와 맞췄으며 기존 테스트 분류·node ID는 전후 비교를 위해 유지했다.
  혼합 책임 파일, `src → scripts` helper 의존, reference 버전 통합, tests 물리적 재분류,
  experiments 관리 체계는 이번 단계에서 내부 구현 변경 없이 남긴다.

## 기준선과 보존

아래 경로는 **로컬 산출물**이며 Git에 넣지 않는다.
`outputs/refactor_phase1_20261203/`의 `baseline.json`은 추적 파일 전체,
개인 자료, 주요 모델/config/manifest SHA-256을 기록한다.
`baseline.tar`는 시작 HEAD의 Git archive이며 SHA-256은
`158a77b8adf2b953d578ea9f7861f05428dad770cc395964d166d632cf83d29c`이다.

최종 대조에서 config/data 추적 파일 246개, 개인 파일 389개, 보호 입력 5개와
`.git/info/exclude`가 원래 내용과 일치했다. 기존 라이브러리 버전 변경 없음.
연구 자료·모델·replay·실험 결과를 삭제하거나 archive로 이전하지 않았다.
`.gitignore`의 build/egg-info/dist 항목은 새 패키징 산출물에 대한 제외 규칙이다.

## 실행한 검증

환경: 기존 `its-merge` Conda Python 3.10.21, CPU 회귀. 웹 Node v24.22.1.
아래 `python`은 해당 Conda Python이다. 기본 쉘의 별도 Python은 테스트에 사용하지 않았다.

```bash
python -m pip install -e . --no-deps --no-build-isolation
python -m pip wheel . --no-deps --no-build-isolation -w outputs/refactor_phase1_20261203/wheel
JAX_PLATFORMS=cpu WANDB_MODE=offline python -m pytest tests/ -m 'not slow' -q
node --test tests/web/*.cjs
```

| 검사 | 이번에 실제 확인한 결과 |
| --- | --- |
| 변경 전 전체 pytest | 1,866 통과 / 3 실패 / 2 skip / slow 3 제외, 1,390.81초 |
| 변경 전 사본의 Git 정보 보완 후 실패 2개 재검사 | 2 통과. 사본에서 Git HEAD를 찾지 못한 검증 환경 문제 |
| 변경 전 사본의 로컬 locator 연결 후 skip 2개 재검사 | 실제 WOMD 2 통과. 원본 데이터 변경 없음 |
| 변경 후 전체 pytest | **1,877 통과 / 기존 실패 1 / skip 0 / slow 3 제외**, 1,443.76초 |
| 최종 패키징·CLI·웹·scripts 선택 검사 | **116 통과**, 7.31초. 전체 검사 이후 추가한 패키징 사례 2개 포함 |
| 최종 패키징 단독 | **9 통과**, 외부 CWD import/옛·새 CLI, 옛 pickle 경로, 원본 소스 변조 거절 등 |
| Node 웹 | **48 통과**, 실패 0 |
| editable / wheel | 설치·빌드 성공, wheel에 canonical 코드·옛 import shim·CLI 포함 |
| Git diff | `git diff --check`, staged diff 검사 통과 |

전체 pytest에는 당시 패키징 7개가 포함됐다. 이후 추가한 소스 복원 및 옛 PPO 부모
패키지 사례까지 최종 9개를 별도로 다시 실행했다. 서로 겹치는 검사 수를 합산하지 않는다.

기존 실패는 두 코드에서 동일한
`tests/training/test_run_training.py::test_run_training_action_stats_only_count_policy_mask_one_rows`다.
기대 `[0,0,0,1]`, 실제 `[0,0,0.25,0.75]`로 동일하며 기존 JAX x64 전역 설정 의존이다.
새 코드에서 `JAX_ENABLE_X64=false`를 명시한 단독 검사는 1개 통과했다.
**전체 회귀의 x64 설정이나 assertion을 바꿔 통과 처리하지 않았다.**

Git 없는 사본에서 발생한 2개 실패와 locator 없는 사본의 2개 skip은 최종 실패/skip과
구분한다. 보완은 원본 Git 객체와 로컬 데이터 연결이며 모델·수식 수정이 아니다.
전체 일반 회귀는 기존 테스트들과 같은 소규모 단위 학습 업데이트를 포함한다.
별도의 새 강화학습 실험·훈련 실행은 시작하지 않았다.

세부 재현 명령:

```bash
JAX_PLATFORMS=cpu WANDB_MODE=offline python -m pytest -q \
  tests/test_packaging.py tests/training/test_sac_dashboard.py \
  tests/training/test_sac_five_behavior_dashboard.py tests/training/test_sac_hybrid_dashboard.py \
  tests/training/test_sac_dashboard_startup.py tests/training/test_sac_project_status.py \
  tests/scripts tests/visualization/test_visualize_cli.py
JAX_PLATFORMS=cpu JAX_ENABLE_X64=false WANDB_MODE=offline python -m pytest -q \
  tests/training/test_run_training.py::test_run_training_action_stats_only_count_policy_mask_one_rows
```

로그: 로컬 `baseline-pytest.log/xml`, `baseline-git-recheck-final.log`,
`baseline-real-data-recheck.log`, `refactored-pytest.log/xml`, `targeted-final.log`,
`packaging-final.log`, `web-tests-final.log`, `x64-isolated.log`.
초기 사본 Git 연결을 잘못 지정한 보조 검사 2실패도 `baseline-git-recheck.log`에 보존한다.

## 모델 복원과 동작 대조

### SAC의 엄격한 복원

모델: `outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000`.
learner SHA-256:
`d624af1e333147e20219358919c6cd3626bfee67f42dcef3707053c659e10699`.
checkpoint manifest SHA-256:
`b79365df7caa0c1610e75c3e0beeabd17dcf5876ec44a71413351aeaf54717c3`.

학습 당시 source 135개와 시작 HEAD의 pre-PPO 인계 source 136개는 이미 달랐다.
기존 reference 1개는 당시 보관본에서 정확한 SHA의 파일을 찾았고, 학습 뒤 추가된
keep-forecast 1개는 새 복원 폴더에서만 제외했다. 원본을 수정하지 않았다.
`legacy_runtime.py`의 실행 준비 명령은 [Framework 문서](../architecture/framework.md#과거-체크포인트와-실행)에 있다.

복원 폴더에서 **원래 `prepare()`가 계산한 versions와 원본 metadata가 완전히 같음**을
확인한 뒤, 원래 `restore()/load_checkpoint()`를 그대로 사용했다.
모델 update 1,000, BC update 0, replay 6,120개, policy/scene RNG 복원 성공.
새 학습 없음. 로컬 `strict_restore_probe.py`, `strict-restore.json`, `strict-restore-final.log`.

새 패키지에서 과거 config의 초기화 factory를 그대로 복원하려는 시도는
`actor mean-basis implementation hash mismatch`로 거절되는 것을 확인했다.
`new-code-strict-rejection.json` 참조. 이는 검증 유지의 증거이며 새 패키지로 이관 완료를
뜻하지 않는다. 과거 실행/재개는 검증된 원본 소스 경로를 사용해야 한다.

### 같은 모델의 수치 동등성

기존 pre-PPO 설정과 같은 모델을 사용하는 **로컬 검증 harness**에서 Git 기준 소스와
새 패키지를 비교했다. 이 harness는 가중치를 고정해 수학 구현을 비교하는 용도이며
production strict loader를 수정하지 않았고 checkpoint migration으로 간주하지 않는다.
원본 hash 검증을 통한 전체 상태 복원은 위 검사에서 별도로 수행했다.

- config: `configs/experiments/sac_five_behavior_preppo_candidate_20261202.json`.
- manifest: `outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json`,
  SHA `cfdba3331040bd844fbdd4db3400daa36888f45918e13389128d27cc33029639`.
- 각 행동의 train 첫 조건, 5행동 × 6틱 = 코드별 **30틱**. 임시 PPO 공급기.
- 모델 seed 0의 평균 출력 및 별도 확률 정책 seed 0/42 비교.
- SAC raw action·waypoint·Seven-Fan 선택/검사·PD 실제 제어·PD 메모리·Waymax 자차 상태·
  피드백/거절/flags/fallback 기록이 **정확히 동일**했다.
- 제외: 랜덤 episode UUID 문자열, 실제 처리 시간 `residual_projection_seconds`/`check_s`.
- 모델 상태는 실행 전후 동일. 팀원 PPO 통합·전체 장면 평가·주행 성능 입증은 아니다.

로컬 `parity_old.py`, `parity_new.py`, `parity-old/report.json`, `parity-new/report.json`,
`parity-summary.json`, 원시 비교 `parity-differences.json`을 보존했다.
보조 harness의 초기 문법 및 bridge hash 경로 오류는 수정 후 다시 실행했다.
해당 초기 로그도 남겼으며 모델/알고리즘 원인의 실패와 구분한다.
원래 인계 CLI 자체도 소스 복원 경로에서 30틱 통과(`original-handoff/report.json`).

206개 이동 소스의 AST를 import·docstring·리소스 경로 치환을 정규화해 비교했다.
202개는 같았고 나머지 4개는 source 지문 열거/trace 지문/오류 경로 문자열 변경이었다.
수식 변경 없음. 로컬 `ast-differences.json` 및 staged diff로 검토했다.

### ITS PPO

`outputs/checkpoints/full_seed0_step000017.pkl`을 변경 전·후 loader에서 복원했다.
모델·가치망·optimizer·난수 상태 56개 leaf의 dtype/shape/bytes 지문이 같았다.
환경 step 35,812, PPO update 17, seed 0, 기존 `merge_decision` schema 유지.
pickle SHA `eab142f3e75e58e5617f1360529ebf0983e727616d7aa0c7fbbab8c5b5961e2a` 불변.
로컬 `its_restore_probe.py`, `its-old.json`, `its-new.json` 참조.

## 웹, 남은 적용 단계와 한계

새 backend로 실제 integration_candidate1000 보고서를 읽어 모델 update 1,000 및
평가 기록 2개를 확인했다. 과거 source와 현재 소스는 `MISMATCH`로 표시했다.
`dashboard-readcheck.json` 참조. 기존 결과·영상 경로를 유지하며 해당 기록을 새 성능 평가로
재분류하지 않았다. 현재 실행 중인 서버는 이전 Python 모듈을 유지하므로 사용자가
기존 웹 터미널에서 종료 후 아래 명령으로 재시작해야 새 backend가 적용된다.

```bash
python scripts/web/serve_sac_dashboard.py
```

새 서버 시작, 브라우저 전체 화면 검증, GPU 실행, slow 전체 데이터 검증, 독립 test,
팀원 PPO 통합, 전체 43조건 성능 재평가는 **미실행**이다.
웹 검증 범위는 Python backend·실제 보고서 읽기·Node 48개이며 화면 실측을 대신하지 않는다.

Phase 2는 사용자 다음 지시 후 같은 브랜치에서 PD/차량/안전성, 학습/추론/평가 책임,
역방향 의존·중복을 정리한다. Phase 3에서 실험 관리·정리 후보를 다시 검토한다.
원본 없는 pyc·version reference·outputs 보관본을 삭제 가능으로 확정하지 않았다.

## 대표 커밋 메시지

```text
refactor(structure): 프로젝트 패키지화 및 디렉터리 구조 재구성

[Phase 1 - Structural Refactoring]

변경 목적:
- 기능별 코드 탐색과 기존 ITS/현재 Capstone 실행 경로 구분

주요 변경:
- 소스 206개를 src/autonav로, 주요 CLI 20개를 기능별 폴더로 이동
- editable 설치, 이전 import/CLI 호환 계층, 원본 소스 복원 도구 추가
- 웹 명령과 프로세스 경로, README와 인계 문서 동기화

호환성과 검증:
- 알고리즘·config·데이터·모델 원본과 기존 해시 검증 기준 유지
- 원본 소스에서 SAC 모델/replay/RNG 엄격 복원 및 ITS PPO pickle 복원 확인
- 동일 가중치 5행동 30틱의 정책·경로·제어·차량 상태 일치
- 전체 pytest 1877통과/기존 x64 실패1/slow3제외, 최종 선택검사116통과
- 패키징9통과, 웹48통과, 설치·wheel 빌드 및 보존 해시 확인

남은 작업:
- 새 코드로 과거 SAC checkpoint 이관은 미구현, 원본 소스 실행 필요
- 팀원 PPO 통합·새 학습·성능 재평가·웹 서버 재시작은 미실행
- Phase 2 내부 책임 분리와 Phase 3 정리는 사용자 다음 지시 후 진행
```
