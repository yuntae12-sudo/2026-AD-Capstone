# 기존 변경 커밋과 생성물 정리

2026-12-05 KST. 사용자가 기존 변경 15개를 먼저 커밋하고, 이전 삭제 후보를
다시 확인한 뒤 불필요 파일을 삭제하도록 승인했다. 기존 ITS 개발 종료 결정은
유지하되, 이번 삭제 범위는 실행 코드와 무관한 생성물 및 사용하지 않는 임시 환경이다.

## 기존 변경 보존

브랜치 `refactor/yuntae_261203`, 시작 HEAD
`95977eccf6942e09b0c944c3725a6f8bcda79ae9`의 미커밋 15개를 다음과 같이 기록했다.

| 커밋 | 내용 |
| --- | --- |
| `5378e70fe4023404e9d2d650d3c2f13c21916d99` | 이미 삭제된 미사용 설정 3개와 해당 목록 항목 정리 |
| `8c96f096c35a3ea9d4dca7cb52dc7c4b1023abc0` | 기존 행동 비교 진단·웹·테스트·실행 안내와 새 설정의 목록 누락 보완 |
| `504e5a5e0511cee0e2553ae05cc2c15899be6508` | 기존 논문·발표 자료 이동 안내 |

목록 검증에서 새 `configs/experiments/ppo_sac_behavior_diagnostic.json` 누락이
발견됐다. 생성기로 검토용 목록을 만들고 이 항목만 추가했다. 기존 수동 분류와
과거 스냅샷의 `basis_commit`, 모델·결과 해시는 변경하지 않았다.
커밋 전 상태·패치·파일 내용은 로컬 `outputs/file_cleanup_20261205/before-*`에
별도로 보존했다. 원격 푸시와 main 변경은 하지 않았다.

## 재확인과 삭제 범위

기존 로컬 분류표 `outputs/file_cleanup_review_20261204/`는 삭제 전 이력으로 유지한다.
이번 실제 삭제 목록은 `outputs/file_cleanup_20261205/deletion-manifest.json`이다.

| 대상 | 삭제한 파일·링크 | 근거 |
| --- | ---: | --- |
| `build/lib/` | 489 | 패키징 복사본. 실제 설치·import 경로는 `src/`와 `scripts/` |
| 개발 경로의 `__pycache__` | 174 | `src/`, `scripts/`, `tests/`의 재생성 가능한 바이트코드 |
| `.pytest_cache/` | 5 | 재생성 가능한 테스트 캐시 |
| `paper/`의 `:Zone.Identifier` | 9 | 다운로드 부가정보. 각 원본 자료의 존재 확인 후 부가 파일만 삭제 |
| `outputs/compatibility_cleanup_20261204/venv/` | 1,894 | 지난 패키징 검증 전용 임시 환경. 실제 사용 환경 및 결과·복원 소스와 분리 |
| 합계 | **2,571** | 모두 Git 비추적 생성물. 기존 설정 3개 삭제와 별도 집계 |

빈 디렉터리 329개도 제거했다. 임시 환경의 `pyvenv.cfg`, editable 설치 대상
`outputs/compatibility_cleanup_20261204/commit-tree`, 기존 검증 기록을 대조했다.
접근 가능한 프로세스의 명령·환경·cwd·실행 파일·열린 파일·메모리 매핑에서
삭제 대상 환경 및 build 사용 흔적이 없음을 확인했다. 디렉터리 심볼릭 링크를
따라가지 않았으며, 실제 `its-merge` 환경과 `src/autonav_capstone.egg-info/`는 보존했다.

삭제 직전 각 파일의 내용 해시/링크 대상을 재확인했다. 압축본의 전체 2,571항목도
읽어 원본과 일치함을 확인한 후 삭제했다. 로컬 복원본:

- `outputs/file_cleanup_20261205/deleted-files.tar.gz` (7,323,043 bytes)
- SHA-256: `5ede72d469192f07d1cd93546b6680ae1e3c2d728afb9e2df59149bf60955fc3`
- 상세 검증: 같은 폴더 `archive-verification.json`, `process-check.json`,
  `deletion-result.json`, `post-cleanup-verification.json`.

복원이 필요하면 현재 파일을 덮어쓰지 않도록 먼저 별도 위치에서 내용을 확인한다.

```bash
mkdir -p outputs/file_cleanup_restore_review
tar -xzf outputs/file_cleanup_20261205/deleted-files.tar.gz \
  -C outputs/file_cleanup_restore_review
```

임시 환경은 당시 검증 소스를 보존한 상태에서 아래 방법으로 재생성할 수도 있다.
이번 작업에서 환경 재생성·패키지 설치는 실행하지 않았다.

```bash
# 기존 its-merge 환경에서 필요할 때만 실행
python -m venv --system-site-packages outputs/compatibility_cleanup_20261204/venv
outputs/compatibility_cleanup_20261204/venv/bin/python -m pip install \
  --no-deps --no-build-isolation -e outputs/compatibility_cleanup_20261204/commit-tree
```

## 실제 검증

기존 `its-merge` Python, `PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
JAX_ENABLE_X64=true WANDB_MODE=offline` 환경에서 실행했다.

```bash
python -m pytest -q -p no:cacheprovider \
  tests/five_behavior/test_frozen_policy_integration.py \
  tests/training/test_ppo_sac_dashboard.py \
  tests/scripts/test_project_catalog.py tests/test_scripts_cleanup.py
node --test tests/web/*.cjs

# 생성물 삭제 후 패키징·CLI·실험 목록 확인
python -m pytest -q -p no:cacheprovider tests/test_packaging.py \
  tests/test_scripts_cleanup.py tests/scripts/test_project_catalog.py
git diff --check
```

- 최초 Python: **31 통과 / 1 실패**, 새 설정의 목록 누락. 보완 후 **32 통과**.
- 웹: **51 통과**. 사용 가능한 로컬 VS Code Server의 Node로 실행했다.
- 삭제 후 패키징·CLI·목록: **27 통과**. 앞 검사와 중복되므로 독립 검사 수로 합산하지 않는다.
- `src/`, `scripts/`, `tests/`의 Python **719개**가 삭제 전후 동일하다.
  이전 전체 정적 분석 720개에는 `experiments/update_inventory.py`도 포함됐으므로 분모가 다르다.
- 진행 중 평가가 기록한 소스 **270개**, 입력·모델 **11개**의 해시가 현재 파일과 일치한다.
- `paper/README.md`의 제작 묶음 및 문서 경로 존재와 `git diff --check` 확인.
- 전체 pytest, GPU, 새 학습, 새 실제 주행, HTTP/브라우저, 서버 재시작은 미실행.
  이번 삭제는 실행 소스를 변경하지 않았으며 해당 범위의 확인과 해시 대조를 수행했다.

## 진행 중 평가와 남은 구조 작업

사용자가 실행한 `outputs/ppo_sac_behavior_diagnostic_run/report.json`은
2026-12-05 **01:05:08 KST** 관찰 시 `RUNNING`, PID `241830`, 9회 중 5회 처리,
총 452tick, 진행 case `738b-avoid`였다. 개발 validation의 고유 4조건을 반복하는
실행이며, 이 중간 관찰을 성능 합격이나 최종 결과로 취급하지 않는다.
프로세스·웹 서버를 종료/재시작하지 않았고 결과 파일도 수정하지 않았다.

실행 당시 기준은 `95977ec` 위 미커밋 소스이고, 이번 커밋 이후 HEAD와 다르다.
같은 내용의 커밋을 만들었다고 과거 report의 코드 기준을 다시 쓰지 않는다.
평가 종료 시 자동 검사는 `input_sha256`에 있는 입력·모델에 적용된다.
`source_sha256`는 기록이며, 이번 소스 동일성은 별도로 확인했다.

이 정리는 전체 구조 리팩토링 완료가 아니다. 기존 분류표의 개발 후보 517개는
일괄 삭제하지 않았다. 다음 작업은 평가 종료를 확인하고 다음 연결을 함께 정리하는 것이다.

1. 기존 ITS 4행동 PPO/Frenet/MPC 47파일과 전용 실행기·설정·테스트를 퇴역 처리한다.
   현재 새 5행동 PPO `decision/ppo/{networks,policy}.py`는 유지한다.
   `training/sac/teacher.py`가 옛 ITS/Frenet을 import하고 `pyproject.toml`에도 패키지가
   등록돼 있어, 폴더만 지우면 남은 경로가 깨진다. 공용 MERGE 데이터 기능은 유지한다.
2. 과거 reference 계보 39파일과 소비자·설정·회귀 검증을 정리하고, 정식 구현에
   필요한 이전 기능과 검증을 남긴다. 버전 번호나 파일 수만으로 제거하지 않는다.
3. 호환 전달 파일·반복 진단과 실행 메뉴·문서·AGENTS 규약을 실제 지원 범위에 맞춘다.
   당시 소스 복원과 현재 모델 이관은 구분하며, 모델·데이터·연구 결과는 보존한다.

관련 노션 기존 페이지에 이번 결과와 다음 작업을 동기화한다.
실험 자체의 최종 결과 분석은 별도 작업이다.
