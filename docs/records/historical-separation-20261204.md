# 정식 구현 통합 4단계 — 현재 개발과 과거 소스 분리

2026-12-04 KST. 사용자가 3단계 설명과 4단계 진행을 승인했다.
시작 브랜치 `refactor/yuntae_261203`, HEAD `b1c4421fae1fe14c24482cd5f470573b01a289e4`,
기존 미커밋489항목. 이번 범위는 확인된 과거 실행기 제거와 현재/전체/과거 조회·복원 구분이다.
모든 과거 코드·호환 연결을 제거한 상태는 아니며 5단계 검토 대상을 아래에 구분한다.

## 변경과 이유

11월 SAC 안정성·짧은 업데이트·고정 정책 Q/실제 수익 및 재수집 비교 전용 실행기
22개를 현재 `scripts/diagnostics/`에서 제거했다. 현재 Python 소비자와 동적 이름 조합,
명령 목록을 확인하고, 기존 실행 기록·결과·Git 소스·미커밋 보관본을 연결한 범위다.
현재 기본 명령, 3단계 공용 진단과 출처 검사8진입점, 모델·설정·연구 결과는 유지했다.

| 사용자 명령 | 역할 |
| --- | --- |
| `python -m scripts catalog inventory` | 현재 인계 설정의 참조 관계3개 + 공통 명령14개 |
| `python -m scripts catalog inventory --all` | 공통·비교·과거 재현을 포함한 전체 설정/지원 도구 |
| `python -m scripts catalog history` | 제거한 실행기·복원 커밋·각 소스 해시·기록·로컬 결과 |
| `python -m scripts catalog verify-history --require-local` | Git 원본22개 + 로컬 작업 소스 tar의 바이트 검사 |
| `python -m scripts catalog restore sac-diagnostics-202611 --output <새폴더>` | Git 커밋의 개발 소스만 복원 |
| 위 restore에 `--snapshot` 추가 | 로컬 보관본에서 정리 직전 미커밋 포함 작업 소스 복원 |

현재 작업 트리 기준 scripts304→282, 진단 실행기109→87이다. 설정226개는 유지했다.
기본 목록에서 보이지 않는 설정을 삭제하거나 사용 금지로 바꾸지 않았다.
원본 catalog의 모델·결과 해시는 갱신하지 않았고 파일 목록에서만 제거22개를 반영했다.

`experiments/historical.json`이 복원 연결 목록이다. 코드 복사 archive 폴더를 새로
만들지 않았다. 정확한 파일 목록·기능별 위치는
[현재/과거 구조 안내](../architecture/current-and-historical.md)를 따른다.

## 삭제 전 복원 근거와 실제 확인

로컬 `outputs/historical_separation_20261204/`에 다음을 먼저 확보했다.

- `before.json`: 시작 HEAD와 실존1243파일 SHA256.
- `worktree-before.tar.gz`: 정리 직전 소스·설정·문서 보관본. ignored 모델·원시 데이터
  전체 백업이 아니다. 기존1단계의 모델/소스 보관본과 실제 연구 결과는 보존한다.
- `history.bundle`: 시작 HEAD의 Git 이력. `git bundle verify` 통과.
- Git 커밋의 원래 `scripts/<이름>.py` 22개와 현재 `scripts/diagnostics/<이름>.py`
  22개의 해시를 각각 기록했다. 서로 같은 바이트나 같은 runtime이라고 표시하지 않는다.

삭제 전에 실제 복원 명령으로 `restored-git/`에 커밋 소스1186파일,
`restored-worktree/`에 작업 소스1243파일을 꺼냈다. 후자는1243개 전부의 해시를
시작 파일 목록과 대조했고, 전자는 대상22개의 Git 해시를 대조했다. 각 복원본의
22개 CLI에 `--help`를 실행해 총44개 성공을 확인했다. 실험은 실행하지 않았다.

보관본 비교 초기에 기존 변경을 import 경로 이동만으로 설명하려던 AST 검사는
공통 runtime 연결·파일 경로 처리 차이 때문에 실패했다. Git과 미커밋 소스를 각각
별도 상태로 기록해 정확 복원하는 방식으로 확인했다. manifest 생성 전의 최초
verify/restore 조회는 manifest 부재로 실패했으며 출력 복원 폴더를 만들지 않았다.
최종 두 복원과 해시 대조가 모두 통과한 뒤에만 22개 파일을 제거했다.

복원기는 기존 목적지 덮어쓰기, archive 경로 이탈·symlink·특수 파일·중복 경로,
누락/다른 소스 해시를 거절한다. 원본 프로젝트나 모델을 수정하지 않고, 패키지 설치나
프로세스를 실행하지 않는다. `SOURCE_RESTORED`는 소스 복원이지 모델 호환성·성능 검증이 아니다.
현재 개발 소스의 복원 커밋을 과거 실험 당시 커밋으로 취급하지 않는다.

## 검증 결과와 범위

기존 its-merge 환경, CPU, `JAX_ENABLE_X64=true`, 새 강화학습0.

| 검사 | 결과 |
| --- | --- |
| 현재5행동 각6틱, 총30틱 출력 | 기존1단계 기준과 EXACT_MATCH, SHA256 `784c4e5475eb742965086f74cb56ebc267d14ca95fc360071f7b8115d99cf604` |
| scripts/SAC/경로/패키징 회귀 | 681 passed, 107.14초 |
| 별도 export한 실제 커밋 소스의 catalog/복원 검사 | 21 passed, 1.16초 |
| 웹 단위 검사 | 49 passed |
| 실제 새 current.json → 화면 설명 함수 | 제거22개 및 결과 보존 안내 일치 |
| 기존 catalog 모델·설정·결과 | 40 MATCH, local_missing0 |
| 역사 소스 | Git22 + 로컬 tar1 MATCH |
| 기존 체크포인트 당시 소스 복원 준비 | prepare-only 통과, `ORIGINAL_SOURCE_NOT_MIGRATED` |
| 실제 복원본 도움말 | Git22 + 작업 소스22 성공 |

이번 제거로 기존 테스트를 삭제하거나 기대값을 완화하지 않았다. 새 검사는 소스 복원,
손상·경로·덮어쓰기 방지, 현재 설정 참조 관계와 과거 목록 구분을 다룬다.
전체 일반 회귀는 이번 재실행하지 않았다. 2단계의 전체1972통과·기존 PPO 행동 통계
실패1·slow3제외는 과거 결과이고 미해결 상태다. 전체 일반 회귀는 최종6단계에서 수행한다.
실제 팀 PPO 연결·새 모델 이관·독립 test 주행 성능 평가는 수행하지 않았다.

```bash
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true WANDB_MODE=offline
python -B -m tests.reference_baseline \
  --output outputs/historical_separation_20261204/behavior-after.json \
  --compare outputs/canonical_refactor_baseline_20261204/behavior-before.json
python -B -m pytest tests/scripts tests/test_scripts_root_moves.py \
  tests/test_scripts_cleanup.py tests/test_framework_moves.py tests/test_packaging.py \
  tests/training/test_sac*.py -q -p no:cacheprovider \
  --junitxml=outputs/historical_separation_20261204/regression.xml
node --test tests/web/*.cjs
python -m scripts catalog verify --require-local
python -m scripts catalog verify-history --require-local
python -B scripts/compat/legacy_runtime.py \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000 \
  --source-files outputs/sac_integration_trials_20261201/source-after --prepare-only
git diff --check
git diff --cached --check
```

별도 커밋 검사는 `git checkout-index` export에서 `PYTHONPATH=src:.`로
`tests/scripts/test_project_catalog.py`와 `test_source_history.py`를 실행했다.
로컬 근거는 `outputs/historical_separation_20261204/`의 복원 JSON, 해시 목록,
소비자 목록, 도움말 결과, behavior/pytest/웹 로그/XML이다.

## 기존 미커밋 변경과 웹 적용

22개는 이미 이전 미커밋 작업에서 루트→diagnostics로 옮겨졌던 파일이다. 이번 단계는
실제 diagnostics 파일을 제거하고 Git의 원래 루트 파일 삭제를 확정한다. 관련44개
상태 항목을 처리하며 나머지 이전 변경을 일괄 커밋하지 않는다. inventory·README·Framework
문서는 이번 삭제·안내만 부분 staging한다. 따라서 커밋 소스와 작업 트리의 기존
설정 수·실행기 위치가 다를 수 있으며 두 상태를 각각 검증했다.

웹에는 과거 실행기22개 분리, 결과 보존 및 현재/과거 조회 명령을 표시하도록 했다.
`python -m scripts web-status`로 새 개발 상태 JSON을 갱신했고 기존 상태 파일은 로컬
`web-status-before.json`에 보존했다. 실행 중인 서버의 `/api/project`는 카탈로그 정보가
없는 이전 응답이므로 새 backend 반영은 미완료다. 서버를 자동 재시작하지 않았다.
사용자가 기존 웹 터미널에서 서버를 종료한 뒤 다음 명령으로 적용한다.

```bash
python -m scripts web
```

## 다음 단계에 남긴 범위

과거 reference 계보39파일은 registry의 비교 옵션 및 회귀 테스트가 아직 소비한다.
현재 인계 실행에서는 사용하지 않지만 미사용 파일로 간주해 삭제하지 않았다.
3단계 진단8진입점과 audit도 유지한다. 지원 비교 설정, 루트 호환 및 pickle/import
연결의 종료는5단계에서 소비자·복원 근거를 대조해 검토한다. 이번22개 정리만으로
모든 과거 코드·호환 정리가 끝났다고 보고하지 않는다. **5단계는 사용자 승인 대기다.**
