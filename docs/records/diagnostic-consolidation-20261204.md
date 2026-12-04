# 정식 구현 통합 3단계 — 반복 진단 공통화

2026-12-04 KST. 2단계 설명과 함께 3단계 진행을 승인받아 수행했다.
시작 브랜치 `refactor/yuntae_261203`, HEAD `e3f863b087a185d8a607a62294dd3653f5faef00`,
기존 미커밋 489항목. 새 강화학습·실제 모델 주행 평가·서버 실행은 하지 않았다.

## 변경과 이유

`successor`, `provider_protected`, `early_moving`, `refresh_context`의
`branch_q` 4개와 `soft_returns` 4개는 각각 실험 출처 검사 이름을 제외하면
AST가 동일했다. 같은 계산을 수정할 때 4개씩 고쳐야 하는 중복을 제거했다.

- `src/autonav/evaluation/sac/policy_diagnostics.py`: 두 종류 진단의 정식 실행 계산.
  복원·추론·상태 재생 대조·출력·실패 처리 순서를 유지한다.
- `src/autonav/evaluation/sac/diagnostics.py`: 기존 사례 선정에 환경 복사, 관측 해시,
  분기 이력 복원, 할인 보상 계산 4개 함수를 본문 AST 동일하게 옮겼다.
- 기존 8개 명령은 CLI 설명·환경 기본값과 실험별 출처 검사를 선택하는 진입점으로
  줄였다. `diagnose_sac_q_values`와 `sac_branch_reconstruction`의 기존 함수 import는
  공용 함수를 재노출해 유지한다. 공용 구현에서 `scripts`로 향하는 import는 없다.
- 기존 보고서 필드를 유지하고 실제 공용 소스 해시 2개를 추가한다. 실행기·선택한
  출처 검사·원본 자료 해시를 서로 바꿔 쓰지 않는다. 모델·소스 검사를 완화하지 않는다.

실험별 audit/replay 검증, 다른 refresh/terminal/stratified/rejection 계산,
학습·수집 옵션은 통합하지 않았다. 공유 함수 변경으로 전체 SAC runtime 해시는 바뀐다.
과거 모델은 당시 소스로 복원하며 새 구조의 모델 이관이나 성능 합격을 의미하지 않는다.
현재 후보 `preppo-20261202`의 가중치·설정·데이터·연구 결과를 보존했다.

기능별 수정 위치와 보고서 출처는 [구조 안내](../architecture/policy-diagnostics.md)에 있다.

## 기존 미커밋 작업과 커밋 범위

앞선 폴더 이동은 여전히 미커밋이다. 현재 파일은 `scripts/diagnostics/`에 있지만
기존 HEAD의 추적 위치는 `scripts/`다. 10개 대상의 기존 변경이 import 경로 이동뿐임을
AST로 확인하고, 이번 공통화만 기존 추적 위치에 부분 staging했다. 작업 트리의 이동은
그대로 보존한다. 이 단계에서 이전 489항목을 한꺼번에 커밋하지 않는다.

새 회귀 테스트는 두 위치 중 현재 트리에 있는 진입점을 검사한다. 커밋에 담길 소스만
별도 `git checkout-index`로 꺼내 같은 검사를 통과시켰다. 작업 트리와 커밋은 소스 위치가
다르므로 동일 파일 목록이라고 설명하지 않는다. 실제 정식 계산은 양쪽 모두 같은
`src/autonav/evaluation/sac/`에 있다. Framework 문서의 이번 안내도 별도로 staging한다.

## 검증과 적용 범위

기존 its-merge, CPU, `JAX_ENABLE_X64=true`, `PYTHONDONTWRITEBYTECODE=1`로 실행했다.
원본 1238개 파일 해시와 소스 tar를 로컬에 먼저 확보하고 제품 코드 변경 전에
8개 실행기의 모의 실행 보고서·상세 trace·audit 호출 순서를 저장했다.

| 검사 | 이번 결과 |
| --- | --- |
| 변경 전 신규 모의 회귀 | 16 passed |
| 8개 CLI의 전후 보고서·trace·audit 호출 | 모두 정확 일치; 소스 식별 해시는 별도 검증 |
| 공용 helper 4개 | 본문 AST 정확 일치 |
| 두 진단 실행 본문 | import·주입 인자·출처 필드만 정규화한 AST 정확 일치 |
| 초기 관련 검사 | 61 passed, 6.97초 |
| 최종 SAC 관련 + 이동·공통 경계·패키징 회귀 | 609 passed, 111.25초 |
| 커밋에 담길 소스만 별도 검사 | 64 passed, 6.64초 |
| 작업 폴더 밖에서 8개 실제 CLI `--help` | 모두 성공 |
| 웹 단위 검사 | 48 passed |
| catalog 원본 파일 무결성 | 40 MATCH, local_missing 0 |

모의 환경은 두 provider의 고정 전이, 가짜 정책·가중치 복원과 CPU 연산으로
분기 Q·누적 보상 보고서 전부를 실행한다. 새 학습을 하지 않는다. 출처 검사 거절 시
모델 실행0, 실패 보고서 FAILED 유지, 기존 출력 덮어쓰기 거절, 첫 행동 entropy 제외,
한 tick 계약과 각 실제 소스 해시를 검사한다. 이 모의 결과를 실제 모델 추론이나
GPU 주행 성능으로 세지 않는다.

실제 Waymax 환경의 부모 상태 보존·동일 분기 결과는 기존 `test_sac_q_diagnostic.py`
검사가 담당하며 이번 관련 회귀에 포함했다. 전체 일반 회귀와 PPO 동작 테스트는 이번
재실행하지 않았다. 2단계의 전체1972통과·기존 PPO 행동 통계 실패1·slow3제외는
과거 실행 결과로 유지한다. 이번 좁은 진단 변경의 회귀가 끝났으며 최종6단계에 전체
일반 회귀를 다시 수행한다. 기존 PPO 실패를 해결했다고 보고하지 않는다.

웹 관련 변경은 출처 메타데이터 추가뿐이며 기존 상태/주행 분모/필수 결과/명령은 같다.
웹의 새 표시 기능은 필요하지 않았고 기존 읽기·표시 검사48개를 통과했다.
기존 보고서·영상·실패 결과를 수정하거나 웹 서버를 재시작하지 않았다.

## 실행 명령과 재현 근거

저장소 루트에서 기존 its-merge Python을 사용했다.

```bash
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true WANDB_MODE=offline
python -B -m pytest tests/training/test_sac*.py \
  tests/test_scripts_root_moves.py tests/test_scripts_cleanup.py \
  tests/test_framework_moves.py tests/test_packaging.py \
  -q -p no:cacheprovider \
  --junitxml=outputs/diagnostic_consolidation_20261204/sac-regression.xml
node --test tests/web/*.cjs
python -B -m scripts catalog verify --require-local
git diff --check
git diff --cached --check
```

별도 커밋 소스 검사에는 `PYTHONPATH=src:.`를 지정한 export 디렉터리에서
`test_sac_policy_diagnostics`, `test_sac_early_moving_diagnostics`,
`test_sac_provider_protected_diagnostics`, `test_sac_refresh_context_diagnostics`,
`test_sac_q_diagnostic`, `test_sac_branch_reconstruction`, `test_sac_branch_q`를 실행했다.

로컬 `outputs/diagnostic_consolidation_20261204/`에 `before.json`, `status-before.z`,
`worktree-before.tar.gz`, `original/`, `capture.py`, `behavior-before.json`,
`behavior-final.json`, `equivalence.json`, `core-equivalence.json`, 각 로그/XML을 보존한다.
해시와 범위는 `experiments/diagnostic-consolidation-20261204.json`에도 기록한다.
tar는 코드·설정·문서 보관본이며 ignored 모델/원시 데이터 전체 백업은 아니다.
1단계 Git bundle/당시 소스/모델 보관본을 유지한다.

## 다음 단계

4단계 현재 사용 코드와 과거 실험 전용 코드의 분리는 사용자 승인 후 진행한다.
이번에 실험별 실행기나 출처 검사를 삭제하지 않았다. 이후 분리할 때 실제 소비자,
복원 가능한 Git·미커밋 소스 보관본, 설정·모델·결과 연결을 먼저 확인한다.
