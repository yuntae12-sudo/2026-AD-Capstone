# 실험과 실행을 찾는 입구

이 폴더는 기존 설정·모델·결과의 **연결 목록**이다. 원본은 기존 경로에 보존한다.
현재 인계 후보와 과거 학습·미채택 비교를 구분하며, 목록 등록은 기본 설정 채택이나
주행 합격·새 학습 승인을 뜻하지 않는다. 과거 학습 재개는 원본 소스에서 실행한다.
현재 추론 이관이 검증된 모델은 별도 이관 profile과 정식 추론 로더를 사용한다.

## 먼저 사용할 명령

기존 환경에서 저장소를 editable 설치한 뒤 실행한다.

```bash
python -m scripts                       # 명령 목록만 표시
python -m scripts catalog list          # 주요 기록 6개
python -m scripts catalog show ppo-sac-integration-20261204
python -m scripts catalog show preppo-20261202
python -m scripts catalog verify        # 있는 파일의 hash 검사, 로컬 누락은 별도 표시
python -m scripts catalog verify --require-local  # 모델·결과 누락도 실패
python -m scripts catalog inventory     # 현재 인계 설정·공통 명령
python -m scripts catalog inventory --all  # 전체 설정·지원 도구
python -m scripts catalog history       # 과거 전용 소스와 복원 근거
```

catalog 명령들은 모델을 로드하거나 학습·평가·서버를 시작하지 않는다.
`verify`의 대상은 주요 기록6개가 연결한 파일이며, 모든 과거 outputs를 검사하는 명령은 아니다.
`verify`의 `FILES_VERIFIED`는 바이트 검사만 뜻한다. 로컬 파일이 없는 clone에서는
`LOCAL_MISSING` 개수도 확인한다. 해시가 달라지면 파일을 자동 복구하거나 목록의 hash를
다시 쓰지 않는다. 실행 호환성은 해당 strict loader의 별도 검사다.


## 현재 개발과 과거 소스 구분

`catalog inventory`는 현재 인계/결합 추론 설정5개와 공통 명령12개를 먼저 보여준다.
전체 설정·지원 도구는 `catalog inventory --all`, 현재 폴더에서 제거한 과거 전용
퇴역한 실행기·구현·설정의 기록과 복원 근거는 `catalog history`로 확인한다.

```bash
python -m scripts catalog verify-history sac-diagnostics-202611 --require-local
python -m scripts catalog restore sac-diagnostics-202611 --output outputs/recovered-git
python -m scripts catalog restore sac-diagnostics-202611 --snapshot --output outputs/recovered-worktree
```

restore는 별도 새 폴더에 소스만 복원하며 실험을 실행하지 않는다. Git 버전과 로컬
미커밋 보관본은 다른 소스 상태다. 모델 당시 소스·가중치·데이터·환경은 별도로 확보한다.
현재 모델 호환성이나 성능 합격을 의미하지 않는다. 원본 결과는 보존한다.
[현재/과거 코드 안내](../docs/architecture/current-and-historical.md)를 따른다.

## 주요 연결

| ID | 의미 | 연결 |
| --- | --- | --- |
| `ppo-sac-integration-20261204` | 실제 PPO+SAC 고정 모델 추론 통합, 주행 미평가 | PPO 원본→정식 정책·SAC 명시적 추론 이관→개발 평가 준비 |
| `preppo-20261202` | 현재 PPO 인계 후보, 성능 미합격 | 고정 모델 → 인계용 설정/manifest → 43조건 개발평가/실패 기록 |
| `integration1000-20261201` | 위 모델의 학습 당시 기록 | 학습용 설정 → 초기 모델 → learner/replay/manifest → report/plan |
| `mapped1000-bootstrap` | 기존 loader가 확인하는 초기 Actor | mapped1000 모델·설정·결과와 그 초기 Actor/report |
| `preppo-comparisons-not-adopted` | 별도 비교, 기본 미채택 | 비교 집계 → 실패 기록 → 보관 소스 4개와 실제 SHA |
| `its-legacy` | 개발 종료한 ITS 4행동 PPO/Frenet/MPC | 당시 소스·설정은 `its-retirement-20261205`로 복원. 원본 pickle 보존. 학습 당시 소스 일치나 현재 실행 호환은 미검증 |

[전체 연결과 해시](catalog.json), [전체 설정·지원 스크립트 목록](inventory.json).
40개 artifact 항목에는 여러 기록에서 공유하는 파일도 포함된다. 40개 독립 파일/실험을
뜻하지 않는다. 이 5개 기록은 주요 인계·재현 경로이며 모든 과거 실험의 전수 등록은 아니다.

현재 인계 설정은 `sac_five_behavior_preppo_candidate_20261202.json`, 학습 당시 설정은
`sac_five_behavior_integration_candidate1000_20261201.json`이다. selector가 다르므로
합치거나 같은 실행으로 표시하지 않는다. config의 과거 `known_limitations`에는 전체 평가가
pending이라고 남아 있지만, 이후 `outputs/sac_preppo_20261202/summary.json`에서 43조건 평가가
완료됐다. config는 동결 입력이므로 수정하지 않고 이 시점 차이를 기록한다.

## 분류의 의미

- `INDEXED`: 주요 기록과 직접 연결된 설정 10개. 모두 현재 기본값이라는 뜻은 아니다.
- `EXPERIMENT_OPTION_REVIEW_REQUIRED`: 나머지 실험 설정 205개. 현재 후보에 없다는 이유로
  미사용·폐기·삭제 가능이라고 판단하지 않는다. 원본의 status/training_permitted는 선언값일 뿐
  이번 작업의 실행 허가가 아니다.
- `SHARED_OR_LEGACY_CONFIGURATION`: 공통 계약·데이터 등 설정. ITS 전용 YAML은 퇴역 기록으로 복원한다.
- 스크립트는 공통 진입점14 / 호환 진입점0 / 진단 진입점87 / 기타 연구 진입점53 /
  helper58로 구분한다. `__main__` guard와 명시적인 진입점 목록에 기반한 탐색 분류이며,
  각각의 실행 안전성·독립 사용 가능성을 보증하지 않는다. 진단 폴더의 helper도 실제
  실행 guard가 없으면 helper로 분류한다.
- 2026-12-04 루트 정리에서 연구 구현148개를 역할별 폴더로 이동했다. 당시 총304개였고
  루트만221→73개로 줄었다. [151개 검토·이동표](../docs/architecture/scripts-root-moves-20261204.json)의
  참조 목록은 작업 시작 시점의 경로이며 현재 import/명령은 새 위치를 따른다.

ITS는 2026-12-05 사용자 결정에 따라 현재 개발 경로에서 제거했다.
`historical.json`의 `its-retirement-20261205`는 제거한 구현·실행기·설정·전용 테스트의
정확한 Git 경로/해시와 로컬 소스 보관본을 연결한다. 공용 기능과 모델·결과는 유지한다. 2026-12-04 실행기·공용 코드 이동은
[정확한 이동표](../docs/architecture/framework-file-moves-20261204.json)를 따른다.
reference 비교 옵션과 과거 실험 source hash는 보존한다. 루트 호환 명령은 종료했고 정식 하위 경로로 실행한다.

## 목록을 유지하는 방법

1. 기존 실행의 config/model/report는 동결 입력으로 보존한다. 새 실험은 새 경로·새 ID를 쓴다.
2. `catalog.json`에 목적·분모·seed·의존 기록과 실제 존재하는 artifact의 상대경로/SHA를 기록한다.
   원본 결과의 성공·실패를 새로운 평가 결과로 덮어쓰지 않는다.
3. `storage=repository`는 Git에서 받을 파일, `local`은 별도로 확보할 모델/결과다.
   개인 절대경로와 원본 binary를 Git에 추가하지 않는다.
4. 설정·스크립트를 추가했다면 아래 명령으로 목록 후보를 만들고 diff를 검토한다.

```bash
python experiments/update_inventory.py --output outputs/inventory-review.json
diff -u experiments/inventory.json outputs/inventory-review.json
# 검토 후 명시적으로 목록을 갱신한다.
python experiments/update_inventory.py --output experiments/inventory.json
python -m scripts catalog verify
```

생성기는 현재 추적/미추적 비제외 파일에서 목록을 만들며 **catalog의 기존 hash는 갱신하지 않는다.**
검토용 출력의 부모 폴더는 먼저 준비한다. 목록은 그 기준 시점의 스냅샷이다.

[공통 실행 명령](../scripts/README.md) · [최종 구조](../docs/architecture/framework.md) ·
[정리/삭제 판단](../docs/records/framework-cleanup-20261203.md)

## 루트 호환 연결 종료

5단계에서 호환 파일70개를 제거해 현재 scripts Python은212개, 루트는3개다.
`catalog history root-compatibility-20261204`는 파일별 정식 구현 위치와 정리 전
Git/로컬 소스를 연결한다. 실제 기능 삭제22개와 호환 파일 제거70개를 구분한다.
예: `python -m scripts catalog restore root-compatibility-20261204 --snapshot --output outputs/recovered-root-compatibility`
는 이 PC의 정리 전 소스를 새 폴더에 복원하며 실행하지 않는다.
