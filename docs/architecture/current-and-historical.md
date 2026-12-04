# 현재 개발 코드와 과거 실험 소스

현재 개발 기준은 `preppo-20261202` SAC 인계 후보다. 성능 합격 모델이나 새로운
학습 기본값을 뜻하지 않는다. PPO/SAC/PD·보상·관측·안전 기준은 그대로 유지한다.

## 현재 무엇을 사용하나

```bash
python -m scripts catalog inventory
python -m scripts catalog show preppo-20261202
```

기본 inventory는 현재 인계 설정과 그 설정이 참조하는 3개 설정, 공통 명령14개를
보여준다. 공통 PPO·데이터·웹 명령도 포함되므로 14개 모두 SAC 인계 실행이라는
뜻은 아니다. 전체 설정과 지원 도구는 `catalog inventory --all`로 확인한다.

| 위치 | 현재 역할과 이번 처리 |
| --- | --- |
| `src/autonav/planning/references/` | 현재 경로 생성은 `command_reference.py`, `longitudinal.py`, `lateral.py`, `stop.py`를 수정 |
| `src/autonav/evaluation/sac/` | 공용 평가·진단 계산. 3단계의 공통 Q/누적 보상 진단 유지 |
| `scripts/` | 현재 실행·지원 비교 도구. 사용되지 않는 과거 전용 진단 실행기22개 제거 |
| `configs/` | 현재 설정·독립 비교·과거 재현 설정의 원본 유지. 목록의 기본 보기를 현재 설정으로 제한 |
| `experiments/` | 현재 catalog, 전체 inventory, 과거 소스의 커밋·경로·해시·기록 연결인 `historical.json` |
| `outputs/` | 모델·실험 결과·당시 소스·정리 직전 로컬 보관본 유지. 개발 소스 복원본과 모델 당시 소스 구분 |
| `tests/` | 기존 기능 검증 유지. 이번 과거 실행기 제거 때문에 테스트를 삭제하거나 기준을 완화하지 않음 |
| `docs/`, `web/` | 현재/과거 조회·복원 안내와 기존 실험 결과를 구분해서 표시 |

## 현재 개발 폴더에서 제거한 범위

11월 수치 안정성·짧은 업데이트 비교, 고정 정책의 Q/실제 수익 진단,
refresh/rejection/stratified/terminal의 과거 비교 전용 실행기22개를 제거했다.
개별 파일명·복원 경로·실제 해시는 [historical.json](../../experiments/historical.json)에 있다.
현재 코드·테스트의 직접 소비자가 없고, 기존 실행 기록·결과와 복원 소스를 확보한
실행기만 대상으로 했다. 결과 파일이나 가중치를 지운 작업이 아니다.

새 `archive/` 코드 복사 폴더를 만들지 않는다. 이전 소스는 Git으로 찾고,
Git에 없던 변경이 포함된 정리 직전 소스는 로컬 보관본으로 복원한다.

```bash
python -m scripts catalog history
python -m scripts catalog verify-history sac-diagnostics-202611 --require-local

# 별도의 새 폴더로 커밋 당시 소스만 복원한다. 실행·설치하지 않는다.
python -m scripts catalog restore sac-diagnostics-202611 --output outputs/recovered-git

# 이 PC의 보관본으로 미커밋 변경까지 포함한 정리 직전 작업 소스를 복원한다.
python -m scripts catalog restore sac-diagnostics-202611 --snapshot --output outputs/recovered-worktree
```

출력 폴더가 이미 있으면 거절한다. 원본 모델·데이터·환경 설치·프로세스 실행은
포함하지 않는다. `SOURCE_RESTORED`는 바이트 복원을 의미한다.
Git 복원과 로컬 복원은 서로 다른 경로·소스 상태이므로 같은 소스라고 취급하지 않는다.
현재 개발 소스의 복원 커밋이 과거 모델의 실행 당시 커밋이라는 뜻도 아니다.
과거 모델 실행은 해당 실험의 동결 소스와 `python -m scripts legacy --help`를 따른다.

## 남겨 둔 코드의 이유

- 과거 경로 생성 계보39파일은 registry의 명시적 비교 옵션 및 회귀 테스트에서
  여전히 참조한다. 현재 인계 실행은 이 계보를 사용하지 않지만, 이번22개처럼
  소비자가 없는 코드로 분류할 수 없다. 5단계에서 호환·비교 소비자와 함께 검토한다.
  과거 계보 삭제를 완료했다고 보고하지 않는다.
- 3단계의 얇은 진단 실행기8개와 실험별 audit는 공용 계산의 출처 검사·회귀 검증에
  사용하므로 유지한다. 출처 조건이 다른 실행기를 이름만 비슷하다고 합치지 않는다.
- 현재 후보와 다른 설정이라도 기존 모델 재현이나 지원 비교에서 사용할 수 있다.
  `--all`로 숨겨진 목록을 확인할 수 있으며 이번 단계에서 설정을 추가 삭제하지 않았다.
- 루트 호환 파일·pickle/import 연결은 5단계의 별도 종료 검토 대상이다.

[4단계 실행·검증 기록](../records/historical-separation-20261204.md)을 함께 확인한다.
