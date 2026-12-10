# 협업과 Git 규칙

이 저장소의 개발은 짧은 작업 브랜치와 Pull Request(PR)로 진행한다.
`main`은 검증된 통합 기준선으로 유지하며, 코드·설정·문서 변경을 PR로 합류한다.

이 문서는 [2026-ASMC 협업 규칙](https://github.com/INHA-AIM/2026-ASMC/blob/ede1247b908e25884af85c8d18a8506763890f52/docs/onboarding/collaboration.md)을
Python·WOMD·Waymax 연구 환경과 개인 저장소 운영에 맞게 적용한 것이다.
알고리즘 규약과 실험 설정은 해당 코드·설정·설계 문서에서 정의한다.

## 1. 작업 단위

- 한 PR에는 독립적으로 검증 가능한 한 목적을 담는다.
- 파일 이동·이름 변경은 동작 변경과 분리한다.
- 브랜치는 수시간에서 2~3일을 목표로 하고, 작업이 길어지면 작은 PR로 나눈다.
- 진행 중인 작업을 공유할 때는 Draft PR을 사용한다.
- 실행한 검증과 남은 한계를 기록한 뒤 Ready로 전환한다.

새 PPO–SAC–PD 개발은 공통 계약, 20초 제어 환경, PD 연결, 학습 연결을 각각
검증 가능한 단위로 나눈다. 현재 PPO·SAC·PD 실행 경로에 영향을 주는 변경은
동일 입력 비교와 해당 경로의 회귀 검증도 포함한다. 2026-12-05 사용자가 개발을 종료한
ITS 4행동 PPO/Frenet/MPC는 Git 복원 대상으로 관리하며 활성 구현으로 되살리지 않는다.
공용 기능의 테스트는 과거 실행기를 제거하더라도 현재 검증에 남긴다.

## 2. 브랜치와 커밋

| 용도 | 이름 예시 |
|---|---|
| 기능 | `feature/yuntae-common-contracts` |
| 수정 | `fix/yuntae-replay-boundary` |
| 문서 | `docs/collaboration-workflow` |
| 구조 개선 | `refactor/scenario-adapter` |

이미 만든 `feat/womd20-control-foundation` 브랜치는 그대로 사용할 수 있다.
새 기능 브랜치는 `feature/<이름>-<작업>` 형식으로 만든다.

커밋은 `feat(scope): 설명`, `fix(scope): 설명`, `test(scope): 설명`,
`refactor(scope): 설명`, `docs: 설명`, `chore(scope): 설명` 형식을 사용한다.
한 커밋에 한 의도를 담고, 커밋 전에 선택한 파일과 diff를 확인한다.

## 3. PR 흐름

아래 명령은 작업 폴더가 깨끗한 상태에서 시작한다. 기존 변경이 있다면 먼저 그 작업의
브랜치에서 정리하고, 다른 작업을 섞지 않는다.

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/yuntae-common-contracts

# 구현하고 변경 범위에 맞는 검증을 실행한 뒤
git status --short
git add <이번-작업-파일>
git diff --cached --check
git diff --cached
git commit -m "feat(contracts): add shared policy interfaces"
git push -u origin HEAD
```

GitHub에서 작업 브랜치를 head, `main`을 base로 PR을 연다.
PR 본문은 [PR 템플릿](../../.github/pull_request_template.md)을 사용한다.

리뷰 중 `main`이 변경되면 아래처럼 동기화하고, 영향을 받는 검증을 다시 실행한다.
이미 원격에 올린 개인 작업 브랜치의 이력을 rebase한 경우에만 `--force-with-lease`를
사용한다. 다른 사람이 함께 사용하는 브랜치는 먼저 작업자를 조율한다.

```bash
git fetch origin
git rebase origin/main
git push --force-with-lease
```

병합 후에는 `main`을 갱신하고 완료한 브랜치를 정리한다.

```bash
git switch main
git pull --ff-only origin main
git branch -d <완료한-브랜치>
```

Squash merge 후 `-d`가 거절되면 PR의 병합 상태와 남은 커밋을 확인한다.
이 규칙은 무조건적인 강제 삭제를 요구하지 않는다.

## 4. 개인 저장소에서의 리뷰

혼자 개발할 때도 PR의 Files changed와 검증 결과를 확인한 뒤 직접 병합한다.
자가 검토는 다른 사람의 승인 리뷰와 구분한다. 승인 리뷰가 필수인 보호 규칙을
설정했다면 해당 조건을 만족할 별도 reviewer가 필요하다.

팀원이 참여하면 관측·행동·경로·좌표·시간 계약 변경은 입력을 만드는 쪽과 소비하는 쪽이
함께 검토한다. 예를 들어 SAC 경로 형식을 바꾸면 SAC 출력과 PD 입력을 함께 확인한다.

이 문서와 PR 템플릿은 운영 규칙이며, GitHub branch protection이나 CI를 자동으로
설정하지 않는다. 실제 실행한 로컬 검증을 PR에 기록한다.

## 5. 검증과 PR 내용

PR에는 다음을 기록한다.

- 해결하는 문제와 변경 후 동작
- 영향받는 모듈과 데이터의 producer/consumer, 호환성
- 실제 실행한 명령과 결과, skip 여부
- 실행하지 못한 검증과 이유
- 되돌리는 방법과 데이터·체크포인트 호환성 영향

공통 확인은 `git diff --check`이며, Python 변경은 관련 pytest를 실행한다.
예를 들어 WOMD 로딩과 물리적 합류 검증을 함께 변경했다면:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python -m pytest -q \
  tests/scenarios/test_womd20.py \
  tests/scenarios/test_physical_merge_validation.py \
  tests/scenarios/test_physical_merge_validation_real_womd.py
```

영향이 넓은 변경은 [실행·검증 가이드](../HANDOFF.md)의 범위를 따른다.
전체 일반 회귀 명령은 `PYTHONPATH=. python -m pytest tests/ -m "not slow"`이다.
전체 데이터에 대한 `slow` 검증은 필요한 작업에서 명시적으로 선택한다.

로컬 데이터가 없어 skip된 테스트를 실제 데이터 검증 통과로 기록하지 않는다.
로그 재생, 제어 입력을 적용한 시뮬레이션, 학습 업데이트, 정책 성능 검증은 각각
실행 여부를 구분한다. CPU 테스트 통과로 GPU 실행이나 전체 데이터 검증을 대신하지 않는다.
문서 변경은 상대 링크와 명령·경로의 유효성을 확인한다.

## 6. 저장소에 넣는 파일

소스, 테스트, 공용 설정과 구현에 필요한 계약·설명서를 관리한다.
새 작업에서는 원시 WOMD, 개인 실험 결과, checkpoint, cache, 비밀값,
개인 PC의 절대경로를 추가하지 않는다. 경로는 인자·환경 변수·저장소 상대경로로 전달한다.
기존 로컬 경로 기본값의 개선은 해당 코드 변경에서 다룬다.

기존에 추적 중인 `data/manifests/`의 동결된 연구 기준 파일은
[데이터 정책](../../.gitignore)과 해당 재현 절차를 따른다.
개인 참고 PDF는 로컬 `.git/info/exclude`의 `/paper/reference/` 규칙으로 제외한다.
이 규칙은 각 clone에만 적용되며 팀원에게 전파되지 않는다.

## 7. 병합 후 문제 대응

`fix/...` 브랜치에서 최소 수정 또는 `git revert`로 복구하고 PR에 원인과 회귀 검증을
기록한다. 공유된 `main` 이력을 force push나 `git reset --hard`로 지워 복구하지 않는다.

## 8. 정식 구현과 실험 이력 관리

2026-12-04 사용자 확정. 정식 구현을 지속적으로 수정하며 발전시키고 이전 소스는
Git으로 관리한다. 기존 Framework의 상위 폴더 구조와 책임을 유지한다.

- 핵심 알고리즘·재사용 기능은 `src/autonav/`, 실행 진입점은 `scripts/`에 둔다.
  실험 조건·하이퍼파라미터는 `configs/`, 실험 이력·재현 연결은 `experiments/`,
  실행 산출물·모델·로그는 `outputs/`에 둔다.
- 기존 기능 개선은 정식 파일을 수정한다. 같은 기능의 개선을 위해 `v1`, `v2`,
  `v3`나 날짜·trial 이름의 Python 복사본 또는 상속 계보를 계속 추가하지 않는다.
  파일은 기능·책임으로 나누며 독립적으로 유지할 알고리즘은 무리하게 합치지 않는다.
  불필요한 추상화·과도한 파일 분리를 피하고 파일 수 감소를 완료 기준으로 삼지 않는다.
- 실험마다 실제 적용 설정·override·seed·코드 기준·모델·데이터 분할·결과 경로를
  기록한다. 구현 비교가 필요하면 Git 작업 브랜치/별도 작업 트리로 비교하며,
  비교 허용을 기본 구현 채택으로 해석하지 않는다.
- 과거 전용 소스를 현재 개발 경로에서 제거하기 전에 복원 가능한 Git 커밋과
  당시 미커밋 소스의 필요한 로컬 보관본·해시를 확보한다. 버전 번호만으로 삭제하지
  않으며, 현재 사용하는 이전 버전의 기능을 정식 구현에 빠짐없이 반영한다.
- 구조 리팩토링은 PPO/SAC/PD 동작, 신경망·보상·행동·관측·안전 기준을 유지한다.
  통합 전후 동일 입력의 출력·판정·상태·실행 결과를 비교하고 차이를 기록한다.
  실패를 숨기려고 기준 데이터나 허용 오차를 바꾸지 않는다.
- 체크포인트·데이터·연구 결과를 보존한다. 체크포인트의 당시 소스 복원과
  새 구조로의 모델 이관은 별도 검증이며 호환성을 맞추려고 원본 해시를 바꾸지 않는다.

이번 후속 리팩토링의 비교 기준은 `preppo-20261202` SAC 인계 후보이며 성능 합격
모델·전역 기본 채택이 아니다. 새 강화학습은 수행하지 않는다. 기존
`refactor/yuntae_261203` 브랜치에서 기준 확보→경로 생성 통합→진단 공통화→현재/과거
분리→호환 정리→전체 회귀 순으로 진행한다. **2026-12-05 사용자 재확정: 이번 전체
구조 정리·검증이 끝나기 전에는 중간 커밋·푸시를 하지 않는다.** 단계별 결과는 계속
보고하되 단계 완료를 커밋 허가로 해석하지 않는다. 전체 완료 후 관련 변경을 한꺼번에
커밋·푸시한다. 이미 존재하는 로컬 커밋을 별도 범위 확인 없이 되돌리거나 합치지 않는다.
커밋 제목·본문은 한국어로 쓰되 2절의 형식을 유지한다. `main`에 직접 푸시·병합하지 않는다. 사용자가 이번에
지정한 예외로 기존 미커밋 변경의 사전 커밋·푸시는 생략하고 로컬 복원본으로 보존한다.

### 정식 실행 경로와 호환 종료 (2026-12-04)

현재 실행은 `python -m scripts` 또는 역할별 하위 CLI를 사용한다. 제거한
`scripts/<파일>.py` wrapper를 다시 만들거나 옛 경로를 새 코드에서 import하지 않는다.
공통 계산은 정식 `planning/references/{longitudinal,lateral,stop}.py`를 참조한다.
과거 구현 비교는 별도 Git 복원 작업 트리 또는 제거 전 고정 출력 fixture로 수행한다. `src.*` 자료형 정체성,
직렬화와 원본 checkpoint 소스 복원은 별도 호환 계약이므로 CLI 정리와 함께 지우지 않는다.

### PPO 전달 통합의 Git 방식 예외 (2026-12-04 사용자 확정)

사용자가 승인한 PPO best021 전달 통합 계획은 순서대로 진행하되 **단계별 중간 커밋·푸시를 하지 않는다**.
전체 구현·검증이 끝나면 이번 통합에 관련된 변경을 한 번의 한국어 커밋·푸시로 반영한다.
전달 브랜치 이력은 보존하고 기존 미커밋 작업은 섞지 않는다. 단계별 검증·결과 기록은
계속 수행하며 새 학습·안전 기준 변경·main 직접 반영은 허용 범위에 포함하지 않는다.

5행동 PPO는 `src/autonav/decision/ppo/{networks,policy}.py`, 결합 평가는
`src/autonav/evaluation/ppo_sac.py`를 발전시킨다. 모델 이름·원본 해시는 `configs/ppo/`,
SAC의 명시적 추론 이관 근거는 `experiments/sac-inference-migration.json`에 둔다.
기존 ITS4행동 PPO는 개발 종료한 복원 대상이며, 원본 학습 재개와 현재 추론 이관은 구분한다. 추론 소스가 바뀌어
hash 검사에 실패하면 해시만 바꿔 통과시키지 않고 원본과의 동일 입력 출력을 다시 검증한다.
실제 PPO 자발적 행동 선택, 강제5행동 계약 검사, 주행 성능을 구분한다.
같은 raw scene/start를 행동 라벨별로 반복해 독립 장면 수를 늘리지 않는다.

### 2026-12-10 사용자 승인: 누적 개발 변경의 main 병합

사용자가 커밋·푸시·main 병합을 명시적으로 요청했다. 기존 커밋을 보존하고 현재
관련 개발 변경을 한 번의 한국어 커밋으로 묶은 뒤, 로컬 검증과 PR 검토를 거쳐 병합한다.
이번 승인으로 위 12월4~5일의 중간 커밋 금지·main 반영 보류는 이번 반영 범위에서 종료한다.
데이터·개인 checkpoint·로컬 포스터 산출물의 비추적 원칙과 원본 해시 보존은 유지한다.
