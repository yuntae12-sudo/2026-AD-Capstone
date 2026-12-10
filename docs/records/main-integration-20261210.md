# 2026-12-10 누적 개발 변경 통합

## 승인과 코드 기준

- 2026-12-10(KST) 사용자가 현재까지의 변경을 커밋·푸시하고 main에 병합하도록 명시적으로 승인했다.
- 준비 기준: `refactor/yuntae_261203`, HEAD `759a421b4cb02ccf593f548038dd93c1811e7991`.
- 당시 `origin/main`은 `7bdb0cb`이며 개발 브랜치의 기존 17개 커밋을 보존한다.
  미커밋 변경은 한 번에 추가 커밋하고 PR의 merge commit 방식으로 반영한다.
- 이 기록의 검증 결과는 커밋 전 작업 트리 기준이다. 실제 커밋·PR·병합 SHA는
  Git 이력과 기존 노션의 「04. 다음 작업과 재현·출처」에 기록한다.

## 반영 범위

- Framework 책임 정리, 종료한 ITS 실행 경로 제거, 현재 설정·CLI·공용 진단 정리와 복원 catalog.
- 5행동 PPO 추론, SAC 경로·PD 연결, SAC 고정 PPO 학습·저장·평가와 실행 상태 표시.
- WOMD 지도·차량 정보를 ASMC 판단·경로와 공통 PD에 연결하는 비교 구현.
- FOLLOW 제약·충돌 시간 해상도·반응형 뒤차의 명시적 비교 옵션과 실패 재현·분석.
- 웹 대시보드, 회귀 검사, 연구 기록, 포스터 자료 준비 스크립트.
  가상 성능 그림은 합성 예시로 표시하며 실제 실험 근거로 사용하지 않는다.
- 이번 작업에서 wheel에 누락된 `training.ppo`, `integration.asmc` 패키지 및 ASMC
  native 소스 포함을 수정했다. 새 설정 3개와 실행 스크립트 10개를 현재 inventory에 등록했다.
- 새 AVOID 평가 설정의 모델 경로를 같은 파일을 가리키는 저장소 상대 경로로 바꾸고,
  cohort 도구의 기본 WOMD 경로는 기존 공용 설정을 참조하도록 했다.
  과거 실행의 해시·모델·결과는 변경하지 않았다.
- 현재 안내 문서의 학습 상태를 실제 WOMD 개발 학습·재평가 수행으로 맞췄다.
  최신 추가학습의 주행 개선 및 독립 test 우월성이 입증됐다는 표현은 하지 않는다.

## 이번 검증

환경: 기존 `its-merge` Python 3.10, CPU JAX, x64 활성화, BLAS/OMP 스레드 1.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true WANDB_MODE=offline PYTHONPATH=. \
python -m pytest tests/ -m 'not slow' -q -p no:cacheprovider
```

- 전체 회귀: 1,017 passed, 1 failed, 19 warnings, 262.25초.
  실패 원인은 inventory에서 새 설정 3개가 누락된 것으로 확인했다.
- inventory 갱신 후 동일 환경에서 `python -m pytest tests/scripts/test_project_catalog.py
  -q -p no:cacheprovider`: **12 passed**. 실패한 검사를 포함한 catalog 검사를 모두 재확인했다.
  갱신 후 전체 1,018개를 다시 실행한 것으로 표현하지 않는다.
- `node --test tests/web/*.cjs`: **62 passed**, 실패·skip 없음.
- `python -m scripts catalog verify --require-local`: `FILES_VERIFIED`, 로컬 누락 0.
- `python -m scripts catalog verify-history framework-responsibilities-20261205 --require-local`:
  `SOURCE_BYTES_VERIFIED`, 로컬 누락 0. 파일 무결성 확인이며 주행 성능 검증과 구분한다.
- `python -m pip wheel . --no-deps --no-build-isolation`: 빌드 성공.
  현재 autonav Python 모듈 180개와 ASMC native 파일 14개가 모두 wheel에 포함됐다.
- `python scripts/dataset/freeze_ppo_comparison_cohort.py --help`: 성공.
- 이번 병합 작업에서는 신규 학습·주행 평가·서버 실행을 하지 않았다.
  기존 경고와 slow/GPU/독립 test 검증은 이번 검사 범위에 포함하지 않는다.

## 보존과 재현

- 로그·검증 산출물·커밋 전 변경 snapshot·Git bundle은 로컬
  `outputs/main_merge_20261210/`에 보존한다. 원본 데이터·모델·생성 포스터/PPTX/ZIP은
  기존 위치에 보존하고 Git 반영에서 제외한다.
- 연구 결과 및 남은 성능 검증은 `ppo-sac-integration-20261204.md`를 따른다.
  코드 통합 완료를 연구 성능 목표 달성으로 해석하지 않는다.
- 병합 복구가 필요하면 실제 merge commit을 확인해 첫 번째 부모 기준으로 revert한다.
  기존 커밋을 reset/rebase/amend하거나 로컬 데이터·결과를 삭제하지 않는다.
