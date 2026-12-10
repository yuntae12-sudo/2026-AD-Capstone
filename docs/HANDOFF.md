# 개발 시작과 인계

현재 개발 대상은 통합된 **5행동 PPO → SAC 경로 생성 → 안전 검사 → PD 제어**다.
현재 인계 후보는 성능 합격 모델이 아니다. 이전 ITS 4행동 PPO·Frenet·MPC 개발은 종료했다.

## 어디부터 보나

- [PPO 위치와 수정 목적별 코드 안내](onboarding/code-navigation.md)
- [현재 모델·추론 실행](onboarding/ppo-best021-handoff.md)
- [상위 폴더 역할과 수정할 코드](architecture/framework.md)
- [실행 명령](../scripts/README.md), [설정 선택](../configs/README.md)
- [현재 코드와 과거 소스 복원](architecture/current-and-historical.md)
- [최신 책임 정리·검증 기록](records/framework-responsibilities-20261205.md)
- [협업·Git 규칙](onboarding/collaboration.md)

## 환경과 명령

기존 `its-merge` 환경을 사용한다. `requirements.txt`는 공통 수치/데이터 환경,
`requirements-five-behavior.txt`는 Shapely 추가 의존성,
`requirements-ppo-best021.txt`는 별도 CPU 추론 환경의 고정 버전이다.
이 세 환경 목적을 혼동해 작업 중인 환경의 JAX/Waymax를 다시 설치하지 않는다.
패키지 경로 설치가 필요한 경우:

```bash
conda activate its-merge
python -m pip install -e . --no-deps --no-build-isolation
python -m scripts
python -m scripts catalog inventory
python -m scripts catalog show ppo-sac-integration-20261204
python -m scripts ppo-sac --help
```

실제 학습·평가·웹 서버 실행은 사용자가 직접 한다. 종료한 원본 실험의 재현은
현재 파일을 되살려 섞는 대신 별도 폴더에 당시 소스를 복원한다.
데이터·checkpoint·원본 결과·실패 기록은 삭제하지 않는다.

## 검증

```bash
PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true WANDB_MODE=offline \
  python -m pytest tests/ -m 'not slow' -q -p no:cacheprovider
node --test tests/web/*.cjs
python -m scripts catalog verify --require-local
python -m scripts catalog verify-history framework-responsibilities-20261205 --require-local
```

일반 회귀/고정 입력 추론 비교는 독립 test 데이터 성능 평가가 아니다.
`slow`는 전체 데이터 검증이 필요한 작업에서 별도로 선택한다. 미실행/skip을 통과로 기록하지 않는다.

웹 코드가 바뀌면 기존 웹 터미널에서 사용자가 서버를 종료한 후 다시 실행한다.

```bash
python -m scripts web
```

코드 저장과 이미 실행 중인 서버 반영은 다르다. 기존 평가·영상·진행 기록은 보존한다.

## 이전 정리의 Git 방식

`refactor/yuntae_261203`에서 전체 구조 정리와 회귀 검증이 끝날 때까지 중간 커밋·푸시하지 않는다.
완료 후 관련 변경을 한꺼번에 반영한다. 이미 있는 로컬 커밋은 임의로 되돌리거나 합치지 않는다.
과거 단계별 기록은 `docs/records/`와 Git에 남아 있다. 이전 ITS 설치/학습 명령을 현재 안내로 사용하지 않는다.

## 2026-12-10 통합 반영 승인

사용자가 지금까지의 개발 변경에 대한 커밋·푸시 및 `main` 병합을 명시적으로 승인했다.
기존 로컬 커밋은 보존하고 관련 변경을 한 번의 한국어 커밋으로 묶어 PR로 병합한다.
이 승인은 기존 중간 커밋 금지와 이번 작업의 main 반영 보류를 대체한다.
데이터·체크포인트·포스터 생성물은 로컬에 보존하며 새 학습·평가·서버 실행은 포함하지 않는다.
검증과 실제 병합 상태는 [통합 반영 기록](records/main-integration-20261210.md)을 따른다.
