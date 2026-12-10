# 2026-AD-Capstone

## 1. 프로젝트 소개

Waymo Open Motion Dataset(WOMD)의 실제 주행 장면을 시뮬레이션 환경에서 사용해,
**행동 선택과 경로 생성·안전 검사·차량 제어를 연결하는 자율주행 구조**를 연구한다.
PPO는 수행할 행동을 선택하고, SAC는 그 행동에 맞는 경로를 생성한다.
생성한 경로는 안전 검사를 거쳐 PD 제어로 차량에 적용한다.

**PPO 행동 선택 → SAC 경로 생성 → 안전 검사 → PD 제어**

| 행동 | 의미 |
| --- | --- |
| KEEP | 현재 차로를 유지하며 주행 |
| FOLLOW | 선행 차량을 추종 |
| MERGE | 목표 차로로 합류 |
| AVOID | 장애물을 회피 |
| STOP | 정지 목표에 맞춰 감속·정지 |

## 2. 현재 구현 범위

| 항목 | 현재 상태 |
| --- | --- |
| PPO 추론 | 전달받은 `best021` 모델을 로딩해 5행동을 선택하는 정식 구현으로 통합 |
| PPO·SAC 연결 | PPO의 선택을 SAC 경로 생성·안전 검사·PD 제어에 연결하고 개발 평가 실행기 구성 |
| PPO 학습 루프 | `training/ppo/`: SAC 고정 PPO 수집·업데이트·저장·추론 및 실제 WOMD 개발 학습·재평가 수행. 최신 추가학습의 주행 개선은 미관찰 |
| ASMC 비교 | WOMD 지도·차량 입력과 원본 판단·경로 로직을 공통 PD에 연결하고 동일 조건 개발 비교 수행 |
| 구조·동작 검증 | 리팩토링 전후 고정 입력 출력 비교와 회귀 검사 수행 |
| 주행 성능 | 개발 장면의 결합 평가를 수행했지만, 현재 SAC 후보와 결합 모델은 **최종 성능 미합격** |

현재 결합 평가 명령은 **고정된 PPO·SAC 모델을 실행하는 개발 검증**이며 새 학습을 수행하지 않는다.
PPO 원본 학습은 Frenet 기반이므로 PPO+SAC 공동 학습 구현과 구분한다.
구조 검사 통과와 주행 성능 합격도 별도다. [현재 모델·검증 범위](docs/onboarding/ppo-best021-handoff.md)

## 3. 폴더 역할

| 폴더 | 역할 |
| --- | --- |
| `.github/` | GitHub 협업 설정과 PR 양식 |
| `configs/` | 실행 조건·하이퍼파라미터·공통 계약 |
| `data/` | 원본 주행 데이터와 사용할 장면·분할·선정 근거 |
| `docs/` | 설계·입출력 계약·개발 안내·기술 기록 |
| `experiments/` | 실험의 설정·코드·모델·결과와 재현 근거 연결 |
| `src/autonav/` | 핵심 알고리즘과 재사용 기능 |
| `scripts/` | 학습·평가·데이터 처리·웹 실행 진입점 |
| `tests/` | 계약과 동작의 회귀 검증 |
| `web/` | 실험 진행·결과·영상을 보여주는 대시보드 화면 |
| `outputs/` | 실행별 모델·로그·보고서·영상·동결 소스 등 로컬 산출물 |
| `results/` | 공유할 비교 결과와 지표 |
| `paper/` | 논문·발표 자료와 참고 자료 |

즉, **실행 조건은 `configs/`, 실험 연결 기록은 `experiments/`, 실제 산출물은 `outputs/`**에 둔다.
전체 구조와 생성 폴더의 구분은 [Framework 안내](docs/architecture/framework.md)를 따른다.

## 4. 코드 수정 위치

기능을 개선할 때는 아래 정식 구현에서 시작한다. Python 경로는 `src/autonav/` 기준이다.

| 수정할 기능 | 시작할 파일 |
| --- | --- |
| PPO 행동 선택·신경망 | [decision/ppo/policy.py](src/autonav/decision/ppo/policy.py), [networks.py](src/autonav/decision/ppo/networks.py) |
| SAC 정책·경로 생성 | [planning/sac/policy.py](src/autonav/planning/sac/policy.py), [references/command_reference.py](src/autonav/planning/references/command_reference.py) |
| 관측·행동 후보 | [environment/five_behavior/observation.py](src/autonav/environment/five_behavior/observation.py), [environment.py](src/autonav/environment/five_behavior/environment.py) |
| PPO 선택을 SAC에 전달하는 과정 | [integration/ppo_sac.py](src/autonav/integration/ppo_sac.py) |
| 전체 평가 흐름·결과 기록 | [evaluation/ppo_sac.py](src/autonav/evaluation/ppo_sac.py) |
| 충돌·도로·동역학 등 안전 검사 | [safety/trajectory.py](src/autonav/safety/trajectory.py) |
| 차량 추종·PD 제어 | [control/pd.py](src/autonav/control/pd.py) |
| SAC 학습 업데이트·체크포인트 | [training/sac/learner.py](src/autonav/training/sac/learner.py), [checkpoint.py](src/autonav/training/sac/checkpoint.py) |

결합 평가 조건·모델·데이터 경로는 [evaluation/ppo_sac.json](configs/evaluation/ppo_sac.json),
PPO 모델 식별·해시는 [ppo/model_identity.json](configs/ppo/model_identity.json)에서 관리한다.
명령행 인자는 [scripts/evaluation/evaluate_ppo_sac.py](scripts/evaluation/evaluate_ppo_sac.py)에서 확인한다.

같은 기능의 `v1/v2/v3` Python 복사본을 늘리지 않고 정식 구현을 수정·검증하며, 이전 소스는 Git으로 관리한다.
상세 함수와 PPO 원본 학습 코드 위치는 [코드 탐색 안내](docs/onboarding/code-navigation.md)에 있다.

## 5. 실행 준비

### 환경과 패키지

아래 명령은 수치·데이터 의존성이 구성된 **기존 `its-merge` 환경** 기준이다.
저장소 루트에서 개발 패키지를 연결한다.

```bash
conda activate its-merge
python -m pip install -e . --no-deps --no-build-isolation
```

이 명령은 JAX·TensorFlow 등을 새로 설치하지 않는다. 새 환경을 준비한다면
[환경 안내](docs/HANDOFF.md)를 먼저 확인한다. `requirements.txt`는 공통 수치·데이터 환경,
`requirements-five-behavior.txt`는 추가 Shapely 의존성,
`requirements-ppo-best021.txt`는 PPO 전달 모델의 CPU 환경 고정 버전이다.

### 모델·데이터·manifest

원본 데이터와 체크포인트, 아래 평가 manifest는 로컬 자산이므로 **Git clone만으로 준비되지 않는다.**
현재 기본 실행은 다음 위치를 사용한다. 경로는 모두 저장소 루트 기준이다.

| 필요한 자산 | 기본 위치·내용 |
| --- | --- |
| PPO 모델 | `outputs/deliveries/ppo_best021_20261204/package/checkpoint/`의 `metadata.json`, `state.msgpack` |
| SAC 모델 | `outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000/`의 `manifest.json`, `learner.msgpack` |
| 평가 장면 목록 | `outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json` |
| 실제 장면 데이터 | 평가 manifest가 참조하는 Scenario `.pb` 원본 파일 |

평가 manifest는 **어떤 장면을 어느 시작 프레임부터 사용할지** 정한 목록이다.
파일 위치가 다르면 `--manifest`, `--ppo-checkpoint`, `--sac-checkpoint`로 지정한다.
장면 경로를 따로 매핑할 때는 `--scene-paths`를 사용한다. 원본 해시 검사는 유지된다.
전달 ZIP·동결 소스·모델 출처는 [모델 준비 안내](docs/onboarding/ppo-best021-handoff.md)를 따른다.

## 6. 주요 명령

실제 평가와 웹 서버는 사용자가 직접 실행한다. 예시의 출력 경로는 매번 **아직 없는 새 폴더 이름**을 사용한다.

### 목록과 사용법 확인

```bash
python -m scripts                           # 실행 가능한 명령 목록
python -m scripts catalog inventory         # 현재 설정·실행기 목록
python -m scripts ppo-sac --help             # 결합 평가 인자 설명
```

### 입력 준비 확인 — 주행하지 않음

```bash
python -m scripts ppo-sac prepare --limit 3 --output outputs/ppo_sac_prepare_example
```

장면 목록·입력 파일·모델 해시를 확인하고 `report.json`에 `PREPARED_NOT_RUN`을 기록한다.
물리 주행과 학습은 수행하지 않는다. 준비 확인 성공은 주행 성능 합격을 의미하지 않는다.

### 실제 개발 평가 — 고정 모델로 주행

```bash
python -m scripts ppo-sac run --limit 3 --output outputs/ppo_sac_run_example
```

정렬된 앞 3개 장면/시작 조건에서 PPO·SAC를 연결해 주행한다. 5행동 대표 샘플이나 독립 test가 아니다.
`report.json`에 진행·종료 결과, `decisions.jsonl`에 행동 선택, `ticks.jsonl`에 틱별 실행을 남긴다.
앞선 `prepare` 결과에서 재개하는 명령이 아니라 입력을 다시 확인하고 새 평가를 시작한다.

### 웹 대시보드 — 진행·결과 조회

```bash
python -m scripts web
```

브라우저에서 **http://localhost:8765**를 연다. 대시보드는 저장된 보고서·영상·진행 상태를 보여주며
평가나 학습을 시작하지 않는다. 이미 서버가 실행 중이면 해당 화면을 사용한다.

---

종료한 ITS 4행동 PPO·Frenet·MPC는 [과거 소스 복원](docs/architecture/current-and-historical.md) 대상으로 구분한다.
데이터·체크포인트·연구 결과는 보존하며 원본 학습 재개와 현재 구조로의 추론 이관을 구분한다.

[설정 선택](configs/README.md) · [실행 명령](scripts/README.md) · [실험 목록](experiments/README.md) ·
[검증 방법](docs/HANDOFF.md#검증) · [협업·Git 규칙](docs/onboarding/collaboration.md) · [구조 정리 기록](docs/records/framework-responsibilities-20261205.md)
