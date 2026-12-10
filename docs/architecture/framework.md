# 프로젝트 Framework

현재 개발 대상은 5행동 PPO·SAC·PD다. 기능 개선은 아래 정식 구현을 수정한다.
동일 기능의 `v1`, `v2`, 날짜별 Python 복사본을 추가하지 않고 이전 구현은 Git에서 관리한다.
상위 폴더 역할은 초기 Framework를 유지한다.
[PPO 위치와 수정 목적별 코드 안내](../onboarding/code-navigation.md)에서 개발 시작점을 찾는다.

## 상위 폴더의 역할

| 폴더 | 정의와 유지 이유 |
| --- | --- |
| `.github/` | GitHub에서 사용할 협업 설정과 양식을 보관하는 폴더 |
| `configs/` | 학습·평가·데이터 처리에 적용할 조건, 하이퍼파라미터와 공통 계약을 관리하는 폴더 |
| `data/` | 원본 주행 데이터와 사용할 장면·분할·선정 근거를 보관하는 폴더 |
| `docs/` | 설계·입출력 계약·협업 규칙·실행 안내와 기술 기록을 보관하는 폴더 |
| `experiments/` | 실험 설정·코드·모델·결과·재현 근거를 연결하는 목록을 관리하는 폴더 |
| `src/autonav/` | 핵심 알고리즘과 여러 실행기가 공유하는 기능을 구현하는 폴더 |
| `scripts/` | 학습·평가·데이터 처리·진단·시각화·웹의 실행 진입점을 두는 폴더 |
| `tests/` | 계약·동작·출력·패키징·웹의 회귀 검증과 고정 기준 입력을 두는 폴더 |
| `web/` | 실험 진행·평가 결과·영상·실패 기록을 보여주는 대시보드 화면을 두는 폴더 |
| `outputs/` | 실행별 모델·로그·보고서·영상·동결 소스 등 로컬 산출물을 보관하는 폴더 |
| `results/` | 공유할 비교 결과와 최종 지표를 정리하는 폴더; 실행 원본은 outputs에서 보존 |
| `paper/` | 논문·발표·포스터와 참고 자료를 보관하는 폴더 |
| `wandb/` | 로컬 W&B 실행 기록을 보관하는 생성 폴더; 정식 소스가 아님 |

`.git/`은 Git 이력이다. `*.egg-info`는 설치 메타데이터다. 캐시/로컬 운영 파일과
데이터셋·연구 결과를 같은 삭제 기준으로 다루지 않는다.

## 기능을 수정할 위치

아래 경로는 `src/autonav/` 기준이다.

| 수정할 기능 | 정식 구현 |
| --- | --- |
| 5행동 PPO 추론·신경망 | `decision/ppo/{policy,networks}.py` |
| PPO 결정과 SAC/PD 연결 | `integration/ppo_sac.py` |
| 결합 평가 조율·보고 | `evaluation/ppo_sac.py` |
| SAC 정책·신경망·모델 생성 | `planning/sac/{policy,networks,actor_factory,critic_factory}.py` |
| SAC 학습 상태·업데이트·재개 | `training/sac/{learner,checkpoint,five_behavior_runner}.py` |
| 현재 명령별 기준 경로 | `planning/references/command_reference.py` |
| 속도·거리 / XY 형상 / 정지 경계 | `planning/references/{longitudinal,lateral,stop}.py` |
| 경로 후보 구성·선택 | `planning/fan/{configuration,sac_fan_selector}.py` |
| 보간·미분 | `planning/{trajectory,interpolation}.py` |
| PD·비상제동 / 차량 예측 | `control/pd.py` / `control/vehicle_model.py` |
| 충돌·도로·동역학·추종 검사 | `safety/{trajectory,types}.py` |
| 제어 환경 / 5행동 상태·목표 | `environment/womd_control/`, `environment/five_behavior/` |
| 관측·행동·경로·차량 자료형 | `contracts/` |
| WOMD 로딩·도로·장면 선정 | `scenarios/` |
| 공용 진단·로그 집계 | `evaluation/sac/` |
| 저장된 평가 진행·영상 프레임 연결 | `evaluation/progress.py` |
| 실험 목록 조회·해시 검사·과거 소스 복원 | `catalog.py` |
| 영상·그림 계산 | `visualization/` |
| 입출력·해시·실행 경로 | `io.py`, `provenance.py`, `paths.py` |

`scripts/{training,dataset,diagnostics,evaluation,visualization,web,compat}/`는 인자를 받아
정식 기능을 호출한다. 단발성 배치/보고 실행기도 해당 역할 폴더에서 찾는다.
공용 계산을 scripts 간 import로 계속 늘리지 않는다.
웹 서버·화면 조율은 `scripts/web/` 내부에서 연결하고, 재사용 상태 판독은
`evaluation/sac/run_status.py`를 사용한다. 목록 생성기가 CLI 메뉴를 읽는 관계는 유지한다.
경로 생성 모듈은 하위 제약 계산에 필요한 solver를 명시적으로 전달해 순환 import를 만들지 않는다.

## 현재 구현과 복원 대상

현재 경로 생성은 한 정식 구현을 사용한다. 과거 생성기39파일과 registry는 제거했고,
111개 경계/상태 표본·유한 지도 재출발2조건은 정리 전 출력 fixture와 비교한다.
순수 SAC Seven-Fan과 명령 기반 경로 생성은 서로 다른 지원 기능으로 유지한다.
종료한 ITS의 `merge_v2` 데이터 구축 코드는 현재 경로에서 제거했다. 동결 데이터·선정 근거는
`data/`에 보존하고 당시 실행 소스는 `catalog history structural-cleanup-20261205`로 복원한다.
공통 Scenario protobuf 읽기는 `scenarios/womd20.py`, 실제 지도 기하 검사는
`scenarios/merge/{lane_geometry,physical_merge_validation}.py`에 유지한다.

현재 설정은 [설정 안내](../../configs/README.md), 실행은 [명령 안내](../../scripts/README.md)를 따른다.
설정은 `evaluation/`, `training/`, `environment/`, `planning/`, `ppo/`, `contracts/`로 책임을 구분한다.
현재 평가 입구는 `configs/evaluation/ppo_sac.json`이다. 보충 평가 장면 등록부는
`data/manifests/supplemental_evaluation_registry.json`, 과거 인계 설정은 Git 복원 기록에서 찾는다.
과거 설정·코드는 [복원 안내](current-and-historical.md)를 따른다. 원본 checkpoint의
당시 소스 복원과 새 구조로의 추론 이관을 구분하고 원본 해시를 바꾸지 않는다.
PPO 모델 전달·설정은 [통합 안내](../onboarding/ppo-best021-handoff.md)에 있다.
SAC 고정 PPO 학습은 `training/ppo/`와 `configs/training/ppo_sac.json`에서 수정한다.
원본 PPO 수식과 계약을 유지한 학습 연결, 합성 검사, 실제 WOMD 개발 학습·재평가를
수행했다. 최신 제한 실험의 추가학습 후 주행 개선은 미관찰이며 독립 test는 미실시다.
전달 원본은 동결 소스에 보존하며 두 정책의 동시 학습으로 표현하지 않는다.

`src/__init__.py`와 `autonav/_legacy_modules.json`은 직렬화 모듈 이름을 연결하는 작은
호환 계층이다. 새 코드는 `autonav.*`의 실제 구현을 import한다.
wheel 사용 시 데이터/설정은 `AUTONAV_PROJECT_ROOT`로 지정한 프로젝트에 둔다.
수치 라이브러리는 패키지 자체 import만으로 초기화하지 않는다.

## 변경과 검증의 이력

[공용 기능·의존 관계 추가 정리](../records/framework-responsibilities-20261205.md),
[추가 정리와 재검증](../records/structural-cleanup-20261205.md),
[앞선 생성기 정리](../records/framework-final-20261205.md),
[ITS 퇴역](../records/its-retirement-20261205.md),
[Phase 1 파일 이동](phase1-file-map.json), [Phase 2 책임 분리](phase2-symbol-map.json),
[후속 파일 이동](framework-file-moves-20261204.json), [루트 실행기 이동](scripts-root-moves-20261204.json).
이전 문서의 파일 수·명령은 해당 날짜의 기록이며 현재 목록은 `catalog inventory --all`로 확인한다.
