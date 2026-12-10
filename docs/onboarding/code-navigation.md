# 코드를 수정할 때 어디부터 볼까

현재 실행은 **5행동 PPO의 행동 선택 → SAC의 경로 생성 → 안전 검사 → PD 제어**다.
모델은 설정에서 선택하고, 기능은 아래 정식 구현을 계속 수정한다.
`scripts/`는 명령을 받아 이 기능을 실행하는 입구다.

## PPO는 어디에 있나

| 구분 | 위치 | 할 일 |
| --- | --- | --- |
| 지금 사용하는 PPO 코드 | [`src/autonav/decision/ppo/policy.py`](../../src/autonav/decision/ppo/policy.py), [`networks.py`](../../src/autonav/decision/ppo/networks.py) | 모델 로딩·추론·허용된 행동 선택 / 입력 구성·ActorCritic |
| PPO 모델 선택 설정 | [`configs/ppo/model_identity.json`](../../configs/ppo/model_identity.json) | 모델 식별·원본 해시. 모델별 Python 파일을 만들지 않는다 |
| 전달받은 실제 가중치 | `outputs/deliveries/ppo_best021_20261204/package/checkpoint/{metadata.json,state.msgpack}` | 로컬 모델. 소스 파일처럼 수정하지 않는다 |
| 팀원이 전달한 전체 원본 | `outputs/deliveries/ppo_best021_20261204/frozen-source/` | 전달 당시 소스 보존·비교용. 현재 개발 코드를 수정할 곳은 아니다 |

`policy.py`의 `FiveBehaviorPolicy.evaluate()`가 관측을 받아 logits/value를 계산하고,
허용 행동 마스크를 적용해 행동을 선택한다. 신경망 본체는 `networks.py`의
`ActorCritic`이다. 공통 입력 인코더는 `planning/sac/networks.py`에서 공유하므로,
그 파일을 바꾸면 PPO와 SAC 양쪽에 영향이 있는지 확인해야 한다.

저장 결과의 조건·모델·로그 검증과 짝비교는
[`evaluation/paired_reports.py`](../../src/autonav/evaluation/paired_reports.py)를 수정한다.
실행 입구는 `python -m scripts ppo-compare`이며 새 주행을 시작하지 않는다.
강제 행동 비교와 자발적 PPO 선택, 단순 결과 차이와 조건이 일치하는 개발 비교를 구분한다.

**현재 PPO 추론·SAC 실행 연결에 이어 SAC 고정 PPO 학습 경로를 구현했다.**
`src/autonav/training/ppo/{configuration,learner,returns,rollout,checkpoint,runner}.py`를 수정한다.
원본 PPO 수식·실제 tick 할인·행동 경계의 보상 누적을 유지하고 실행기를 SAC/fan/PD로
연결했다. 원본 가중치와 value head를 사용하되 optimizer는 새로 초기화한다. 원본 Frenet
학습 코드와 checkpoint는 `frozen-source/`에 보존하며 옛 실행기를 되살리지 않는다.
합성 수집·업데이트·저장/복원·추론 연결과 실제 WOMD 개발 학습·재평가를 수행했다.
`actor_shared_reset_value`는 승인된 별도 실험에서 value/optimizer를 초기화하는 선택이다.
최신 추가학습 후 주행 개선은 미관찰이며 독립 test·정확한 실행 중간 재개는
미검증/미지원이다. 두 정책의 동시 학습이 아니다.

종료한 **ITS 4행동 PPO**는 현재 코드에서 제거했다. 이것과 현재 **5행동 PPO 추론**은
다른 구현이다. ITS 코드는 필요할 때 Git·퇴역 기록으로 복원한다.

## 수정 목적별 첫 파일

| 바꾸려는 내용 | 먼저 볼 파일·함수 |
| --- | --- |
| PPO의 모델 로딩, 추론, 최종 행동 선택 | [`decision/ppo/policy.py`](../../src/autonav/decision/ppo/policy.py) — `FiveBehaviorPolicy` |
| PPO 신경망과 텐서 구성 | [`decision/ppo/networks.py`](../../src/autonav/decision/ppo/networks.py) — `ActorCritic`, `network_input` |
| PPO가 보는 주변차·도로·목표 정보 | [`environment/five_behavior/observation.py`](../../src/autonav/environment/five_behavior/observation.py) — `ppo_observation`; 형태 계약은 [`contracts/observation.py`](../../src/autonav/contracts/observation.py) |
| KEEP/FOLLOW/MERGE/AVOID/STOP 허용 여부·대상 후보 | [`environment/five_behavior/environment.py`](../../src/autonav/environment/five_behavior/environment.py) — `candidates`; 후보별 세부 구현은 같은 폴더 |
| 선택한 행동을 SAC에 넘기는 시점·명령·token | [`integration/ppo_sac.py`](../../src/autonav/integration/ppo_sac.py) — `PPOSACBridge` |
| PPO+SAC 평가 순서·기록·중단 처리 | [`evaluation/ppo_sac.py`](../../src/autonav/evaluation/ppo_sac.py) — `prepare`, `drive_episode`, `run` |
| 원본 ASMC 판단·경로와 WOMD 입력 연결 | [`integration/asmc/configuration.py`](../../src/autonav/integration/asmc/configuration.py), `lane_map.py`, `road_map.py`, `planning.py`; 원본 C++ 빌드/transport는 같은 폴더 `build.py`, `native/` |
| ASMC + 공통 PD 개발 진단·저장 비교 | [`evaluation/asmc_pd.py`](../../src/autonav/evaluation/asmc_pd.py), `asmc_replay.py`, `asmc_comparison.py`; 실행 `python -m scripts asmc-pd`. 현재 전체 Rule-Based 기준선 적합성 미검증이며 native MERGE 임무·종료 조건 등 비교 제한은 보고서에 기록한다 |
| SAC 정책·경로 출력 | [`planning/sac/policy.py`](../../src/autonav/planning/sac/policy.py); 현재 명령별 기준 경로는 [`planning/references/command_reference.py`](../../src/autonav/planning/references/command_reference.py) |
| 속도/거리 계산, 경로 형상, 정지 경계 | [`planning/references/longitudinal.py`](../../src/autonav/planning/references/longitudinal.py), [`lateral.py`](../../src/autonav/planning/references/lateral.py), [`stop.py`](../../src/autonav/planning/references/stop.py) |
| 경로 후보 조합·선택 | [`planning/fan/configuration.py`](../../src/autonav/planning/fan/configuration.py), [`sac_fan_selector.py`](../../src/autonav/planning/fan/sac_fan_selector.py) |
| 충돌·도로·차량 한계 검사 / 실제 추종 제어 | [`safety/trajectory.py`](../../src/autonav/safety/trajectory.py) / [`control/pd.py`](../../src/autonav/control/pd.py) |
| SAC 학습 업데이트·체크포인트 | [`training/sac/learner.py`](../../src/autonav/training/sac/learner.py), [`checkpoint.py`](../../src/autonav/training/sac/checkpoint.py); 실행 조율은 `five_behavior_runner.py` |
| SAC 고정 PPO 추가 학습 | `training/ppo/{learner,rollout,runner,checkpoint}.py`; `python -m scripts ppo-train prepare/collect/train` |
| 장면·평가 범위·seed 등 실행 조건 | [`configs/evaluation/ppo_sac.json`](../../configs/evaluation/ppo_sac.json); 강제 행동 비교는 `ppo_sac_behavior_diagnostic.json` |
| 명령행 인자 | [`scripts/evaluation/evaluate_ppo_sac.py`](../../scripts/evaluation/evaluate_ppo_sac.py); 공통 메뉴는 [`scripts/__main__.py`](../../scripts/__main__.py) |

표의 `decision/`, `environment/` 등은 `src/autonav/` 아래다.
한 기능을 바꾸기 위해 이 파일을 전부 수정하는 것은 아니다. 예를 들어 행동 선택을
확인하려면 `policy.py`에서 시작하고, 선택 불가 원인을 찾을 때 후보·관측 생성으로 이동한다.

## 현재 기본 구현과 비교 기능

현재 기본 설정은 `configs/`와 [설정 안내](../../configs/README.md)에서 확인한다.
`prediction_window.py`와 감속·가속·위치·속도 추정의 다른 구현은 서로 다른 예측 가정이다.
현재 선택되지 않은 비교 옵션도 기본 채택이나 성능 합격을 의미하지 않는다.
`CurrentLaneProgress`, `ConfiguredStopApproach`도 독립 비교 기능으로 유지한다.
이들을 단순 버전 중복으로 합치거나 기본값으로 바꾸지 않는다.

`*_v1` 같은 문자열 중에는 저장된 설정·계약·결과의 식별자가 있다. Python 버전 복사본과
구분한다. 문자열을 보기 좋게 바꾸면 과거 모델·결과 대응이 깨질 수 있다.

## 수정 후 확인 순서

1. 목적에 맞는 정식 구현과 관련 테스트를 수정한다. 새 버전 파일을 만들지 않는다.
2. 동일 입력의 출력·마스크·명령·안전 판정이 유지되어야 하는 변경이면 전후 비교한다.
3. 관련 회귀 검사 후 전체 검증은 [개발 시작 안내](../HANDOFF.md#검증)를 따른다.
4. 설정은 `configs/`, 재현 정보는 `experiments/`, 결과는 `outputs/`에 기록한다.

현재 모델의 신경망·관측·행동·보상·안전 기준을 바꾸는 일은 구조 정리와 범위가 다르다.
원본 해시를 새로 써서 호환 검사를 통과시키지 않는다. 구조 정리는 동작 보존 근거를 남기며,
추론 이관 검증과 실제 주행 성능 검증을 구분한다.
