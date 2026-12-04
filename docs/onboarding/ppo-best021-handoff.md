# PPO best 021 실행 안내

Frenet과 공통 검사·PD로 학습한 5행동 PPO 판단 후보를 팀 SAC 실행부에 연결하는 안내다. 같은 개발 조건에서 기존 기록을 개선한 후속 후보가 없어 best 021을 유지했다. [선정 기준·실제 평가·행동별 검증 한계](../models/ppo-best021.md)

## 설치와 모델 배치

코드 전달 브랜치 `delivery/seojun-ppo-best021`을 체크아웃한 상태에서 저장소 루트로 이동한다. 모델은 별도 전달하는 `PPO_best021_five_behavior_20261204.zip`에서 풀고 `checkpoint/metadata.json`과 `checkpoint/state.msgpack`을 함께 둔다. 모델 다운로드 URL은 아직 배정되지 않았다.

기존 팀 SAC 환경의 JAX/CUDA 설치를 건드리지 않고 CPU 추론을 준비하려면 Python 3.10 가상환경을 사용한다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ppo-best021.txt
unzip /path/to/PPO_best021_five_behavior_20261204.zip -d /path/to/best021
(cd /path/to/best021 && sha256sum -c SHA256SUMS)
```

검증은 위에 핀으로 지정한 버전의 기존 로컬 설치를 사용했다. Git 아카이브만 푼 체크아웃과 새 디렉터리에 푼 모델 ZIP으로 별도 프로세스에서 로드와 추론을 확인했다.

## CPU 실제 추론

`--scenario`에는 팀원이 보유한 WOMD `Scenario` 프로토바이너리 하나를 지정한다. TFRecord shard 전체는 이 인자의 형식과 다르다. `--start-frame`은 원본 장면의 리셋 프레임이며 두 개의 유효한 과거 상태와 남은 주행 길이를 확인한다. 예제의 프레임 2는 검증에 사용한 장면 `57eb0840351f6cdc`의 프레임이다. 다른 장면을 사용할 때는 그 장면의 유효한 프레임을 사용한다.

```bash
python scripts/check_ppo_best021.py \
  --checkpoint /path/to/best021/checkpoint \
  --scenario /path/to/scenario.pb \
  --start-frame 2 \
  --platform cpu \
  > /path/to/best021/ppo-inference.json \
  2> /path/to/best021/ppo-inference.stderr.log
```

정상 실행은 `ppo-inference.json`을 남긴다. 검증 장면 `57eb0840351f6cdc`의 프레임 2에서는 `action_index=1`(FOLLOW), `action_mask=[true,true,false,false,true]`였다. 입력 장면이 달라지면 정상 선택도 달라질 수 있다. JSON에서 `action_mask[action_index]`가 참인지, `logits`와 `value`가 유한한지, `learner_device`와 `checkpoint_sha256`가 예상과 같은지 확인한다. 리셋 seed는 0이다. 이 명령은 한 결정만 추론한다. CUDA가 구성된 환경에서는 `--platform gpu`로 PPO만 GPU에 둘 수 있고 Waymax는 CPU에서 실행한다.

## 팀 SAC와 연결

저장소 루트에서 팀 실행기가 기존 버전·해시 검사로 로드한 SAC `sac_state`와 유효한 WOMD 장면·시작 프레임을 넘긴다. 예제의 설정 경로는 main의 팀 통합 후보 설정이다. 기존 팀 실행기가 다른 검증된 설정을 쓰면 그 설정 경로와 동일한 상태를 사용한다. `scripts/check_ppo_sac_handoff.py`의 `--checkpoint`는 SAC용이며, 스크립트 자체의 PPO는 연결 점검용 시험 대역이다.

```python
import json
from pathlib import Path

import jax

from src.contracts.planning import to_wire
from src.environment.five_behavior.environment import FiveBehaviorEnvironment
from src.integration.ppo_best021 import Best021Policy
from src.integration.ppo_sac import PPOSACBridge
from src.planning.sac_command_reference import command_selector
from src.scenarios.five_behavior_selection import at_frame
from src.scenarios.womd20 import parse_scenario
from src.training.sac.five_behavior_data import read_json
from src.training.sac.five_behavior_runner import make_policy


def drive_with_best021(sac_state, sac_device, checkpoint_directory, scenario_path,
                      start_frame, trace_path):
    config = read_json("configs/experiments/sac_five_behavior_preppo_candidate_20261202.json")
    cpu = jax.devices("cpu")[0]
    policy = Best021Policy(checkpoint_directory, device=cpu)
    _, sac_proposer = make_policy(sac_state, config["seed"], sac_device, deterministic=True)
    selector = command_selector(read_json(config["selector_configuration"]))
    environment = FiveBehaviorEnvironment(Path(config["environment_configuration"]))
    decision = None

    def team_action(observation):
        nonlocal decision
        action = policy(observation)
        decision = {
            "tick": observation.token.sim_tick,
            "revision": observation.token.revision,
            "mask": observation.action_mask.tolist(),
            "action_index": action,
            "action": policy.action_names[action],
        }
        return action

    bridge = PPOSACBridge(
        environment, team_action, sac_proposer, selector, action_names=policy.action_names,
    )
    scenario = at_frame(parse_scenario(Path(scenario_path).read_bytes()), start_frame)
    with Path(trace_path).open("x", encoding="utf-8") as trace, jax.default_device(cpu):
        boundary = environment.reset(scenario, seed=config["seed"])
        while not (boundary.terminated or boundary.truncated):
            decision = None
            event = bridge.step(boundary)
            boundary = event.boundary
            result = event.result
            if event.receipt is not None and not event.receipt.accepted:
                trace.write(json.dumps({
                    "scene_id": scenario.scenario_id,
                    "decision": decision,
                    "rejection": to_wire(event.receipt.reason),
                }) + "\n")
                trace.flush()
                raise RuntimeError(event.receipt.reason)
            trace.write(json.dumps({
                "scene_id": scenario.scenario_id,
                "tick": result.post_tick,
                "decision": decision,
                "executed_mode": result.executed_command_snapshot.draft.maneuver.value,
                "command_id": result.executed_command_snapshot.command_id,
                "source": result.source.value,
                "check": result.check_result.reason,
                "stage": boundary.feedback.stage.value,
                "progress": boundary.feedback.progress,
                "completed": boundary.feedback.completed,
                "terminal": boundary.terminal_reason.value if boundary.terminal_reason else None,
            }, allow_nan=False) + "\n")
            trace.flush()
```

`Best021Policy`는 원본 schema 3의 feature·field/item mask·후보 슬롯을 소비하고 마스크가 열린 행동의 정수 인덱스 하나를 돌려준다. 인덱스는 KEEP 0, FOLLOW 1, MERGE 2, AVOID 3, STOP 4다. 물리 객체 ID를 슬롯으로 쓰거나 마스크를 임의로 열면 계약이 달라진다. 좌표계와 정규화 값은 [모델 카드](../models/ppo-best021.md)에 있다.

`PPOSACBridge.step()`은 현재 경계 token을 검사하고 `needs_ppo_action`일 때만 정책을 호출한다. 행동을 수락하면 그 결과로 받은 새 token을 SAC에 전달한다. COMMITTED에서 경계가 요구하면 SAC가 계속 경로를 만들며, STOP/HOLD는 `step_forced()`로 진행한다. 두 구간의 연속 틱을 새 PPO 선택에 넣지 않는다.

## 오류와 검증 범위

- 해시 또는 schema 오류는 원본 ZIP의 두 체크포인트 파일을 같이 풀었는지 확인한다. 기존 4행동 pickle은 별도 모델 형식이다.
- 아무 행동도 허용되지 않는 관측은 오류를 돌려준다. 팀 실행기는 현재 경계와 실제 action mask를 확인한다.
- 잘못된 프레임이나 데이터로 리셋할 수 없는 경우 유효한 원본 시작 프레임을 지정한다. 검증을 위해 마스크나 안전 기준을 변경하지 않는다.
- **PPO 추론 PASS.** 실제 가중치 CPU·GPU 추론, 원본과 실장면 시작 관측 17조건 대조, bridge의 실제 PPO → 새 token 인계까지 확인했다.
- **실제 PPO+SAC 통합 주행 NOT_RUN.** 로컬 SAC 가중치가 없어 새 token 인계에서는 SAC proposer를 시험 대역으로 사용했다. 위 연결 예제의 통합 주행과 성능은 팀 환경에서 확인한다.

### 팀 연결 후 볼 지표와 로그

| 확인할 항목 | 기록과 판단 |
|---|---|
| 체크포인트·스키마·장치 | `ppo-inference.json`의 체크포인트 및 설정 해시, `learner_device`, `simulator_device`, `module_paths`를 확인한다. 파일 누락·해시·스키마·리셋 오류는 `ppo-inference.stderr.log`에서 먼저 찾는다. |
| PPO 후보와 선택 | 위 예제의 `trace_path` JSONL에서 `decision.mask`와 `decision.action_index`를 비교한다. 행동별 후보 가능·선택 횟수와 COMMITTED/HOLD에서 `decision=null`인 틱을 분리한다. |
| 경로 검사와 실제 실행 | JSONL의 `executed_mode`, `command_id`, `check`, `source`, `stage`, `completed`, `progress`를 본다. 완료는 장면 안의 같은 명령을 중복 집계하지 않는다. 실패 재현 시 팀 실행기에 `event.result.check_result.first_failure`, `event.result.attempts`, `event.result.event_flags`, `event.selection`도 기록해 SAC 후보·checker·fallback의 차이를 찾는다. |
| 개발 평가 | 같은 패널·초기 프레임·seed·실행부에서 도달·충돌·이탈·과제 상실·기록 종료와 행동별 선택·완료, 검사 거절, `REUSED`·`BRAKE`·`EMERGENCY`·`HOLD` 빈도를 비교한다. PPO+Frenet의 기존 점수는 참고 기준으로 분리한다. |

token 또는 명령 거절이 나면 팀 실행기의 stderr와 마지막 JSONL 행에서 장면·틱·revision·`event.receipt.reason`을 확인한다. `STALE_OBSERVATION`은 이전 경계를 다시 넘겼는지, `POLICY_ERROR`는 현재 마스크와 candidate token을 썼는지부터 확인한다. 강제 행동을 사용한 계약 점검은 자발적 정책 선택의 성능 표본과 분리한다.

### 기준 브랜치

실행 예제는 main `7bdb0cbb7926d5868f246b4369dcecbc25acf589` 기반이다. `refactor/yuntae_261203`의 `af034f0da09ac9a26bf076a5fdd8affa0d2b67ba`에서도 파일 충돌을 다시 확인했다. `src/integration/ppo_best021.py`의 대상이 `src/autonav/integration/ppo_best021.py`로 바뀌는 위치 충돌이 남아 있다. 해당 브랜치에 적용할 때 import와 경로를 별도 검증한다. [SAC 공용 파일 보존 범위](../models/ppo-best021.md#소스와-전달-자료)

## 공용부 회귀

환경·Frenet·SAC·bridge 및 PPO 계약의 관련 테스트 164개가 통과했다. 아래 명령은 새 가중치 작업이나 학습을 시작하지 않는다.

```bash
python -m pip install pytest
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m pytest -q -p no:cacheprovider \
  -k 'not test_real_womd_keep_and_stop_are_physically_different and not test_real_womd_merge_reaches_target_frame_d_near_zero' \
  tests/contracts/test_planning.py \
  tests/environment/test_womd_control.py tests/environment/test_sac_fan_restart.py \
  tests/planning/test_frenet_planner.py tests/planning/test_sac_fan.py \
  tests/five_behavior/test_integration.py tests/five_behavior/test_ppo_sac_bridge.py \
  tests/five_behavior/test_ppo_best021.py tests/five_behavior/test_avoid_evasion_completion.py \
  tests/five_behavior/test_follow_continuity.py tests/five_behavior/test_stop_restart_diagnostics.py \
  tests/five_behavior/test_rear_constrained_stop.py tests/five_behavior/test_command_reference_v3.py \
  tests/five_behavior/test_pd_reference.py
```

제외한 기존 Frenet 테스트 2개는 `configs/dataset.yaml`의 legacy TFExample shard 10개가 있어야 실행된다. 로컬의 Scenario 형식으로 이 fixture를 대체하지 않았다. 원래 PPO 개발 17조건의 Frenet 주행은 별도 동결 런타임에서 실제로 재현했다.
