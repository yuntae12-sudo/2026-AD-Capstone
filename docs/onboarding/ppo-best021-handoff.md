# PPO best 021 실행 안내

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
  --platform cpu
```

JSON 출력의 `action_index`, `action_mask`, `logits`, `value`, `learner_device`와 `checkpoint_sha256`으로 결과를 확인한다. 리셋 seed는 0이다. 이 명령은 한 결정만 추론한다. CUDA가 구성된 환경에서는 `--platform gpu`로 PPO만 GPU에 둘 수 있고 Waymax는 CPU에서 실행한다.

## 팀 SAC와 연결

팀 실행기가 이미 구성한 `FiveBehaviorEnvironment`, SAC proposer, selector에 정책 객체를 한 번만 생성해 전달한다.

```python
import jax

from src.integration.ppo_best021 import Best021Policy
from src.integration.ppo_sac import PPOSACBridge

team_action = Best021Policy(checkpoint_directory, device=jax.devices("cpu")[0])
bridge = PPOSACBridge(
    environment,
    team_action,
    sac_proposer,
    selector,
    action_names=team_action.action_names,
)
boundary = environment.reset(scenario, seed=0)
while not (boundary.terminated or boundary.truncated):
    event = bridge.step(boundary)
    if event.receipt is not None and not event.receipt.accepted:
        raise RuntimeError(event.receipt.reason)
    boundary = event.boundary
```

`team_action`은 현재 `PPOObservation`을 받아 가능한 행동의 Python `int`를 반환한다. bridge에서 `needs_ppo_action`과 token을 검사하므로 팀 실행기가 COMMITTED/HOLD 사이에 정책을 추가 호출할 필요가 없다. 팀 SAC의 환경과 selector는 팀 실행 설정을 사용한다. `scripts/check_ppo_sac_handoff.py`의 `--checkpoint`는 기존 SAC용 인자다.

## 오류와 검증 범위

- 해시 또는 schema 오류는 원본 ZIP의 두 체크포인트 파일을 같이 풀었는지 확인한다. 기존 4행동 pickle은 별도 모델 형식이다.
- 아무 행동도 허용되지 않는 관측은 오류를 돌려준다. 팀 실행기는 현재 경계와 실제 action mask를 확인한다.
- 잘못된 프레임이나 데이터로 리셋할 수 없는 경우 유효한 원본 시작 프레임을 지정한다. 검증을 위해 마스크나 안전 기준을 변경하지 않는다.
- 원본 PPO의 CPU 추론과 17개 실장면 시작 관측 비교, GPU 1건, bridge의 실제 PPO → 새 token 인계까지 확인했다. 로컬 SAC 가중치가 없어 SAC proposer는 위임 지점에서 시험 대역으로 확인했다. 실제 두 모델의 통합 주행과 그 성능은 팀 환경에서 별도로 검증한다.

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
