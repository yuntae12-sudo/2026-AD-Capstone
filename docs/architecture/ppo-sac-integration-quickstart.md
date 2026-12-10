# SAC 결과와 PPO 연결 — 2026-12-02

> **2026-12-05 상태 구분:** 아래 내용은 해당 작성 시점의 설계·실험·구현 기록이다.
> 현재 팀 PPO best021은 5행동 PPO→SAC→PD 경로에 통합돼 있으며 성능 합격은 별도다.
> 종료한 ITS·KEEP/FOLLOW 전용 명령과 제거된 설정은 현재 실행 안내로 사용하지 않는다.
> 현재 수정 위치는 [Framework](framework.md), 실행·모델 전달은
> [PPO 인계 안내](../onboarding/ppo-best021-handoff.md), 과거 소스는
> [복원 안내](current-and-historical.md)를 따른다. 아래 당시 결과·제약은 보존한다.

## 당시 기록

목표는 12월3일까지 검증된 최선 모델/설정과 비교 결과를 준비하고, 12월4일 실제 팀 PPO를
연결하는 것이다. 팀 PPO 코드·가중치는 아직 전달 전이며 아래 stand-in 점검은 실제 통합이 아니다.

## 현재 전달 후보 — 12/02 PPO 연결 전 확대 검증

- 최종 모델: `outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000`.
  learner SHA `d624af1e333147e20219358919c6cd3626bfee67f42dcef3707053c659e10699`.
- 아래12/01 수동 학습은 사용자가 완료했다. 기존 output에 train을 다시 실행하지 않는다.
- 사용자 후속 요청에 따른 이번 통합 후보 설정: `configs/experiments/sac_five_behavior_preppo_candidate_20261202.json`.
  KEEP 생성 단계 뒤차 제약·AVOID 전체검사 잔차 탐색을 포함한다. **이번 통합 후보 적용**,
  전역 기본/후속 학습 채택과 성능 합격은 아님. `training_permitted=false`.
  이전 비교 설정과 완료된 학습 설정은 그대로 보존한다.
- 동일 최종 가중치에서11e6 KEEP 비상7→0·목적지, c6a3 AVOID 확률은시간초과→회피/STOP/재출발/목적지.
  실행부 보완의 효과이며 새 학습 성과나 Rule보다 우수한 정책 확보를 뜻하지 않는다.
- 같은 보완의 Rule reference도11e6/c6a3 목적지·비상0. FOLLOW3352 기존 평균/확률도목적지·비상0.
  67a4 회피 후KEEP 거절17/비상7은 기존 후보에 남는다. 전체43조건/19원본 개발평가는 SAC/Rule 각각 완료했고,
  양쪽 목적지13/43·충돌/실제도로이탈0이나 SAC거절138/비상67tick, Rule거절130/비상64tick이 남았다.
  독립test는 미실행이다. 별도 방향/생성기 대안은 일부 지표 악화로 아직 채택하지 않았다.
- 최종모델의 기존/비교 설정 각각5행동×6tick PPO bridge 검사 완료(학습0·모델불변).
  **테스트 공급기**이며 실제 팀 PPO 코드/관측 인코더/가중치는 아직 미전달이다.
- 상세 결과·재현·기본채택과 비교 허용의 구분:
  `docs/records/sac-preppo-validation-20261202.md` (완료된 확대 평가),
  `docs/records/sac-final1000-priority-comparison-20261202.md` (앞선 소수 장면 비교).
  현재 확대평가 `outputs/sac_preppo_20261202/summary.json`. 앞선 결과/웹 링크: `outputs/sac_final1000_priority_20261202/summary.json`.
- 아래 이력의 `train_sac_five_behavior.py evaluate`는 저장된 source/config 전체 일치를 요구한다.
  12/02 비교 구현 이후 현재 트리에서는 이전 checkpoint와 source가 달라 거절될 수 있다.
  버전 검사를 끄지 않는다. 변경 설정의 고정 모델 비교는 위 기록의
  `validate_sac_transfer_drive.py --checkpoint ...` 명령을 사용하며, 전체 조건 확대는
  동일한 manifest의 명시적 조건 목록으로 별도 구성한다.

## 현재 연결 검사와 실제 PPO 연결 시점

`outputs/sac_preppo_20261202/ppo-handoff/report.json`에서 이번 통합 후보 설정으로
5행동×6tick/총30tick을 다시 확인했다. 명령 접수·token·물리step·모델 불변이 확인됐고
bridge 관련11테스트가 통과했다. **기술적 연결 준비와 주행 성능 합격은 별개**다.
실제 팀 PPO 코드/관측 인코더/가중치가 오면 기존 bridge에 어댑터를 연결할 수 있다.

처음 통합은 이미 비교한 KEEP11e6, FOLLOW3352, MERGEa7ca, AVOID738b, STOP82b9를
우선 사용하고, 실제 PPO의 행동 전환을 포함해 다시 검증한다. 이 장면 선택은 다른 실패
장면을 전체 평가에서 제외한다는 뜻이 아니다. 전체43조건 표와67a4/3146/ff7e 등의
실패 기록을 함께 전달한다. MERGE는 원본8초 내 합류 완료만 확인할 수 있다.

인계 식별자와 제약은 로컬 `outputs/sac_preppo_20261202/handoff.json`에 정리했다.
최신43조건 비교는 `summary.json`, 실제 실패행동·HOLD 외 정지는 `tick-attribution.json`이다.
진행방향·생성 fallback·차체 경계 비교는 통합 후보에 자동 채택하지 않았으며 결과/코드를
`comparison-summary.json`, `comparison-source-archives.json`으로 보존한다.

현재 설정으로 연결부만 다시 확인하려면 아래 명령을 **새 출력 폴더**에 사용한다.
이 명령은 학습/서버를 시작하지 않으며 실제 팀 PPO도 사용하지 않는다.

```bash
conda activate its-merge
python -u scripts/check_ppo_sac_handoff.py \
  --configuration configs/experiments/sac_five_behavior_preppo_candidate_20261202.json \
  --manifest outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000 \
  --output outputs/ppo_sac_handoff_manual_20261202
```

## 12/01 전달 후보와 학습 준비 이력 (아래 시점의 상태)

- 완료된 모델: `outputs/sac_five_behavior_mapped1000_20261130_resumed/checkpoints/episode-000057-update-0001000`.
- learner SHA: `85e685c840ab3e1c1dfd91e96a4c2e150ea16ace50d2871e1106366fc854d8b4`.
- AVOID 보완 비교: `configs/experiments/sac_five_behavior_avoid_kinematics_diagnostic_20261201.json`.
- 후속 STOP 보완 비교: `configs/experiments/sac_five_behavior_finite_stop_diagnostic_20261201.json`.
  둘 다 기본/다음 학습 채택과 구분한다. 같은 체크포인트를 다른 실행 변환으로 비교한
  결과이며, 새로운 학습 모델이 만들어졌다는 뜻이 아니다.
- 새 manifest: `outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json`.
- FOLLOW 초기 대상 선정 오류를 기존 차체 순서 검사와 일치시켰다. AVOID 잔차 운동 한계
  보완은 사용자 허용 비교이며 기본 채택은 결과 검토 후 결정한다.
- 후속 finite-stop 비교에서 FOLLOW3146은 Rule/SAC 평균·확률 모두 두 번 정지·재출발,
  비상/충돌0을 확인했다. SAC 확률 경로 거절1회는 기존경로 재사용으로 진행했다.
  검증 범위는 개발 장면 하나이며 전행동/독립test 합격을 뜻하지 않는다.
- 12/01 추가 사용자 허용 비교: `sac_five_behavior_keep_follow_diagnostic_20261201.json`.
  개별 KEEP738b 보완은151tick 목적지·거절0, FOLLOW3352 보완은147tick 목적지·충돌0/
  거절2(REUSED)를 확인했다. 결합 설정의 회귀·같은소스 대조는 별도 보고서를 따른다.
  기존 FOLLOW 충돌과 KEEP 거절5의 과거 결과를 삭제하거나 새 학습 성과로 바꾸지 않는다.
- 신호 STOP42bc의 앞차 대기와67a4의 회피 후 KEEP 제동 문제는 남아 있다. 과거 위치로
  뒤차 속도를 추정하는 대안은 일반 제동이 늘어 결합 후보에 포함하지 않았다.
- 원본 학습의 실패505/재개1000 결과와 기존 영상은 보존한다. 상세는
  `docs/records/sac-deadline-rootcause-20261201.md` 및 웹의 resumed 실행.

## 다음 학습/평가 준비 상태

`sac_five_behavior_candidate1000_20261201.json`은 **비활성 초안**이다.
최종 joint1000 Actor만 이전하고 critic/target/optimizer/alpha/replay/이번 update counter는
새로 만드는 명시적 초기화 경로를 준비한다. 과거 Actor10000부터 다시 시작하거나
이전6008경험을 다른 실행 변환에 그대로 연결하는 resume가 아니다.

AVOID 실행 변환의 학습 설정 채택과 회귀 결과 확인 전에는 실행하지 않는다. 새 학습은
사용자가 직접 시작한다. 소스가 바뀌었으므로 과거run의 strict resume/evaluate 명령은
그대로 사용하지 않는다. 고정 체크포인트 진단은 아래처럼 모델 의미/해시를 확인하는 별도
입구를 사용하며, 새 학습이 끝난 뒤에는 그 새 실행의 설정/manifest/checkpoint로 평가한다.

### 12/01 최신 STOP 보완을 포함한 별도 초안

`configs/experiments/sac_five_behavior_finite_candidate1000_20261201.json`은 위 기존
AVOID-only 초안을 보존하며 만든 **별도 비활성 제안**이다. finite-stop 생성 목표,
물리적 FOLLOW 대상 정렬, 기존 AVOID 운동한계 보완 비교를 함께 사용한다.
KEEP/FOLLOW 잔차 실행 변환과 새로운 뒤차 예측은 포함하지 않는다.
`training_permitted=false`, 기본/학습 채택 대기다. 5,000 warmup 전이 후
최대1,000 update 설정이며, 실제 학습·새 모델 평가는 미실행이다.

로컬 `outputs/sac_deadline_rootcause_20261201/manual-finite-training-plan.json`에
사용자 수동 train/evaluate 명령과 입력 경로를 보존했다. 현재는 실행을 권하는 명령이
아니다. 두 명령의 CLI 인자는 파서로 확인했으며 새 평가 checkpoint는 아직 없다.
`manual-finite-input-check/report.json`은 입력만 확인(주행0/update0)했고,
`native-finite-transfer-audit.json`은 Actor48개 파라미터 묶음이 원본과 같고
나머지525개 상태는 새 초기화와 같음을 확인했다. 성능 검증을 뜻하지 않는다.
기존 초안의 현 설정도 `manual-input-check-current/`, `native-transfer-audit-current.json`
으로 재확인했으며 과거 해시의 감사 파일은 덮어쓰지 않았다.

### 12/01 KEEP/FOLLOW 비교를 포함한 후속 초안

`configs/experiments/sac_five_behavior_integration_candidate1000_20261201.json`은
KEEP 운동한계 잔차 탐색과 FOLLOW 같은7후보 전체검사 잔차 탐색을 포함한
**사용자가 이번1,000회 제한 학습에 적용하도록 확정한 설정**이다.
위 finite 초안과 기존 실패 기록을 보존한다. 뒤차 속도 대안은 포함하지 않는다.
로컬 `outputs/sac_integration_trials_20261201/manual-training-plan.json`에 수동 학습/평가
명령을 준비했다. 입력 확인은 주행0/update0, native Actor48개와 새 나머지 상태525개를
활성화 후 다시 확인했다. `training_permitted=true`, `default_adoption=false`이며
규약 기본 채택/전행동 성능 합격과 구분한다. 학습은 아직 시작하지 않았다.
KEEP11e6·67a4의 기존 제동 실패를 포함한다. 실제 새 학습은 사용자가 직접 실행한다.
완료된 모델과 비교 실행부는 함께 전달해야 한다.

```bash
conda activate its-merge
python -u scripts/train_sac_five_behavior.py train \
  --configuration configs/experiments/sac_five_behavior_integration_candidate1000_20261201.json \
  --manifest outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json \
  --platform cpu \
  --output outputs/sac_five_behavior_integration_candidate1000_20261201
```

학습 후 전체 개발 validation 평가(독립 test 아님):

```bash
python -u scripts/train_sac_five_behavior.py evaluate \
  --configuration configs/experiments/sac_five_behavior_integration_candidate1000_20261201.json \
  --manifest outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/latest-checkpoint.json \
  --platform cpu --all-scenes \
  --output outputs/sac_five_behavior_integration_candidate1000_20261201/evaluation-manual
```

재개/resume는 새 실행의 저장된 설정·버전과 일치하는 경우에만 사용한다. 위 train은 새 출력
디렉터리용이며 반복 실행해 이미 시작한 작업을 덮어쓰지 않는다. 학습/평가는 사용자 직접 실행이다.

## PPO 개발자가 연결할 부분

`src/integration/ppo_sac.py::PPOSACBridge`는 한 번 호출할 때 실제0.1초를 실행한다.
입력은 현재 환경의 `PPOObservation`을 받아 **한 개의 정수 인덱스**를 반환하는 함수다.
계약은 `KEEP=0 / FOLLOW=1 / MERGE=2 / AVOID=3 / STOP=4`다.
예전4행동에서 STOP=3인 모델을 그대로 넣으면 AVOID로 오인할 수 있어,
생성자에 명시한 행동 목록이5행동 계약과 다르면 거절한다.
4행동을 사용할 경우 명시적 매핑뿐 아니라 AVOID 미지원 범위 및 관측 인코더도 맞춰야 한다.

```python
from src.integration.ppo_sac import ACTION_NAMES, PPOSACBridge

# environment: FiveBehaviorEnvironment
# team_action: 팀원 PPO의 관측 변환·mask·추론을 담당하는 함수
# sac_proposer: 로딩한 SAC 모델의 (environment, token) -> WaypointProposal
# selector: 현재 설정의 command_selector
bridge = PPOSACBridge(environment, team_action, sac_proposer, selector,
                      action_names=ACTION_NAMES)
boundary = environment.reset(scenario, seed=0)
while not (boundary.terminated or boundary.truncated):
    event = bridge.step(boundary)
    boundary = event.boundary
    if event.receipt is not None and not event.receipt.accepted:
        # 거부를 성공/KEEP으로 바꾸지 말고 팀 실행기의 오류 처리로 전달한다.
        raise RuntimeError(event.receipt.reason)
    # receipt = 명령 접수 결과; boundary.feedback = 행동 진행·완료·실패
    # event.result = 실제 제어 출처·검사·종료; PPO 학습 reward/transition은 팀이 연결
```

PPO는 `needs_ppo_action`일 때만 호출한다. 수락된 명령의 새 token으로 SAC를 호출하고,
MERGE/AVOID 잠금 중에는 PPO를 다시 부르지 않는다. STOP HOLD는 SAC 경로 없이 진행한다.
PPO recurrent state/reset 및 관측 인코더, PPO 보상/transition 저장은 팀 구현의 책임이다.
이번 연결부는 이를 임의로 정의하지 않는다. STOP을 강제로 선택하는 학습용 scripted
supplier와 달리 실제 PPO 연결부는 현재 mask 안에서 팀 정책이 선택한 행동을 전달한다.

현재 팀원 PPO의 최신 코드/체크포인트·인코더 경로는 미확인이다.
`scripts/check_ppo_sac_handoff.py`는 **테스트용 행동 공급기**와 고정 SAC로 실제 Waymax
연결만 확인하며, 실제 PPO 정책 통합·성능 검증을 완료한 것으로 보고하지 않는다.
기존 `outputs/sac_deadline_rootcause_20261201/ppo-handoff-check/report.json`의 연결검증은
아래 AVOID 비교설정으로 수행한30tick이다. 이후 finite-stop 설정까지 같은 연결검증을
이미 실행한 것으로 해석하지 않는다. **12/01 후속 별도 실행**인
`outputs/sac_deadline_rootcause_20261201/ppo-handoff-finite-check/report.json`에서
finite-stop 설정도5행동 각6tick/총30tick 연결을 확인했다. 명령 접수·token·물리step·
모델 불변만 검증하며 실제PPO·장기행동완료·성능 합격은 아니다.
이30tick 중AVOID에서 PREDICTED_OFFROAD1회와 기존경로 재사용이 있었다.
이 연결검사는12/01 18:12의소스 기준이다. 후속 LP 내부오류 복구 수정은별도
Rule/SAC738b 및 SAC3146 주행으로검증했으며,최종설정채택시연결검사의소스식별자도
다시확인한다. 과거30tick을모든후속소스의연결검증으로재분류하지 않는다.
실행 설정은 모델과 함께 명시적으로 전달해야 한다.

12/01 19:38 추가 `outputs/sac_integration_trials_20261201/ppo-handoff/report.json`에서
KEEP/FOLLOW 결합 비교 설정으로5행동 각6tick/총30tick 연결을 다시 확인했다.
명령 접수·token·step·모델불변 확인, 학습0이며 **여전히 테스트용 공급기**다.
실제 팀 PPO 코드/인코더/체크포인트를 받은 뒤 통합 검증해야 한다.

```bash
python scripts/check_ppo_sac_handoff.py \
  --configuration configs/experiments/sac_five_behavior_avoid_kinematics_diagnostic_20261201.json \
  --manifest outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json \
  --checkpoint outputs/sac_five_behavior_mapped1000_20261130_resumed/checkpoints/episode-000057-update-0001000 \
  --output outputs/ppo_sac_handoff_manual_20261201
```

실제 팀 코드가 준비되면 `team_action`의 관측/행동 매핑을 연결해 고정모델로 짧게 주행한다.
SAC 학습 완료를 기다리지 않고 기존checkpoint로 먼저 통신·명령 전환을 점검할 수 있다.
