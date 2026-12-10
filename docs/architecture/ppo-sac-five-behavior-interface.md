# PPO–SAC 5행동 인터페이스 기준표

> **2026-12-05 상태 구분:** 아래 내용은 해당 작성 시점의 설계·실험·구현 기록이다.
> 현재 팀 PPO best021은 5행동 PPO→SAC→PD 경로에 통합돼 있으며 성능 합격은 별도다.
> 종료한 ITS·KEEP/FOLLOW 전용 명령과 제거된 설정은 현재 실행 안내로 사용하지 않는다.
> 현재 수정 위치는 [Framework](framework.md), 실행·모델 전달은
> [PPO 인계 안내](../onboarding/ppo-best021-handoff.md), 과거 소스는
> [복원 안내](current-and-historical.md)를 따른다. 아래 당시 결과·제약은 보존한다.

## 당시 기록

2026-11-30 후속: 현재 계약을 사용하는 실제 추론 연결부 `PPOSACBridge`와
[통합 실행 안내](ppo-sac-integration-quickstart.md)를 추가했다. 팀 PPO 체크포인트·관측
인코더 연결은 아직 미확인이다. 아래11/22의 미합의 항목은 팀 합의로 간주하지 않는다.
AVOID는 이후 사용자 확정된 `safe_evasion_v2`에 따라 추월 없이 안전 회피로 완료할 수 있다.
아래 과거표의 ‘대상 통과’ 조건을 현재 필수 완료 조건으로 해석하지 않는다.

작성: 2026-11-22 KST. **코드에 존재하는 계약을 정리한 팀 검토안**이다. 아직 PPO 네트워크 연결과 팀원 합의가 확인되지 않았으므로, 이 문서는 팀 승인 완료나 성능 검증으로 볼 수 없다.

## 코드에서 확인한 현재 계약

`src/contracts/planning.py::Maneuver`와 `PPOObservation`의 index는 고정이다.

| index | 행동 | 환경이 채우는 대상 정보 | 현재 후보 자격 |
| ---: | --- | --- | --- |
| 0 | KEEP | 현재 경로·차로 | 항상 후보 |
| 1 | FOLLOW | 실제 차량 ID, 기준 시간간격 1.5초, 최소 간격 3m | 관측된 선행 차량이 있을 때 |
| 2 | MERGE | 실제 목표 차로 ID, 선택 방향, 목표 경로 corridor, 가능한 앞/뒤 차량 ID | 연결된 목표 차로와 현재 gap 검사가 통과할 때 |
| 3 | AVOID | 실제 장애물 차량/객체 ID, 목표 차로 ID, 방향, corridor, 가능한 앞/뒤 차량 ID | 전방 경로 방해물 및 안전한 인접 차로가 있을 때 |
| 4 | STOP | 월드 좌표 정지 목표 `[x, y, yaw]` | 현재 지도 신호/표지 또는 외부 정지 목표가 있을 때 |

행동 결정 시점에는 `PPOObservation`이 관측 token, 기존 core 관측, 후보 명령 `(5, 19)`, 각 필드 mask, 대상 agent/lane의 **관측 배열 slot**, 5개 action mask와 후보 token을 제공한다. PPO는 mask가 참인 후보만 골라야 한다. 배열 slot은 Waymo actor ID나 lane feature ID가 아니다.

현재 호출 형태는 `select(action_index, observation_token)`이다. 즉 PPO가 내는 값은 **0–4의 행동 index**이고, 차량·차로·정지 pose는 환경이 현재 관측에서 만든 후보와 token으로 결합한다. 임의의 target ID나 target pose를 PPO가 직접 조립하는 입력은 아니다. 명령은 token revision으로 상태와 묶고 `EXECUTE`로 제출한다. `PREPARE`와 `CANCEL`은 현재 구현에서 거절한다.

`configs/experiments/sac_five_behavior_v1.json`의 명령 갱신 간격은 5 tick(0.5초)이다. MERGE/AVOID가 수락되면 환경이 완료 또는 실패까지 `COMMITTED`로 잠그고, STOP 접근/HOLD 중에는 PPO 결정을 받지 않는다. STOP 완료 후 원인·앞 공간 검사를 환경이 수행해 KEEP 또는 FOLLOW로 재개한다. 이는 현재 초기 구현 설정이지 검증된 성능 기준은 아니다.

## 행동별 payload와 완료·실패 응답

명령 후보는 `CommandDraft`의 공통 필드로 전달된다: `maneuver`, `route_id`, `source_lane_id`, `target_lane_id`, `target_agent_id`, `target_pose_world`, `direction`, `desired_speed_mps`, `time_gap_s`, `minimum_gap_m`, `preferred_front_id`, `preferred_rear_id`, `allowed_corridor_id`, `binding_policy_version`.

| 필요한 내용 | 현재 계약 필드·응답 |
| --- | --- |
| FOLLOW 대상 | `target_agent_id` 실제 actor ID; 관측의 `candidate_agent_slots`는 배열 slot만 가리킴 |
| MERGE 목표 | `target_lane_id` 실제 map feature ID 및 `allowed_corridor_id`; `candidate_lane_slots`는 배열 slot만 가리킴 |
| AVOID 대상·차로 | `target_agent_id`, `target_lane_id`, `direction`, `preferred_front_id`, `preferred_rear_id` |
| STOP 목표 | `target_pose_world=[x,y,yaw]` (world frame) |
| 명령 접수 | `Receipt(request_id, accepted, reason, active_command_id, revision)`; accepted는 접수 여부이지 행동 완료가 아님 |
| 진행·완료·실패 | `ExecutionFeedback(stage, active_command_id, accepted, execute_authorized, proposal_valid, source, reason, reconsider_event, progress, completed)` |
| episode 종료 | `Boundary.terminal_reason`로 `COLLISION`, `OFFROAD`, `TASK_LOST`, `TIME_LIMIT` 등 별도 전달 |

팀원이 PPO trainer를 연결할 때, action 선택 시점의 Receipt와 이후 maneuver lifecycle을 구분해 replay/보상에 넣어야 한다. `COMMITTED`는 아직 성공이 아니며 `COMPLETED` 또는 종료/실패 원인이 최종 결과다. STOP의 `HOLD`는 완료 후에도 원인이 남아 있을 수 있어, 정지 완료와 재출발 완료를 같은 이벤트로 합치면 안 된다.

## 팀과 확인할 미결 항목

1. **PPO 출력 범위:** 현 코드대로 행동 index만 출력하고 target은 환경이 결정하는지. PPO가 목표 차로·대상 actor까지 선택하게 하려면 별도 action schema와 mask가 필요하다.
2. **STOP 원인·재개:** 현재 `CommandDraft`에는 정지 원인과 `resume_mode`가 없다. 지도 신호/표지 정지는 환경이 관리하고, 외부 정지는 `set_stop_goal(..., reasons, resume)`로 주입한다. 팀이 어떤 입력에서 정지 목표·해제 원인을 제공할지 정해야 한다.
3. **전환 시점과 크레딧:** 행동 선택은 0.5초 경계지만 MERGE/AVOID는 완료까지 고정되고 STOP은 HOLD 및 자동 재개를 거친다. PPO의 한 transition을 접수 시점에 닫을지, `COMPLETED`/`FAILED`까지 누적할지 학습기와 맞춰야 한다.
4. **거부·실패 피드백:** masked action은 PPO가 선택하면 안 된다. token 만료/잠금 등 접수 거부는 `Receipt`; 경로 거절은 `ExecutionFeedback.proposal_valid/reason`; maneuver 실패/episode 실패는 stage와 `terminal_reason`으로 구분한다.
5. **버전:** 현재 공통 DTO는 schema 3이지만 5행동 관측 의미 버전은 `schema3_five_behavior_signals_execution_v1`이다. 기존 PPO weight/replay와 자동 호환되지 않는다.

이 항목들은 팀 검토 전까지 **미결**이다. 담당자에게 메시지를 보내거나 합의를 대신 확정하지 않았다.

## 구현되지 않은 연결

현재 구현은 5행동 후보·mask·명령·feedback을 제공하는 `FiveBehaviorEnvironment`다. 실제 PPO actor/checkpoint, PPO→환경 실행기 연결, PPO 전이/보상 저장, 실제 장면에서의 5행동 성공 평가는 아직 이 계약만으로 확인되지 않았다. 구현·실행·성능 상태를 각각 별도로 기록한다.

## PPO handoff 회의 질문지 — 2026-11-22

아래는 팀에 확인할 질문이다. 현재 코드 동작은 왼쪽에 사실로 적고, 결정이 필요한 내용은 팀 답변 전까지 `미합의`로 둔다. 이 문서만으로 PPO 구현 방향이나 보상 규약을 확정하지 않는다.

| 주제 | 현재 코드에서 확인한 사실 | 팀에서 답할 질문 | 상태 |
| --- | --- | --- | --- |
| 행동 출력 | `select(action_index, observation_token)`은 index와 현재 observation token을 받는다. 환경이 해당 index의 `CommandDraft` 후보를 선택한다. | PPO는 0–4 행동 index만 출력할까, 아니면 목표 차량·차로까지 고르는 계층형 출력을 맡을까? | 미합의 |
| 후보·대상 binding | `action_mask`가 참인 행동만 선택할 수 있다. 현재 후보는 행동별로 환경이 만들고 실제 actor/lane ID를 binding한다. 관측의 candidate slot은 배열 slot이지 world ID가 아니다. | PPO가 행동 안에서 여러 target 중 하나를 선택해야 하는 요구가 있는가? 있다면 target mask·token·출력 형식을 누가 추가할까? | 미합의 |
| 결정 주기와 transition 길이 | 일반 PPO 결정 경계는 5 tick(0.5초). MERGE/AVOID는 완료·실패 전까지 `COMMITTED`; STOP 접근/HOLD 중에는 PPO 결정을 받지 않는다. | 학습 transition은 매 결정 경계에서 닫을까, 완료/실패까지 누적할까? 가변 길이면 실제 tick 수 `Δt`에 따른 discount를 어떤 PPO runner 규약으로 계산할까? | 미합의 |
| STOP 원인·재개 | STOP 후보에는 world-frame 목표 pose가 있지만 `CommandDraft`에는 stop cause와 `resume_mode`가 없다. signal/sign/traffic 원인과 해제, KEEP/FOLLOW 재개는 환경이 관리한다. | STOP을 PPO의 명시적 선택으로만 취급할까, 환경 safety override도 허용할까? 원인·해제·재개 mode를 PPO 관측과 transition에 어떤 필드로 전달할까? | 미합의 |
| 결과와 credit assignment | `Receipt.accepted`는 명령 접수만 뜻한다. 이후 `ExecutionFeedback.stage/progress/completed/reason`과 `Boundary.terminal_reason`이 실행 결과를 나타낸다. 경로 제안 거절은 command receipt와 별도다. | PPO가 접수 거절, 경로 거절, 행동 실패, episode 종료를 각각 어떻게 저장하고 reward/cost credit에 반영할까? | 미합의 |
| 목적함수 경계 | FOLLOW의 기본 1.5초·3m는 현재 lower-level 목표/보상 계약이며 hard collision 검사와 구분된다. PPO 행동 목표의 보상·제약은 현재 별도 PPO 연결에서 확인되지 않았다. | 상위 PPO의 행동별 보상·비용은 누가 정의하며 SAC 경로 품질과 어떤 이벤트를 공유할까? | 미합의 |
| 버전·호환성 | 관측 의미 버전은 `schema3_five_behavior_signals_execution_v1`이다. 기존 PPO weight/replay와 자동 호환된다고 볼 근거가 없다. | PPO가 소비할 관측 버전과 checkpoint/replay 전환 정책을 무엇으로 고정할까? | 미합의 |

### 회의 후 기록할 결정

답변을 받으면 아래 필드를 채워 설계 제안과 채택 결정을 구분한다. 결정 전에는 PPO runner·replay에 미합의 해석을 하드코딩하지 않는다.

| 항목 | 팀 결정 | 담당 | 결정일·적용 버전 |
| --- | --- | --- | --- |
| PPO 출력과 target 선택 | 미정 | 미정 | 미정 |
| transition 종료·duration discount | 미정 | 미정 | 미정 |
| STOP cause / release / resume 입력 | 미정 | 미정 | 미정 |
| Receipt·ExecutionFeedback·terminal 결과의 reward/cost mapping | 미정 | 미정 | 미정 |
| PPO 관측·checkpoint 호환성 | 미정 | 미정 | 미정 |

## 실장면 행동·전이 평가표

이 표는 **실행할 평가 계획**이지 현재 성능 결과가 아니다. 각 행의 통과 기준 숫자는 팀·프로젝트가 확정하기 전까지 비워 둔다. `configs/experiments/sac_five_behavior_v1.json`의 dwell, timeout, 위치/속도 허용치는 초기 구현 설정이며 안전 보증이나 최종 연구 수락 기준으로 쓰지 않는다.

| 평가 사례 | 장면·명령 조건 | 반드시 기록할 증거 | 판정할 결과 |
| --- | --- | --- | --- |
| KEEP | 진행 가능한 route 및 감속/정지 필요 장면을 분리 | scene/split/start frame, route·lane ID, action mask, 선택 index/token, progress, proposal valid/reason, 실제 control source | route 진행 또는 종료 사유, collision/off-road/corridor 위반, 제동·E-stop 개입 |
| FOLLOW | target이 현재 route 앞에 있는 장면. target actor ID와 선택한 candidate가 같은지 확인 | target ID, 최소 gap, time gap, front/rear 상대 속도, 제안/실행 경로와 거절 사유 | 추월 여부, 최소 간격, FOLLOW 목표 간격 오차, 완료·target loss/episode 실패 |
| MERGE | 실제 연결 지도·횡단 가능한 경계·안전한 앞뒤 gap이 함께 있는 장면 | source/target lane ID, 물리 연결·corridor, front/rear ID·간격, 후보 mask, `COMMITTED` duration, stage/progress/reason | 목표 차로 진입·방향 정렬·완료 dwell, timeout/실패 원인, merge 후 KEEP 전이 |
| AVOID | 대상 장애물과 후보 회피 차로가 실제로 관측되는 장면. 양측 가능/한쪽만 가능/양측 불가를 구분 | target actor ID, 방향·target lane, 주변 8영역 객체, mask, 앞뒤 간격, 7 fan 후보별 선택·거절 reason | 대상 통과, collision/off-road, 불가 시 mask/STOP·fallback 동작, 완료·실패 이유 |
| STOP: 정체 | 현재 차로의 저속 선행 차량과 충분/불충분한 정지 여유를 분리 | target ID·속도·거리, STOP 목표 pose, 원인·정지 위치 오차·속도, HOLD tick, clearance 시각·resume mode | 정지선/목표 overshoot, 정지 완료와 HOLD, 원인 해소 후 KEEP/FOLLOW 재출발 성공 여부 |
| STOP: 신호·표지 | 정체 STOP과 별도 장면군으로 관리 | signal/sign ID·상태·현재 관측 시각, stop cause, 정지선 거리, HOLD 원인·해제 근거 | 적색/주의/unknown에서 정지 준수, 허용 상태 전환 뒤 해제, 남은 원인이 있으면 HOLD 유지 |

### 명령 전이 사례

| 전이 | 준비할 장면/사건 | 확인할 수신·실행 순서 | 결과로 남길 값 |
| --- | --- | --- | --- |
| KEEP ↔ FOLLOW | 선행 차량 출현·이탈 또는 유효 target 변경 | mask/token → 선택 index → Receipt → 실행 중 새 boundary의 target/mask | target binding, 추월, 간격 변화, 전이 시각·실패 사유 |
| MERGE → KEEP | merge 후보가 열린 장면에서 target lane 변경 명령 | Receipt → `COMMITTED` → 성공 시 `COMPLETED` 및 환경의 KEEP binding. 실패 시 기록된 `FAILED`/terminal·recovery 상태를 확인하며 KEEP을 가정하지 않음 | 완료 tick/dwell, 실패·timeout, 최종 lane, transition credit 구간 |
| AVOID → KEEP | 고정 대상 장애물이 회피 corridor에 들어오는 장면 | Receipt → `COMMITTED` → 성공 시 대상 통과 후 `COMPLETED` 및 KEEP binding. 실패 시 명시된 실패/terminal 상태를 기록하며 자동 KEEP을 가정하지 않음 | 선택 방향, target pass, 충돌·최소 gap, 완료·실패 tick |
| STOP → HOLD → KEEP/FOLLOW | traffic·signal·sign 원인별로 분리하고, 해소/미해소 조건 포함 | STOP 선택/접수 → 목표 정지 → HOLD forced ticks → 원인·앞 공간 재확인 → 실제 resume mode 관측 | stop 완료와 episode 성공을 분리, hold ticks, cause release, 재출발 시간·성공/실패 |
| mask 밖 선택 / command lock | 현재 `action_mask=false` 또는 MERGE/AVOID committed 중 변경 요청 | 잘못된 index/token 요청 → Receipt/rejection 또는 고정 command 상태 → 다음 유효 boundary | 거절 종류와 상태 보존, 무효 action이 replay에 저장되지 않았는지 |

### 공통 로그와 지표 분모

| 구분 | 로그/집계 항목 | 분모 |
| --- | --- | --- |
| 재현 식별 | branch/HEAD, observation semantics, config+override, seed, split/group, scene ID, start frame, model/checkpoint ID | 고유 scene 수와 실행 episode 수를 따로 기록 |
| decision/command | decision tick, observation token, action mask, 선택 index, 실제 `CommandDraft`의 world IDs, Receipt accepted/reason, active command ID | command 요청 수 및 mode별 요청 수 |
| 경로·제어 | 각 결정의 SAC raw action과 7 후보별 검사 결과/reason, 선택 경로, `proposal_valid`, source(BRAKE/EMERGENCY/HOLD/NEW/REUSED), brake/E-stop | 경로 proposal 수, 실행 tick 수를 구분 |
| lifecycle | stage 변화, progress, completed, reason, HOLD ticks, 실제 command 종료 시점, 다음 boundary token/mask | command instance 수 및 전이 사례 수 |
| 주행 안전·목표 | terminal reason, collision/off-road/corridor violation, route/task completion, STOP 목표 오차, FOLLOW gap, MERGE/AVOID target 통과 | episode 수와 mode command 수를 따로 집계 |
| 성능 요약 | mode별 성공·실패·접수거절·경로거절·제동·E-stop 비율, completion time, progress, gap/정지 오차 분포 | 비율의 분자·분모를 함께 표시; proposal 거절률은 proposal 기준 |

- 개발 train/validation과 독립 test를 분리한다. 현재 scene 재선별은 bounded 개발 자료이며 `scenario_fallback_overlap_unverified`; 같은 scene의 여러 start frame이나 mode를 독립 scene으로 세지 않는다.
- reset/action mask 통과, synthetic integration pass, 원본 로그에서 관찰한 차량 이동, 실제 제어 episode 성능은 서로 다른 증거다. 각각 별도 행/상태로 기록한다.
- 같은 scene/split/seed/start frame에서 Rule-Based와 PPO/SAC를 비교할 때는 상위 명령·경로 checker·PD/제동 조건을 맞추고, 명령 공급자가 다른 경우 그 차이를 별도 조건으로 표시한다.
- 숫자 수락 기준은 아직 미합의다. 초기에는 원시 수치·분포와 실패 사유를 보고하고, 반복 결과를 본 뒤 팀이 통과선을 정한다. 안전검사 완화로 실패율을 낮춰 합격 처리하지 않는다.

## 기존 PPO 코드와 5행동 계약 호환성 감사 — 2026-11-22

이 절은 현재 checkout의 기존 PPO 경로를 읽어 대조한 결과다. 코드/설정·학습·checkpoint를 변경하거나 실행하지 않았다.

| 항목 | 기존 PPO 경로 | 새 FiveBehavior 계약 | 연결 영향 |
| --- | --- | --- | --- |
| action 개수와 ID | `src/environment/behavior_action.py`: 4개. `0 KEEP, 1 FOLLOW, 2 MERGE, 3 STOP`; `AVOID` 없음 | `Maneuver`/`PPOObservation`: 5개. `0 KEEP, 1 FOLLOW, 2 MERGE, 3 AVOID, 4 STOP` | action 3/4 의미가 다르므로 기존 PPO 출력 index를 새 환경에 그대로 전달하면 안 된다. 새 head와 명시적 version/mapping이 필요하다. |
| Actor/Critic 입력 | `src/policies/ppo/networks.py`: Actor와 Value 각각 14D 입력, hidden `(256,64,32)`. PPO config도 `observation_dim: 14` | `CoreObservation`은 고정 feature·field/item masks를 포함하고 flatten feature만 5,975개. `PPOObservation`에는 여기에 candidate command/field mask, agent/lane slots, action mask, candidate token이 추가된다. | 14D 기존 encoder가 새 입력 계약을 소비하지 못한다. 새 encoder/feature selection 및 Value 입력 설계가 필요하다. |
| Action mask | 기존 `distribution.sample_action(logits)`와 `PPOPolicy.act()`는 4-way unmasked categorical. `BehaviorAction` 주석은 기존 경로에서 masking을 추가하지 않는다고 명시 | 새 관측은 5개 `action_mask`를 강제하며 닫힌 action/token 선택은 contract error다 | masked logits가 sampling·log-prob·entropy·PPO update/KL에서 일관되게 적용되어야 한다. 기존 `Transition`에는 observation별 action mask 저장 필드가 없다. |
| 환경·출력 의미 | `scripts/train_ppo.py` → `src/training/rollout.py` → `MergeEnvironment`; PPO는 behavior action을 내고 기존 `BehaviorExecutor`/Frenet-MPC 경로로 연결 | `FiveBehaviorEnvironment`는 action index를 현재 `CommandDraft` 후보에 binding하고 SAC의 3초·30점 경로/PD 실행 입력과 lifecycle을 사용 | PPO를 새 환경에 연결하는 runtime adapter, command/target binding 및 low-level SAC 호출이 아직 필요하다. 기존 PPO 실행기만 교체해서 연결되는 형태가 아니다. |
| 시간·transition | 기존 rollout은 물리 tick마다 14D observation/value/reward를 저장하고 `merge_committed` 시 `policy_mask=0`; GAE는 설정 gamma/lambda를 tick 단위로 적용 | 새 계약은 일반 decision을 5tick(0.5초)마다 받고 MERGE/AVOID commit, STOP/HOLD 중 선택을 막는다 | per-tick critic trajectory+decision mask로 유지할지, 가변 duration macro transition으로 바꿀지 결정해야 한다. 경계·discount·reward aggregation이 현재 handoff 미결 질문이다. |
| 보상·체크포인트 | 기존 `configs/reward.yaml`과 PPO checkpoint는 MERGE dataset/schema, Frenet-MPC downstream 및 4-action/14D 기준 | 새 action/output/observation semantics는 다르고 `FiveBehaviorEnvironment`용 PPO reward 연결도 없다 | 기존 checkpoint·replay를 새 contract에 직접 이어 붙일 수 있다고 가정하지 않는다. 보상 변환/가중치 이식 여부는 별도 승인·검증 대상이다. |

### 감사 결론

**기존 PPO 모델은 새 5행동 계약에 plug-in 호환되지 않는다.** 이는 PPO 알고리즘 자체의 부적합을 뜻하는 게 아니라 현재 PPO 구현·훈련 자료의 action/observation/environment 계약이 다르다는 뜻이다. 따라서 팀에서 먼저 선택할 갈림길은 다음 두 가지다.

1. 기존 PPO를 확장해 5개 action, 새 observation encoder/action mask, FiveBehavior–SAC 실행기를 지원하고 새 schema 기준으로 학습한다.
2. 기존 4-action PPO는 MERGE/Frenet-MPC 기준선으로 보존하고, PPO–SAC 프로젝트의 상위 PPO는 별도 5-action 모델·runner로 정의한다.

어느 쪽도 아직 팀이 확정하지 않았다. 특히 기존 checkpoint의 첫 층/출력 head가 다른 차원·의미를 가지므로 그대로 재사용한다고 약속하면 안 된다. 다음 단계는 MERGE 장면 조사와 별도로 이 선택을 팀이 확정하고, 선택한 쪽의 encoder/action/reward/transition adapter 요구를 분리해 기록하는 것이다.
