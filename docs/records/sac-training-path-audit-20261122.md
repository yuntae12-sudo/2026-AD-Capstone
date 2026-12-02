# SAC 학습·통합 경로 읽기 전용 감사

2026-11-22 23:06 KST. branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`. 시작 시 source tree에 기존 미커밋 변경이
다수 있었다. 해당 변경을 수정하지 않았다.

## 범위와 결론

학습 entrypoint부터 관측·경로 제안·검사·PD/Waymax 실행·보상/replay·SAC update·평가까지
현재 코드를 정적으로 추적했다. 테스트, 학습, rollout, 웹서버를 실행하지 않았다.

**KEEP/FOLLOW용 Pure SAC와 7-candidate hybrid pilot은 실행된 경로가 있다. 새 FiveBehavior
5행동 쪽은 환경·보상·collector·mode-balanced replay 부품은 있으나 이를 `learner.update()`와
학습 실행기·검증까지 연결하는 user-run training command가 없다. 현재 상태로는 새 5행동 SAC
학습을 시작할 수 없다.**

## 코드 경로와 현재 지원 범위

| 경로 | 입력·행동·학습 | 평가 및 범위 |
| --- | --- | --- |
| 기존 Pure SAC | `run_pure_sac_experiment.py` → `run_sac_online.py` → `Policy`의 연속 raw action `(30,2)` → `proposal_from_action`의 미래 waypoint decode → `SACPlanningEnvironment.step_waypoints`의 검사/기존경로·제동·E-stop fallback → PD control → Waymax step → 실제 전이 보상/replay → SAC update. 처음 5,000개는 자기경험 warmup, 이후 전이당 update 1회. 기본 총예산은 seed당 15,000전이(10,000 update) 이상. | fixed KEEP/FOLLOW provider만. deterministic-mean validation, 5,000전이 간격 평가·episode 경계 checkpoint. 이 runner는 `src/scripts/configs`에 미커밋 변경이 있으면 고정 source revision 요구로 시작을 거절한다. 현재 checkout은 그 상태다. |
| 7후보 hybrid pilot | `train_sac_hybrid_pilot.py run`은 seed0, 기존 actor만 이식하고 critics/optimizer/alpha/replay는 새로 초기화, 자기경험 5,000 warmup + SAC 1,000 update를 실행한다. `HybridFanSelector`가 중심 SAC 경로와 횡방향 6개 경로를 검사 순서대로 제출해 **처음 통과한 것**을 선택한다. 전부 거절되면 downstream fallback에 넘긴다. | fixed KEEP/FOLLOW, 개발 validation 3 scenes. 별도 hybrid 조건이지 pure SAC나 5행동 학습이 아니다. transition에는 제출된 fan 경로 대신 원래 Gaussian `raw_u`가 저장되고, 보상·결과는 fan이 선택한 실제 실행 상태에서 온다. 실험은 이 의미를 `policy_gaussian_before_hybrid_adapter_v1`로 명시한다. |
| FiveBehavior | `FiveBehaviorEnvironment`는 다섯 명령 후보·mask·lifecycle, SAC용 CoreObservation, 공통 검사/PD/Waymax step을 제공한다. `sac_five_behavior.py`는 `verify`, `inventory`, `status`만 제공한다. `five_behavior.py`에는 mode별 보상, transition 수집, 균형 replay primitive가 있지만 학습 loop/update/checkpoint/evaluator를 조립하는 runner가 없다. `BehaviorCollectionCounts`는 미수집 행동을 고르는 deterministic collector supplier이지 PPO 정책이 아니다. | `sac_five_behavior_v1.json`은 `IMPLEMENTED_NOT_EXECUTION_VERIFIED`. 기존 synthetic integration PASS는 real-scene 학습·주행 검증이 아니다. |

## 중요 연결 간격

1. **정책 경계:** SAC는 고수준 KEEP/FOLLOW/MERGE/AVOID/STOP을 선택하지 않는다. PPO가 선택할 행동은 새 환경의 `PPOObservation.action_mask`로 표현되고, SAC Actor는 mode command가 포함된 `CoreObservation`을 받아 연속 30×2 raw action을 만든다. 이는 waypoint decoder에서 미래 3초의 XY 경로로 변환된다. PPO 구현은 다른 팀원 범위다.
2. **데이터 manifest:** 기존 `runtime.selected_scenes()`는 `provider` 기반 `split_v2` fixed-provider manifest를 읽는다. 새 `five_behavior_scene_manifest_v1`의 각 row는 `mode`, `start_frame`, 후보 map을 갖고 `provider`가 없다. 새 manifest는 loader에 직접 호환되지 않는다. `sac_five_behavior.py inventory`도 `selected_scenes()`를 호출하며 `start_frame`을 적용하지 않고 reset한다. 따라서 선택된 신규 시작점의 train collector 연결에는 manifest adapter와 start-frame 보존이 필요하다. 현재 inventory는 STOP 목표를 route 위에 인공 주입해 검사하므로 자연 STOP 후보 성능 평가와도 다르다.
3. **학습 조립:** 실제 five-mode 수집기(`collect_decision`)는 transition을 replay에 넣지만 SAC update를 하지 않는다. 균형 replay는 다섯 mode 중 하나라도 data가 없으면 batch를 거부한다. runner가 command supplier/PPO boundary, 현재 mode가 반영된 observation, forced HOLD tick 누적, mode-balanced sample, `learner.update`, checkpoint/resume, per-mode validation을 한 번도 끝까지 연결한 실행 evidence가 없다.
4. **7 fan의 의미:** 현재 selector는 일곱 경로를 동시에 점수화해 최적 경로를 찾지 않고 결정된 순서에서 첫 검사 통과 경로를 고른다. pilot의 `policy_action_changed`는 recovery reference 변경도 포함하고, `failed_fan_ticks`는 일곱 후보가 모두 통과하지 못한 tick 수다. 이를 PPO/SAC가 7개 중 학습해 최적을 선택한 결과로 해석하면 안 된다.
5. **경험과 업데이트 상태:** 로컬 `outputs/sac_hybrid_pilot1000_20261122/report.json`은 COMPLETE지만 `qualified=false`: seed0, 5,000 warmup + 1,000 update, 6,000 valid transitions, 3,431 adapter action changes, 2,171 all-fan-failed ticks. `evaluation-progress.json`은 14/14 job 완료이나 `qualified=false`이고 총 24 개발-validation episode(3 scene × 2 mode × before/after × adapter/unadapted)다. 이는 다섯 행동 평가도 독립 test도 아니다. Notion 03의 기존 결과에서 Rule/학습전 hybrid/학습후 hybrid는 각각 4/6 성공·2/6 충돌이었고 새 학습 후 성공 추가는 없었다. 원래 SAC 출력은 1/6에서 0/6으로 악화했다. 기존 결과를 이번에 재실행하지 않았다.

## 다음 SAC 작업의 실용 순서

- 다른 채팅의 실제 MERGE·신호/표지 STOP 장면 조사 결과를 먼저 반영한다. 22:23 KST에 기록된 직전 reset inventory는 AVOID train6/validation2, traffic-queue STOP train15/validation3, MERGE0, signal/sign STOP0이며 policy step/update가 없었다. 23:05 KST에는 route/신호·표지 command 후보 경로가 수정됐고 MERGE frame57 초기화·명령 접수는 확인됐으나, 새 코드 기준 재선별/reset inventory는 진행 중이다. 따라서 직전 manifest 수를 수정된 코드의 현재 coverage로 쓰거나 전체 WOMD의 부재로 일반화하지 않는다.
- 다섯 행동 통합을 진행할 때는 별도 5-action PPO runner를 여기서 만들지 않고, 다른 팀원의 실제 action/mask/target 입력 경계에 맞춰 SAC path runner를 연결한다. 새 manifest의 mode/start-frame 의미, `collect_decision`, balanced replay, learner update, episode-boundary resume/progress, 행동별 evaluation/Rule baseline 증거가 필요하다.
- 다음 반복은 기존 7-fan pilot의 1,000 update 수를 무조건 늘리기보다, action-to-execution/selector 의미와 terminal·replay 지표를 원본 trace에서 검토한 뒤 구성한다. 새 변경을 기존 pilot 결과에 소급 적용하지 않는다.

## 확인 내역

- 읽은 코드: `scripts/run_pure_sac_experiment.py`, `scripts/run_sac_online.py`, `scripts/train_sac_hybrid_pilot.py`, `scripts/sac_five_behavior.py`, `src/training/sac/{policy,collector,replay,learner,checkpoint,five_behavior,hybrid_collection}.py`, `src/environment/five_behavior/`, `src/environment/womd_control/environment.py`, `src/planning/sac_fan_selector.py`, configs 및 기존 pilot report.
- 실행한 확인은 `git status --short --branch`, `git rev-parse HEAD`, 정적 `rg`/파일 읽기, 기존 JSON report의 read-only 집계뿐이다. pytest·benchmark·Waymax reset/step·training·evaluation·server는 미실행.
- 새 소스·설정·실험 산출물 변경 0. 이 감사 기록 외 기존 working tree는 건드리지 않았다. commit/push 0.
