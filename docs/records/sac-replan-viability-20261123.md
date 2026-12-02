# STOP·재계획 모델 원인 수정과 회귀 — 2026-11-23

상태: 구현·짧은 주행 비교 완료, **5행동 본 학습 보류**. STOP만 남은 상태가 아니다.
브랜치 `feature/yuntae-sac-training`, 기준 HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`
위 **미커밋**. 기존 변경 보존. 학습/커밋/푸시/서버 시작·재시작0.
사건은11/23 오후 KST, 정리18:11 KST. 노션 저장 확인은 마지막 절에 추가한다.

## 실제 원인과 변경

### 1. 첫 참조속도 목표가 실행 보간과 달랐다

`pd_profile`, `pd_bounded_profile`, `_forward_profile`은 5점 보간에도3점 전용
`5*p[2]`를 첫 미래 속도로 최적화했다. 실제 PD는5점 미분을 읽는다.
`interpolation.first_knot_velocity_weights()`로 세 목표식을 공통 보간과 일치시켰다.
기본3점 계수는 정확히 이전과 같으며 PD 이득·안전 한계·목적함수 가중치·보상은 바꾸지 않았다.

이전 STOP5874 tick140/MERGE21f5 tick54 기록 상태에서 실제 다음 속도와 직선 PD 모델의 차이는
약4.4e-6/7.0e-5m/s, 위치 예측 차이는0.26/0.24mm로 작았다. 목표식 불일치는
요청 참조속도1.51998/4.03923에 대해1.53887/4.05854를 만들어 덜 제동하게 했다.
수정 후 요청값을 재현했고 같은 상태의 감속은−0.691→−0.890,−1.797→−2.000m/s²였다.
직선1단계 모델에서는 다음 LP 불가능→가능으로 바뀌었다. 실제 전체 주행 결과와 구분한다.

### 2. 현재 속도만으로 미래 STOP 기하 보완을 건너뛰었다

e186 tick4는 현재 약4.5m/s이나 경로 끝에서 거의 정지한다. 기존 현재속도<2m/s 조건은
이 미래 저속 부분의 횡방향 보완을 건너뛰었다. 잔차0에서도 곡률 변화율1.2115>0.5로
거절됐고, 같은 상태에서 전체 미래 STOP 기하를 보완하면 전체 검사 통과했다.
`PredictiveStopGeometryReference`로 별도 비교했다.

그러나 실제 주행에서는 e186 충돌34→54tick으로 늦춰졌을 뿐 해결되지 않았고,
STOP5874의 거절도 늘었다. **단일 상태 통과를 전체 해결로 보지 않는다.**

STOP5874 tick100은 다른 원인이다. 기본 생성 경로는 통과하나 SAC 잔차 최대5.00mm를
더한 뒤 초기 곡률 변화율0.5232>0.5로 거절됐다. 정책 출력 문제와 생성기/검사 오류를
구분했다. 이 잔차를 삭제해 정책 성능이 개선됐다고 주장하거나 학습에 BC를 추가하지 않았다.

### 3. 다음1단계 가능성은 장기 재계획 가능성을 보장하지 못했다

수정된 목표식에서도 MERGE59tick의 현재 LP는 가능하지만 다음 LP는 불가능했다.
같은 제약에서 첫 참조속도0을 목표로 한 제동 대안은−2.451→−2.840m/s²로 더 제동하며
다음 LP를 가능하게 했다. `sac_pd_viability.py`의 opt-in 비교로 연결했다.

고정 지도/정지 거리 상한에만 적용하고, 현재 distance와 다른 시간별/외부 차량 bounds는
추가 검사를 건너뛴다(`MOVING_ENVELOPE_NOT_SUPPORTED`에는 이런 외부 bounds도 포함).
제동 대안도 다음 LP를 만족할 때만 선택하며, 둘 다 실패하면 원래 후보를 기존 검사에 맡긴다.
추가 정책 표본이나 실행7후보를 늘리지 않는다. 후보의 직선 모델이고 실제2D 안전 증명이 아니다.

실제59→60tick은 통과했지만60tick에는 다음 단계를 구할 제동 대안도 없었고61tick에
다시 실패했다. 최종 전체후보실패70은 그대로, 비상3→4로 증가했다. **미채택**이다.
한 단계의 가능성을 모든 미래의 가능성으로 과장하지 않는다.

### 4. 정지 경계 검사가 미래 차체 방향을 현재 방향으로 되돌렸다

`FiveBehaviorEnvironment._check`의 STOP/신호 경계 검사만 미래속도<0.01일 때
현재 자차 yaw를 사용했다. 공통 도로·충돌 검사/PD의 `trajectory.yaws(times)`와 달랐다.
원본 기준서§6의 정확히 상수인 정지 구간은 이전 유효 yaw를 사용한다는 규칙에도 맞지 않았다.

공통 경계 검사도 같은 trajectory pose를 사용하도록 수정했다. 목표선·마진·허용오차는
그대로다. e186 기하 비교 tick4의 **동일 XY**에서 현재방향−1.55147을 쓰면 경계11.56mm
초과였지만, 실제 미래 정지방향−1.57127을 유지하면7.89mm 안쪽이고 전체 검사OK였다.
실제 목표선 초과는 계속 거절하는 회귀를 추가했다. 향후 Rule-Based/SAC 공통 적용이며
이번 Rule-Based 전체 주행 재평가는 미실행이다.

## 실제 주행 결과

**12실행 COMPLETE,35episode/4780tick,고유9scene/10시작행동조건** 반복 개발 진단.
CPU·seed0·평균 경로·최대200tick, Actor10000 고정, 학습/replay0.
각 실행의 learner 전후 SHA 동일. 독립test/다른seed/확률표본/새 학습은 미실행.

- Actor: `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`,
  SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
- Manifest: `outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json`,
  SHA `b8eb9be59a36eacb5fced6f026d83734534ef3902c6818bbb0b9587dc85641f1`.
- 이번 비교는 고정 Actor+규칙 보조 생성기/공통 실행 수정이다. 새 SAC 정책 학습 성과가 아니다.
- 5점 보간·PD10·관측 뒤차 감속은 기존 사용자 비교 허용 범위이며 **기본 미채택**.
  새 비교 설정은 모두 `training_permitted=false`. 원래3점 기본 규약 자체는 채택 변경하지 않았다.

| 조건 | 대조/중간 비교 | 최종 `pose-*` 결과 |
|---|---|---|
| validation STOPe186 | 목표식만34tick 후방충돌,미래STOP기하만54tick 후방충돌 | 114tick RECORD_END까지 충돌 미관측. NEW99/재사용5/비상8/제동1/HOLD1·전체후보실패14 |
| TRAIN STOP5874 | 이전 정렬일치189tick ROUTE_GOAL·실패14/비상5. 목표식 수정196tick 기록끝·실패7/비상1 | 196tick 기록끝·실패22/비상3/제동10. 전역 기하 옵션은 거절을 늘렸다 |
| TRAIN MERGE21f5 | 이전42tick 합류완료→KEEP 실패69,첫거절55 | 42tick 합류완료→141tick 기록끝,실패70/비상3/제동57,첫거절60 |
| TRAIN AVOIDc6a3 | 이전72tick 회피완료→181tick ROUTE_GOAL·거절8 | 71tick 회피완료→196tick RECORD_END·거절2/비상0. 거절 감소에도 목표 도달 회귀 |
| validation AVOID67a4 | 이전120tick TASK_LOST·실패7 | 120tick TASK_LOST·실패13/비상4/제동1 |
| validation AVOID738b/e311 | 이전17/18tick 구역이탈 | 동일 CORRIDOR_VIOLATION |
| TRAIN KEEP/FOLLOW13aa | 5tick STOP 전환 후190tick 비상 | 각각195tick 기록끝·190tick 비상 유지. 순수KEEP/FOLLOW195tick 아님 |
| TRAIN STOP3164 | 목표식/기하만181tick 후방충돌 | 181tick 후방충돌·전체후보실패21/비상15/제동3/HOLD27 |

e186:37tick 정지판정→46대기→47해제→49재출발.50tick 두 번째STOP으로 전환했고,
114tick 기록끝까지 완료하지 못했다(마지막 목표거리1.987m·속도0.378m/s).
기록끝은 전체 경로 성공이 아니다. 이전3점 보간의 별도 비교에서도114tick 충돌 미관측 사례가
있었으므로 최초로 모든 STOP을 해결했다고 쓰지 않는다.

5874 최종 정지149/해제158/재출발165tick,3164 정지39/대기48/해제75/재출발77tick.
원래3점 STOP5874의189tick 목표·거절0은 과거 결과이며 이번에 회복한 것이 아니다.

## 검증과 재현

- 최종 **113pytest 통과**, `pytest-final-pose.txt`. 실제 보간의 첫 속도·PD 감속,3점 동일성,
  모델scope 복원,다음1단계 가능성/외부bound 처리,정지방향 일치/진짜 초과 거절,
  기존5행동·계약·수집 회귀를 포함한다.
- Node 웹 검사 **20통과**, `node-tests.txt`.
- 초기 분석에서 존재하지 않는 checker 파일명을 포함한 `rg` 호출2회는 파일 없음으로 exit2;
  실제 코드 위치를 찾아 읽었다. 실험 실패나 통과 분모에는 포함하지 않는다.
- 실행 중인 사용자 학습/평가/서버를 종료하지 않았다. 짧은 진단 실행은 모두 foreground로
  관리했고, 종료 시점에 추가 학습/진단을 백그라운드로 남기지 않는다.

로컬 산출물 루트 `outputs/sac_replan_viability_20261123/`:
`summary.json`/`outcomes.json`/`reproduction-commands.txt`,각 실행의
`plan.json/report.json/context.jsonl/decisions.jsonl/ticks.jsonl`.
목표식 근거 `objective-comparison.json`,1단계 한계 `recursive-probe.json`/
`one-step-horizon-limit.json`,잔차/기하 분리 `geometry-probe.json`,정지방향 대조
`stop-heading-probe.json`/`stop-heading-checked.json`,최초 실패 `remaining-failures.json`.
직선 진단/단일 상태 검사 횟수를 실제 주행35episode에 합치지 않았다.
`source-before/`는 목표식 수정 전4개 파일의 로컬 사본이며 전체 저장소 스냅샷은 아니다.

실행 config는 `configs/experiments/`의
`sac_five_behavior_pd_objective_trial.json`,
`sac_five_behavior_predictive_stop_geometry_trial.json`,
`sac_five_behavior_one_step_feasibility_trial.json`,
`sac_five_behavior_stop_pose_consistency_trial.json`으로 분리했다.
같은 config를 나중 소스에서 재실행하면 공통 수정도 적용되므로 보고서의 당시 source SHA를
반드시 함께 본다. 이전 결과 파일을 덮어쓰지 않았다.

재현 예시(아래 새output 자체는 미실행, 학습 명령 아님):

```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_stop_pose_consistency_trial.json \
  --manifest outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json \
  --context-trace --ticks 200 --split validation --modes STOP \
  --conditions e1869bfa31744623:82:STOP \
  --output outputs/sac_stop_pose_user_recheck
```

## 다음 작업

1. `pose-validation` e186의34tick 잔차/운동 한계 거절과50tick 두 번째STOP 접근을 대조한다.
   이번 경계방향 오류 수정으로 해결한 부분과 남은 속도·정지 목표 추종 문제를 분리한다.
   `pose-regression`3164의77tick 재출발 이후 지도 끝/뒤차 접근은 계속 미해결이다.
2. `one-step-train` MERGE59→60→61tick에서, 한 단계만 가능한 상태를 왜 선택하는지 검토한다.
   동일3초 후보 표현/실제PD 앵커/정지까지 이어지는 제어 가능성을 대조한다. 한 단계 검사
   횟수만 무작정 늘리거나 거리 여유를 임의로 줄이지 않는다. 규약 변경이 필요하면 먼저 설명·동의.
3. STOP5874의잔차 이후 거절과 목표 지연,AVOIDc6a3의거절 감소/목표 회귀를 함께 판단한다.
   새 학습 전에 모든 정책 출력을 완벽하게 만들자는 뜻이 아니라, 실행 오류와 학습할 잔차
   문제를 구분하려는 단계다. 유효한 생성기 결과에 다시 잔차를 더하는 효과도 명시적으로 평가한다.
4. AVOID738b/e311 후속LP불능·구역이탈과MERGE validation0이 남는다. 단일 설정의5행동 회귀,
   개발validation→다른seed/확률표본→동일 Rule-Based 비교 후 채택/사용자 직접 학습 명령을 정한다.

웹 입구 `http://localhost:8765/?run=sac_five_behavior_joint_train_20261122#joint-readiness`.
새 비교는 같은 Actor의 보완 비교이며 Rule-Based 대조나 학습 전후 영상으로 이름 붙이지 않는다.

## 저장·웹 반영 확인 (2026-11-23 18:15 KST)

- 실제 기존 웹에서 47비교세트/67GIF/139근거링크 정상 로딩, JS오류0·390px 가로넘침0.
  `web_qa.py` 통과와 `web-replan-viability.png` 화면 확인. 기존 서버PID23564 유지.
- 노션 첫 화면·02·03·04를 갱신한 뒤 각각 다시 읽어18:15 기록·수치·미채택 상태를 확인했다.
  상세3페이지의 기존 본문 전체가 보존되고 새 제목은 각각1회이며, 첫 화면의4개 하위페이지도 유지됐다.
  [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
  [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802),
  [03 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1),
  [04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32).
- 최종12run COMPLETE·35episode/4780tick, 각 learner 전후 SHA 및 원본 Actor 파일 SHA 동일 확인.
  새 학습/평가 프로세스 없음, HEAD 변경/커밋/푸시/서버 시작·재시작0.
