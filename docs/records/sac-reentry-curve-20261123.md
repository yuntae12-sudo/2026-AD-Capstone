# STOP 재진입·곡선 재출발과 후속 행동 재검증 — 2026-11-23

## 기준

branch `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` 위 **미커밋**.
고정 Actor10000 SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
CPU, seed0, 평균 경로, 최대200tick. 모든 설정 `training_permitted=false`, 학습/replay 삽입0.
사용자 승인 범위는 공통 PD·관측 뒤차 감속의 **별도 비교**이며 기본 채택이 아니다.
기본 PD6/CV, 7후보, 보상, 충돌0.3m·도로0.1m·운동 한계를 보존했다.
코드/설정/실험을 커밋·푸시하지 않았고 학습·웹 서버를 시작/재시작하지 않았다.

이번 로컬 산출물은 `outputs/sac_reentry_curve_20261123/`에 있다.
아래 반복 진단은 독립 성공률 표본이 아니며, SAC 가중치 학습 개선과 구분한다.

## 원인과 보완

1. **STOP 재진입 대상:** e186의 앞차22는 차로 밖으로 빠져나가면서 일부 차체가 차로를
   점유하지만, 기존 `_lead`의 차체 완전 포함 검사에서 빠졌다. FOLLOW 대상은 먼 정지차38,
   현재 방해 차량은22로 달라져 해제35tick과 동시에 움직이는22를 기준으로 새 고정 STOP이 발급됐다.
   별도 `experimental_lead_binding=lane_occupancy_v1`은 실제 차체/도로 교차 면적이 있는
   같은 방향 앞차를 유지한다. 안전검사 또는 자차 도로 포함 기준을 바꾸지 않았다.
   수정 후35tick FOLLOW →38tick 재출발 →50tick 실제 남아 있는 정지차38 대상 STOP이다.
2. **곡선 정지·재출발:** v24는 정지한 뒤에만 방향을 고치던 것을 저속 정지 접근에도 적용했다.
   재출발은 가능해졌지만 2ms LP 격자가0.01m/s 직전의 곡률 변화율 극값을 놓쳤다.
   실제 실패값0.50~0.64는 hard limit0.5를 넘었다. v25는 속도 다항식의 근을 이용해
   경계 부근 제약 시점을 추가한다. 기존 실패6시점의 운동 한계 검사를 통과했고 실제 전체
   주행에서 거절/비상0·재출발·목표 도달을 확인했다. 검사 기준과 실제 anchor는 그대로다.
3. **뒤차 접근 여유:** v23의 traffic STOP 목표 허용 범위 내 여유는 뒤차가 감속한다고
   추정되는 동안만 적용됐다. 실제 뒤차가 다시 접근할 때 여유가 사라지는 것을 확인했다.
   v26은 현재 뒤차의 접근 방향·차로 겹침으로 목적을 정해 감속 추정 부호와 분리한다.
   신호/표지 STOP은 제외하고 기존1m 목표 범위·충돌 검사·예측은 유지한다.

관련 구현: `src/environment/five_behavior/{environment,obstruction}.py`,
`src/planning/sac_lateral_profile.py`, `sac_pd_reference_v24.py`~`v26.py`,
`scripts/validate_sac_transfer_drive.py --context-trace`, `scripts/sac_drive_context.py`.
현재 상태·PD memory·명령·대상은 각 실행의 `context.jsonl`로 확인할 수 있다.
이 기록은 진단 전용이며 정책의 미래 입력이 아니다.

## 바인딩과 재현성

원래 manifest SHA `0d536ac94b00db7b62ce8a86eb16049f77ccd5e6e0c7e860221d2eeda7d0f2fe`를 보존했다.
선행차 바인딩 변경 후 이전 manifest를 사용한 `lead-occupancy`, `aligned-approach`는
명령/대상 변경을 감지해 **주행0으로 실패**했다. 차단을 우회하지 않고 별도
`outputs/sac_lead_occupancy_rebound_20261123/manifest.json`에47회 실제 reset으로
111조건을 재바인딩했다(제외0). 이 파일은 기존 학습 manifest에 덮어쓰지 않았다.
격리 곡선 비교는 기존 바인딩·PD10·CV를 유지했고, 재진입/최종 회귀는 새 바인딩과
승인된 PD10·1초 뒤차 감속 예측 비교 설정을 쓴다. 두 그룹을 동일 설정 표본으로 합치지 않는다.
각 `report.json`의 `versions`, `initialization`, 설정 SHA가 실행 당시 근거다.

## 핵심 실제 결과

| 장면/실행 | 결과 | 해석 |
| --- | --- | --- |
| TRAIN5874 / curve-baseline v21 | 196tick RECORD_END, 비상7, 전체후보실패19, 재출발0 | 기존 실패 재현 |
| 같은 조건 / curve-aligned-isolated v24 | 196tick ROUTE_GOAL, 비상3, 전체후보실패9, 재출발172tick | 접근 보완만으로는 거절 잔존 |
| 같은 조건 / curve-threshold-isolated v25 | 189tick ROUTE_GOAL, NEW189, 거절/비상0; 정지판정157/해제166/재출발171 | 이1조건에서 개선 확인; 정지는 기존 위치/속도 허용 기준이며 정확한0속도 보장과 다름 |
| validation e186 / reentry-baseline v23 | 66tick 후방충돌 | 기존 실패 재현 |
| 새 바인딩 / lead-occupancy-rebound v23 | 107tick 후방충돌, 재출발38tick, 비상26 | 잘못된 즉시 재진입 개선, 충돌 지연은 성공 아님 |
| 새 바인딩 / approaching-rear-stop v26 | 114tick RECORD_END, 충돌 미관측, 비상15, 전체후보실패17 | 두 번째 STOP 완료 미확인·종료 이후 안전 미검증 |
| validation82b9 / v26 | 195tick RECORD_END, NEW195, 정지/해제/재출발 확인 | 이전v18의194tick ROUTE_GOAL과 달라 전체 성공으로 기록하지 않음 |
| validation738b / v26 | 156tick RECORD_END, NEW155/REUSED1, 비상0 | 정지146/해제155, 재출발 관측시간 부족 |
| TRAIN3164 / rear-stop-recheck v24 | 183tick 후방충돌, 비상19 | 지도 끝/접근 차량 문제 미해결 |

최종 v26 TRAIN3조건 회귀도 완료했다. 5874는189tick NEW189·거절/비상0·목표 도달을
유지했다. 3164는183tick 후방충돌·비상19·전체후보실패23으로 미해결이다.
13aa는135tick RECORD_END·비상0·전체후보실패3(REUSED3)이며 실제 재출발66tick이지만
STOP 해제/재진입을 반복했다. e186 대상 선정 보완을 모든 STOP 재진입 문제의 해결로
일반화할 수 없다. 동일 v26 최종 회귀는 TRAIN3+validation3, 고유6조건이다.

최종 집계: **10실행 COMPLETE + 바인딩 차단 FAILED2(주행0),20episode/2718tick,
고유13scene·14시작행동조건**이다. 완료10실행의 learner 전후 SHA는 모두 동일하다.
새 rebound manifest SHA는 `7c27aa5cb4d72d8eb07f0edc30aced7479c011410d8acbd115b3024ed5a24c09`.
전체 실행별 분모·설정/manifest SHA는 `summary.json`을 따른다.

## AVOID 시간 초과·실패 재검증

`avoid-train-recheck` 5조건, `avoid-validation-recheck` 3조건을 끝까지 실행했다.
**완료0/8, 시간 초과4, 기타 TASK_LOST2, 충돌2.** 모두 개발 자료이며 독립 test는 열지 않았다.

- 21f5: NEW120, 거절0이어도 시간 초과. 초기 잠깐 앞섰을 때는 목표 차로 밖이었고,
  차로 진입 후 대상보다 앞선 tick이0이다. 대상의 마지막 관측 속도16.66m/s.
- 23fe: NEW109, 거절0이나109tick에 대상 차량 기록이 invalid가 되어 TASK_LOST.
- 2e0e:84tick에 경로 목표에 먼저 도착했지만 대상 추월 여유−26.55m로 AVOID 미완료.
- 243a/27c5: 운동 한계(곡률 변화율) 거절 후 정체·시간 초과.
- 67a4: 도로 이탈 예측 거절 후 정체·시간 초과.
- 738b/e311: 각각99/37tick 후방충돌. 최초 거절은 각각 미래 충돌/도로 이탈 예측.

`avoid-completion-audit.json`은 **사후 기록 분석**으로 목표 차로 포함/정렬/추월 여유/
유효 대상/목표 잔여 거리를 대조한다. 미래 기록을 정책에 공급하지 않았다.
`failure-summary.json`에는 최초7후보 거절 원인과 실제 접촉 차량의 뒤쪽 위치가 있다.
시간 제한·완료 기준을 완화하거나 이 실패들을 성공/학습 가능 장면으로 재분류하지 않았다.

## MERGE 평가 장면 확보 조사

캐시된 실제 WOMD20 원본과 SHA를 대조하고 `split_v2` 개발 validation만 조사했다.
과거 출처가 TRAIN shard인 개발 validation이며 공식 독립 test와 다르다.

- 우선 합류 가능성이 보인11장면을2frame 간격752시점 재검사: 통과0.
- 확대: 고유1,540장면,5frame 간격43,020시점에서 현재 위치/속도/점선/잔여거리/
  합류 연결성을 사전 검사하고, 가능성이 있는464시점에 현재 환경/후보 검사를 적용: 통과0.
- `merge-fine-report.json`, `merge-broad-report.json`, 각 attempts 기록에 범위·거절 이유 보존.
  경계 누락/모호함, 사용 가능한 목표 차로 길이와 현재 ODD가 주요 제한이다.
- **새 MERGE 평가 장면 확보는 미완료다.** 사전 필터와5frame 표본을 사용했으므로 모든
  시작 시점이나 WOMD 전체에서 불가능하다는 증거는 아니다. train을 validation으로
  옮기거나 임의 차로/가짜 경계를 만들지 않았다. 과거 INVALIDATED 보고서는 원본 캐시의
  SHA를 다시 검증해 사용했으며 과거 결과를 유효한 성능 평가로 승격하지 않았다.

## 검증·웹·다음 작업

관련 Python49개, 웹 Node20개와 실제 서버의 DOM/GIF/모바일 검사를 수행했다.
Python 최종49passed/18.76s, Node20passed, 브라우저26비교세트39GIF·89근거링크,
JS오류0·390px가로넘침0을 확인했다. headless 화면의 한글 폰트가 없어 QA에만 Windows
맑은 고딕을 주입해 재촬영했다(제품 코드/사용자 브라우저 폰트 변경 아님).
회귀 테스트는 원본 저속 실패 후보를 보존하고 실제 production kinematics로 보완을 검사한다.
첫 fixture 작성에서 좌표 변환 후 재최적화한 후보가 같은 실패를 재현하지 않아2개가
실패했으며, 원본 후보·당시 sweep 속도를 보존한 fixture로 수정해 통과시켰다.

웹은 기존 실행 `sac_five_behavior_joint_train_20261122`의 **다음 학습 전 짧은 주행 검증**에
곡선 STOP와 정체 재진입 GIF, AVOID 결과, MERGE 미확보 근거를 추가했다. 이전 실패/GIF 유지.
서버 PID23564는 유지했으며 새로고침으로 반영된다. 비교 영상은 고정 Actor 규칙 보조 비교다.

다음 순서는 (1) e186 최초22tick 거절과 두 번째 STOP의 실제 완료 확보,
(2)3164의 남은 지도/후방차 조건 분리, (3)AVOID의 실행 가능한 대상/구간과 저속 후보 보완,
(4)MERGE 목표 차로 경계 거절 원인 검토 및 추가 실제 원본 확보,
(5)동일 설정 전체 개발 validation·다른seed·동일 조건 Rule-Based 비교다.
**새 본 학습 명령은 아직 준비 완료로 안내하지 않는다.** PPO 팀원 코드는 변경하지 않았다.

### 재현 명령 (본 학습 아님)

```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_threshold_stop_trial.json \
  --manifest outputs/sac_obstruction_rebound_v3_20261123/manifest.json \
  --context-trace --ticks 200 --split train --modes STOP \
  --conditions 58740fbcb0e50a46:2:STOP \
  --output outputs/sac_curve_threshold_user_recheck
```

기존 결과 디렉터리를 덮어쓰지 않는다. v26 회귀는 `sac_five_behavior_command_trial_v26.json`과
별도 rebound manifest를 함께 사용한다. 파일 이름만 바꿔 기존 replay 학습을 재개하지 않는다.

노션: [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802),
[03 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1),
[04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32).
02는15:08 KST 최초 저장,15:14~15:16 최종 집계로02/03/04·첫 화면을 동기화하고
모두 다시 읽어20episode/2718tick·본 학습 보류·기존 결과 보존·새 기록 중복 없음을 확인했다.
실행 프로세스는 모두 종료했고 기존 웹PID23564는 유지한다. 커밋/푸시 없음.
