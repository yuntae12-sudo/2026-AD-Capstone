# AVOID 연속 재계획 원인 분리·보완 — 2026-11-23 16:08 KST

## 결론과 코드 기준

**한 TRAIN 조건에서 실제 AVOID 완료를 확인했지만 5행동 본 학습 준비는 미완료다.**
branch `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` 위 **미커밋**.
기존 변경을 보존했고 커밋/푸시·학습·서버 시작/재시작은 하지 않았다.
이번 변경은 고정 Actor10000의 후보 생성 보완이며 SAC 가중치 학습 개선이 아니다.

CPU·seed0·평균 경로·최대200tick, `training_permitted=false` 비교만 실행했다.
기본 PD6/CV·보상·최종7후보·충돌0.3m·도로0.1m·운동 한계를 유지했다.
사용자 허용 PD10/관측 뒤차 감속 비교는 기본 채택이 아니다. 기존 예측 모델, AVOID 제한120tick,
완료10tick·실제 목표 차로 포함·추월 조건을 바꾸지 않았다.
STOP 재진입·후방충돌·두 번째 정지는 이번에 수정/재실행하지 않았다.

Actor SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
manifest는 이전 별도 `outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json` 그대로,
SHA `b8eb9be59a36eacb5fced6f026d83734534ef3902c6818bbb0b9587dc85641f1`.
최종 v37 configuration SHA `2d6db37c9948e6a9f4815d3a57955f94369a614feaa6a5e48dbaad398ba1f33e`.
소스 SHA는 실행 당시 각 `plan.json`/`report.json`의 `versions.source_sha256`에 있다.
현재 수정 트리의 SHA와 과거 실행 SHA를 혼동하지 않는다.

## 확인한 원인과 보완

로컬 산출물 루트는 `outputs/sac_avoid_replan_20261123/`다.

1. **최초 경로의 보간 문제:** v30의 c6a3 3tick,243a 0tick,27c5 2tick에서 실제 anchor·PD memory를
   복원했다. Actor 잔차를 제거해도 곡률 변화율 위반이 남았다. 원래 c6a3의0.533은 hard limit0.5를
   넘는다.3상태×잔차유무×3종방향여유×횡방향제약유무=36회 검사이며 독립36장면이 아니다.
   횡방향 LP와 저속 경계 시점 제약을 적용하면 세 실패 상태가 기존 검사를 통과했다.
2. **연속 주행과 차체 여유:** v31의 보수적인 횡방향1m 제한은 충분한 회피를 막았고,
   v32의 넓은 후보는 회전 중 긴 차체 모서리가 도로를 벗어났다. v33은 실제 지도 단면에서
   차체 길이·너비·방향의 근사 제약을 후보 생성에 추가했다. 지도 확장/구멍 메우기나
   최종 containment 검사 변경은 없다. 근사 LP의 통과를 실제 안전 판정으로 쓰지 않는다.
3. **실제 PD 추종:** v34는 목표 차로를 완전히 점유하기 전 속도 증가를 제한하되 정지 자차에
   1.5m/s 출발 목적을 남겼다. v35는 동일 PD의 선형화된 차체 응답까지 후보 제약에 넣었다.
   c6a3에서 PD 도로 이탈 거절이 사라졌지만 다른 예측 차량과의 충돌 거절은 남았다.
   v35부터 새 횡방향 변경은 AVOID에 한정하고 다른 행동은 기존 v30 생성 방식으로 복원했다.
4. **진입 차량과 제동 후보 불일치:** v36은 기존 현재/과거 기반 예측으로 목표 차로를 점유할
   차량 앞의 진행 상한을 후보에 반영했다. 단순4m/s³ 생성 제한이 필요한 감속 경로까지
   불능으로 만드는 상태가 남았다. v37은 횡방향 제약을 유지하고 종방향 생성 여유를 원래16으로
   복원했다. 실제 jerk 한계20 및 전체 검사/PD/7후보는 그대로다.

관련 구현: `src/planning/sac_pd_reference_v31.py`~`v37.py`,
`sac_maneuver_lateral.py`, `sac_lateral_corridor.py`, `sac_corridor_lateral.py`,
`sac_lateral_pd.py`, `sac_pd_corridor_lateral.py`, `sac_command_reference.py`.
설정은 `configs/experiments/sac_{fan,five_behavior}_command_trial_v31.json`~`v37.json`.
이전 비교 구현을 보존하며 실제 기본 채택 전 단일 구현 정리가 필요하다.

## 실제 최종 v37 결과

TRAIN3조건 + 개발validation3조건, **6episode/728tick**이다. 독립 test 미사용.
AVOID 명령 완료는1/6이나 비상/거절이 남아 주행 성공률1/6으로 대신 쓰지 않는다.
개발validation은 반복 개발에 사용했으므로 독립 일반화 성능이 아니다.

| 조건 | 종료·명령 완료 | 전체후보실패 / 비상tick | 판단 |
| --- | --- | --- | --- |
| TRAIN c6a3 | 102tick AVOID 완료→KEEP,196tick RECORD_END | 17 /14 | 처음 실제 회피 완료. 기록 내 충돌 미관측. 안정 주행 입증 아님 |
| TRAIN243a |120tick TASK_LOST(시간초과) |44 /19 | 기존 v30의전체후보실패120보다는 감소, 완료 없음 |
| TRAIN27c5 |120tick TASK_LOST(시간초과) |112 /0 | 운동 한계 대신 충돌 예측으로 진행이 막힘. BRAKE109 |
| validation67a4 |120tick TASK_LOST(시간초과) |61 /41 | 도로/운동 한계/충돌 예측 잔존 |
| validation738b |98tick COLLISION |35 /33 | 실제 충돌 미해결 |
| validation e311 |74tick COLLISION |28 /26 | 실제 충돌 미해결 |

c6a3 과거 v30은120tick 시간초과, 전체후보실패117, 정지110tick, 이동2.77m였다.
v37은196tick 기록끝, 전체후보실패17, 정지7tick, 이동50.41m다. 관찰 길이가 다르므로
단순 비율 개선으로 해석하지 않는다. 최초 실패3tick→48tick, 회피 완료102tick 자체가
확인된 개선이다.196tick 경로 목표 도달이 아니라 원본 기록 끝이다.

## 중간 실패와 회귀 보존

| 실행/설정 | 결과 |
| --- | --- |
| lateral-bounded/v31 | AVOID3조건 모두120tick 시간초과, 전체후보실패31/34/112. MERGE도120tick 시간초과로 회귀 |
| maneuver-room/v32 | AVOID3조건 모두시간초과, 전체후보실패111/111/118 |
| corridor-shape/v33 | c6a3 시간초과·전체후보실패92 |
| steady-entry/v34 | c6a3/243a/27c5 시간초과·전체후보실패12/40/108 |
| pd-corridor/v35 | c6a3 시간초과·전체후보실패12, PD 도로 거절 제거만으로 완료되지 않음 |
| traffic-progress/v36 | c6a3 시간초과·전체후보실패14, 제동 생성 불능 잔존 |
| traffic-regression/v36 |243a/27c5 시간초과·전체후보실패38/108. 기존TRAIN MERGE는107tick 완료→KEEP,141tick 기록끝·전체후보실패31/비상25로 v30 수준 유지 |

전체 이번 **10 COMPLETE /22episode /2669physical tick /고유7scene·7조건**이다.
반복과 설정 차이를 합쳐 독립 성공률로 계산하지 않는다. 학습 update/replay 삽입0,
10실행 모두 learner 전후 SHA 동일. `summary.json`, `final-review.json`에 분모/설정 SHA 보존.

## 실패를 좁힌 다음 수정 지점

`failure-audit.json`에 최초 전체후보실패 tick, 중심 후보 원인 집계, 당시 생성 상태를 보존했다.

- c6a3 48tick: 횡방향 LP 불능 후 기존 곡선 후보가 곡률 변화율0.5017로 거절된다.
  안전 기준을 반올림하지 말고 제동과 횡방향 기하를 동시에 만족하는 후보를 구성해야 한다.
- 243a 1tick: 진행 상한1.786m에서 종방향 PD 후보 자체가 불능이다. 도로 길이/진입 예측/
  실제 제동 가능 거리와 원본 입력을 대조한다. 이후 sweep 해상도 미해결11회도 별도 원인이다.
- 27c5 2tick: 새 횡방향 경로는 만들어지지만 충돌 예측이112tick 지속된다. 어떤 차량의
  어느 미래 위치가 충돌하는지 분석해야 하며 곡률 문제가 해결됐다는 이유로 성공 처리하지 않는다.
- validation738b 61tick/e311 46tick: 예측 진행 상한0으로 종방향 후보 불능,
  제동 뒤 실제 충돌이다. 진입 차량·뒤차·정지 목표와 이전 상태의 선택 가능성을 분리한다.
- validation67a4 5tick: 횡방향 LP 불능 후 기존 곡선 후보의 곡률 변화율0.592 거절.

추가 검사 완화·예측 변경·AVOID 제한 연장·장면 삭제는 하지 않았다. STOP의 두 번째 목표
완료와3164 후방충돌은 앞선 작업의 미해결 항목으로 유지한다. 새 MERGE validation도 미확보다.
학습 시작 전에 정책이 완벽해야 한다는 뜻은 아니지만, 이번 비교를 전체5행동 준비 완료로
보고하지 않는다. 다음 본 학습은 사용자 직접 실행이며 명령/예산 승격은 보류했다.

## 검증과 재현

Conda `its-merge`에서 다음을 실제 실행했다.

```bash
python -m pytest -q \
  tests/five_behavior/test_avoid_replan_reference.py \
  tests/five_behavior/test_stop_threshold_reference.py \
  tests/five_behavior/test_rear_constrained_stop.py \
  tests/five_behavior/test_pd_reference.py \
  tests/five_behavior/test_obstruction_binding.py \
  tests/five_behavior/test_integration.py \
  tests/environment/test_pd_trial.py \
  tests/environment/test_stop_interpolation.py
```

**61passed/24.51s**, Web Node3파일20passed, `git diff --check` 통과.
실제 실패3상태의 anchor 보존·운동 검사, 분리된 지도 구간/경계 끝, 현재 예측의
목표 차로 진입 차량 진행 상한과 기존 STOP/PD 회귀를 검사했다.
처음 manifest 목록을 base Python으로 읽은 단순 조회는 numpy 부재로 실패했고,
Conda Python으로 재실행해 확인했다. 주행 실패나 학습 실패와 구분한다.

최종1조건 재현 입구(아래 새 output은 미실행 예시; 학습 명령 아님):

```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_command_trial_v37.json \
  --manifest outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json \
  --context-trace --ticks 200 --split train --modes AVOID \
  --conditions c6a3b61571635ed5:2:AVOID \
  --output outputs/sac_avoid_v37_user_recheck
```

전체 실행 명령은 실제 plan/report로 복원한 로컬 `reproduction-commands.txt`를 따른다.
기존 결과를 덮어쓰지 않고 새 output을 사용한다. `docs/HANDOFF.md`의 outputs가 runtime
입력이 아니라는 설명은 기존 PPO 경로 기준으로, 현재 SAC 진단이 outputs의 manifest/Actor를
읽는 구현과 다르다. 위 실제 명령과 설정을 재현 기준으로 삼는다.

## 웹과 기록

기존 joint run readiness에10실행, 개선 c6a3/실패243a 비교 GIF2개, 최종 평가/실패 원인/분모
링크를 추가했다. 과거 실험/영상을 보존한다. 실제 브라우저 **31세트44GIF·108링크**,
JS오류0·390px 가로넘침0을 확인하고 스크린샷을 검토했다.
`web-avoid-replan-qa.json` 및 이미지, GIF manifest를 보존했다. 한글 폰트 주입은 QA 전용이다.
기존 서버PID23564를 유지했고 새로고침으로 적용된다.
주소: `http://localhost:8765/?run=sac_five_behavior_joint_train_20261122#joint-readiness`.

새 영상은 고정 Actor의 후보 보완 비교이며 Rule-Based 대조나 SAC 학습 전후가 아니다.
노션 기존 첫 화면/02/03/04를16:10 KST 기준으로 갱신하고 모두 다시 읽어 확인했다.
새 제목1회·핵심 수치·학습 보류·기존 결과/하위 링크 보존을 확인했다.
04의 다음 작업 문장은 읽기 쉽게 정리한 뒤 다시 읽어 재확인했다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 현재 상태/웹/남은 범위.
- [02. 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): 비교 코드·제약 보존·미채택.
- [03. 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1): 완료1조건과 추가 실패·검증 분모.
- [04. 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): 정확한 실패 tick·재현·우선순위.

10개 주행과 렌더링은 모두 종료했다. 기존 웹 서버만 유지하며 추가 학습은 실행 중이지 않다.


## 후속 감사 정정 — 2026-11-23

`probe.json`의 과거 수동 tick 복원은 자차/PD memory만 복원했고 주변차의
시뮬레이션 프레임이 채워지지 않은 경우가 있었다. 따라서 해당 격리 검사에서의
곡률/jerk 재현은 유효하지만, 전체 주변차를 포함한 안전검사 통과 증거로 해석하지 않는다.
이 기록의 실제 closed-loop 실행(report/ticks/context)은 해당 수동 복원 방식을 쓰지 않아
그 결과를 철회하거나 바꾸지 않는다. 후속 `sac_constraint_root_20261123/ablation-checked.json`은
현재 주변차 위치를 기록과 1e-6m 이내 대조한 뒤 검사했다. 최초 복원 누락·probe 타입 오류와
수정된 재실행도 후속 기록에 함께 남겼다.
