# 정지 보간과 후보 모델의 계산 정합성 — 2026-11-23

상태: 비교 구현·짧은 주행 검증 완료, **기본 미채택·본 학습 보류**.
브랜치 `feature/yuntae-sac-training`, 기준 HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`
위 **미커밋**. 기존 작업 트리 변경은 보존했다. 이번에는 커밋/푸시, 학습, 서버 시작/재시작을 하지 않았다.
사건: 11/23 오후 KST. 아래 이전 실험은 이번 재실행과 구분한다.

## 확인한 원인과 수정

이전 `sac_constraint_root_20261123` STOP5874 tick64 / MERGE21f5 tick48을
기록된 선택 XY로 실제 환경에 순서대로 재실행했다. 각 tick의 자차 위치·속도와 진단
시점 주변 차량 위치를 기록과 대조했다. 두 실패는 SAC 잔차가 0이어도 재현됐다.
LP 부등식 오차는 약 5.39e-8/6.65e-8인데 실제 곡률 변화율은 0.695/1.456이었다.

선형 모델의 x-only 기준 곡선과 y basis에 **데이터에 따라 달라지는 정지 suffix 정렬**이
독립 적용되면서 base+basis와 실제 XY 곡선이 달라졌다. 이는 LP 허용오차나 SAC 잔차가
주원인이라는 가설과 다르다. 실행부 안전 한계는 수정하지 않았다.

1. `sac_five_behavior_linear_consistency_trial.json`: 후보 모델에서 자동 정렬을 제외.
2. `sac_five_behavior_aligned_consistency_trial.json`: 최종 XY에서 관찰한 정렬 시작점을
   고정한 선형 모델로 재계산. 실제 정렬 구간과 같아질 때까지 확인하며, 구간이 순환하면
   최초 raw 후보로 돌아가 기존 검사에 맡긴다. 실제 정책 표본·실행 7후보 수는 그대로다.

두 옵션 모두 `training_permitted=false`. §6 5점 보간/PD10/관측 뒤차 감속 비교 조건을
계승했으며 사용자 비교 허용을 기본 채택으로 해석하지 않는다. 공통 실행의 suffix 정렬,
anchor, 30점, 보상과 안전검사는 그대로다. `Trajectory`의 정렬 비활성/고정 구간 옵션은
내부 계산 전용이며 `_check`가 `CANDIDATE_LINEAR_MODEL_NOT_EXECUTABLE`로 실행을 거부한다.

주요 파일: `src/planning/sac_linear_model.py`, `sac_lateral_profile.py`,
`sac_predictive_avoid_reference.py`, `sac_command_reference.py`,
`src/environment/womd_control/{control,environment}.py`.

후속 STOP tick123에서는 실행 정렬의 최대 위치 수정이 0.0000963m뿐인데 곡률 변화율이
0.16451→2.46578로 변했다. 해당 정렬 구간을 같은 모델로 계산하자 **동일 상태의 전체 검사**를
통과했다. 이 단일 상태 통과와 아래 전체 주행 결과는 구분한다.

## 실제 주행 결과

6실행 COMPLETE, **18episode/1996tick, 고유9scene/10시작행동조건**의 반복 개발 진단이다.
CPU, seed0, 평균 경로, episode 최대200tick, 학습/replay0. 모든 실행의 learner 전후 SHA가 같다.
Actor10000 고정: `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`,
SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
Manifest: `outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json`,
SHA `b8eb9be59a36eacb5fced6f026d83734534ef3902c6818bbb0b9587dc85641f1`.
독립 test, 확률표본·다른 seed, Rule-Based 전체 재평가, 새 학습은 **미실행**이다.

| 조건 | 이전 결과(이번 재실행 아님) | 자동 정렬 분리 | 정렬 구간 일치 |
|---|---|---|---|
| TRAIN STOP5874 | 5점:196틱 RECORD_END, 전체후보실패45/비상2 | 181틱 ROUTE_GOAL, 실패13/비상1 | 189틱 ROUTE_GOAL, 실패14/비상5 |
| TRAIN MERGE21f5 | 42틱 MERGE완료→141틱 RECORD_END, 실패69/비상3/제동56 | 같은 최종 집계, 첫 거절48→55틱 | 같은 최종 집계 |
| TRAIN AVOIDc6a3 | 72틱 AVOID완료→181틱 ROUTE_GOAL, 비상/제동0·재사용8 | 유지 | 유지 |
| validation STOPe186 | 이번 별도 동일 설정 대조:34틱 후방충돌·비상15 | 34틱 후방충돌·비상15 | 동일 |
| validation AVOID67a4 | 120틱 TASK_LOST, 실패18/비상4 | 120틱 TASK_LOST, 실패7/비상2/제동2 | 실패7/비상2/재사용5 |
| validation AVOID738b/e311 | 17/18틱 CORRIDOR_VIOLATION | 동일 | 동일 |

STOP5874 최초 거절은64→123→141틱으로 늦어졌다. 정렬 일치에서 정지 판정145,
해제154, 재출발162틱이지만 비상은 자동 정렬 분리의1→5로 늘었다. **마지막 옵션이 더 좋은
주행이라는 결론은 내리지 않는다.** 원래 3점 보간은189틱 목표/거절0이었으므로 그 수준도
회복하지 못했다. 모든 옵션과 실패를 보존한다.

추가 `aligned-regression`: KEEP/FOLLOW13aa는 각각195틱 RECORD_END, 5틱 STOP 전환 후
190틱 비상제동으로 기존 실패 유지. 이를 순수 KEEP/FOLLOW195틱 결과로 쓰지 않는다.
STOP3164는43틱 정지,74틱 해제,76틱 재출발 후180틱 뒤차1540과 충돌했다
(상대 종거리 −4.589m, 접근속도9.939m/s). e186은 뒤차19와 충돌했다.
MERGE 개발 validation은0인 상태 그대로다.

## 남은 원인과 다음 작업

- MERGE 후 KEEP55틱: 실제 상태 재현 후 종방향 LP의 거리 상한만 진단적으로 제거하면
  최소3초 PD 전진거리는 **1.884672m**, 원래 상한은 **1.843988m**다. 앞/뒤 차량 bound0개,
  남은 지도 거리의 제한이다. 원래 문제는 불가능, 완화한 문제는 가능했다.
- STOP5874 정렬 일치141틱: 기록된 속도1.537965m/s·가속도−0.691290m/s²·PD memory로
  원래 LP 불가능을 재현했다. 같은 방식의 거리 하한은 **0.432425m**, 상한 **0.411608m**.
  이 경우 초기 후보 생성 실패 후 raw SAC 경로가 곡률 변화율로 거절된다.
- 위 두 수치는 **현재 직선 PD/후보 모델의 제약 하한**이다. 실제2D 안전 보장이나 최적 제동
  거리의 일반 정리가 아니다. 완화한 진단 경로는 실행하지 않았다. 임계값/지도 여유를 임의로
  줄이지 말고, 직전 수락 경로의 예측 제어와 다음 실제 상태를 대조해 재계획 가능성이 깨지는
  지점을 찾는다. 기존 경로 재사용과 새3초 경로의 제약 차이도 분리한다.
- e186은 이번 변경 전부터 같은34틱 충돌이다. 원래3점 보간 비교와5점 보간에서 초기3틱
  곡률 위반/후방 예측을 대조한다. 3164는 재출발 후 지도 끝/뒤차 접근 문제를 계속 분리한다.
- 고속 AVOID738b/e311의9/10틱 횡방향 LP 불능과 뒤이은 구역이탈은 미수정이다.
  후보가 처음 통과한 것만으로 후속 제어 가능성을 주장하지 않는다.
- 한 설정에서5행동 회귀→개발validation→다른seed/확률표본→동일 Rule-Based 비교 후,
  채택 여부와 사용자 직접 실행할 짧은 학습 명령을 정한다. 현재는 준비 완료가 아니다.

## 검증·실패 기록·재현

- 최종 관련 **103pytest 통과**: 실제 실패 fixture의 affine 합성·anchor/점 보존,
  고정 suffix와 실행 미분 일치, scope/cache 분리, 계산 모델 실행 금지,
  두 실제 설정 로더와 기존 STOP/PD/계약/수집 회귀. 로그 `pytest.txt`.
- 웹 관련 Node **20통과**, 로그 `node-tests.txt`.
- 새 aligned 옵션 초기3회는 factory의 `if/elif` 연결 오류로 config load에서 실패했다.
  reset/주행0, output 생성 전이다. 수정하고 실제 config 로더 테스트 후 재실행.
  `startup-failures.json` 보존. 실험의 성능 실패와 구분한다.
- LP 감사는3번째 c6a3 상태에서 종방향 LP가 먼저 실패해 횡방향 호출이 없는데 이를 조회한
  진단 스크립트의 IndexError가 있었다. 앞2개 결과를 보존했고 c6a3는 다른 원인으로 분리했다.
  시스템 Python에는 numpy가 없어 진단1회 import 실패; 이후 its-merge 사용.
- 단일 상태 정렬/거리 하한 탐색은 실제 주행 episode 분모에 포함하지 않았다.

산출물은 모두 **로컬** `outputs/sac_curvature_consistency_20261123/` 아래다.
`summary.json`은 실행별 config/source SHA·분모, `reproduction-commands.txt`는 실제 주행 명령,
`reproduced.json`, `lp-audit.json`, `alignment-probe.json`, `fixed-suffix-probe.json`,
`remaining-failures.json`, `map-bound-probe.json`, `stop-bound-probe.json`은 원인 근거다.
각 실행의 `context.jsonl/decisions.jsonl/ticks.jsonl/report.json`을 함께 사용한다.

재현 예시(아래 새 output 자체는 미실행, 학습 명령 아님):

```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_aligned_consistency_trial.json \
  --manifest outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json \
  --context-trace --ticks 200 --split train --modes STOP \
  --conditions 58740fbcb0e50a46:2:STOP \
  --output outputs/sac_alignment_user_recheck
```

웹: `http://localhost:8765/?run=sac_five_behavior_joint_train_20261122#joint-readiness`.
같은 고정Actor의 보완 전후6GIF를 추가했다. Rule-Based vs 학습된SAC 최종 비교가 아니다.
과거 영상/실패 보존, 서버PID23564 유지. 노션·브라우저 저장 확인은 아래 완료 항목에 덧붙인다.

## 저장 확인 — 2026-11-23 17:39 KST

브라우저에서42비교세트/57GIF 모두 자연너비1020으로 로딩,127근거링크 HTTP200,
JS오류0·390px화면 넘침0을 확인했다. `web-curvature-consistency-qa.json`과 화면 PNG를
보존했고 STOP 비교 화면을 직접 확인했다. 서버PID23564 유지, 새로고침만 필요하다.

다음 기존 노션4페이지를 갱신한 뒤 다시 읽어 새 수치·미채택 상태·다음 작업·기존 기록과
첫 화면의4개 상세 페이지 링크 보존을 확인했다. 상세 페이지의 새 제목은각1회이며
같은 실험 기록을 중복 삽입하지 않았다. 로컬 산출물은 로컬 경로로 표시했다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 최신 상태/잔여 문제/웹 요약
- [02 시스템](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): 후보 모델 분리·정렬 일치·실행 금지 가드
- [03 실험](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1): 18episode/1996tick·회귀/충돌·거리 하한·검증
- [04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): STOP140→141/MERGE54→55 재계획 분석과 재현 입구

모든 이번 주행/진단 프로세스는 종료했다. 본 학습·커밋/푸시0. 새 비교 옵션은 미채택이다.
