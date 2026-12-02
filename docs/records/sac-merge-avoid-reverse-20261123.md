# MERGE / AVOID 후방 경로 조사

2026-11-23 01:14 KST. Branch `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`, 미커밋. 기존 미커밋 변경은 유지했다.

## 확인 결과

저장 로그 조사이며 새 학습/Waymax rollout은 실행하지 않았다.
`outputs/sac_lane_reverse_review_20261123/`는 로컬 산출물이다.
`audit.py`, `audit.json`에는 읽은 완성 JSONL prefix SHA와 집계,
장면/episode/tick 및 원본 decision을 담은 대표 사례 JSON이 있다.
분모는 완료된 smoke 4 episode / 본 학습 snapshot 36 episode이며 독립 scene 수가 아니다.
현재 자차 heading으로 투영한 30개 점 중 -0.01m 미만을 후방 점으로 집계했다.
이는 곡선 도로에서의 route 역주행 판정이나 실제 차량 후진을 의미하지 않는다.

| 수집 | 행동 | 결정 수 | 원래 SAC 후방 점 포함 | 후방 후보 / 전체 후보 | 후방 후보 검사 수락 |
|---|---|---:|---:|---:|---:|
| smoke | MERGE | 120 | 16 | 112 / 840 | 0 / 112 |
| smoke | AVOID | 120 | 115 | 163 / 840 | 0 / 163 |
| train snapshot | MERGE | 821 | 96 | 672 / 5747 | 0 / 672 |
| train snapshot | AVOID | 933 | 66 | 462 / 6531 | 0 / 462 |

기존 `LowSpeedFanReference.center`는 KEEP/FOLLOW 외 행동을 즉시 제외한다.
MERGE/AVOID recovery_active는 모두 0. decoder는 규약대로
`s(t)=v_forward*t + 0.5*a_forward*t² + 3*t²*u_forward`를 사용한다.
본 학습 MERGE scene21f584ad2dd5d7b8/tick18의 끝점은
1.39323 - 26.99999 - 0.00028 = -25.60705m이다.
AVOID scene23fe4495986c8472/tick20은 -26.96905m이다.
현재 감속을 미래 3초까지 외삽한 항을 SAC 잔차가 상쇄하지 못하고,
이 두 행동에는 기존 hybrid 복구가 적용되지 않는 구조를 확인했다.
후방 후보가 최초 거절의 유일 원인이라거나 실제 후진했다고 결론내리지 않는다.

## 단순 수정안 반증

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python outputs/sac_lane_reverse_review_20261123/counterfactual.py`

smoke/train 각각 MERGE/AVOID 대표 상태 4건에서 기존 1D forward profile
LP는 모두 infeasible이다. 원래 SAC의 횡방향 좌표를 유지하며 종방향을
비음수 coast로 바꾸는 별도 계산은 후방 점을 없앴지만 공통 보간의
`_reference_kinematics` 검사에서 4/4 KINEMATIC_LIMIT( jerk/곡률 등)이다.
목표 속도 5m/s, profile acceleration 1.5 / jerk 18 설정.
이는 counterfactual.json에 기록했고 실제 planner에 적용하지 않았다.
도로/충돌/PD 검사 및 새 주행은 미실행. 단순 clipping이나 KEEP 복구의
무조건적인 행동 확장을 해결책으로 채택하지 않는다.

## 웹 변경과 검증

`web/sac_dashboard/five_behavior.js`에 현재 자차 방향 기준 원래 SAC의 후방
최대 거리, 후방 점 포함 후보 수, 선택 후보의 후방 거리를 표시했다.
선택 후보 없음과 미기록을 구분하고 실제 후진 판정이 아님을 표시한다.
소스의 경로나 과거 실험 결과는 바꾸지 않는다.

`/tmp/sac-dashboard-browser-qa/playwright/driver/node --test tests/web/test_five_behavior_trace.cjs`: 7 pass.
`browser.cjs`: 이미 실행 중인 8765 서버에서 smoke MERGE tick18 / AVOID tick11
실제 저장 데이터의 새 HUD 확인, pageerror0. browser.json과 두 HUD PNG 보존.
MERGE HUD screenshot 육안 확인. `git diff --check` 통과.

## 실행 영향과 다음

이번 변경 파일은 웹 JS, 해당 Node 테스트, 이 기록과 별도 outputs 산출물이다.
학습 환경/selector/decoder/보상/설정/가중치/replay는 편집하지 않았다.
학습·서버 시작/종료/재시작, commit/push 없음.
01:14 조회 PID3839817 RUNNING, 38episode/4500전이/update0.
`outputs/sac_five_behavior_joint_train_20261122/report.json`으로 상태 확인.

다음은 최초 거절 직전 상태에서 목표 차로 방향을 보존하는 저속/감속 복구를
분리 구현하고, 동일 상태 공통 검사·실제 rollout을 대조하는 작업이다.
급제동 이후 점을 앞쪽으로 옮기는 것만으로는 해결되지 않는다.
현재 실행 도중 adapter 의미를 변경하거나 기존 replay와 섞지 않는다.
기존 초기화/정지 경로 반복과 MERGE completion 문제는 별도 미해결이다.

## 재확인: 초기 거절과 학습 후 정책 평균 문제 — 2026-11-23 01:48 KST

사용자가 다른 채팅의 위 분석을 전달하며 해결 필요성을 재확인해 달라고 요청했다.
**수정이 필요한 문제임을 확인했다. 주행 문제 해결은 미완료이며, 단순 복구 확장 패치는
적용하지 않았다.** 기존 설명은 초기 감속 구간에는 맞지만 학습 이후에는 정책 평균 자체가
큰 후방 점을 만드는 별도 문제가 확인됐다. 둘을 한 원인으로 합치지 않는다.

기준 branch/HEAD는 위와 같고 미커밋이다. 기존 노션 첫 화면·02/03/04, 위 로컬 기록과
실제 코드·설정·저장 로그를 대조했다. 이번 변경은 웹 사건 시점 표시·해당 Node 검사·이 기록,
로컬 진단 산출물이다. 학습 source55개 중 실행 SHA와 다른 기존 계측3파일
`src/environment/womd_control/control.py`, `src/environment/womd_control/environment.py`,
`src/training/sac/five_behavior_runner.py`는 그대로이며 이번 core 변경0이다.

### 1. 후방 점 이전에 발생한 거절

로컬 `outputs/sac_lane_recovery_review_20261123/log-prefixes.json`에 고정한 완성 로그
prefix 길이/SHA를 `audit.py`가 재검증했다. 현재 계속 늘어난 파일 전체와 섞지 않는다.
실제 command ID 기준 MERGE10명령 구간/1scene/1181결정 중 후방 점258,
AVOID11명령 구간/5scene/1145결정 중166이었다. 후방 점이 나타난 구간은 각각9개이고
그중8개씩은 앞선 tick에 제출 거절이 있었다. 같은 장면 반복을 독립 장면 수로 세지 않는다.

- 본 학습 첫 MERGE, scene `21f584ad2dd5d7b8`, start56: tick0 제출 거절·비상제동,
  tick4 첫 후방 점. 저장 anchor/원래 좌표를 원본 초기 상태와 일치시킨 재검사에서도
  원래 경로는 미래 **1.30719초에 PREDICTED_OFFROAD**였다.
- 본 학습 첫 AVOID, scene `243a5afb864425fd`, start22: tick1 첫 제출 거절
  `PREDICTED_OFFROAD`, tick9 첫 비상제동, tick10 첫 후방 점.
- 여기서 후방은 현재 자차 heading 투영 -1cm 미만인 원래 SAC의 미래 점이다.
  실제 차량 후진, route 역방향 속도, 최초 거절의 단일 원인으로 해석하지 않는다.

기존 포화 감속 상태의 1D forward LP 실패도 유지된다. 고정 전진 방향 1D 모델에서
가속도 a<0을 jerk J 이내로0까지 풀 때 최소 속도 손실은 a²/(2J)이다. a=-6, J=20이면
0.9m/s이므로 속도 약0.46m/s 상태를 단순 전진 치환으로 회복시키기 어려운 것과 일치한다.
이 계산은 단순화한 모델의 필요조건이며 곡선 도로 전체의 불가능성 증명은 아니다.

### 2. 목표 차로 단순 곡선도 수정안으로 채택하지 못함

`native_probe.py`는 manifest SHA/원본 proto 검증과 `reset_selected` 후 **실제 Waymax step은
수행하지 않고** 고정 경로의 공통 검사를 호출했다. KEEP/FOLLOW/STOP이나 현재 selector를
바꾸지 않았다. 공통 검사 안의 충돌·도로·가상 PD 예측은 그대로 적용했다.

train의 MERGE1+AVOID5 시작 상태, 총6조건/고유5scene에서 현재 위치·속도·가속도를 보존한
목표 차로 quintic을 전이 시간3/4/6/8초로 구성했다. 출력 계약은 미래3초30점 그대로다.
24설정 중5개는 알려진 지도 길이를 넘어서 생성하지 않았고, 생성19개는 모두 거절됐다:
**KINEMATIC_LIMIT11, PREDICTED_OFFROAD8, 수락0**. 성공률이나 완주 평가는 아니다.
직선으로 두 차로를 연결하거나 단순 quintic만 쓰면 도로 곡선·실제 보간 jerk/curvature_rate를
동시에 만족하지 못하는 사례가 있다는 반증이다. 이것이 모든 가능한 수정안의 실패를 뜻하지 않는다.
첫 시도는 기존8초 development reference가 지도 길이를 넘어 중단됐으며, 후속 진단은
이를 명시적인 coverage 제외로 기록했다. 지도 밖 경로를 임의로 채우지 않았다.

실행 명령:

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python outputs/sac_lane_recovery_review_20261123/native_probe.py
python outputs/sac_lane_recovery_review_20261123/audit.py
```

이는 채택되지 않은 규칙 기반 비교 경로이며 학습 SAC 수정 또는 teacher 경험으로 사용하지 않았다.

### 3. 같은 입력에서 정책 평균만 비교해도 후방 점이 재현됨

MERGE/AVOID 초기 상태 각각1개를 고정하고 저장 모델 update0/620/1000의 actor 평균을
직접 추론했다. 탐색 잡음0, 추가 학습0, replay 삽입0, 실제 환경 step0이다.
`fixed_state_actor_probe.py`는 learner 파일 SHA와 network/policy/replay/관측/decoder source
SHA를 검증했다. 기존 계측 차이를 무시해 학습 재개하는 경로가 아니며,
정식 evaluate/resume 보호 검사는 우회하지 않았다. 두 모델에 같은 관측을 입력했다.

| 입력 | 모델 update | mean 최대 절댓값 | 경로의 후방 최대 거리 | 3초 끝점 전방 거리 |
| --- | ---: | ---: | ---: | ---: |
| MERGE scene21f584ad2dd5d7b8/start56 | 0 | 0 | 0m | 41.25m |
| 동일 MERGE 입력 | 620 | 7.492 | 41.10m | -27.02m |
| 동일 MERGE 입력 | 1000 | 10.311 | 38.61m | 153.95m |
| AVOID scene243a5afb864425fd/start22 | 0 | 0 | 0m | 15.04m |
| 동일 AVOID 입력 | 620 | 7.514 | 66.52m | -53.30m |
| 동일 AVOID 입력 | 1000 | 9.816 | 54.56m | 121.23m |

MERGE620의 끝점은 속도항33.79 + 가속도항7.46 + 정책항(-68.27) = -27.02m이다.
이 상태는 감속 중이 아니다. 1000 모델은 끝점만 앞에 있어도 중간 점이 크게 뒤로 향하므로
끝점 비음수만 검사해 해결됐다고 하면 안 된다. 이는 두 입력의 출력 진단이며 전체 행동
성능/일반화 결과는 아니다. NaN이 없고 loss/Q가 유한해도 실행 가능한 경로라는 뜻이 아니다.

현재 joint runner는 `initialize(..., actor=None)`의 `Actor()` 기본값을 쓴다.
평균 basis는 direct, mean_gain1, head_layer_norm=False, mean_coordinate_scale=raw이다.
기존 integrated/LayerNorm/entropy-coordinate 옵션은 존재하지만 이 실행의 채택 설정은 아니다.
출력 확대는 확인했으나 최적화·Q·표현 방식 중 무엇이 원인인지에 대한 분리 실험은 미실행이다.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python outputs/sac_lane_recovery_review_20261123/fixed_state_actor_probe.py
```

모델 SHA: update0 `b413b3b7579c99fe6a35f27d66b645e748949c8c6873be6d06fd08b8269e260d`,
620 `71ebc5de0861972ea5d4c884a655c0c4ac8d8544202b93100fde8133586f4862`,
1000 `0a77f66e2b77cf4487715d80ceacdcdbf3543a4c3b27023d8dba3dc771dd1304`.
전체 로컬 결과와 script/source SHA는 위 outputs의 `provenance.json`, `native-probe.json`,
`fixed-state-actor.json`, `audit.json`에 보존했다.

### 4. 기존 실행 완료와 웹 확인

조사 중 기존 사용자 실행은 스스로 **COMPLETE·update1000·51episode·6015전이**로 종료했다.
새 학습/평가를 시작하거나 기존 프로세스를 중단하지 않았다. 자동 개발 validation의
620/1000 보고서가 모두 완료됐고 각12scene/mode episode, MERGE는 native validation0이라 미평가다.
최종1000은 AVOID 행동 완료0/3, 충돌1/3, 후보 전부 실패277/277결정이다.
이는 개발 validation이며 independent test가 아니다. 전체 route goal0/12,
충돌7/12, FOLLOW TASK_LOST1, AVOID TASK_LOST2, STOP RECORD_END2였다.
51학습 episode를51개 독립 scene으로 세지 않는다.

웹 재생에는 같은 command ID 내 첫 제출 거절·첫 비상제동·첫 후방 제안 tick과
좌표 확인 분모를 추가하고 각 시점으로 이동하는 버튼을 연결했다. 실제 실행 경로나
보고서 결과는 수정하지 않았다. 새로고침으로 적용되며 서버 재시작 불필요다.

- Node `--test tests/web/test_five_behavior_trace.cjs tests/web/test_sac_five_behavior_dashboard.cjs tests/web/test_sac_five_behavior_composition.cjs tests/web/test_sac_five_behavior_timing.cjs`: **21 passed**.
- 실제8765 서버 MERGE/AVOID의 command별 사건 시점과 두 이동 버튼 대조 PASS,
  390px overflow0·pageerror0, MERGE 화면 육안 확인. `browser.cjs/json`, 두 sequence PNG 보존.
- `git diff --check`: 통과. 현재 55개 runtime source hash 재대조에서 기존 계측3파일 차이만 유지.
- 새 수정안으로 Waymax 주행/재학습/독립 성능평가: **미실행**. 유효한 수정안으로 검증되지 않았다.

### 5. 다음 수정 작업의 범위 — 설계 제안, 미채택

1. 같은 초기 상태와 정지/감속 상태를 고정하고 actor update 전후의 mean 크기,
   보간 jerk/curvature, 후보 수락을 비교하는 출력 안정화 검증부터 한다.
   기존 평균 좌표/정규화 옵션도 비교 후보이며 옵션 존재를 채택으로 쓰지 않는다.
2. MERGE/AVOID 복구는 목표 차로와 실제 지도 곡선을 보존하고, 현재 anchor에서 공통 보간·
   운동학·전진·도로·충돌·가상 PD까지 통과하도록 생성해야 한다. 임계값 완화나 점 clipping으로
   실패를 숨기지 않는다. 포화 감속 뒤뿐 아니라 최초 거절 전 입력을 포함한다.
3. 위 비교가 통과한 설정만 별도 버전의 실행기에 연결하고 사용자가 짧은 주행 검증을 실행한다.
   adapter/decoder 의미가 바뀌면 현재 replay를 그대로 섞지 않고 새 경험을 수집한다.
   원래 학습/최종 모델/실패 결과는 기준 실험으로 보존한다. 모델 warm-start 여부는 별도 결정이다.

기존 PID3839817은 학습 완료로 종료됐으므로 앞선 시간 측정 안내의 py-spy PID 명령은
현재 실행에 사용하지 않는다. 성능 병목 sampling은 다음 실행의 PID/상태 확인 후 별도 작업이다.

노션은 2026-11-23 01:49 KST에 [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
[02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802),
[03 분석](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1),
[04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)을 갱신했다.
저장 후 다시 읽어 최신 결과·미완료 상태·새 절 중복 없음·과거 기록/하위 링크 보존을 확인했다.
첫 화면의 진행 중 요약과04의 이전 PID 안내는 완료 상태/과거 기록으로 구분했다.
