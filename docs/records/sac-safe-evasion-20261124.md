# AVOID 회피 완료와 후방 충돌 실행 가능성 — 2026-11-24

상태: **구현·이번 제한 검증 완료 / 안정 주행 미달 / 다음 학습 보류**. 2026-11-24 19:42 KST 갱신.
브랜치 `feature/yuntae-sac-training`, 기준 HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋.
기존 변경/실패/GIF 보존. 커밋·푸시·optimizer·서버 시작/재시작 없음.
로컬 산출물: `outputs/sac_safe_evasion_20261124/`.

## 변경과 이유

사용자 확정: AVOID는 추월 필수 조건 없이 회피하면 완료.
`avoid_completion.py` / `environment.py`: safe_evasion_v2, 기존 passed_target_v1 보존.
차로 전체 진입·방향10도·2m진행·1초dwell, NEW/REUSED, 관측된 대상의 기존3초예측 swept footprint와
목표차로 분리를 요구. 관측소실·BRAKE/EMERGENCY/HOLD는 완료근거가 아니다.
기존 실제 충돌/이탈/신호 위반 종료가 완료보다 우선한다. 보상계수/안전검사/7후보 유지,
완료시점과 완료보상 발생은 달라지는 작업 의미 변경이다.

`validate_sac_transfer_drive.py --policy-kind rule-reference`: 동일 reference에서 SAC residual=0.
Actor 출력 없이 동일 7후보/검사/PD를 적용하며 FrenetTeacher와 구분.
`render_sac_short_drive.py`, `five_behavior_trace.py`, 웹 `five_behavior.js`에서
정책 종류/작업 의미를 구분하고 동일 환경·selector·source hash 대조를 강제한다.

## 실행 기준

seed0 CPU 개발 validation, 독립 test 미사용. 고정 모델
`outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000`,
learner SHA `68ca8e29cbc9b363126434eabbdb1c996c9b6dc82badc167ed4e8091c078e368`.
BC0, 이번 optimizer/replay삽입0; 각 주행의 모델 직렬화 전후SHA로 불변 확인.
환경 `configs/experiments/sac_five_behavior_safe_evasion_v2.json`,
공동 구성 `configs/experiments/sac_five_behavior_safe_evasion_joint_v2.json`,
selector `configs/experiments/sac_fan_stop_residual_trial.json`.
PD10·관측 뒤차 감속·5점 보간 등 기존 비교 옵션이며 뒤차 가속 비교를 기본 채택하지 않았다.

`rebound/manifest.json`: 기존45원본/48시작/112조건 실제 reset, 유지112·제외0·대상/목표변경0.
최신 완료 기준으로 새 manifest 생성, 원본 불변. reset은 성능 검증이 아니다.

## 재현 입구

```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_safe_evasion_joint_v2.json \
  --manifest outputs/sac_safe_evasion_20261124/rebound/manifest.json \
  --checkpoint outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000 \
  --split validation --conditions 67a4c6c86fe551bf:22:AVOID 738b41cf13a785f8:2:AVOID e31188404edadaf1:22:AVOID \
  --ticks 200 --context-trace --output outputs/sac_safe_evasion_recheck_NEW
```

실제 실행은 `sac-avoid`, `rule-avoid`(추가 `--policy-kind rule-reference`),
`sac-regression`, `rule-regression`, `sac-stochastic`(추가 `--stochastic`)에 분리.
각 `plan.json`과 `report.json`에 사용 구성·hash·선택조건·seed·분모를 보존한다.
재실행 시 기존 출력 폴더를 덮어쓰지 않는다.

## 근본 원인 조사

- `rear_feasibility.py` / `rear-feasibility/report.json`: 이전 현재속도유지 trial의 저장 경로를
  같은 실제 anchor로 재생하고 2장면×5시점×56종 진행 프로파일을 전체 checker로 검사.
  프로파일만 바꿔 진단하며 실제 상태재현은 저장된 경로로 진행한다. 미래 로그를 후보 입력에 쓰지 않는다.
  11e6 tick37에서 생성기 끝 여유1.05m→0.1m일 때 통과8개, tick40은 탐색 통과0.
  2424 tick43 통과27개, tick45/48 통과0. 제한된 탐색 실패는 모든2D경로 불가능 증명이 아니다.
- `map_reserve_trial.py`: 생성기 끝 여유만 바꾸는 실제 주행 비교. 별도 script hash/override를 기록하며
  전체 road0.1/충돌0.3/PD/운동한계 검사 불변. 효과 확인 전 기본 코드 미채택.
- `merge_rescan.py`: 기존 topology 적합후보29원본 중 12초 이상 남은21원본/99시작 추가 조사.
  LoggedCandidateProbe 통과65시작이나 MERGE 적격0. 실제 Waymax reset 가능한 MERGE 후보0.
  나머지8원본은 남은 시간 부족으로 실행 대상 없음. 전체 WOMD 부재 결론이 아니다.

## 최종 실제 결과와 한계

`analysis.json`에 27회/11고유원본/3030tick: validation26회 + 기존 TRAIN MERGE1회.
별도 진단용 저장경로 재생158tick(2원본 반복)은 이 정책 평가 분모에 넣지 않았다.
두 상태 탐색은 총16시점/896프로파일 시도 중588개를 전체checker 검사,477개 통과.
초기 원래 실패11e6 tick18은56/56통과, tick25는0. 2424 tick43은42/56통과, tick45는0.
이는 앞선 경로 선택/감속 개선 여지가 있다는 근거이며, 늦은 상태의 전역 불가능 증명은 아니다.

| 검증 | 실제 결과 |
|---|---|
| AVOID 평균3조건 | 67/738/e311 각각29/26/30tick 회피완료. 이후67 record end176(거절17/비상7),738후방충돌91(27/25),e311후방충돌72(22/20) |
| AVOID 확률1조건 | 67에서29tick 회피완료. record end176, 거절22/비상9. 안전 주행 통과 아님 |
| KEEP/FOLLOW 회귀9조건 | 2d의 두 행동83tick goal/거절0. 기존11e6/2424후방충돌35/63 유지. FOLLOW30/314 record end176/195, 거절2/14 |
| STOP 평균/확률 | 82각191tick goal, 거절10/비상2. 69tick 정지조건→78해제→81재출발. STOP42/30 record end136/176, 거절2/2;42목표미완료 |
| 지도끝여유 비교 | 이전 현재속도보호57/66tick 충돌→59/66tick 충돌, 해결 아님. 현재설정 미채택 |
| MERGE TRAIN | 42tick 합류완료→97tick 목적지, 거절7. 기존 TRAIN1조건이며 validation 대체 불가 |

동일 새 구성의 Rule reference와 SAC 평균 비교: 8조건/7원본.
Rule은 목적지2/8·충돌4/8·거절108/798tick·비상89/798·정지89/798,
SAC는 목적지3/8·충돌4/8·거절113/794tick·비상91/794·정지80/794.
보상계수는 그대로지만 완료사건 시점은 변경됨. 각 행동/종료 길이가 다른 합계이며 독립 test가 아니다.
SAC의 한 STOP 목적지 도달만으로 전체 우월/안정 판정하지 않는다.

AVOID738/e311의 최초 거절은 회피 완료 이후 신호 STOP에서64/49tick,
이후 뒤차370/732가91/72tick에 충돌. 기존 AVOID timeout은 신기준에서 해소됐지만 후속 안전 실패는 남는다.
`map-end-audit.json`: 11e6은 `SUCCESSOR_CORRIDOR_MISSING_OR_AMBIGUOUS`,
2424는 `BOUNDARY_COVERAGE_END`. 불명확한 도로를 외삽하거나 지나가도 된다고 처리하지 않았다.

## 검증·웹·학습 진입

- pytest82 PASS: AVOID 새/구 완료·dwell/비상/관측소실·환경/route49, trace33. 기존 NumPy경고5.
- Node22 PASS: trace/dashboard17 + short-drive5.
- 평균/확률을 혼합한 STOP GIF 생성 시도는 의도된 동일 sampling 검사에서 거절됨. 산출물 없으며 검사 완화 없음.
- 새 Rule/SAC GIF: AVOID3 (`gif-avoid-*-completion/AVOID.gif`) + KEEP/FOLLOW/STOP3 (`gif-regression/`).
  완료시점 `done@...` 표시. 기존GIF/실패/보고서 보존. 웹 readiness에 실제 모델/새task/Rule잔차0/성과미달 표시.
  서버 PID352998 유지, 재시작0. 브라우저 최종 결과는 `web-qa.json`.
- 다음1000회는 미실행·비활성. `sac_five_behavior_safe_evasion_joint_v2.json`은
  초기Actor10000+freshcritic/replay 설정이지 검증한 native1000의 학습재개가 아니다.
  실제 학습 초기정책/설정의 확률검증과 진입 판단을 분리한다. 기존 replay를 hash 검사 우회해 재사용하지 않는다.

## 다음 재개 지점

1. 초기에는 안전한 경로가 존재하고 이후 잃는 두 후방 장면: 선택 경로의 현재 실행 부분과
   신호/횡단 객체/뒤차 제약을 함께 추적한다. 지도끝여유나 가속예측만 조절하는 실패 대안을 반복 채택하지 않는다.
2. 짧은 mapped-prefix 목적지 이후3초 검사 범위와 불명확한 후속도로, 기록 재생 뒤차의 비반응성을
   분리한다. 실제 지도 연결로 해결 가능한지 먼저 확인하고, 목적지/예측/주변차 동작 규약 변경이 필요하면
   근거를 설명한 후 사용자 확인을 받는다. 기존 frozen 실패는 새 학습용 장면선정과 별도로 보존한다.
3. MERGE는 새 적합 원본을 확보해야 한다. 이번99시작은 후보 조사이지99독립 장면이 아니다.
4. 같은 모델/설정의 회귀·Rule대조·실제 학습초기정책 확률검증 후에만 수동1000명령 활성 여부를 판단한다.

## 저장/반영 확인

2026-11-24 19:45 KST. 웹 최종11GIF 재생/링크 PASS, JS0·모바일overflow0.
로컬 작업 결과·현재 상태·다음 작업을 아래 기존 노션5페이지에 반영하고 각각 다시 읽어 확인했다.
첫 화면의 오래된 미완료 항목(속도확률검증/실행연결)과 현재Frenet 대조군 표기도 현 상태로 바로잡았다.
과거 실험/실패·상세페이지 연결 보존, 동일 최종기록 중복없음 확인.

- 첫 화면: https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- 결정: https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525
- 구현: https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- 결과: https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- 다음 작업: https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32
