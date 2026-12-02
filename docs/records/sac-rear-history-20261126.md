# 뒤차 예측 오차·STOP 경로 선택 분리 — 2026-11-26

상태: **이번 비교 완료 / 충돌 미해결 / 비교 옵션 미채택 / 반응형 뒤차 비교 사용자 확인 대기**.
20:14 지도 보완 작업의 후속이며 과거 결과는 별도 보존한다.
코드 `feature/yuntae-sac-training` / HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋.
학습/커밋/푸시/서버 시작·재시작0. 로컬 결과 `outputs/sac_rear_history_20261126/`.

## 예측 가설과 비교

기존 v3는 과거1초 속도11점의 선형 기울기에 2표준오차 여유를 빼 감속을 예측한다.
738 실패구간에서는 속도 관측 노이즈로 감속을 작게 측정하는 영향과 이후 더 강해지는 감속이 섞여 있다.
`history-audit.json`: 같은 과거1초 위치11점의 2차식으로 가속도를 측정하면
738 tick75의3초 위치 오차4.09→3.13m. 위치의3차식으로 현재 가속도를 추정하는 진단도 했지만
분산/불안정성이 있어 구현하지 않았다. 미래 기록은 오차 측정에만 사용했다.

`prediction_position.py`: 관측 속도 v3가 감속을 인정한 경우에만 위치 기반 추정,
같은2표준오차 차감·속도기울기/기존3m/s² 상한. 현재/과거만 사용하며 전방차·가속·유효하지 않은
속도 이력은 감속 추정0. 위치 이력이 유효하지 않으면 기존v3으로 fallback.
새 모델 `observed_rear_position_braking_v5`는 **기존 사용자 허용한 관측 감속 비교 범위의 별도 옵션**,
기본 채택이 아니다. PD/3초 horizon/안전 마진/보상/7후보 불변.

`coverage-audit.json`: 개발validation18원본의 기록 ego 상태에서1초 간격 조사,
감속 예측134쌍의3초 종방향 오차 MAE2.543→2.421m.
하지만 실제보다1m 이상 뒤로 예측하는 경우37→46쌍 증가.
이는 반응형 주변차/안전한 주행 검증이 아니며 평균 오차만으로채택하지 않는다.

## 실제 실행 기준

Conda its-merge, CPU seed0, 고정native 공동1000 checkpoint
`outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000`.
learner SHA `68ca8e29cbc9b363126434eabbdb1c996c9b6dc82badc167ed4e8091c078e368`.
manifest `outputs/sac_stop_approach_20261126/rebound-final/manifest.json`.
새 학습/replay 삽입0, 각 실행 전후SHA 동일 여부 확인. 독립test 미사용.
기존 v3 결과는 이전 실행 인용이며 이번 재실행과 구분한다.

- `position-only`: 새 예측만.738 collision91tick/거절25, e311 collision73/거절21.
- `position-progress`: 새 예측+이전 STOP 전후방 위치 제약.738 collision96/거절21,e311 collision76/거절20.
- `rule-position`: 새 예측의 동일7후보 잔차0 Rule reference. FrenetTeacher와 구분.
- `regression`:2424 KEEP·2dKEEP/FOLLOW·82STOP 회귀.

**위치 추정 v5는 충돌을 해결하지 못했고 과소예측 증가도 있어 미채택.**
가중치 학습 효과와 규칙 생성기/예측기의 변경 효과를 혼동하지 않는다.
각 plan/report에 설정·모델·소스·manifest hash/분모 보존.

## 같은 상태의 실행 가능성

`feasibility.py`는 기존joint-progress 저장경로를 exact anchor로 재생한 뒤,
738 tick64/74와e311 tick49/55에서 CV/v3/v5 세 예측으로 각각21종 진행 프로파일을 탐색한다.
현재·과거만 사용, 모든 생성경로에 기존 전체checker 적용. 탐색후 원래v3을 복구하고
원래 저장경로만 실제replay한다. 후보 수를 실행기의7개보다 늘리는 변경이 아니다.

- 738 tick64: CV0/21,v3와v5 각21/21통과. v3 rear최소12.523m/front최대18.937m.
- 738 tick74: CV/v3 각0/21,v5 21/21. v3 rear최소14.300m/front최대14.095m로상충,
  v5 rear최소13.465m로간신히경로존재. 작은예측변화가한tick실패지연을만들지만주행해결은아니다.
- e311 tick49/55: 각모델21/21통과. 나중의충돌을초기부터불가능했던것으로분류하지않는다.

## 진단 기록 보완

`scripts/sac_drive_context.py`가 raw 관측과 실제 `_check_objects()` 예측을 분리해서 기록한다.
기존 `objects` 필드는 그대로 두고 의미를 명시, `checker_predictions`에 실제모델/감속/가속과
1/2/3초예측위치를 추가했다. 미래WOMD 정답위치가 아니다. 현재pose/크기가 유일하게일치할때만
관측ID를부여하고, cached/missing/중복배치는 ID후보와null로표시해추측하지 않는다.
과거 raw objects의 prediction=0을 checker가 감속을 무시한다는뜻으로읽지않도록 한다.

## 경로 선택 목적함수의 별도 비교

`CurrentLaneProgress.balance_stop_clearance` / `balanced_stop_clearance_v4`:
STOP에서 실제예측상 앞차/뒤차가 있고3초뒤 후방최소진행>0일때,
기존 전방최대/후방최소의 중간점을 향한 상수가속도 목표를 첫 PD 참조속도 목적에 추가한다.
한계 내에서 마지막순간까지최소후방여유만만족하려는선택을분리검증한다.
앞뒤위치제약/정지목표/지도/운동한계/7후보는그대로다. 불가능한목표를옮기거나
KEEP/FOLLOW의목적함수에이균형항을넣지않는다. 재귀안전성증명은아니다.

- 기존v3+균형 `balanced-stop`:738 collision96tick/거절22/비상21,e311 collision78/22/20.
- 위치v5+균형 `position-balanced`:738 collision97/22/21,e311 collision78/22/20.
- **둘다미채택**. 실패시점이늦어져도해결로분류하지않는다. 추가50회/100회학습을실행한결과가아니다.

## 최종 분모·검증 — 2026-11-26 20:41 KST

`analysis.json`: **14회/5고유원본/1254tick**, 전부seed0 개발validation 고정정책.
서로다른설정·동일장면반복을합쳐성공률로쓰지않는다. optimizer/replay삽입0·모든완료보고서의상태SHA불변.
`regression`4조건:2424 KEEP48,2dKEEP83/FOLLOW83 모두목적지·거절0/비상0,
STOP82 191tick목적지·거절10/비상2 유지. `rule-position`의738/e311은SAC와같은91/73tick충돌.
이번새옵션의확률주행·독립test·다seed·MERGE새원본조사는미실행. 이미평균에서충돌이남아채택하지않는다.

`same-state-feasibility`는 별도저장경로129tick재생/4시점/3모델/252프로파일시도,
189개실제전체검사/189개통과. 이재생을14정책평가분모에포함하지않는다.
`coverage-audit`는18원본/후방관측567개 중10원본의감속예측134쌍; 기록ego의사후예측오차이며
실제제어주행/독립평가/반응형차량검증이아니다.

- 관련pytest **50개 PASS**(새위치추정/원시관측-예측구분/미래변조불변/앞뒤제약/기존trace).
- 실제405회귀tick의context에예측snapshot별도저장 확인. 기존raw관측/기록의호환성보존.
- `git diff --check` PASS. `implementation-sha256.json`에최종관련소스/설정hash.
- 새Rule/SAC GIF2개 `gif-738/AVOID.gif`, `gif-e311/AVOID.gif`.
  두경로의같은모델/seed/환경/selector/source hash를렌더러에서검사했다.
- 대시보드최신후속결과·원인분리근거·미채택상태반영. 기존16+새2 총18GIF(16선택그룹),
  실제decode/근거링크HTTP200·JS오류0·모바일overflow0. `web-qa.json`, `web-readiness.png`.
- 사용자서버PID352998/8765 유지. 새서버/학습/커밋/푸시0. 이번진단프로세스모두종료.

## 재현 명령

```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py   --manifest outputs/sac_stop_approach_20261126/rebound-final/manifest.json   --configuration configs/experiments/sac_five_behavior_position_prediction_joint_trial.json   --checkpoint outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000   --split validation --conditions 738b41cf13a785f8:2:AVOID e31188404edadaf1:22:AVOID   --ticks 200 --context-trace --output outputs/sac_rear_history_recheck_NEW
```

위치는선택모델`observed_rear_position_braking_v5`. `position-progress`구성은
`sac_five_behavior_position_progress_joint_trial.json`, 균형비교는
`sac_five_behavior_balanced_stop_joint_trial.json`/`sac_five_behavior_position_balanced_joint_trial.json`.
정확한각조건/환경/selector/seed/hash는실제실행의plan/report를따른다. 기존output덮어쓰기금지.

## 다음 단계와 확인 대기 범위

`docs/records/sac-reactive-traffic-comparison-proposal-20261126.md`에구체적인비교안을남겼다.
현재주변차는기록재생. 설치Waymax의IDMRoutePolicy/PlanningAgentEnvironment actor인터페이스를
읽어반응형연결가능성을확인했으나구현/실행하지않았다. 기록경로를따르는배경모델에미래경로geometry가
쓰인다는한계도명시했다. SAC관측/teacher로미래정답을공급하는변경은없다.

후방차가자차를보고감속하는원인분리비교는실제배경차동작변경이므로,
기존예측변경승인과달라AGENTS§8에따라사용자확인을요청했다. **답변전변경/실행하지않음**.
기존로그재생benchmark/실패기록/명령/보상/안전마진은보존. 반응형이좋아져도현재실패해결이나
기본환경채택으로치환하지않는다. MERGE validation/실제다음초기Actor/수동1000학습진입은미완료.

노션 저장·재확인 결과는 아래에 기록한다.


노션 **저장 및 재읽기 확인 완료**(2026-11-26 20:42 KST):
- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4):후속14회/미채택/승인대기 요약.
- [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802):위치감속·STOP균형옵션·checker예측로그 분리.
- [03 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1):실패수치/134예측쌍/252프로파일/14회분모/웹검증.
- [04 다음작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32):실제반응형뒤차비교 사용자확인대기·미구현/미실행,기존미완료범위.
기존20:14/11월24일 기록·하위링크 보존,새날짜절각1개확인. 미반영항목없음.
