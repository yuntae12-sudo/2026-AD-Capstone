# 지도 경계 이음부·STOP 접근 후방 충돌 — 2026-11-26

상태: **2424 지도 오류 보완 확인 / STOP 후방 충돌 미해결 / 다음 학습 비활성**.
브랜치 `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + **미커밋**.
기존 변경·실험·실패를 보존. 학습/커밋/푸시/서버 시작·재시작0.
로컬 산출물 `outputs/sac_stop_approach_20261126/`.

## 원인과 변경

1. **2424의 실제 연결 경계를 잘못 끊음.** 원본 차선207의 경계38/42는 끝점이 정확히 같다.
   표시 종류가 바뀌는 shared index139에서 두 유한 선분에 따로 투영하면 한쪽은 끝점에 clamp되어
   약0.395m 차이가 생긴다. 기존0.25m 충돌 판정이 이 점을 지워 도로를67.368m로 잘랐다.
   `boundary_projection.py`와 `routes.py`의 `connected_endpoints`는 단일 공유 index·정확히 같은
   끝점·두 경계일 때만 실제 연결 선분 합집합에 투영한다. 경계 누락/간격/모호성은 메우지 않는다.
   `environment.py`의 `mapped_boundary_projection=connected_endpoint_v2`는 기존 목적지 월드 좌표를
   그대로 계승한다. 2424 도로 길이112.080m로 복구, 목적지 좌표/goal_s64.525m 불변.
   11e6의 실제 후속차선 경계 누락은 이 수정으로 복구되지 않는다.
2. **STOP 조기 감속 목적함수 비교는 실패.** `sac_stop_approach.py`의 선택 옵션
   `stop_approach_objective=configured_comfort_v1`은 구PD 보정용0.45 대신 환경comfort2.0을 사용한다.
   `sac_five_behavior_configured_stop_trial.json`에서만 비교했다. 738/e311 충돌이 남고
   STOP82 거절이10→15로 증가하여 **미채택**, 기본 selector 변경0.
3. **신호 STOP의 전후방 제약 연결도 충돌 해결 실패.** `sac_current_lane_progress.py`의
   `include_stop`, selector `current_lane_progress=all_longitudinal_v3`는 KEEP/FOLLOW에 사용하던
   시간별 전후방 위치 제약을 STOP에도 적용한다. 정지 목표/앞차/지도 상한을 유지한다.
   같은7후보/안전검사/PD/보상. `sac_five_behavior_joint_progress_trial.json` 별도 비교이며 미채택.
   생성기 개선은 고정 SAC 가중치의 새로운 학습 성과가 아니다.

## 실행 기준과 재현

Conda `its-merge`, CPU, seed0, 개발 validation만 사용. 독립 test 및 MERGE 신규 스캔 미실행.
고정 native1000 checkpoint:
`outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000`,
learner SHA `68ca8e29cbc9b363126434eabbdb1c996c9b6dc82badc167ed4e8091c078e368`.
BC0/teacher replay0. 모든 완료 평가의 optimizer/replay삽입0 및 상태 직렬화 전후SHA를 확인한다.
각 `plan.json`/`report.json`에 설정·코드·모델·manifest hash와 조건/분모를 저장한다.

`rebind_sac_development_manifest.py`: 기존45원본48시작112조건 reset, 유지112·제외0.
명령binding 차이1: 30f2 STOP 목표 좌표의 약4.15e-8m 수치 차이. 변경0이라고 기록하지 않는다.
다른111조건의 명령 동일. 이번 비교에 해당 STOP30 조건은 포함하지 않는다.
기존 manifest 불변, 새 `rebound/manifest.json` 사용. reset은 성능 입증이 아니다.

```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_boundary_joint_trial.json \
  --manifest outputs/sac_stop_approach_20261126/rebound/manifest.json \
  --checkpoint outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000 \
  --split validation --conditions 24240293b71e6198:102:KEEP \
  --ticks 200 --context-trace --output outputs/sac_boundary_recheck_NEW
```

실제 실행 `map-only`(2424), `map-regression`(2d KEEP/FOLLOW·82 STOP),
`map-rule`(같은4조건, `--policy-kind rule-reference`),
`stop-comfort`(738/e311 AVOID·82 STOP), `joint-progress`(11e6/2424 KEEP·738/e311 AVOID).
각 output의 plan에 정확한 명령 입력과 분할/설정을 보존한다.
Rule reference는 SAC 잔차0+동일7후보이며 **FrenetTeacher baseline과 다르다**.

## 원인 분석과 한계

- 기존11/24 실패와 비교: 2424는63tick 후방충돌/거절20 → 이번 지도만 보완한 평균48tick 목적지/거절0.
  기존 목적지 동일. 기존KEEP/FOLLOW2d 각83tick 목적지/거절0 유지.
  STOP82 평균191tick 목적지/거절10·비상2 유지. 전체5행동 안정성 입증이 아니다.
- 조기 감속2.0 비교: 738 collision93tick/거절29·비상28, e311 collision72/22·21,
  STOP82 goal163/15·5. STOP82 시간 단축만 보고 채택하지 않는다.
- 전후방 제약 비교: 11e6 collision47/거절11, 2424 goal48/0,
  738 collision95/21, e311 collision76/20. 738의 기존64tick 실패를 통과했지만74tick부터 다시 실패.
- `prediction-audit.json`: 현재·과거 관측으로 실제 v3 predictor를 재계산한 사후 오차.
  738 tick74/75의 뒤차3초 위치를 실제보다4.40/4.09m 전방으로 예측한다. 미래 기록은 진단에만 사용.
  **context.jsonl의 objects는 raw actors로 prediction 필드0이며 checker의 실제 예측값이 아니다.**
  초안에서 raw 필드를 예측값으로 읽은 문제를 발견해 predictor 재계산으로 수정했다.
- `queue-replay-audit.json`: e311은 나중에 앞744/뒤732 모두 목표차로에 있는 기록에서
  bumper gap3.16m까지 줄어든다. 삽입된 자차+앞뒤0.3m에 필요한5.886m보다 작다.
  tick100부터 부족. 기존로그 차량이 삽입된 자차에 반응하지 않는 제약이며,
  모든2D경로의 불가능 증명은 아니다.738은 최소7.492m로 이 부족 결론을 적용할 수 없다.
- `probe.json`, `lead-probe.json`은 이전 저장경로 exact anchor 재생 비교,
  `map-audit.json`, `seam-audit.json`, `route-comparison.json`은 원본 지도 증거.

## 남은 작업

1. 지도 보완의 확률 경로·동일 Rule 비교와 웹 반영은 아래 최종 결과로 완료했다. 선택 옵션의 기본 채택/전체 안정성은 별도 판단한다.
2. 738의 보수적 예측과 실제 감속 차이, 11e6의 최초감속·지도끝 horizon 충돌을 분리한다.
   미래 기록을 정책에 입력하거나 안전마진을 낮춰 통과시키지 않는다.
3. e311 등 기록 재생 주변차가 새자차에 반응하지 않는 상황의 평가 범위를 결정한다.
   기존 실패를 삭제하지 않는다. 주변차 모델/검사 horizon/명령 의미 변경은 근거 설명 후 사용자 결정.
4. MERGE 추가 validation 확보, 실제 다음 학습 초기Actor의 확률 검증과 진입 판단은 미완료.
   새 구성 모두 `training_permitted=false`; 다음1000 학습은 사용자 직접 실행 원칙 유지.

## 최종 검증과 인계 — 2026-11-26 20:15 KST

`analysis.json`: **21회/6고유원본/1909tick**, 모두 개발 validation. 반복·설정·정책을 섞은
단일 성공률이 아니라 실제 실행 분모다. 각 완료 보고서 optimizer/replay0·전후 상태SHA 동일.
최종 추가 `map-final`/`map-rule-final` 각각2424 48tick 목적지·거절0/비상0.
`map-stochastic`4조건:2424 KEEP48,2d KEEP83/FOLLOW83 모두목적지·거절0/비상0;
STOP82 191tick목적지·거절10/비상2,정지69→해제78→재출발81 유지.
`map-rule`4조건에서2424/2dKEEP/2dFOLLOW는48/83/83tick목적지·거절0;
STOP82는195tick기록종료·거절6/비상1. 완료 길이가 다르므로 우월성 입증으로 쓰지 않는다.

최종 경계 선언 순서/누락 처리 보완 뒤 `rebound-final`에서48reset/112조건 유지,
추가binding변경0/제외0. 최초 rebind의 미세좌표변경1과 구분한다.
실제 평가들은 `rebound`를 사용했고 덮어쓰지 않았다. 두 단계 소스 hash는 각 보고서에 보존.
`implementation-sha256.json`은 최종 코드/설정/관련검사 hash.

- pytest56개 PASS(기존NumPy경고5), 최종 경계 순서 보완 후 관련12개 재검증 PASS.
- Node11개 PASS, `git diff --check` PASS. 테스트는 가중치 학습/주행 성능을 대신하지 않는다.
- 새GIF5개: `gif-keep-2424-rule/KEEP.gif`, `gif-keep-2424-fix/KEEP.gif`,
  `gif-regression/{KEEP,FOLLOW,STOP}.gif`. Rule/SAC는 동일 runtime/hash를 검사했고,
  지도 전후는 명시적 rebound 허용 후 선택 장면/명령 일치를 검사했다. 기존11GIF 및 별도26영상 보존.
- readiness의 전체14그룹/16GIF decode·근거링크HTTP200,JS오류0·390px넘침0.
  최종COMPLETE 상태 갱신 후 브라우저 재확인PASS. `web-qa.json`, `web-readiness.png`.
  동일고정Actor 비교만 있다는 오해를 주던 웹 공통 설명도 정책/보완 비교로 정정.
- 사용자 관리8765 서버(PID352998) 유지, 시작/재시작0. 웹새로고침:
  `http://localhost:8765/?run=sac_five_behavior_pilot1000_20261123#joint-readiness`.
- 이번 진단 프로세스 모두 완료. 새1000학습·커밋/푸시0. 안정 주행 미달·새 구성비활성 유지.

노션은 아래 기존 페이지를 갱신하고 **다시 읽어 실제 문구·수치·기존 기록/링크 보존·중복없음을 확인**했다.
최초02 삽입 호출은 필수content 인자 오류로 미반영됐고, 페이지를 다시 읽어 미반영 확인 후
올바른 인자로1회 삽입했다. 최종 저장/재확인 완료, 미반영 항목 없음.
- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 최신상태/핵심결과/남은범위.
- [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): 지도수정·실패한STOP 비교옵션·웹설명.
- [03 실험 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1):21회 분모/설정별실패/지도·예측·로그제약.
- [04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32):738 64/74/75tick 재개지점,11e6/e311 구분,
  MERGE/다음학습 미완료와 수동실행 원칙.
