# STOP 접근 거절·정지 유지 후속 수정 — 2026-11-23

## 범위와 기준

사용자의 다음 수정 요청에 따라11:35 기록 이후 STOP 접근 최초 거절을 분석했다.
branch `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` 위 **미커밋**.
고정 Actor10000의 미채택 규칙 보조 생성기 진단이며 SAC 가중치 학습 개선이 아니다.
PD·보상·7후보·운동/도로/충돌/신호 검사와 STOP 위치/속도/대기 기준은 변경하지 않는다.
장기 학습·서버 시작/재시작·커밋·푸시는 수행하지 않는다. 기존 웹 PID23564 유지.

실행은 `its-merge`, CPU, seed0, 결정적 평균, 각 최대200physical tick의 짧은 진단이다.
원본 Actor `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`,
SHA256 `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
v3 manifest `outputs/sac_obstruction_rebound_v3_20261123/manifest.json`,
SHA256 `0d536ac94b00db7b62ce8a86eb16049f77ccd5e6e0c7e860221d2eeda7d0f2fe`.
이번 작업에서 장면·상위 명령 바인딩·원본 데이터·모델 가중치는 변경하지 않는다.
각 실행 당시 소스/설정 SHA는 plan/report를 기준으로 한다. 독립test는 사용하지 않았다.

로컬 산출물 루트 `outputs/sac_stop_approach_20261123/`.
과거 대조는 `outputs/sac_remaining_recovery_20261123/`의 v7/v11 기록이며 이번 재실행이 아니다.

## 확인한 원인

1. validation 표지판82b9452d05eb833a:2의 v11 최초 거절은28tick의
   `virtual_pd_stop_boundary`다. 차량 앞부분의 미래 경로좌표132.474380885m가
   정지 경계132.469829141m를 약4.55mm 넘는다. TTC 거절이 아니다.
   28/29tick은 REUSED,30tick부터 EMERGENCY, 이후 측정 가속도 약−6m/s²와
   미래 곡률변화율 위반으로 연쇄 거절했다. 이전 v7은같은 첫거절 이후 즉시 비상이었으나
   최종 비상8tick, v11은13tick이었다. 첫 거절 수치만으로 전체 성능 우열을 판단하지 않는다.
2. 후보 점의 이동거리만 제한하면 PD 이동거리까지 제한되지 않는다.
   실제 기록 anchor/제동 memory의 직선 회귀에서도 참조8.04998m 이내인 경로를
   PD로 따라가면 그보다0.3m 이상 더 이동했다. PD 응답을 포함한 프로파일은 해당 거리 안에 머문다.
3. TRAIN 표지판58740fbcb0e50a46:2,66tick은 speed3.02846m/s·acceleration−0.93907m/s²·
   남은 후보거리2.14187m다. 기존 jerk 생성 여유16으로 필요한 최소 참조거리는 약2.32544m,
   여유19.5에서는 약2.12402m다. 이는 특정 스칼라 참조 문제의 필요 거리이며 전체 주행 성공 증명이 아니다.
   같은 시점의 PD까지 제한한 LP는19.9에서도 infeasible이므로 늦어진 상태에서 단순 여유 변경만으로
   복구된다고 주장하지 않는다. 처음부터 생성 여유를 바꾼 별도 rollout으로 확인한다.
4. v12 신호738b41cf13a785f8:42는138tick에 목표거리0.999509m·속도0.090306m/s로
   기존 정지 기준을 만족했다. 그러나 목표 중앙으로 더 가려는 목적이 속도를 다시 올려
   144tick에0.2007m/s가 되어10tick 대기 조건이 초기화됐다. 이후 기록 끝까지 완료하지 못했다.
   완료 기준 자체의 문제가 아니라 이미 만족한 정지 목표를 유지하지 않는 후보 목적 문제다.

근거: `baseline-rejections.json`, `profile-feasibility.json`, `jerk-headroom-checks.json`, 각 ticks/decisions.
스냅샷 검사에서는 최초 거절 이전 NEW 경로의 PD memory를 실제 기록 anchor로 재구성했다.
정확한 Waymax 분기 재실행과 구분하며 원본 미래 궤적은 정책 입력에 넣지 않았다.
초기 probe에 `target_estimated`가 없어 실패한 진단은 STOP의 현재 객체만 사용하는 false 상태를
명시해 재실행했다. 원본 로그를 수정하지 않았다.

## 구현과 대조

- `sac_pd_reference_v12.py`: 기존 저속 KEEP의 직선 PD 거리 제약을 STOP 접근 후보에도 적용한다.
  실제 조향·포화·정렬을 완전히 대신하지 않으므로 기존 full checker를 계속 통과해야 한다.
- `sac_pd_reference_v13.py`: STOP 후보 생성기의 jerk 여유만19.5m/s³로 시험한다.
  실제 검사20m/s³는 그대로다. 스냅샷82b9는16/18.5/19.5에서 통과했지만19.9에서는
  2D jerk20.00195로 실패했으므로19.9를 채택하지 않았다. 기록된 실패는 보존한다.
- `sac_pd_reference_v14.py`: 위치와 속도가 기존 STOP 범위에 들어오면 해당 episode/command에
  정지 목표를 유지한다. 제어 과도 응답으로 순간 속도가 다시 올라가도 가속 목적을 재설정하지 않는다.
  위치가 범위를 벗어나거나 명령/episode가 바뀌면 유지 상태를 풀고 새 목표를 적용한다.
  완료 이벤트를 조작하지 않으며 위치1m·속도0.2m/s·대기10tick을 그대로 사용한다.
- 모든 새 설정은 `training_permitted=false`, `NOT_DEPLOYED`이며 기본 학습/평가 설정을 바꾸지 않는다.
- `sac_pd_reference_v15.py`: v13의 강화된 jerk 생성 여유를 제외하고 기존16/18.5를 복원한다.
  STOP PD 거리 제약과 정지 유지 수정만 함께 비교한다. 새 조건부 학습 채택이 아니다.
- 웹 비교 목록의16개 절단을 제거해 새 비교가 추가되어도 기존 GIF를 숨기지 않는다.
  경로/행동 검증은 그대로 유지하고 실제 브라우저에서 과거·최신 자료를 확인한다.

## 중간 결과: v12

| 조건 | 과거 v11 | 이번 v12 |
|---|---|---|
| TRAIN 표지판5874… | 157tick ROUTE_GOAL·비상8·STOP완료/재출발1 | 156tick ROUTE_GOAL·비상7·STOP완료/재출발1 |
| TRAIN 정체13aa… | 135tick 기록끝·비상0·STOP완료/재출발1 | 동일 종료·비상0·STOP완료/재출발1 |
| validation 표지판82b9… | 195tick 기록끝·비상13·STOP완료/재출발1 | 195tick 기록끝·비상9·STOP완료/재출발1 |
| validation 신호738b… | 156tick 기록끝·비상10·STOP완료/재출발1 | 156tick 기록끝·비상11·STOP완료0·재출발0 |

v12는 표지판의 비상을 줄였지만 신호 정지 유지가 악화했다. 일부 지표만 보고 채택하지 않는다.
v13도 TRAIN 표지판에서 비상65·재출발0·196tick 기록끝으로 악화했다. 이는 별도 실패 이력으로 남긴다.
v14도 TRAIN 표지판 비상65/196·재출발0이었다. 정지 유지가 바로잡혀도 해당 자세에서
직선 재출발 후보의 미래 도로이탈은 해결되지 않았다. 목표는 차량 기준 전방1.0305m/횡−0.1396m.
별도 공간 곡선의 직선 prefix0.05/0.1/0.2m 진단은 곡률변화율0.841/1.363/1.061>0.5로
실패했다. `launch-curve-checks.json`의 제한된 스냅샷 진단이며 실제 분기 rollout이나
전역 불가능 증명이 아니다. 해당 곡선은 runtime에 넣지 않았다.

## 최종 v15와 남은 실패

13:45 KST 집계: v12~v15 및 후방 충돌 회귀 **10실행 모두 COMPLETE, 18episode/2816physical tick**.
고유6scene/6시작행동조건의 반복 개발 진단이며 독립 성공률 분모가 아니다.
전 실행 learner 전후 SHA 동일·학습 update0·replay삽입0.
최신 v15만6조건/844tick이며 TRAIN3/472tick·개발validation3/372tick이다.

| 조건 | 과거 대조 비상 tick | v15 결과 | STOP 완료/재출발 |
|---|---:|---|---|
| TRAIN 표지판5874…:2, v11 | 8/157 | 7/156, ROUTE_GOAL | 1/1 |
| TRAIN 정체13aa…:62, v9 | 0/135 | 0/135, RECORD_END | 1/1 |
| validation 표지판82b9…:2, v11 | 13/195 | 9/195, RECORD_END | 1/1 |
| validation 신호738b…:42, v11 | 10/156 | 11/156, RECORD_END | 1/1 |
| TRAIN 정체3164…:2, v9 | 13/181 | 13/181, COLLISION | 1/1 |
| validation 정체e186…:82, v9 | 21/21 | 21/21, COLLISION | 0/0 |

표지판2조건은 접근 비상이 줄었으나 신호는 v11보다1tick 악화했다.
신호 v12의 STOP완료0은 v15에서 정지138/해제147/재출발153tick으로 복구됐다.
v11의 재출발150tick보다 늦으며 새 성공 장면 확보가 아니다.
TRAIN 표지판은 정지117/해제126/재출발133tick 뒤156tick 경로 목표 도달.
기존 후방 충돌2조건은 여전히 실패했다. 3164는 STOP 후 FOLLOW→KEEP165tick,
168tick부터 비상,181tick충돌이고 e186은 처음부터 미래충돌 거절 후21tick충돌이다.
**다음 본 학습 보류. v15도 미채택이며 전체 안정 주행을 확보하지 못했다.**

다음 수정 지점은 v15 표지판82b9의 첫 거절34tick과 TRAIN 표지판64tick이다.
기존28tick PD 경계 위반을 늦췄으나 안전한 감속을 끝까지 이어가지 못했다.
잔여 거리·실측 감속·직선 PD LP feasible 영역·full checker 불일치를 대조해,
불능 상태에 들어가기 전 재계획 목표를 검증해야 한다. 안전 한계 완화로 통과시키지 않는다.
후방2조건은 정지 목표와 뒤차 CV 및 지도 끝 PD 제약을 별도로 풀어야 하며,
현재 제한된 표본/LP 실패로 모든 안전 경로가 불가능하다고 결론내리지 않는다.

## 검증

최종 관련 pytest41 PASS(기존 NumPy 경고1개, STOP 회귀8개 포함).
Node 주행/5행동/trace20 PASS. 물리 기준을 완화하지 않고 실제 PD의 이동거리와 명령별 정지 목표
유지를 검사한다. 전체 장면 주행 안정성이나 학습 성공을 대신하지 않는다.

```bash
python -m pytest -q tests/environment/test_stop_interpolation.py \
  tests/five_behavior/test_joint_runner.py tests/five_behavior/test_integration.py
```

실제 rollout은 아래 형식이며 설정 v12/v13/v14/v15 및 split/conditions/output을 명시한다.
기존 결과를 덮어쓰지 않도록 새 output을 사용한다. 이는 본 학습 명령이 아니다.

```bash
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_command_trial_v15.json \
  --manifest outputs/sac_obstruction_rebound_v3_20261123/manifest.json \
  --ticks 200 --split validation --modes STOP \
  --conditions 82b9452d05eb833a:2:STOP 738b41cf13a785f8:42:STOP \
  --output outputs/sac_stop_approach_recheck_next
```

TRAIN 대조는 `58740fbcb0e50a46:2:STOP 13aa35ab0bfd6381:62:STOP`이다.
e186/3164는 v15에서도 실제 후방 충돌을 확인했다. AVOID시간초과·MERGE validation0은
이번에 재검증하지 않았다. 새 본 학습/전체validation/다른seed/독립test/PPO통합은 미실행이다.

## 웹·노션 반영 확인

기존 joint run의 readiness에10개 실행과 최종 결과를 연결했다. 새 GIF4개는 같은 Actor/manifest/
명령 선정본의 v11→v15 표지판2조건·신호1조건 및 실패 v14→v15 TRAIN 표지판 비교다.
학습 전후나 Rule-based/SAC 비교로 이름 붙이지 않았다. 기존15비교 이력/28GIF를 보존한
총19비교 이력/32GIF와54주행+3적합성 보고서 링크를 실제 브라우저에서 확인했다.
STOP 단계·과거 실패·MERGE 미평가 유지, pageerror0·390px 가로넘침0.
`web-stop-approach-qa.json`, `web-stop-approach.png`, `web-stop-approach-status.png`에 근거를 저장했다.
Headless 한글 폰트 미설치 스크린샷 한계는 DOM 검증과 구분했다. 최신 GIF의 마지막 프레임도
직접 확인했다. 기존8765 서버는 재시작하지 않았으며 웹 새로고침으로 최신 자료가 표시된다.

2026-11-23 13:47 KST 기준 결과를 아래 기존 노션 페이지에 갱신하고 저장 후 재조회했다.
핵심 문장·수치·기존 제목 보존·새 절1개만 존재함을 확인했다.
첫 화면 현재 요약을 갱신했고 과거 실패 결과는 삭제하지 않았다.
`notion-verification.json`에 검증 결과를 남겼다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 현재 부분 개선·본 학습 보류·최신 웹 수량.
- [02. 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): STOP PD 거리·정지 유지·미채택 v15 범위.
- [03. 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1):10실행 분모·개선/악화·후방 실패 보존.
- [04. 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): 다음 거절 분석 시점·재현 명령·웹 확인.

최종 compileall 및 git diff --check 통과. 관련 pytest41 PASS를 최종 v15 hook 이후 재확인했다.
작업 종료 시 짧은 검증/렌더링은 모두 종료했으며 새 학습·서버 시작/재시작·커밋/푸시0이다.
