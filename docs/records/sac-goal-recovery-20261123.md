# 명령 대상 재선정·STOP 목표 정지와 재출발 보완 — 2026-11-23

## 범위와 상태

사용자의 후속 수정 및 STOP 목표 정지·재출발 개선 요청에 따른 실제 코드 수정과 짧은 주행 검사다.
고정 Actor10000의 **미채택 규칙 보조 후보 생성기**를 보완했다. SAC 가중치 학습 개선이 아니며
BC·teacher replay·학습 update는 없다. 기존 PD·보상·충돌/운동/도로 검사·7후보 수를 유지한다.
기본 실행 설정과 기존 manifest는 보존하고 새 설정/출력에만 적용했다. 본 학습은 아직 보류한다.

코드 기준: `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` 위 **미커밋**.
이번 기록은 앞선 [09:15 PD 복구 기록](sac-pd-recovery-20261123.md)의 후속이다.
커밋/푸시·장기 학습·서버 시작/재시작은 하지 않았다. 실행은 CPU, `its-merge`, seed0, 평균 경로다.
독립 test는 사용하지 않았다. 같은 장면의 반복 및 다른 행동을 독립 장면으로 세지 않는다.

## 확인한 원인과 구현

1. `src/environment/five_behavior/obstruction.py`와 환경의 opt-in `current_obstruction_v2`:
   단순히 60m 안에 있다는 이유로 멀어지는 빠른 앞차를 AVOID 대상으로 고르던 조건을 수정한다.
   실제 CV 충돌 예상·느린 진행 방해를 구분하고 현재 유한 차로에 추월 완료 공간이 있는지 필요조건을 검사한다.
   움직이는 FOLLOW 대상 때문에 그 차량의 현재 위치 앞에 고정 traffic STOP을 만드는 조건도 분리한다.
2. `sac_pd_reference_v5.py`: KEEP/FOLLOW에도 PD 참조 보완을 적용하고 FOLLOW 간격·대상 속도,
   STOP 목표까지 남은 거리로 후보 속도를 제한한다. 실제 검사나 보상을 완화하지 않는다.
3. `sac_pd_reference_v6.py`: 저속 STOP의 측정 횡가속을 보존한 곡선으로 연결하고 정지 부근의
   작은 종·횡 잔차를 줄인다. 허위 초기 속도/가속도 설정 없이 곡률변화율 위반을 줄이는 보완이다.
4. 후속 `current_obstruction_v3`: STOP 재출발 뒤 tick170, 뒤쪽 11.637m에 있는 차량1540을
   근거로 ego 현재 위치에 traffic STOP 목표를 만들고 tick172에 STOP_OVERSHOOT가 발생했다.
   이 원인은 `followup-stop-analysis.json`에 재구성했다. **현재 앞쪽에 있는 장애물만** traffic STOP
   목표의 근거로 허용한다. 뒤차 충돌 예측·신호·정지표지판·명시적 정지 목표는 유지한다.
5. `validate_sac_transfer_drive.py`: 정확한 `scene:start:MODE` 선택, STOP 목표 위치/속도 충족·HOLD·
   원인 해제·실제 출발 이벤트를 기록한다. 부분 행동 검사나 기록 끝을 전체5행동 성공으로 분류하지 않는다.
   웹에는 각 단계의 첫 시각을 표시한다. 첫 재출발 확인이 이후 모든 STOP의 성공을 뜻하지 않는다.

현재 비교 설정은 `sac_five_behavior_command_trial_v6b.json`(v6 후보+v3 명령 바인딩)이며
`training_permitted=false`다. 이전 v4/v5/v6와 v2 바인딩은 재현용으로 보존한다.

## 장면 재선정과 적용 범위

`scripts/rebind_sac_development_manifest.py`로 기존 원본115조건/47시작점/44scene를 별도 reset했다.
v2와 v3 모두111조건을 유지하고 움직이는 앞차와 관련된 STOP4조건을 제외했다.
새 원본 확보/증강/학습 데이터 확장 결과가 아니다. 공식 split·원본·시작점·출처를 보존한다.

- 기존: `outputs/sac_merge_stop_verified_20261122/manifest.json`
  SHA256 `49bf22be0e7cfbc20c2a9f2a53a512de3f65ca2b037ac24f9619174bdf3d92f6`.
- v2: `outputs/sac_obstruction_rebound_20261123/manifest.json`.
- v3: `outputs/sac_obstruction_rebound_v3_20261123/manifest.json`.
  SHA256 `0d536ac94b00db7b62ce8a86eb16049f77ccd5e6e0c7e860221d2eeda7d0f2fe`.
- TRAIN K/F/M/A/S = 27/16/1/5/14, 개발 validation = 20/15/0/3/10.
- AVOID `21f584ad2dd5d7b8:56`의 대상14→2. 기존 대상14의 유한 차로 추월 불가능 기록은 보존한다.
  새 대상의 AVOID8조건 기하 점검은 모두 `NOT_RULED_OUT_NOT_VERIFIED`다. 성공을 증명하지 않으며
  실제 첫 AVOID 주행은120tick에 여전히 시간 초과로 실패했다. MERGE validation은 여전히0이다.

## 이번에 실제 실행한 주행 결과

모든 경로는 로컬 `outputs/sac_goal_recovery_20261123/` 아래다. 보고서/plan은 실행 당시
모델·manifest·환경·소스 SHA를 포함한다. 뒤늦게 수정된 현재 소스와 실행 당시 소스를 혼동하지 않는다.
Actor 원본 `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`,
SHA256 `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.

| 실행 | 분모/조건 | 결과와 한계 |
| --- | --- | --- |
| binding-only | TRAIN K/F, 같은 scene·시작,2회 | 새v2 명령+v4: KEEP96tick 기록 끝, FOLLOW84tick 충돌. 초기 잘못된 STOP은 없어졌지만 안전 주행은 미확보 |
| follow-pd | 위와 동일2회 | v5 KEEP/FOLLOW 모두96tick 기록 끝, 각 비상18tick. FOLLOW 충돌은 이 관측 구간에서 사라졌지만 완주·안정성 증명 아님 |
| stop-baseline | TRAIN STOP3조건/3scene | v4:3164…105tick 충돌·완료0;13aa…135tick 기록 끝·완료1;5874…196tick 기록 끝·완료0 |
| stop-lifecycle | 위와 동일3회 | v5:앞2개 baseline과 같은 완료/종료. 표지판 STOP은 여전히 목표 정지 미완료 |
| stop-arrival | 위와 동일3회 | v6:3164…목표 정지22/HOLD31/해제41/재출발48tick·완료1. 이후 잘못된 후방 STOP으로172tick TASK_LOST.13aa…정지19/HOLD28/해제55/재출발60tick·완료1.5874…완료0 |
| rebound-lateral | TRAIN M/A2조건/2scene,각 최대120tick | MERGE 완료1·비상15/120. AVOID 완료0·비상13/120·TASK_LOST. M 완료가 전체 route 완주를 뜻하지 않음 |
| stop-validation | 개발 validation STOP3조건/3scene,372tick | e186…21tick 후방 충돌(비상21),82b9…195tick 기록 끝·완료0,738b…156tick 기록 끝·완료0. 목표 정지·재출발 모두 미확인 |
| forward-stop-baseline | v3 바인딩,TRAIN STOP3164…1조건 | v4:105tick 충돌·완료0. 같은 바인딩으로 재실행한 대조군 |
| forward-stop-guard | v3 바인딩,TRAIN STOP2+K/F2조건,3scene·508tick | 3164…STOP완료/재출발 유지,잘못된 STOP 생성0. 그러나181tick 후방충돌·비상13.13aa…135tick 기록끝·완료1·비상2. K/F 각각96tick 기록끝·비상18 |

실행 회계 `execution-summary.json`: 이번9개 짧은 rollout 실행/23episode/2972physical tick 모두 COMPLETE.
모든 learner 전후 SHA 동일, 학습/optimizer/replay0. 같은 장면 반복을 독립 표본으로 합산한 성능이 아니다.
새 v3 검증의 KEEP/FOLLOW 결과는 v2의 v5와 동일하며 회귀/개선으로 과장하지 않는다.
`restart-late-failure.json`에는3164…의166tick 후보 거절(중앙/±0.2m 미래충돌,나머지 곡률변화율),
168tick 비상제동,181tick 뒤차1540 충돌 순서를 기록했다. 잘못된 STOP170tick보다 거절이 먼저라서
후방 STOP 생성만 없애면 안전 주행이 된다는 가설은 기각한다. 단계 완료와 episode 실패를 함께 보고한다.

STOP validation 남은 원인:

- `e1869bfa31744623:82`: 첫 tick 미래 충돌 예측, 전 구간 비상제동, 목표6.547m 전에서 뒤차19와 충돌.
- `82b9452d05eb833a:2`: tick25 곡률변화율0.8884 >0.5. 종료 때 목표3.829m 전 정지, 완료0.
- `738b41cf13a785f8:42`: tick35 미래 jerk23.084 >20. 기록 끝 목표2.486m,속도0.610m/s, 완료0.
- TRAIN 표지판 `58740fbcb0e50a46:2`: 기록 끝 목표1.366m,속도0.254m/s. 위치1m/속도0.2m/s 기준을
  만족하지 않았으므로 완료로 세지 않는다. 정지 허용 오차를 넓혀 통과시키지 않았다.

## 재현 명령과 검증

```bash
conda activate its-merge
# 새 출력 이름으로 실행한다. 원본 manifest와 기존 보고서는 덮어쓰지 않는다.
python scripts/rebind_sac_development_manifest.py \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --environment configs/experiments/sac_five_behavior_obstruction_v3.json \
  --output outputs/sac_obstruction_rebound_v3_20261123
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_command_trial_v6b.json \
  --manifest outputs/sac_obstruction_rebound_v3_20261123/manifest.json \
  --ticks 200 --conditions 3164f239951863c2:2:STOP 13aa35ab0bfd6381:62:STOP \
    1040032268476ad1:102:KEEP 1040032268476ad1:102:FOLLOW \
  --output outputs/sac_goal_recovery_20261123/forward-stop-guard
python -m pytest -q tests/five_behavior tests/environment/test_sac_fan_restart.py \
  tests/planning/test_sac_fan.py tests/visualization/test_five_behavior_trace.py
```

위 명령은 이번 실제 실행 명령이며 재실행에는 새 출력 이름이 필요하다. pytest133 PASS,
기존 NumPy2차원 cross 경고11개. 실제 측정 anchor 유지·저속 곡률변화율·뒤차 traffic STOP 금지 및
앞쪽 정지 장애물/명시적 목표 보존을 검사했다. Node 주행/5행동/trace20 PASS.
STOP `329a…` 선택은 새 manifest에서 제외되어 preflight가1회 거절했다. rollout/출력 생성 전 중단으로
주행 실패와 구분하며 올바른 조건으로 다시 실행했다.

## 웹·후속 검증

웹 `sac_five_behavior_joint_train_20261122` → **다음 학습 전 짧은 주행 검증**에 보고서와 GIF를 연결한다.
같은 manifest/Actor/상위 supplier의 비교만 `render_sac_short_drive.py`가 허용한다.
비교 영상의 양쪽은 고정 Actor의 후보 보완 전후이며 Rule-based 대조군이나 학습 전후가 아니다.
기존 영상·실패·적합성 보고서는 보존한다. 코드/데이터 갱신과 서버 재시작을 구분한다.

다음은 validation의 첫 충돌/곡률변화율/jerk를 실제 후보와 PD 궤적으로 분리하고, STOP 목표 접근·
유지·합법 해제·재출발을 같은 조건에서 재검사하는 것이다. AVOID 시간 초과와 MERGE validation 부족도
남아 있다. 짧은 검증 후 전체 개발 validation·확률 표본·다른 seed를 통과해야 사용자 본 학습을 권장한다.

## 완료 기록 — 2026-11-23 10:12 KST

- 최신 `comparison-stop-final/STOP.gif`: 같은v3 manifest의v4 대조→v6 후보181프레임.
  대조105tick 충돌, 보완본 정지/재출발 후181tick 충돌까지 포함한다. 후반 실패를 잘라내지 않았다.
  `comparison-stop-queue/STOP.gif`는13aa…135프레임, `comparison-follow/` K/F와 앞선 STOP 실패 영상도 유지한다.
- 실제 기존 서버에서 Playwright 검사:31주행+3적합성 원본 링크34개,8비교 세트/21GIF 로드 성공.
  STOP 단계·기존 실패·MERGE 미평가 표시 확인, JS 오류0,390px 가로 넘침0.
  `web-goal-recovery-qa.json`·화면 캡처2개 보존. headless 환경의 한국어 폰트 미설치로 캡처의 한글은
  사각형이지만 DOM의 한국어 문구를 검증했다. GIF 영문 상태 문구·도로/차량 패널은 육안 확인했다.
- 이번9개 rollout과 렌더가 모두 종료됐고 새 학습/웹 프로세스를 남기지 않았다. 기존 웹 PID23564 유지.
  서버 재시작 없이 브라우저 새로고침으로 최신 상태를 읽는다. `git diff --check`도 통과했다.
- 노션 knowledge-capture 절차로 아래 **기존4페이지**를 갱신하고 모두 다시 읽어 새 기록1회 반영,
  이전 결과·링크 보존, 학습 보류와 실패 상태를 확인했다. 중복 페이지 생성0.
  - [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 현재 상태·31주행/3적합성·21GIF와 다음 작업.
  - [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): v2/v3 명령 재선정·v5/v6 후보·단계 기록과 미채택 상태.
  - [03 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1): STOP 개선과 재출발 후 충돌·validation 실패를 함께 기록.
  - [04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32):9실행 종료·재현 명령·166tick부터 이어갈 실패 진단.
