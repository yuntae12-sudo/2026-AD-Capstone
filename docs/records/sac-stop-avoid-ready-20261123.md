# STOP 재진입·뒤차 접근 보완 / AVOID 실행 조건 — 2026-11-23

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. Conda 실행 경로는 `conda activate its-merge` 후의 `${CONDA_PREFIX}/bin/python`으로 표기한다.

## 상태와 기준

**부분 개선, 5행동 본 학습 보류.** 이번 짧은 실행은 모두 종료했다.
branch `feature/yuntae-sac-training`, 기준 HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` 위 **미커밋**.
작업 트리의 기존 변경을 보존했다. 커밋/푸시·학습·서버 시작/재시작은 하지 않았다.
실험은 CPU, seed0, 평균 경로, 최대200tick, 고정 Actor10000이다.
Actor SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
8실행의 learner 전후 SHA가 동일하며 학습 update/replay 삽입은 모두0이다.
본 산출물은 로컬 `outputs/sac_stop_avoid_ready_20261123/`에 있다.

사용자 허용 PD10·현재/과거 뒤차 감속 예측 비교를 사용했으며 기본 채택이 아니다.
기본 PD6/CV, 보상, 최종7후보, 충돌0.3m·도로0.1m·운동 한계를 유지했다.
새 비교 설정은 전부 `training_permitted=false`. 기존 replay/resume과 혼용하지 않는다.
이번 결과는 고정 Actor의 규칙 보조 후보/환경 개선이며 SAC 학습 성능 향상이 아니다.

## 확인된 원인과 코드

- `src/environment/five_behavior/{obstruction,environment}.py`: traffic STOP에서 앞차가
  정지해 있고 새 정지 목표가 기존 완료 허용 범위 안이면, 해제 직후 같은 STOP을 발급하는
  문제가 있었다. 비교 옵션 `available_progress_v2`는 새 진행 여유를 확인해 HOLD를
  유지한다. 기존 목표 위치/속도/대기 조건과 신호·표지 이유를 보존한다.
- `src/planning/sac_pd_reference_v11.py`: 선택적인 종방향 진행 하한·후보 속도 상한을
  추가했다. 기본 호출 동작은 유지한다. 현재/과거 관측 기반 뒤차 예상 앞부분과 자차
  뒤부분의 여유를 후보 LP에 반영한다. 최종 실제 검사에서 다시 검사한다.
- `sac_pd_reference_v27.py`~`v29.py`: 뒤차 하한, 부호 있는 STOP 목표 잔여 거리,
  일관된 기존 목표 허용 범위 내 진행 목적을 비교한다. 남은 거리를 먼저0으로 자른 뒤
  여유를 더하면 목표를 지난 뒤에도 새 진행 예산이 생기는 문제를 분리했다.
  v29는 뒤차 하한 때문에 필요한 진행이 저속 desired speed에 의해 막히는 경우도 보완했다.
- `sac_pd_reference_v30.py`: 실제 공통 PD로 예상 STOP 초과량을 계산해 후보 목표를
  최대2회 보정하고, MERGE/AVOID 후보 생성 jerk 여유를16→4로 줄였다. 실제 한계20,
  최종 후보7개는 유지한다. STOP 성능은 v29보다 악화했으므로 채택하지 않는다.
- `sac_command_reference.py`와 `configs/experiments/sac_*trial_v27.json`~`v30.json`,
  `sac_five_behavior_{stop_progress,progress}_trial.json`은 별도 비교 진입점이다.
  코드/설정 SHA는 실행 당시 각 `plan.json`/`report.json`의 `versions`를 따른다.

## 실제 주행 결과

8 COMPLETE, **12episode / 1509physical tick / 고유7scene·7시작행동조건**이다.
같은 조건 반복과 서로 다른 설정을 독립 성공률로 합치지 않는다. 독립 test는 사용하지 않았다.

| 실행 | 조건과 결과 | 판단 |
| --- | --- | --- |
| progress-train | 13aa:135tick RECORD_END, NEW113/REUSED3/HOLD19, 비상0. STOP3→1, 재출발66→61tick | 불필요한 반복 개선. 경로 완주로 계산하지 않음 |
| progress-train | 3164:183tick 후방충돌, 비상18·전체후보실패22. STOP2→1 | 반복 개선과 충돌 미해결 구분 |
| progress-validation | e186:114tick 기록끝, 비상15·전체후보실패17 | 이전 수준, 다음 STOP 미완료 |
| rear-constrained v27 | e186:114tick 기록끝, 비상15·전체후보실패17 | 최초 뒤차 제약 보완만으로 해결되지 않음 |
| signed-stop v28 | e186:114tick 기록끝, 비상21·전체후보실패23 | 회귀, 미채택 |
| stable-rear-stop v29 | e186:114tick 기록끝, 비상9·전체후보실패12 | 최선 비교지만 두 번째 STOP 미완료 |
| refined-stop v30 | e186:114tick 기록끝, 비상19·전체후보실패21 | 가상 PD 목표 보정만으로 악화, 미채택 |
| avoid-slow-drive v28 | 신규TRAIN c6a3:120tick 시간초과, 비상/전체후보실패120 | reset 성공과 주행 가능성은 다름 |
| lateral-headroom v30 | c6a3:NEW3/REUSED2/비상7/BRAKE108, 3tick 최초 거절,120tick 시간초과 | 첫 경로 통과가 계속 주행을 보장하지 않음 |
| lateral-headroom v30 | 243a:120tick 비상120;27c5:NEW2/REUSED2/BRAKE116. 둘 다 시간초과 | 기존 저속 후보 문제 잔존 |
| lateral-headroom v30 | 기존TRAIN21f5 MERGE:107tick 명령완료→KEEP,141tick 기록끝, 비상25·전체후보실패31 | 명령 완료 확인. 안정 주행/새 validation 확보 아님 |

이전 곡선 STOP5874의189tick 거절/비상0은 이전 설정에서 검증한 결과로 보존하며
이번12episode에 포함하지 않는다. 이전 결과는 `sac-reentry-curve-20261123.md` 참조.

## 후방 충돌과 자료 제약

`rear-bounds.json`은 실패 당시 상태에서 직선 종방향 필요조건을 비교한 **사후 진단**이다.
3164의170tick은 뒤차 예측 회피에 약20.74m 진행이 필요하지만 현재 지원 지도 여유는
약16.28m이고,180tick은27.97m 대12.48m다. e186 v29의96tick도 뒤차 하한3.417m와
STOP 허용 상한3.140m가 충돌했다. 특정 상태·예측 가정의 충돌이지 초기 장면 전체에서
모든 정책이 불가능하다는 증명은 아니다. 이전 접근을 달리하면 상태가 달라질 수 있다.
후방 충돌을 단순히 TTC 완화 또는 관측 종료로 성공 처리하지 않는다.

## AVOID 실행 조건과 새 원본

[조건표](../architecture/sac-avoid-training-conditions.md)를 작성했다. 대상 차량·합법적인
목표 차로·추월 후10tick 유지·경로 목표/원본 유효 시간·실제 주행 완료를 구분한다.
초기 조사 필터는 저속 앞차≤2m/s, 자차0.2~10m/s, 앞쪽4~35m, 잔여130tick 등이다.
이는 쉬운 상황군을 찾는 필터이며 AVOID 정의/보상/전체 학습 분포를 변경한 것이 아니다.

캐시 **4055고유장면 / 28372시점 사전검사 / 2703현재 후보검사**,190.93초에서
TRAIN1·개발validation0을 찾았다. 신규 `c6a3b61571635ed5:2:AVOID`는 실제 Waymax reset과
명령 바인딩을 확인했다. 자차3.38m/s·대상0.04m/s, 필요 진행26.52m·목표까지54.39m.
이후 주행 실패를 확인했으므로 `RESET_VERIFIED_PLANNER_BLOCKED`로 보존한다.

별도 `avoid-reset/manifest.json`은 기존111조건+신규1이며 SHA
`b8eb9be59a36eacb5fced6f026d83734534ef3902c6818bbb0b9587dc85641f1`이다.
원래 rebound manifest SHA `7c27aa5cb4d72d8eb07f0edc30aced7479c011410d8acbd115b3024ed5a24c09`와
기존 학습 manifest는 덮어쓰지 않았다. source/binding 출처는 기존 항목에서 상속하고
신규 reset의 설정·검증 근거는 `avoid-reset/report.json`에 별도로 기록했다.
미래 원본 유효성은 사후 자료 품질 점검에만 사용하며 정책 입력으로 주지 않는다.

`avoid-profile-probe.json`에서 같은 최초 상태의 Actor 잔차 제거/실제 잔차 모두
jerk 여유16/12/8에서 곡률 변화율로 실패,4에서 통과했다. 실제 후속3tick에서 다시
실패하므로 단순 상수 변경을 완성된 해결책으로 채택하지 않는다.
기존8실패조건+신규1의 검토는 `avoid-condition-review.{json,csv}`에 보존했다.
빠른 대상·대상 invalid·목표 먼저 도달·생성기/도로/후방충돌을 분리했고,
기존 frozen validation 실패를 삭제하거나 전체 물리적 불가능으로 재분류하지 않았다.

## 검증·웹·재현

환경 `"${CONDA_PREFIX}/bin/python"`에서 실행:

```bash
python -m pytest -q \
  tests/five_behavior/test_stop_threshold_reference.py \
  tests/five_behavior/test_rear_constrained_stop.py \
  tests/five_behavior/test_pd_reference.py \
  tests/five_behavior/test_obstruction_binding.py \
  tests/five_behavior/test_integration.py \
  tests/environment/test_pd_trial.py \
  tests/environment/test_stop_interpolation.py
```

**56passed/23.76s**. 실제 Waymax STOP 해제, 뒤차 하한/예측, 실제 PD 거리,
부호 있는 목표 거리, 가상 PD 초과량과 기존 저속 회귀를 검사했다.
Web Node3파일20passed, `git diff --check` 통과.
실제 실행별 명령은 `plan.json`/`report.json`에서 복원한
`reproduction-commands.txt`에 모았다. 재실행 시 새 output을 사용하고 현재 소스 SHA와
실행 당시 SHA를 구분한다. 신규 조건 예시(본 학습 아님):

```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_command_trial_v30.json \
  --manifest outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json \
  --context-trace --ticks 200 --split train --modes AVOID \
  --conditions c6a3b61571635ed5:2:AVOID \
  --output outputs/sac_avoid_user_recheck_next
```

대시보드 readiness에8실행·새 비교 GIF3개·분석 근거를 추가했다. 기존 서버PID23564 유지.
실제 브라우저 **29비교세트/42GIF/99보고서 링크**, JS오류0·390px 가로넘침0을 확인했다.
`web-stop-avoid-qa.json`과 스크린샷 보존. 한글 QA에만 Windows 폰트를 주입했다.
웹 주소 `http://localhost:8765/?run=sac_five_behavior_joint_train_20261122#joint-readiness`에서
새로고침하면 반영된다. 기존 실패·영상은 보존했고 새 GIF는 고정 Actor의 보완 비교이지
Rule-Based 대조나 학습 전후 비교가 아니다.

## 다음 작업과 오늘 학습 판단

1. AVOID c6a3의3tick/27c5의2tick에서 실제 명령·PD memory·종방향 속도와 횡방향
   다항식의 곡률 변화율 극값을 대조한다. 초기 한 경로 대신 연속 재계획을 통과하도록
   후보 생성기를 보완한다.243a의0tick 거절도 별도 확인한다.
2. e186 v29의 목표 허용 상한·뒤차 하한 충돌 전에 접근을 보완하고 두 번째 STOP 완료를
   확인한다.3164는 지도 끝 이전 진행/후속 차로 지원과 뒤차 접근을 분리한다.
3. 설정 하나를 정해 기존 곡선 STOP·KEEP/FOLLOW를 포함한 회귀, 개발validation,
   확률 표본/다른seed·동일 조건 Rule-based 비교를 진행한다. 새 MERGE 평가 장면은 미확보다.
4. 학습 시작 전에 정책이 완벽해야 한다는 의미는 아니다. 현재는 생성기/명령/자료 제약이
   학습 실패와 섞여 있어 먼저 실행 가능한 초기 상황군을 확인해야 한다.
   **오늘 안에 본 학습 시작 가능하다고 확답할 근거가 없다.** 준비되면 사용자가 직접
   실행할 단기 학습 명령을 안내하며, 지금 trial 학습 제한을 풀지 않는다.

## 노션 저장 확인

2026-11-23 15:43 KST 기준으로 기존 페이지를 갱신했고, 저장 후4페이지를 다시 읽어
새 결과·학습 보류·다음 작업·수치·기존 기록 보존·새 제목 중복0을 확인했다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 현재 요약/웹/남은 범위 갱신.
- [02. 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): 비교 옵션·미채택·코드 기준.
- [03. 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1): 12episode/1509tick·개선/회귀·실패 근거.
- [04. 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): AVOID 후속 tick·STOP/뒤차 제약·재현 명령.

새 장기 실행은 없으며 완료 산출물은 위 로컬 루트에 보존했다. 기존 대시보드만 계속 실행 중이다.
