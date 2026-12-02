# STOP 보간·목표 접근·재출발 후속 진단 — 2026-11-23

## 상태와 코드 기준

11/23 10:47 KST 이후 실제 수정과 짧은 실행이다. 고정 Actor10000의 **미채택 규칙 보조 후보 생성기**를
보완했으며 SAC 가중치 학습 개선이 아니다. 기본 채택 및 본 학습은 보류한다. 공통 보간 구현은 수정했고,
PD·보상·7후보·도로/충돌/운동 검사 기준과 STOP 허용오차는 유지했다. BC/teacher replay는 없다.
이전 실험은 [앞선 목표·재출발 기록](sac-goal-recovery-20261123.md)이며 이번 재실행과 구분한다.

브랜치 `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` 위 **미커밋**.
커밋/푸시·장기 학습·서버 시작/재시작은 하지 않았다. 기존 사용자 웹 PID23564를 유지한다.
실행 환경 `its-merge`, CPU, seed0, 결정적 평균, 최대200 physical ticks/episode. 독립 test 미사용.
모든 새 산출물은 로컬 `outputs/sac_remaining_recovery_20261123/` 아래다.

- Actor: `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`.
  SHA256 `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
- Manifest: `outputs/sac_obstruction_rebound_v3_20261123/manifest.json`.
  SHA256 `0d536ac94b00db7b62ce8a86eb16049f77ccd5e6e0c7e860221d2eeda7d0f2fe`.
  111조건/47시작점/44scene. TRAIN K/F/M/A/S27/16/1/5/14, 개발 validation20/15/0/3/10.
  이번 작업에서 원본/manifest/명령 바인딩은 변경하지 않았다.
- 각 실행의 `plan.json`, `report.json`에 설정·실행 당시 소스 SHA·초기화·전후 learner SHA를 보존한다.
  현재 파일을 과거 실행 소스라고 표시하지 않는다. 동일 장면 반복을 독립 장면 수나 성공률로 합산하지 않는다.

## 원인과 수정

1. `src/environment/womd_control/control.py:Trajectory`의 끝점 정렬은 1mm 내 위치만 보고
   아직 감속 중인 suffix까지 속도/가속도0으로 바꿨다. 신호 STOP 738b…tick35에서
   미래 jerk23.084>20을 만들었다. 이제 suffix 속도≤0.001m/s·가속도≤0.01m/s²인
   수치적 정지에만 정렬을 적용한다. 실제 anchor와 움직이는 knot를 보존한다.
   **공통 보간 변경**이며 안전 임계값 변경이 아니다. 새로운 Rule-based/SAC 실행에 같이 적용되지만
   이번에 Rule-based 전체 성능을 재평가하지는 않았다.
2. `sac_pd_reference_v7.py`: 시간에 따라 달라지는 잔차 계수가 원래 통과하던 곡선에
   곡률변화율 위반을 추가했다. 표지판82b9…tick25의 점별 계수는0.8884>0.5로 실패하고,
   동일한 계수를 전 구간에 적용한 곡선은 통과했다. 미래 최소 속도로 경로 전체 계수를 정한다.
   원본 SAC 출력을 학습한 것이 아니라 제출 경로 adapter를 바꾼 규칙 보조다.
3. `sac_pd_reference_v8.py`: STOP에도 적용되던 지도 잔여 거리/5 속도 상한 때문에 목표2.37m 앞에서
   목표속도0.376m/s로 기어갔다. STOP 목표 접근 속도를 분리했다. 그러나 실제 v8 주행은
   일부 비상제동 증가와 기록 끝까지 정지 대기 미완료가 남아 기본 채택하지 않는다.
4. `sac_pd_reference_v9.py`: 고정 PD+bounded reference의 반복 제어에서 요청−2m/s²가
   실제 약−0.939m/s²에 머무는 직선 메커니즘 검사를 근거로 접근 감속 목적을 더 일찍 시작한다.
   접근 파라미터0.45m/s²는 별도 진단 선택이며 측정된 물리 한계나 확정 규약이 아니다.
   신호 STOP 목표 정지·대기 완료·해제를 확인했으나 KEEP 재출발 속도는0.2m/s 미만이었다.
5. `sac_pd_reference_v10.py`: 지도 끝1.05m의 후보 여유가 route goal보다0.85m 앞에서 경로를
   끝내는 문제를 분리한다. 저속 KEEP(<1m/s)·goal4m 이내에서만 후보 여유0.15m와
   목표속도 최대0.5m/s를 시험한다. 공통 base의 기본 여유는1.05m로 보존했다.
   전체 가상 PD·차체 도로 검사는 그대로 적용한다. **재출발만 확인됐다고 채택하지 않는다.**

6. `sac_pd_reference_v11.py`: v10에서 재출발은 됐지만 실제 가상PD가 참조 끝보다 앞서 나가
   거절되는 문제에 대해, 저속 KEEP 최적화에 기존 직선 PD의 위치·속도·가속 응답을 함께 제약한다.
   이전의 제한된 반례 조사와 달리 이 함수는 별도 v11 진단에만 runtime 연결했다.
   affine 모델은 조향·수치정지 정렬·포화의 완전 모델이 아니므로 전체 production checker가
   최종 판정한다. PD 자체나 안전검사는 변경하지 않는다.

각 trial_v7~v11 설정은 `training_permitted=false`, `NOT_DEPLOYED`다. 기본 실행 설정과
학습 경험/모델을 덮어쓰지 않았다. 학습 행동 의미가 바뀐 adapter를 예전 replay/resume과 혼용하지 않는다.

## 짧은 실행에서 확인한 결과

수정 후 v6(`stop-snap-only`)와 v7은 같은 새 보간으로 비교한다. v6 전체 옛 기록과는 코드 차이가 있다.

| 조건 | 대조 | 후속 결과 |
|---|---|---|
| validation 표지판82b9452d05eb833a:2 | 보간만 수정:195tick, 비상48, STOP완료0 | v7:195tick, 비상8, STOP완료1·재출발1. 정지53/해제83/출발87tick |
| validation 신호738b41cf13a785f8:42 | v7:156tick, 비상9, STOP완료0 | v8:정지152tick이나 대기 미완료, 비상16. v9:정지136/해제145tick, STOP완료1, 비상10, 재출발0 |
| TRAIN 정체13aa35ab0bfd6381:62 | 이전v6:비상2, STOP완료1·재출발1 | v7/v8/v9:135tick 기록끝, 후보 전체실패0·비상0, STOP완료1·재출발1 |
| TRAIN 표지판58740fbcb0e50a46:2 | 이전v6:196tick, 목표1.366m 전·완료0 | v7:STOP완료1·비상6, v9:완료1·비상8. 두 실행 모두 재출발0 |
| TRAIN 정체3164f239951863c2:2 | 이전v6b:STOP완료 후181tick 후방충돌 | v7/v8/v9 모두181tick 후방충돌. STOP완료·재출발은 유지하나 이후 KEEP 실패 미해결 |
| validation 정체e1869bfa31744623:82 | 처음부터 뒤차 충돌 예측 | v6/v7/v9 모두21tick 비상 후 후방충돌, STOP완료0 |
| TRAIN KEEP/FOLLOW1040032268476ad1:102 | 이전 각96tick 기록끝·비상18 | v7 각96tick 기록끝·비상15/16, 전체후보실패18/18. 완주나 안정 주행 아님 |

v8은82b9 표지판 비상8→15로 악화했고 v9도13으로 v7보다 많다. 신호 목표 정지 개선만 보고
v9를 전 장면의 우수한 설정으로 채택하지 않는다. 종료 `RECORD_END`도 route 성공으로 세지 않는다.
v10 신호는정지136/해제145/재출발150tick·비상10으로 정지와 실제 출발을 확인했다.
TRAIN 표지판5874…도재출발133tick이 확인됐지만 비상8→26으로 악화해 채택하지 않았다.
정적 목표 차체는 도로 내부인 반면 이동 중PD overshoot가 문제인 점을
`finite-end-goal-containment.json`에서 별도로 확인했다. 정적 포즈 통과는 경로 전체 통과가 아니다.
최종 실행 분모·v11 결과·웹 확인은 아래 완료 기록에 추가한다.

## 후방 충돌 및 지도 끝의 별도 진단

- `stop-rear-conflict.json`: e186…초기 뒤차19는−12.778m, 속도6.733m/s이고 자차는5.116m/s.
  STOP목표는앞8.738m인데, 뒤차의3초 CV예측은앞7.422m다. 필요한 차체 중심 간격5.167m를
  고려하면 목표±1m·횡±0.6m의273개 표본 자세 모두 충돌 예측과 겹친다.
  **유한 표본 점검이며 모든 가능한 경로의 불가능 증명은 아니다.** 기록된 미래는 원인 분석에만 쓰고
  정책/생성기에는 넣지 않았다. 목표 부근 정지를 유도하는 것과 뒤차 CV 회피 사이의 충돌을 확인했다.
- `finite-end-counterfactual.json`, `finite-end-pd-counterfactual.json`: 3164…KEEP166tick의
  미래 이동거리를0.8/0.85m 늘리면 참조 경로의 뒤차 충돌은 피하지만 전체 가상PD 검사는 도로이탈이다.
  첫 KEEP 명령 memory를 근사 복원했으며 다음tick 위치 오차0.00045m였다. 정확한 실행 fork나
  실제 새 rollout으로 과장하지 않는다. successor320의 양쪽 도로 경계도 연속 복원되지 않아 외삽하지 않았다.
- `coupled-feasibility.json`: 직선 affine-PD와 실제PD 일치 오차6.95e−13인 제한된 종방향 LP에서
 20.4/20.5/20.6m는 infeasible, 실제 지도 밖25m는 feasible이다. 곡선/횡방향 전체의 불가능 증명이 아니다.
 실험 함수 `longitudinal_feasibility.py`는 outputs 안에만 있고 runtime에 연결하지 않았다.
- `pd-braking-capacity.json`: 직선40tick 요청−2m/s² 실험의 마지막10tick 평균 실제 감속−0.93913.
  실제 WOMD 성능 평가나 PD 상수 변경이 아니다.

## 검증과 재현

이번 실행: common/five_behavior/fan/trace pytest176 PASS(기존 NumPy 경고11개).
이후 v10 목표/고속 보존 회귀를 포함해 다음38 PASS(기존 경고1개):

```bash
python -m pytest -q tests/environment/test_stop_interpolation.py \
  tests/five_behavior/test_joint_runner.py tests/five_behavior/test_integration.py
```

fixture `tests/fixtures/stop_residual_curvature.json`은 기록된 곡선/측정 anchor/잔차를 평행 이동한
수치 회귀 자료다. 검사 기준을 약화하거나 측정 가속도를0으로 조작하지 않는다.
Node `test_sac_short_drive.cjs`, `test_sac_five_behavior_dashboard.cjs`, `test_five_behavior_trace.cjs`20 PASS.
후속 v11의 실제 PD 거리 회귀는 참조0.3m 이내여도 기존PD가0.30446m 이동하는 사례를 재현한다.
보완은 실제PD 이동도0.3m 이내다. 수치정지 정렬 이후 affine 모델과 약0.000082m 차이가 생겨
초기 테스트의 전체구간 정밀 일치 주장은 실패했다. 정렬 전 정확한 일치와 정렬 후 실제 제어의
거리 한계 준수를 구분해 검사하며, 물리 허용오차는 변경하지 않았다.
실행 중 v11의 NumPy bool 진단 필드 직렬화 오류도 확인했고 해당 실패 실행은 보존한다.

실제 짧은 주행은 다음 형식으로 실행했다(장기 학습 아님). `--output`은 새 경로여야 한다.

```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_command_trial_v10.json \
  --manifest outputs/sac_obstruction_rebound_v3_20261123/manifest.json \
  --ticks 200 --split validation --modes STOP \
  --conditions 738b41cf13a785f8:42:STOP 82b9452d05eb833a:2:STOP \
  --output outputs/sac_stop_remaining_recheck_next
```

기존 run은 `stop-snap-only`(v6b, validation STOP3), `stop-v7-validation`(v7, STOP3),
`train-v7`(STOP3+KEEP/FOLLOW2), `stop-v8-validation`(STOP2), `train-v8`(STOP3),
`stop-v9-validation`(STOP3), `train-v9`(STOP3), `stop-v10-validation`(STOP2), `train-v10`(STOP1).
추가 `train-v11`/`stop-v11-validation`은 로그 직렬화 오류로 FAILED를 보존했다. bool 변환 수정 후
`train-v11-fixed`/`stop-v11-validation-fixed`를 새 출력으로 재실행했다. 실패 시점 마지막 한 step은
로그 쓰기보다 먼저 실행됐으므로 완료 episode tick 합계와 부분 기록 줄 수를 실제 전체 실행량으로
혼동하지 않는다. 재현 명령 전체는 outputs 루트의 `executed-commands.txt`에 정리한다.
정확한 조건·분할·설정은 각 report/plan에 있으며 같은 조건 반복을 합쳐 성공률을 만들지 않는다.

웹은 기존 joint run의 짧은 주행 검증 영역에 연결한다. `five_behavior.js`에서 각 보완 설명,
STOP 대기 tick 없이 해제되는 경우, 최대16개 비교 이력 보존을 반영했다. 예전 Rule/SAC 비교와
이번 고정 Actor의 규칙 보조 전후 GIF는 서로 다른 실험이다. 서버 재시작 없이 새로고침으로 적용된다.

## 노션 기록

대상 기존02/03/04 및 첫 화면에 이번 결과를 반영한 뒤 재조회한다. 이 문단 아래 완료 기록으로
저장·재확인 상태를 확정한다. 이전 결과와 설정별 실패를 보존한다.

## 후속 v11 재검증

TRAIN 표지판58740fbcb0e50a46:2, v11-fixed: **157tick ROUTE_GOAL**, STOP완료1·실제 재출발1.
정지119tick(목표0.556m·0.167m/s), 해제128tick(목표0.548m·0m/s), 재출발135tick(0.220m/s).
NEW143/REUSED6/EMERGENCY8, 전체후보실패14. 해제 이후29tick은 NEW27/REUSED2·비상0이다.
v9는196tick RECORD_END·재출발0, v10은재출발1이나비상26이었다. 이번은 단순 출발만이 아니라
기존 route goal까지 도달했지만 STOP 접근 중비상8이 남아 readiness_pass=false다.

후속검사39 PASS(기존 경고1개), NumPy bool 직렬화 회귀를 추가한 STOP6 PASS.
초기 v11 FAILED는 별도 기록으로 남기며 같은 장면 재실행을 독립 장면 증가로 세지 않는다.
commit/push·장기학습·서버 재시작은 계속0이다.

## 11:32 KST 실행 종료와 남은 문제

이번13개 짧은 실행은11 COMPLETE·2 FAILED로 모두 종료했다. 완료 실행은28episode/4250 physical tick,
고유7scene/8시작행동조건의 반복 진단이다. 실패한 로그 직렬화 실행의 부분 기록273tick을 포함하면
저장된 ticks.jsonl은4523줄이다. 마지막 미기록 step이 있을 수 있어 이 값을 실제 실행 총량으로 단정하지 않는다.
완료11개 실행의 learner 전후 SHA는 모두 같다. training/replay0. 실패2개는 전후 SHA 확인 미완료이며
학습 코드가 없는 고정가중치 진단 실행이었다. `execution-summary.json`에 분모와 오류를 보존했다.

최종 v11 개발validation은2조건/2scene·351tick이다.

| 조건 | 목표 정지/해제/재출발 tick | 비상 | 종료 |
|---|---|---|---|
| 신호738b…:42 | 136 / 145 / 150 | 10/156 | RECORD_END; STOP완료1·재출발1 |
| 표지판82b9…:2 | 85 / 94 / 98 | 13/195 | RECORD_END; STOP완료1·재출발1 |

신호는 v7 STOP완료0에서 개선했지만, 표지판82b9의 비상은v7의8보다 많다.
v11의 TRAIN 표지판1개 route goal 도달을 전체 STOP 또는 전체5행동 성공으로 일반화하지 않는다.
v11에서 e186 정체와3164 재출발 뒤 후방충돌을 다시 실행하지 않았고, 이 실패는 v7/v9에서
이번에도 재현했다. 최신 v11이 그 충돌을 해결했다고 기록하지 않는다.

다음 순서:

1. STOP 접근 구간에 남은 곡률/충돌 거절을 시각별로 분리하고, v7보다 비상이 늘어난82b9 원인을
   확인한다. 새로운 보완은 같은 장면 고정 대조 후 채택 여부를 판단한다.
2. e186의 정지 목표와 뒤차 CV 충돌,3164의 유한 도로 끝과 뒤차 회피 요구 충돌을 분석한다.
   현재 근거는 유한 표본·제한된 최적화이지 모든 경로 불가능의 증명이 아니다. 신뢰할 수 있는
   지도 연속 구간/명령 실행 가능성을 먼저 검증하고 임계값을 낮추거나 장면을 조용히 제외하지 않는다.
3. 남은 AVOID시간초과·MERGE validation0 및 확률표본/다른seed/동일 조건 Rule-based 비교를
   해결·검증한 뒤 사용자에게 본 학습 명령을 안내한다. 본 학습은 아직 보류한다.

전체 개발validation/독립test/PPO통합/새 SAC 학습은 이번에 수행하지 않았다.

## 웹·노션 저장 확인 — 11:35 KST

기존 joint run에44주행·3적합성 보고서 링크와15비교 이력/28GIF를 연결했다. 최종 Playwright 확인은
28GIF 모두1020px 로딩,47보고서 링크, STOP 단계·과거 실패·MERGE 미평가 보존,
pageerror0·모바일390px 가로 넘침0이다. 실제 GIF frame에서 신호 STOP/재출발과 표지판 ROUTE_GOAL
표시를 확인했다. headless 환경의 한글 폰트 미설치로 스크린샷 한글이 네모인 한계는 DOM 확인과
구분한다. 서버 재시작 없이 새로고침으로 적용된다. 이전 v10 악화와 v11 로그 실패도 접힌 이력으로 보존한다.

다음 기존 노션 페이지를 수정하고 **저장 후 재조회하여 실제 반영을 확인했다**.
핵심 수치4250tick/157tick ROUTE_GOAL/28GIF, 본 학습 보류, 기존 기록과 링크 보존을 확인했다.
새03/04절은 각각1회만 존재하고 기존 절 수는 유지됐다. 증거는 로컬 `notion-verification.json`이다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 현재 상태·핵심 결과·남은 문제·웹 분모.
- [02. 시스템 구조와 코드 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): 공통 보간/잔차/접근 속도/PD 이동거리 보완, 미채택 상태와 검증.
- [03. 실험 결과와 실패 분석](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1): 설정별 개선·악화·로그 오류·남은 후방충돌과 분모.
- [04. 다음 작업과 재현·출처](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): 다음 원인 분리, 진단 명령, 학습 보류, 웹/실행 종료 상태.

최종 compile/diff-check PASS. 모든 진단 프로세스 종료, 기존 사용자 웹만 유지. 커밋/푸시와 본 학습은 미실행.
