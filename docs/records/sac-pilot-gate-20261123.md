# 5행동 수집 연결·지도 경계·제한 pilot 검토

## 후속 사용자 확정 — 2026-11-23 20:33 KST 기록

사용자가 “ㅇㅋㅇㅋ 그렇게 진행하자.”로 설명한1000update 제한 학습을 승인했다.
**사용자 확정/설정 준비, 학습 미실행**이다. 아래19:44 승인대기 기록은 과거 상태다.
`configs/experiments/sac_five_behavior_pilot1000_v1.json`을 새로 만들어 해당 설정만
`training_permitted=true`로 두었다. pending/trial 파일의false와 이전 근거는 보존했다.
환경/selector·Actor·manifest·보상·안전검사·7후보·실패 장면은 직전 점검과 동일하다.
PD10/뒤차 감속/5점 보간의 **이번 제한 학습 사용**이며 기본 규약 채택은 아니다.
이전 `training_ready=false` 판정도 통과로 바꾸지 않았다.

승인된 설정으로 `train_sac_five_behavior.py check`를 다시 실행해
`outputs/sac_pilot_gate_20261123/approved-preflight`에 입력검사 결과를 저장했다.
학습/새주행 미실행. Node 관련9검사 통과·diff 공백검사 통과.
이전36pytest·923틱 수집은 아래의 과거 실행이며 이번에 반복하지 않았다.
설정/명령/승인 범위는 로컬 `outputs/sac_pilot_gate_20261123/pilot-approved.json`.
사용자 실행 명령은 [실행 문서](../architecture/five-behavior-training.md) 맨 위에 있다.

웹 latest_review는 “1000회 제한 학습 승인·사용자 실행 대기/안정 주행 미달”로 갱신했다.
엄격한 진단표의 “학습 진행 보류”를 “엄격한 주행 기준 미달·안정 주행 판정 보류”로
바꿔 실험 실행 승인과 성능 판정을 구분했다. 기존130보고서/70GIF 보존.
새 실행은 실제 학습보고서가 생긴 뒤 발견된다. 실행 전 가짜RUNNING 기록을 만들지 않는다.
실제 브라우저에서 승인상태·141링크 유지·새2링크HTTP200·JS오류0·390px넘침0 확인.
노션 첫화면·01·02·04에 승인/미실행·명령을 반영하고 재조회하여 중복없음·과거기록 보존 확인.
01 결정 기록: https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525

2026-11-23 19:44 KST 기록. `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447` 위 **미커밋**.
이전 기록/실패를 보존하며, 이번 실행은 학습이나 독립 성능평가가 아니다.

## 결과와 남은 범위

1. 지도 원본의 후속 lane 경계를 조사했다. 3164의 lane320은 left80–96/102,
   right0–1로 양쪽 지원 구간이 겹치지 않는다. MERGE21f5의 lane251은
   진입부 양쪽 지원이 없고 후반31–35의 짧은 구간만 겹친다. 실제 경계는
   올바른 좌우에 있어 단순 부호 오류가 아니다. e186 출구569/568도 한쪽 경계가
   각각 없다. 현 규칙으로 주행영역을 임의 확장하지 않았다. 이것이 모든2D
   경로 불가능을 증명하는 것은 아니다. STOP/뒤차 제약 충돌·후방충돌은 미해결.
2. 실제5행동 collector·보상·종료·replay·checkpoint 연결 검증을 통과했다.
   주행 기준 통과와 구분한다. 엄격한 `training_ready` 기준은 변경하지 않았다.
3. 1000update pilot 설정과 명령 초안을 작성하고 입력검사를 통과했다.
   **설계 제안/사용자 승인 대기**, `training_permitted=false` 유지.
   PD10·관측 뒤차 감속·5점 보간의 제한 학습 사용은 기본 채택과 구분한다.

## 실제 실행 범위

`scripts/validate_sac_five_behavior_collection.py`를 추가했다. TRAIN 고유4scene의
5시작조건, 5episode/923physical tick/923전이, seed0·CPU·고정 평균Actor10000.
학습 업데이트0, teacher 데이터0. 진단 replay는 학습 초기화에 재사용하지 않는다.
모든 episode는 RECORD_END이며 목표 성공 판정이 아니다.

| 시작 행동 | 실제 행동 틱 | 전체후보실패 / 비상 | 결과 |
| --- | --- | --- | --- |
| KEEP | KEEP5 + STOP190 | 190 / 190 | 신호STOP 전환 뒤 정지 |
| FOLLOW | FOLLOW5 + STOP190 | 190 / 190 | 신호STOP 전환 뒤 정지 |
| MERGE | MERGE42 + KEEP99 | 70 / 3 | MERGE 완료, 후속 실패 |
| AVOID | AVOID71 + KEEP125 | 2 / 0 | 회피 완료, route 목표 미달 |
| STOP | STOP158 + KEEP38 | 22 / 3 | 정지·해제·재출발 각1, 비상 잔존 |

실제 replay 분포 KEEP267/FOLLOW5/MERGE42/AVOID71/STOP538.
모든 행동 존재는 확인했지만 FOLLOW 데이터 충분성은 입증하지 않는다.
현재 학습 최소 행동별64·warmup5000은 그대로다.

매 전이의 원시 정책 행동(어댑터 전), 실제 delta_ticks·할인 보상,
다음 관측/마스크, 종료·절단 bootstrap, teacher=false를 검증했다.
checkpoint learner/replay 배열과 다음 batch RNG 일치. learner 전후 SHA
`1b00c2d5420148758f933ea03e9f5b4ce359d080c0338db091c7c4aafbe10008` 동일.
수집 측정522.16초는 이 결정론적5조건 진단이며 확률 수집·optimizer·평가 포함
학습 소요시간으로 외삽하지 않는다.

별도3164 기존tick47 복원에서 정책1회+HOLD27틱이 실제 경험1개로 저장됐다.
delta28, discount0.7547192872, reward−0.0104406886, 다음FOLLOW/ bootstrap=true.
복원 prefix47틱·후속28틱은 새 독립episode가 아니다. 후방충돌 해결 증거도 아니다.

## 설정과 재현

환경/selector는 `configs/experiments/sac_five_behavior_stop_pose_consistency_trial.json`
에서 고정했다. 정지목적 변경 trial은 사용하지 않았다.
Actor `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`,
SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
manifest `outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json`,
SHA `b8eb9be59a36eacb5fced6f026d83734534ef3902c6818bbb0b9587dc85641f1`.
환경은 `its-merge` Python3.10.21. 실행 당시 runner 사본과 SHA는 산출물에 보존했다.

실제 실행(재현 시 output은 새 경로 사용):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/validate_sac_five_behavior_collection.py \
  --configuration configs/experiments/sac_five_behavior_stop_pose_consistency_trial.json \
  --manifest outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json \
  --conditions 13aa35ab0bfd6381:2:KEEP 13aa35ab0bfd6381:2:FOLLOW \
    21f584ad2dd5d7b8:56:MERGE c6a3b61571635ed5:2:AVOID 58740fbcb0e50a46:2:STOP \
  --output outputs/sac_pilot_gate_20261123/collection

python scripts/train_sac_five_behavior.py check \
  --configuration configs/experiments/sac_five_behavior_pilot1000_pending.json \
  --manifest outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json \
  --platform cpu --output outputs/sac_pilot_gate_20261123/pilot-preflight

PYTHONPATH=. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q \
  tests/five_behavior/test_joint_runner.py tests/five_behavior/test_actor_transfer.py \
  tests/training/test_checkpoint.py tests/five_behavior/test_rear_constrained_stop.py
```

관련36pytest 통과, 기존 의존성 경고49. 실제 collector assertion 통과.
입력검사는 주행/학습이 아니며 MERGE validation0을 계속 명시한다.
지도/HOLD 로컬 분석 명령: `python outputs/sac_pilot_gate_20261123/map_audit.py`,
`boundary_audit.py`, `hold_audit.py`(뒤 두 파일도 같은 폴더).
산출물은 모두 **로컬** `outputs/sac_pilot_gate_20261123/`의 summary/map-audit/
boundary-audit/hold-audit/pilot-plan JSON, collection report/ticks/transitions/checkpoint.

## 학습 계획과 다음 작업

`configs/experiments/sac_five_behavior_pilot1000_pending.json`은 1000update,
warmup5000, 행동별 최소64, batch256, replay10000, seed0.
기존SAC Actor만 이전, Critic/optimizer/alpha/replay 새 초기화. BC/teacher 없음.
약500update 간격의 episode경계와 최종1000에서 개발평가, MERGE 미평가 유지.
명령 초안은 `outputs/sac_pilot_gate_20261123/pilot-plan.json`.
**아직 실행 지시가 아니며 차단을 임의 해제하지 않는다.**

AGENTS §8에 따라 실패 장면·안전검사·보상·7후보를 유지하는 제한 pilot 사용
범위를 사용자에게 확인했다. 승인 시 새 설정에만 명시하고 사용자가 직접 실행한다.
승인하지 않으면 남은 STOP 명령 가능성·지도 지원·후방충돌을 먼저 보완한다.
다seed/독립test/동일Rule-Based 비교는 학습 후 검증이며 이번에 미실행이다.

웹 latest_review에 이번 연결 결과/실패/승인대기와 근거를 반영했다.
기존50비교세트/70GIF/130보고서는 그대로 보존했다. 새 학습/GIF라고 표시하지 않는다.
서버PID23564 유지, 새로고침 적용. 학습/서버 시작·재시작·커밋·푸시0.
웹70GIF/141링크 HTTP200·JS오류0·390px넘침0 검증 통과.
노션 첫화면·02·03·04 갱신 후 재조회하여923틱/승인대기·기존실패 보존·중복없음을 확인했다.
- 첫화면: https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- 구현: https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- 결과: https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- 다음작업: https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32
