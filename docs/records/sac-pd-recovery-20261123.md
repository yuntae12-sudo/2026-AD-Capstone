# PD 재계획 보완, 실제 주행 및 AVOID 완료 조건 점검

2026-11-23 KST. 사용자 재지시 후 **08:43부터 실제 수정·검사를 재개했다. 다음 본 학습은 보류**한다.
앞선 04:18 이후 6시간 연속 작업이 수행됐다는 의미가 아니다.
브랜치 `feature/yuntae-sac-training`, 기준 HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`.
이번 변경은 미커밋. 기존 미커밋 작업을 유지했으며 commit/push, 장기 학습, 웹 서버 재시작은 하지 않았다.

## 구현과 범위

- `src/planning/sac_pd_reference.py`: 기존 PD가 다음 0.1초에서 실제로 추종하는 속도를 역산해 후보의 첫 참조 속도 목적함수로 사용한다. 30점의 실제 quintic 보간을 Bernstein 연속 제약으로 제한하고, 같은 다항식을 세분화해 과도하게 보수적인 계수 상한을 줄였다. **검사 기준·PD·보상은 변경하지 않았다.**
- 목표 차로 조향, 저속 출발 직선화, 미래 정지 부근 조향/잔차 보정, 지도 끝에서 PD 위치 오차를 고려한 후보 여유를 추가했다. 기존 7후보와 전체 검사 후 선택은 유지한다.
- M/A 진입 중 뒤차의 CV 궤적이 자차 통로로 진입할 때 감속으로 간격을 줄이는 문제를 후보 속도 목표에 반영했다. 이는 현재 관측에 기초한 **규칙 보조**이며 충돌 검사 면제나 TTC 완화가 아니다.
- MERGE 완료 직후 KEEP으로 바뀔 때 기존 실패 후보 생성기로 즉시 돌아가는 문제를 보완했다. 같은 episode·목표 route의 후속 KEEP에만 복구 참조를 유지하며, 초기 KEEP/FOLLOW와 다른 episode에는 전파하지 않는다.
- `sac_five_behavior_command_trial_v4.json`과 `sac_fan_command_trial_v4.json`은 미채택 진단 옵션이다. `training_permitted=false`. 원본 Actor 출력·실제 제출 경로를 구분해 기록한다. **SAC 가중치 학습 성능이 개선됐다는 결과가 아니다.**
- `scripts/audit_sac_command_feasibility.py`: AVOID의 유한 목표 차로와 추월 완료 조건을 모든 기록된 미래 target frame에 대해 대조한다. reset만 수행하고 policy/rollout/학습은 실행하지 않으며 기존 manifest를 수정하지 않는다.

## 실행 식별자와 조건

모든 결과는 로컬 `outputs/sac_pd_recovery_20261123/` 아래 보존한다.
manifest: `outputs/sac_merge_stop_verified_20261122/manifest.json`.
manifest SHA256: `49bf22be0e7cfbc20c2a9f2a53a512de3f65ca2b037ac24f9619174bdf3d92f6`.
고정 Actor10000 source: `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`.
source SHA256: `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
seed0·CPU·결정적 평균, TRAIN 또는 개발 validation. 모든 완료 rollout의 학습/optimizer/replay 삽입0 및 learner 전후 SHA 불변을 확인한다.
실행별 소스·설정 SHA는 각 report/plan 기준이며 중간 실행을 현재 소스의 결과로 혼동하지 않는다.

## 최신 TRAIN 5조건 결과

`final-native`: 5조건/고유3scene, 366 physical tick, 각 최대100tick=10초. 같은 native supplier/시작점/Actor를 사용한다.
비교 대상은 직전 `sac_transfer_short_drive_20261123/spatial-v3-final`의 실제 기록이며 이번에 재실행한 대조군은 아니다.

| 시작 행동 | 직전 v3 새 경로 | v4 새 경로 | v4 비상제동 | v4 정지 tick | v4 행동 완료 | 결과 |
| --- | --- | --- | --- | --- | --- | --- |
| KEEP | 5/33 | 5/33 | 28/33 | 5/33 | 0 | 3.3초 충돌 |
| FOLLOW | 5/33 | 5/33 | 28/33 | 5/33 | 0 | 3.3초 충돌 |
| MERGE | 21/100 | 83/100 | 15/100 | 4/100 | 1 | 차로 변경 완료, 이후 KEEP 포함. 완주 아님 |
| AVOID | 21/100 | 82/100 | 14/100 | 5/100 | 0 | 관측 상한, 완료 조건 문제 별도 확인 |
| STOP | 67/100 | 100/100 | 0/100 | 55/100 | 0 | 앞차 뒤 접근/대기, 정지 목표 완료·재출발 검증 아님 |

MERGE/AVOID 변위는 각각48.477/49.089m, STOP1.095m. 단순 이동량이나 경로 수락을 성공률로 바꾸지 않는다.
KEEP/FOLLOW는 tick5 자동 traffic STOP 전환 후 실패하는 동일 문제이며 초기 행동과 실제 실행 행동을 구분한다.
MERGE 첫 거절 tick38은 유한 거리 안의 참조 최적화 infeasible 후 원본 후보의 도로 이탈 예측이다.
이전 run의 tick37 도로 이탈은 참조 자체보다 약0.484m 앞서는 **가상 PD 차량**에서 발생했다.
지도 여유 추가로 끝 구간 곡률 변화율 문제가 드러났고, 미래 저속 직선화로 일부 완화했으나 모든 실패를 해결하지 못했다.

## 개발 validation: 일반화 실패를 보존

`validation-straight-tail`: KEEP/FOLLOW/AVOID/STOP 각 첫 조건, 4조건/고유4scene·293tick. MERGE 장면0으로 미평가.

| 행동 | 새 경로 | 비상제동 | 정지 tick | 종료 |
| --- | --- | --- | --- | --- |
| KEEP | 0/25 | 25/25 | 1/25 | 2.5초 충돌 |
| FOLLOW | 20/68 | 38/68 | 31/68 | 6.8초 충돌 |
| AVOID | 1/100 | 15/100 | 85/100 | 관측 상한·완료0 |
| STOP | 82/100 | 14/100 | 4/100 | 관측 상한·완료0 |

추가 `validation-stop-tail`은 같은 STOP 장면에서 미래 저속 종·횡 잔차를 함께 줄인 시험이다.
NEW45/100·비상10/100·정지38/100·완료0으로 **경로 수락과 정지 비중은 악화**했다. 첫 거절은 tick36 곡률변화율0.562965>0.5.
비상제동 숫자만 감소했다고 개선으로 채택하지 않는다. 이 분기를 포함한 최종 v4도 미채택·학습 차단 상태다.
validation의 다른3행동은 최종 후속 KEEP 분기 변경 전 기록이다. 최종 전체 validation 재평가, 확률 표본, 다른seed, 독립test는 미실행이다.

## AVOID의 학습으로 해결할 수 없는 한 조건

`avoid-feasibility`: 기존 manifest의 AVOID 8조건/고유8scene(TRAIN5/validation3), reset 및 기하 점검만 수행.
TRAIN `21f584ad2dd5d7b8`, start56, target14, target lane268의 길이는56.646401m다.
AVOID 완료 조건은 `ego_s > target_s + (ego_length + target_length)/2`인데,
기록된 유효 target142frame 모두에서 필요한 최소 ego_s가 **61.453366m 이상**이다.
유한 차로 투영의 ego_s는 최대56.646401m이므로 이 조건은 해당 기록 재생 구간에서 달성 불가능하다.
target14는 원래부터 차로 끝보다 앞서 있고 이후에도 진행한다. 차체 여유를 무시한 낙관적 상한에서도 불가능하므로 학습량을 늘리는 해결책은 타당하지 않다.
나머지7조건은 이 필요조건으로 배제되지 않았을 뿐, 안전 주행이나 과제 완료가 검증된 것은 아니다.
기존 manifest/분할/학습·평가 결과는 변경하지 않았다. 다음 선정본에서 잘못된 AVOID 대상/완료 가능성을 교정하고 식별자를 새로 남겨야 한다.

## 중간 실패 및 합성 원인 분리

- `replanning.json`: 동일 PD·합성 직선10초, 초기10→목표2m/s. 매tick ramp 재생성은 최종8.517m/s, 첫 참조 목적함수는2.059m/s. WOMD/장면 checker 없는 메커니즘 점검이며 주행 성능 수치가 아니다.
- `first`: M/STOP 각100tick, 후보 모두 거절100/98회.
- `steering`: 각40tick, MERGE40회 거절, STOP40회 수락.
- `stop100`: STOP100회 수락, 비상0·정지55·완료0. 최종 native에서 같은 결과 재확인.
- `lateral-headroom`: M/A 각100회 거절. jerk 여유만으로 미래 후방 진입 충돌을 해결하지 못함.
- `rear-aware`: M/A 각80tick, M완료1이나 최초tick37 가상PD 도로이탈 및 후속KEEP 문제. 이100tick 전 결과를 최종 분모와 섞지 않음.
- `tracking-reserve`: M/A 각100tick. M NEW50, A NEW37; 저속 끝부분 곡률 위반 노출.
- `straight-tail`: M NEW39/100·완료1, A NEW82/100·완료0. M완료 후 KEEP에서 비상59회. 후속KEEP 연결이 최종 native의 M NEW83/100·비상15회로 개선했지만 전체 통과는 아님.

## 재현 명령

```bash
conda activate its-merge
# 현재 미커밋 코드의 새 진단이다. 학습 명령이 아니다. 새 출력 이름을 사용한다.
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_command_trial_v4.json \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --ticks 100 --output outputs/sac_pd_new_check

python scripts/audit_sac_command_feasibility.py \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --output outputs/sac_avoid_feasibility_new_check
```

개발 validation은 첫 명령에 `--split validation`을 추가한다. STOP 단독은 `--modes STOP`.
이번 실행은 위 명령과 동일한 진단기로 run별 `--modes`, `--ticks`, `--split`을 사용했으며 plan/report에 분모·설정·결과를 보존했다.

## 검증·웹·남은 작업

Python `tests/five_behavior`73 PASS, restart/fan/trace53 PASS(별도 총126개).
Node short-drive/기존 대시보드20 PASS와 five-behavior/trace/short-drive20 PASS(중복3개 제외37개).
중간 테스트 파일 경로 오타로1회 미실행, 신규 테스트 코드의 위치 오류1회 실패 후 수정·재검증했다. 런타임 실패를 숨기거나 테스트 성공으로 대체하지 않는다.
`git diff --check` PASS. 기존 NumPy2D cross deprecation11건 경고는 남아 있다.

웹은 실제 최신 보고서, 미평가 MERGE, AVOID 완료 불가능 조건과 이전 실패 기록을 함께 표시한다.
새 GIF는 고정 Actor의 보완 전후 **진단 영상**이며 Rule 대조군 또는 SAC 학습 전후가 아니다. 기존 Rule/SAC 주행 비교는 유지한다.
브라우저/GIF와 노션 저장 재조회 결과는 아래 완료 확인 절에 기록한다.

다음 우선순위:
1. 잘못된 AVOID 대상 선택/완료 가능성과 MERGE validation 부족을 새 선정본에서 해결. 기존 실험 manifest는 고정 보존.
2. native supplier의 움직이는 앞차 traffic STOP 문제와 FOLLOW 실제 감속 실패를 분리. 현재 원본 KEEP/FOLLOW 충돌과 후보 후방 생성 문제는 해결되지 않았다.
3. 가상 PD가 실행 가능한 초기 제동과 미래 저속 보간을 함께 만족시키는 후보를 검증. STOP validation에서 악화한 분기는 기본 채택하지 않음.
4. 동일 명령 조건에서 실제 주행·확률 표본·개발 validation 통과 후 사용자 실행용 단기 학습 명령을 확정. 현재는 본 학습 권고 불가.

## 완료 확인 — 2026-11-23 09:15 KST

10개 rollout run 모두 COMPLETE, 총23episode·1899physical tick. 같은 장면의 반복이므로 독립 장면 수가 아니다.
전부 learner 전후 SHA 불변, 학습/optimizer/replay0. 최종 native의 generator SHA가 현재 파일과 일치한다.
적합성 audit8조건은 이 rollout 분모와 별도이며 학습·rollout0이다.

최신 `comparison-final-clipped`의5GIF를 웹에 연결했다. 패널 바깥 도로가 옆 영상과 상단/하단 상태 글씨를
덮던 표시 오류를 `render_sac_short_drive.py`에서 패널별 캔버스와 상태 배경으로 수정했다.
이전 미수정 render도 별도 폴더에 보존했다. 실제 새 GIF 프레임을 열어 차로/차량/경로/상태와 패널 분리를 확인했다.

기존8765 서버를 재시작하지 않고 실제 브라우저 검사:22주행+1적합성 보고서 링크,4비교 이력/16GIF 로딩,
AVOID 완료 불가능 수치/누락 MERGE 표시, 모바일390px overflow0·pageerror0. 최신 결과를 이전 접힌 기록 위에 배치했다.
`web-pd-recovery-qa.json`, `web-pd-recovery.png`, `web_qa.py`가 로컬 근거다. headless 한글 글꼴 미설치로
일부 캡처 글리프가 네모인 한계는 남으며 DOM 내용은 별도 검증했다. 첫 브라우저 검사의 접힌 과거 기록
`inner_text` 검증 실패는 실제 문구 부재가 아니라 접힘 상태 때문으로 확인해 `text_content`로 과거 보존을 검사했다.

노션 지식 기록 skill에 따라 기존4페이지에 저장 후 재조회했다. 최신 절 각1회, 핵심 수치/학습 보류/이전 기록 보존을 확인했다.
02는 구현 설명이므로 83/100 유무를 요구한 공통 검증 대신 실제 구현 경로/학습 차단/검증/이전 절 보존으로 재확인했다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 최신 요약·상태표·잔여 작업.
- [02 시스템 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): PD 후보·추월 가능성 audit·웹/렌더러.
- [03 실험/실패](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1): TRAIN 개선 일부, validation 실패/악화, AVOID 완료 불가능 근거.
- [04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): 실제 작업 재개·명령·검증·보류 사유와 다음 수정 지점.
