# 명령별 복구 추가 보완과 실제 주행 재검증

2026-11-23 KST. **다음 학습 보류.** 이번 실행은 고정 Actor의 후보 생성/명령 공급 원인 분리이며 SAC 학습 개선 증명이 아니다.
기준 branch `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`, 변경은 모두 미커밋.
코드/설정은 실행별 report.json의 source/config SHA가 기준이다. 현재 소스와 이전 중간 실행 소스를 혼동하지 않는다.
학습/optimizer/replay 삽입0, commit/push0. 사용자 웹 PID23564를 시작/재시작하지 않았다.

## 변경과 범위

- `src/planning/sac_command_reference_v2.py`: 실제 30점 quintic 보간의 Bernstein 속도/가속/jerk 제약으로 종방향 후보 계산. 전역 v2 시험은 실패 보존.
- `src/planning/sac_command_reference_v3.py`: 저속 횡방향 SAC 잔차를 이동 거리/차량 길이에 맞춰 점진 적용, 속도 2m/s 이상 원래 잔차 복귀. 원본 Actor 출력/벡터 anchor는 기록 및 유지하고 제출 경로가 바뀐 사실을 표시. 이는 **규칙 보조 옵션이며 순수 SAC 출력 개선이 아니다**.
- 목표 차로 참조 길이 확대, 지도 끝 참조점을 알려진 끝으로 제한(외삽 없음), 유한 도로 길이에 따른 조기 속도 목표. STOP 접근은 정지 목표 외 같은 주행 통로의 앞차 속도/간격도 고려.
- 양의 실측 가속도에서 목표 속도를 낮출 때, 후보 생성 LP의 속도 상한을 현재 속도로 고정하면 즉시 infeasible이 되는 오류를 확인. v3는 가속도를 줄이는 동안 필요한 작은 속도 증가 여유를 허용한다. 실제 속도/가속/충돌/도로 검사 한계는 그대로다. v2 기본 수식은 과거 실패 재현을 위해 유지.
- `src/environment/five_behavior/environment.py`: STOP 거절을 reference_stop_boundary / virtual_pd_stop_boundary로 구분하고 최초 시점·정지 경계 수치를 기록. 검사 판정 기준은 변경하지 않음.
- `src/training/sac/diagnostic_supplier.py`: 움직이는 선행차에 대한 traffic STOP 대신 FOLLOW를 선택하는 **별도 상위 명령 원인 분리 옵션**. 신호/정지표지/정지 차량 STOP과 초기 STOP 과제는 유지. 기본 train/evaluate supplier 및 PPO 규약 변경 없음.
- 검증기 `--modes`, `--supplier` 추가, 부분/명령변경 검사는 학습 준비 판정을 낼 수 없고 분모·supplier를 기록. SIGTERM은 이후 실행부터 INTERRUPTED로 기록. 렌더러는 서로 다른 supplier를 동일 조건 비교로 합치지 않는다.
- trial v1/v2/v3 모두 `training_permitted=false`; 기존 기본 실행 설정은 유지. PD/보상/안전 한계/7후보 변경 없음.

## 실제 실행 조건

로컬 `outputs/sac_transfer_short_drive_20261123/` 하위에 보존. manifest는
`outputs/sac_merge_stop_verified_20261122/manifest.json`.
원본 Actor10000 learner SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
TRAIN의 첫 KEEP/FOLLOW/MERGE/AVOID/STOP 조건, seed0·CPU·결정적 평균, 최대100 physical tick=10초.
5조건은 고유3scene이며 반복 실행을 독립 장면으로 세지 않는다. validation/확률 표본/독립test 미실행.
완료 실행은 learner 전후 SHA 동일. 중단 실행은 최종 SHA 미확인.

| 시작 행동 | 직전 after-map-fix | 최신 전체 spatial-v3-final |
|---|---|---|
| KEEP/FOLLOW | 3.3초 충돌·비상28/33 | 동일 |
| MERGE/AVOID 각각 | 새 경로10/100·거절90/100·정지70tick·변위24.25m | 새 경로21/100·거절79/100·정지59tick·변위36.31m |
| STOP | 새 경로16/100·거절84/100·비상0·정지100tick·변위0.00012m | 새 경로67/100·거절33/100·비상12·정지61tick·변위0.965m |

M/A/STOP 행동 완료는 모두0. STOP 출발은 일부 개선되었지만 비상제동0→12로 악화되어 전체 성공으로 채택하지 않는다.

## 원인 분리에서 확인한 사실

1. KEEP/FOLLOW의 tick5 STOP은 신호가 아니라 움직이는 선행차307에 대한 `traffic` 후보를 테스트 supplier가 우선 선택한 것이다. 자차14.49m/s, 앞차9.35m/s인데 앞차의 현재 위치 뒤 약29.45m 지점을 고정 STOP 목표로 설정한다. 기존 기록의 STOP 전환 충돌은 이 조건을 포함한다.
2. 움직이는 앞차에는 FOLLOW를 선택한 `supplier-ablation`은 같은 시작점의2조건/고유1scene. 충돌 시점은 KEEP 시작9.5초, FOLLOW 시작8.4초로 늦춰졌으나 둘 다 실패. 최초 거절은 tick23 미래 약2.82초 PREDICTED_COLLISION, 첫 비상tick27, 최종 후방actor306 충돌. 이 변경만으로 정책 문제가 해결되지 않는다. 서로 다른 명령열이므로 SAC 자체의 동일 조건 성능 향상으로 해석하지 않는다.
3. M/A의 최신 최초 재거절은 tick21·미래3초, XY 약(8224.475,4743.964). 목표 차로 중심과 약0.04m 차이이나 차량 앞부분이 알려진 도로 끝 약8227.27m를 넘어간다. 종전 지도 미세 틈이나 단순 횡방향 이탈과 다르다.
4. `reference-execution-analysis.json`: M/A tick20 속도11.204m/s, 미래3초 참조6.885m/s인데 실제 다음tick속도11.190m/s, 감속 약0.144m/s². 매tick 실측 상태로 감속 ramp를 재생성하는 방식과 PD 첫 참조 추종의 불일치를 확인했다. 모든 정책이 물리적으로 불가능하다는 증명은 아니며 PD 규약을 임의 변경하지 않았다.
5. STOP 미세 횡오차(초기 점 약수십 μm)가 저속 곡률/곡률변화율로 증폭되는 문제를 합성 full-checker 테스트와 실제 기록으로 확인. 공간 기반 보정 후 실제 출발을 확인했지만 앞차·후속 저속 검사 실패가 남는다.

## 실행/실패 이력과 재현

- `interpolant-v2`, `spatial-v3`, `spatial-v3-lead-fixed`, `spatial-v3-finite-map`, `spatial-v3-final`: 각각5조건의 완료된 중간/최종 시험, 모두 학습 미달. 삭제/덮어쓰기 없음.
- `spatial-v3-lead`: 처음 앞차 투영의 반환값을 횡거리로 잘못 취급해 ValueError, KEEP5tick 후 중단. 실제 투영점에서 signed lateral을 계산하도록 수정하고 별도 파일로 재실행. 실패 보고서를 보존.
- `supplier-ablation`: 완료2조건/179tick. 기본 상위 선택기의 자동 STOP 영향을 분리한 시험.
- `stop-headroom`: 최종 LP 가속도 여유 보완 후67tick에서 실행 도구 exit143(SIGTERM), 원인 불명. PID34729 종료 확인 후 stale RUNNING을 INTERRUPTED로 정정. episode/최종 SHA 미완료를 성공으로 세지 않음.
- `stop-headroom60`: 같은 추가 보완의6초 STOP 한 조건 재검증. 아래 최종 확인 절 참조.

학습이 아닌 사용자 재검증 예시(항상 새로운 output):
```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_command_trial_v3.json \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --ticks 100 --output outputs/sac_command_trial_recheck
```
상위 선택기 원인 분리는 `--supplier moving-lead-follow --modes KEEP FOLLOW`, STOP 단독은 `--modes STOP --ticks 60`.
이 명령은 과거 소스의 정확 재현이 아니라 **현재 미커밋 코드의 신규 검사**이다.

## 웹/검증/다음 작업

웹 기존 joint train의 ‘다음 학습 전 짧은 주행 검증’에 결과/실패/중단/고유scene 분모/상위 명령 변경 경고를 표시.
이전 시험은 접힌 기록으로 보존하고 GIF 비교 이력을 선택할 수 있다. `comparison-spatial-v3`의5GIF는 같은 supplier/Actor의 보완 전후이며 Rule 비교·SAC 학습 전후가 아니다.

Python 전체 관련103 PASS 후 추가·수정 테스트7 PASS(고유105검사). Node 관련36 PASS. 실제 사용자8765 웹 이력/5행동×2비교GIF/명령 변경 경고/모바일overflow0/pageerror0 확인 후 STOP 추가 결과는 별도 재확인한다.
headless Chromium 한글 폰트 미설치로 캡처 일부 글리프가 네모인 한계는 DOM 검증과 구분한다.

다음은 자동 traffic STOP 선택과 실제 FOLLOW 감속 문제를 분리한 채, 경로 재계획과 PD 실행의 가속/감속 정합을 먼저 보완해야 한다. STOP 저속 후속 거절과 유한 지도 구간 진입 속도를 함께 검증한다. 해당 수정 후 동일 명령 조건 실제 주행→확률 표본/validation→동일조건 Rule 비교 순서다. 본 학습은 사용자가 직접 실행하며 아직 권고하지 않는다.

노션 첫 화면/02/03/04 갱신 후 재조회: 최신 상태·수치·후속 작업·이전 절 보존·새 절1회 확인. 아래 정확한 기존 페이지에 반영했다.
- https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32

## STOP 최종 추가 확인 (6초 범위)

`stop-headroom60`: STOP 1조건/고유1scene·60tick 완료, learner SHA 불변. NEW42/60·REUSED16·EMERGENCY2·거절18/60. 변위 0.961m, 정지 14/60tick, STOP 완료0. 같은 첫60tick에서 직전 after-map-fix는 NEW16/60·거절44/60·비상0·변위 약0m였다. 출발 일부 개선과 비상제동 증가를 같이 보고하며, 100tick 결과와 분모를 섞지 않는다. 현재 코드의 M/A/K/F는 LP 수정에 따른 재실행을 추가하지 않았고 최신 전체5조건 기록은 spatial-v3-final의 소스 기준이다.

최종 웹 재확인:12개 보고서 링크,3개 비교 이력/11GIF 로딩, 이전 기록 유지, 상위 선택기 변경 경고,390px overflow0/pageerror0. `web-nextfix-qa.json`, `web-nextfix.png`(headless 한글 폰트 한계), `web_qa_nextfix.py` 근거. 코드 compile 및 git diff --check PASS. STOP 추가 최초 거절 tick26·미래0.799초 곡률변화율0.500067553>0.5 기록 보존.
