# pilot1000 비교 영상과 KEEP 성능 저하 원인

2026-11-24 16:17 KST 기록. 브랜치 `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447` 위 **미커밋** 작업이다.
사용자의 비교 평가·GIF·실패 분석/해결 요청에 따라 고정 가중치 평가를 실행했다.
새 optimizer 학습/서버 시작·재시작/커밋/푸시는 하지 않았다.

## 비교 범위와 출처

- 원본 실행: 로컬 `outputs/sac_five_behavior_pilot1000_20261123/`.
  기존 최종 `validation-update-0001000`의 12조건/고유10장면/1319틱을 재사용했다.
  시작 KEEP/FOLLOW/AVOID/STOP 각3조건, 이후 명령 전환 포함. MERGE 검증 장면0이다.
- 설정 `configs/experiments/sac_five_behavior_pilot1000_v1.json` 및 원본 plan의
  환경/selector 설정을 사용했다. CPU, seed0, 결정론적 평균 정책, 개발 validation.
  PD10/관측 뒤차 감속/5점 보간은 제한 pilot의 비교 조건이며 기본 규약 채택이 아니다.
- manifest `outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json`, SHA256
  `b8eb9be59a36eacb5fced6f026d83734534ef3902c6818bbb0b9587dc85641f1`.
- 초기 Actor: `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`,
  SHA256 `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
- 최종 `checkpoints/episode-000049-update-0001000/learner.msgpack`, SHA256
  `68ca8e29cbc9b363126434eabbdb1c996c9b6dc82badc167ed4e8091c078e368`.
  체크포인트 검증 후 모델을 실제 복원했다. 이전 완료 확인 기록의 ‘모델복원 미실행’은
  당시 상태이며 이번에는 복원·실행했다. 초기 replay를 새 학습에 사용하지 않았다.
- **Rule reference**는 현재 5행동 명령 참조 생성기에 `raw_u=0`을 넣고 동일7후보를
  검사하는 진단 대조군이다. 기존 KEEP/FOLLOW 전용 **FrenetTeacher가 아니다**.
  기존 연구의 Frenet 대조군을 교체한 결정이 아니며 공식 최종 Rule-Based 비교는 별도다.
- 실행기에서 원본 `versions`와 현재 runtime/configuration/manifest의 일치를 확인했다.
  각 실행의 helper/script SHA와 학습 상태 전후 SHA를 기록했다. 모두 학습0/replay추가0,
  상태 SHA 전후 동일. 추가 비교 helper는 원본 versions 밖의 별도 override로 명시한다.

## 실제 결과

산출물은 로컬 `outputs/sac_pilot_comparison_20261124/`에 있다.
`analysis.json`은 아래 모든 COMPLETE 보고서를 집계하며 `summarize.py`로 재생성한다.

| 새 실행 | episode / 틱 | 결과 |
| --- | --- | --- |
| initial | 12 / 1297 | 초기 이전 Actor: 목표2, 충돌2, 기록끝5, TASK_LOST1, 구역위반2 |
| rule-reference | 12 / 1297 | 현재 규칙 참조: 종료 유형은 initial과 같음 |
| speed-budget | 2 / 166 | 같은 최종 모델, 2d4149 KEEP/FOLLOW 각각 목표83틱·거절0·비상0 |
| speed-budget-collision-check | 2 / 98 | 다른 KEEP2개 후방 충돌 유지 |
| speed-budget-regression | 5 / 874 | 다른 FOLLOW2/STOP3, 종료·거절·비상·명령완료·재출발 지표 유지 |
| lane-bounds | 2 / 100 | 현재 차로 전후방 진행 범위 추가 가설: 후방 충돌2, 미채택 |
| lane-bounds-speed | 2 / 106 | 공통 속도 상한 정합+속도 여유 조합도 후방 충돌2, 미채택 |

이번 새 실행은 총 **37episode/3938틱**이며 고유10개 개발 장면의 반복 비교다.
독립37장면/독립 test로 세지 않는다. 원본 학습 후12episode는 위 새 실행에 포함하지 않는다.
별도 2d4149의4복원 상태×3후보 검사 및 prefix 재현은 독립 episode로 집계하지 않는다.

| 조건 | 초기 Actor / Rule reference | 학습 후 원본 | 같은 학습 모델 + 속도 여유 |
| --- | --- | --- | --- |
| 2d4149:102 KEEP | 목표83틱, 거절16 / 0 | 기록끝96틱, 거절12, 비상8 | 목표83틱, 거절0, 비상0 |
| 2d4149:102 FOLLOW | 목표83틱, 거절16 / 0 | 기록끝96틱, 거절12, 비상8 | 목표83틱, 거절0, 비상0 |
| 11e688:62 KEEP | 충돌35틱 | 충돌35틱 | 충돌35틱 |
| 242402:102 KEEP | 충돌63틱 | 충돌63틱 | 충돌63틱 |
| 82b945:2 STOP | 기록끝195틱 | 목표191틱, STOP완료/재출발1 | 목표191틱, STOP완료/재출발1 |

초기 전체 거절145 → 학습후121이지만 목표 도달은2→1이다. 거절 감소만으로 개선으로
판정할 수 없다. 학습 후82b945 STOP은 개선, 2d4149 KEEP/FOLLOW는 악화했다.
AVOID3건은 초기/Rule/학습후 모두 TASK_LOST1·CORRIDOR_VIOLATION2로 완료0이다.

## 확인된 원인과 보완 범위

1. **KEEP 악화:** 2d4149의 제한속도6.7056m/s에 맞춘 참조에 SAC 잔차를 더하면서
   최종 보간 속도가 한계를 초과했다. 14틱 center는 최종 최대6.708106m/s,
   잔차0 대조는6.705600393m/s로 기존 허용오차 안에서 통과했다. 원시 XY 차이는
   최대 약0.03515m다. 15틱에서 전체 후보 거절, 20틱 첫 비상제동이다.
   15틱 첫 위반은 미래+0.01105초, 속도6.705616727m/s였다. 이미 달라진 상태에서
   나중에 잔차만 없애는 것은 앵커의 위반까지 되돌리지 못한다. `keep-probe.json` 참고.
2. **보완 비교:** `scripts/sac_residual_speed_trial.py`는 기존 참조와 SAC 보정을 합친
   보간 곡선의 속도 차이를601지점에서 측정하고 그 크기만큼 참조 목표속도에 여유를
   둔다. 동일 SAC 출력으로 참조를 재생성하며 새 정책 표본을 추가하지 않는다.
   최종7후보·보상·가중치·안전 한계와 검사는 유지한다. 표본 근사이므로 안전성 증명이
   아니며 최종 검사 실패는 그대로 거절한다. KEEP/FOLLOW 외에는 원본 생성기를 사용한다.
   고정 모델 KEEP3/FOLLOW3/STOP3의9조건/고유7장면/1138틱에서 위2조건 개선,
   나머지7조건 주요 지표 동일. **실험 구현/검증 상태이며 학습 실행기 기본 채택 아님**.
3. **후방 충돌:** 11e688은18틱 첫 거절/비상 후34틱 뒤차488과 충돌,
   상대 종방향−4.90m·접근속도15.25m/s였다. 242402는43틱 거절/비상,
   45틱 KEEP→STOP, 62틱 뒤차2534와 충돌(−4.20m·11.47m/s)했다.
   초기정책·Rule 참조도 같아 이번1000update만의 문제로 볼 수 없다.
   현재 차로 전후방 진행 범위를 생성 제약에 추가하는 가설도 실패했다.
   첫 lane-bounds 구현은 도로 제한만 사용해 공통15m/s 상한이 누락됐고,
   이를 바로잡은 조합도11e68843틱/24240263틱에 충돌했다. 실패 원인의 이동이나
   충돌 지연을 해결로 보고하지 않는다. `scripts/sac_keep_progress_trial.py`는 미채택 진단이다.

## 구현·영상·검증

- `scripts/evaluate_sac_policy_comparison.py`: 고정 모델·동일 조건 비교, 새 출력 폴더만 허용.
- `scripts/render_sac_policy_comparison.py`: 기록에서 같은 장면/명령/설정의 두 주행을
  나란히 렌더링. 지도·주변차·7후보·선택 경로·원시 입력·실제 궤적·거절·제동 표시.
- `scripts/publish_sac_policy_comparison.py`: 같은 run/최종 checkpoint의26GIF와 근거 연결.
- `src/visualization/five_behavior_trace.py`: 비교 평가를 학습 수집과 구분해 읽는다.
- `web/sac_dashboard/{app.js,index.html,five_behavior.js}`: 자동 발견/5초 갱신,
  재생 중 영상 보존, 장면별 양쪽 종료·관찰시간·거절·비상 횟수 표시.
- 영상: 원본run의 `visualization/policy-comparison/{rule-full,initial-full,speed-budget}`.
  Rule/SAC12개 + 초기/학습후12개 + 속도보완 전후2개. MERGE 영상은 만들지 않았다.
  기존 GIF/실패 기록은 보존하고 이전run readiness 최신 요약도 갱신했다.
- 사용자 웹 서버를 새로 시작하거나 재시작하지 않았다. 최종 조회 PID352998/8765 응답200.
  실제 브라우저26GIF/근거 링크 확인,
  JS오류0·390px 가로넘침0, 스크린샷 `web-comparison.png`, `web-qa.json` PASS.
  최초 QA는 상대 URL을 APIRequestContext에 넘긴 오류였고 URL 수정 후 통과했다.
- trace pytest26개 통과. 최종 웹 Node21개 통과. `git diff --check` 통과.
  로그 `trace-tests.txt`, `node-tests-final.txt`. 새 학습/확률 정책 검증은 미실행이다.
- 실행기 확장 전 실제 baseline source는 `baseline-runner-executed.py`, 속도 비교 당시
  source는 `speed-runner-executed.py`, 첫 진행 범위 source는
  `keep-progress-trial-v1-executed.py`로 보존했으며 각각 report SHA와 대조했다.

실제 실행 명령의 형태(재실행 시 output은 새 경로로 변경):

```bash
conda activate its-merge
python scripts/evaluate_sac_policy_comparison.py \
  --run outputs/sac_five_behavior_pilot1000_20261123 --arm initial \
  --output outputs/sac_pilot_comparison_20261124/initial
# rule-reference 대조: --arm rule-reference
# 고정 최종 모델의 속도 보완: --arm trained --residual-speed-trial
# 실제 조건 부분집합: --conditions 2d4149e85c157525:102:KEEP 2d4149e85c157525:102:FOLLOW
python scripts/render_sac_policy_comparison.py \
  --before outputs/sac_pilot_comparison_20261124/rule-reference \
  --after outputs/sac_five_behavior_pilot1000_20261123 \
  --after-source validation-update-0001000 \
  --before-label 'Rule reference (no learned residual)' \
  --after-label 'SAC pilot +1000 / fan7' \
  --output outputs/sac_five_behavior_pilot1000_20261123/visualization/policy-comparison/rule-full
python scripts/publish_sac_policy_comparison.py \
  --run outputs/sac_five_behavior_pilot1000_20261123 \
  --groups rule-full initial-full speed-budget
```

## 다음 단계 / 남은 제한

1. 속도 여유 보완을 확률 표본과 더 넓은 장면에서 검증하고 실행기 옵션으로 연결한다.
   지금 학습 명령의 기본 생성기가 자동으로 바뀐 것은 아니다. 새 학습은 사용자 직접 실행.
2. 11e688/242402의 명령 목표속도·뒤차 예측 하한·도로/정지 상한을 같은 상태에서
   대조해 실행 가능한 경로의 존재와 후보 생성 실패를 분리한다. 안전 한계 완화로 우회하지 않는다.
3. AVOID3실패와 STOP 신호 목표 미완료/후속 재진입, MERGE validation 장면 부족을
   별도로 해결한다. 전체5행동 안정정책·다seed·독립test·공식 Frenet 비교·PPO통합은 미완료다.

노션 첫 화면·02·03·04에 이번 결과/구현/미채택/다음 작업을 반영한 뒤 다시 읽어
핵심 수치·상태·기존 기록 보존·새 절 중복 없음을 확인했다. 01 연구 결정은 수정하지 않았다.

- https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32
