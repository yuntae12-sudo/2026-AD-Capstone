# 최종 1,000회 모델 — KEEP·AVOID 실행부 비교 (2026-12-02)

## 범위와 승인

사용자 답변 **“두 보완의 별도 비교 허용 — 결과 보고 채택 결정”**에 따라,
KEEP 생성 단계의 기존 뒤차 예측 제약과 AVOID 전체 검사 잔차 탐색을 비교했다.
학습·기본 채택은 승인 범위가 아니다. 모델·보상·안전 한계·7후보·PD·교통 예측은 유지했다.
추가 학습 update/replay 삽입0, 모델 상태 전후 SHA 동일. 학습/서버 시작·commit/push 없음.

- 코드: `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + **미커밋**.
- 최종 체크포인트: `outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000`.
- learner SHA256: `d624af1e333147e20219358919c6cd3626bfee67f42dcef3707053c659e10699`.
- manifest: `outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json`.
  SHA256 `cfdba3331040bd844fbdd4db3400daa36888f45918e13389128d27cc33029639`.
- 기존 설정: `configs/experiments/sac_five_behavior_integration_candidate1000_20261201.json`.
- 비교 설정: `configs/experiments/sac_five_behavior_keep_avoid_safety_compare_20261202.json`.
  `training_permitted=false`, 기본 채택/성능 합격=false.
- selector: `configs/experiments/sac_fan_keep_avoid_safety_compare_20261202.json`.
- 환경: `configs/experiments/sac_five_behavior_ordered_follow_20261201.json`.
- 수치 실행: its-merge Python, CPU, seed0, 각 주행 상한200tick, 실제 원본 끝/종료를 우선한다.
- 아래 산출물은 모두 **로컬** `outputs/sac_final1000_priority_20261202/` 아래다.

## 원인과 구현

### KEEP11e6: 생성기와 검사기의 제약 불일치

저장 행동을 tick18까지 재생했을 때 제출 경로/실제 자차 XY 오차0을 확인했다.
SAC와 잔차0 Rule 모두 약2.91초 뒤 뒤차488과의 마진 충돌로 거절됐다.
기존 일반 KEEP은 뒤차의 시간별 진행 요구를 생성 제약으로 사용하지 않았으나,
검사기는 해당 예측을 사용했다. 같은 검사기의 제약을 생성 LP에도 넣으면
같은 상태에서 양쪽 모두 기존 전체 검사를 통과했다.

`src/planning/sac_keep_forecast_reference.py`는 일반 KEEP에 한해
`target_lane_progress_envelope`의 최소/최대 진행량을 기존 `pd_bounded_profile`에 전달한다.
속도 목적함수·가감속/지도 상한·예측 모델은 유지한다. 이미 이 제약을 쓰는 회피/합류 후 KEEP과
다른 행동은 기존 구현으로 위임한다. 유효해를 못 찾으면 기존 fallback과 전체 검사로 처리한다.
새 옵션은 `keep_progress_bounds=checker_forecast_v1`이며 기본 설정에 추가하지 않았다.

뒤차488은 반응형 환경에서 움직이므로 원본 기록 미래와의 차이를 실제 반응형 예측 오차로
단정하지 않는다. 미래 기록은 진단 전용이다. 근거 `11e6-first-failure.json`.

### AVOIDc6a3: 운동 검사만 통과한 잔차의 도로 이탈

최종 모델 평균 경로는 성공했으나 seed0 확률 경로는 다시 실패했다.
tick12 동일 상태에서 원래 잔차·절반 잔차는 도로 이탈, 1/4 잔차·0은 전체 검사를 통과했다.
이를 Actor 학습 실패 전체의 유일 원인으로 단정하지 않는다.

`src/planning/sac_command_reference.py`에서 이미 FOLLOW에 있던
`StopResidualKinematics`의 **7후보 전체 검사** 잔차 탐색을 AVOID에 선택적으로 적용했다.
원래 7후보 중 통과 경로가 있으면 유지하고, 전부 실패하면 참조 경로를 검사한 뒤
같은 잔차 방향에서 최대8회 크기를 탐색한다. 안전 검사를 완화하거나 후보를 무조건 채택하지 않는다.
옵션 `avoid_residual_safety=seven_fan_ray_search_v1`과 기존
`avoid_residual_kinematics`의 중복 사용은 오류로 처리해 두 투영을 겹쳐 쓰지 않는다.
관련 규약 `docs/contracts/planning.md`에 비교만 허용된 범위를 함께 기록했다.
근거 `c6a3-first-failure.json`.

## 실제 연속주행 결과

각 행은 같은 조건의 반복 실행이며 독립 장면 수/학습 seed를 늘려 세지 않는다.
KEEP11e6·FOLLOW3352는 개발 validation, c6a3는 **train 진단**이다. 독립 test가 아니다.
Rule은 같은 명령 참조에 SAC 잔차0을 적용한 기준이며 과거 FrenetTeacher가 아니다.

| 조건 | 보완 전 SAC | 별도 보완 SAC | 같은 보완 Rule reference |
|---|---|---|---|
| KEEP11e6 평균 | 111tick 목적지, 거절7/비상7 | **93tick 목적지, 거절1(REUSED)/비상0** | 94tick 목적지, 거절1(REUSED)/비상0 |
| AVOIDc6a3 확률 seed0 | 120tick 행동 시간초과, 거절108/비상7/일반제동99 | **171tick 목적지, 회피·정지·재출발, 거절3(REUSED)/비상·일반제동0** | 확률 정책이 아니므로 아래 평균과 구분 |
| AVOIDc6a3 평균 | 170tick 목적지, 거절4(REUSED) | 170tick 목적지, 거절2(REUSED) | 170tick 목적지, 거절2(REUSED) |
| FOLLOW3352 기존 설정 평균·확률 | 각각147tick 목적지, 거절2(REUSED), 비상·일반제동0 | 추가 회귀는 아래 결과 참조 | 기존 설정148tick 목적지, 거절2(REUSED) |

위 주행들은 충돌/실제 도로 이탈0. **같은 최종 모델에 실행부 보완을 적용한 효과**이며
SAC가 새로 학습해서 좋아졌거나 Rule보다 우월해졌다는 결과가 아니다.
`control-keep11-mean-v2`, `control-c6a3-sample-v2`는 선택 옵션만 기존값으로 둔
현재 코드 대조군이다. source/environment/manifest/model/seed/조건/공급기 일치를 검사했다.
Rule/보완 SAC 비교에서는 selector도 같음을 확인했다. 전체 식별자는 각 report/plan 및 `summary.json`.

AVOID 확률 보완의 전체 검사 구간41decision 중 잔차 축소3회, 내부 검사294회/14.05초.
평균은41decision 중1회 축소,164회/11.04초; Rule은 축소0,101회/8.28초.
동시 CPU 진단에서 측정한 투영 내부 시간이며 전체 실행 시간·실시간 성능 벤치마크가 아니다.
후속 STOP 투영까지 합친 에피소드 통계와 AVOID 구간 통계를 혼동하지 않는다.

## 미해결 KEEP67a4와 기록 길이

tick125에서 현재 예측은3초 뒤 최소10.6714m 전진을 요구하지만 생성기의 지도 잔여는1.9301m다.
SAC raw fallback은 운동 한계, 잔차0은 예측 충돌로 거절된다.
원본 뒤차64의 이후 움직임은 옆 차로를 유지하고 예측과 횡방향 약1.09m 차이가 있다.
이는 현 제약 조합의 불일치 증거이며, 모든 물리적으로 가능한 경로가 없다는 증명은 아니다.
이전 과거위치 속도 대안은 제동이 늘어 미선택했고 이번에 채택하지 않았다.
현재 비교에서도176tick 기록끝·거절17/비상7은 남는다. 근거 `67a4-first-failure.json`.

기존 자동13조건의 STOP 재출발 관측 범위도 재집계했다(`restart-coverage.json`).
3146 두 번째 STOP은 해제 후0.4초, 실제 속도0.2m/s 초과 확인 뒤0.2초뿐이다.
반면 기존82b9는 해제 후10.9초/실제 움직임 뒤10.6초가 있다.
82b9를 긴 재출발 검증에 활용하며, 원본 끝을 넘어 시뮬레이션 시간을 늘리지 않았다.
시작 시점을 앞당기는 것은 원본 종료 이후 관측을 추가하지 않는다.

## 검증과 재현

관련 테스트 **43 passed** (4.47초), `git diff --check` 통과.
검사 범위: command reference, PPO bridge, KEEP forecast, FOLLOW/AVOID full-check residual,
residual kinematics/speed budget, current-lane STOP progress. 전체 저장소 테스트는 미실행.
PPO 테스트 공급기 검사도 기존/비교 설정 각각5행동×6tick=30tick 완료, 모델 불변/학습0.
이는 실제 팀 PPO의 encoder/행동 정책/성능 검증이 아니다.

```bash
conda activate its-merge
python -u scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_keep_avoid_safety_compare_20261202.json \
  --manifest outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000 \
  --ticks 200 --context-trace --split train --modes AVOID \
  --conditions c6a3b61571635ed5:2:AVOID --stochastic \
  --output outputs/sac_final1000_priority_recheck
```

위는 완료된 확률 진단의 재현용 명령이며 **학습 명령이 아니다**. 기존 결과를 덮어쓰지 않도록
새 output을 사용한다. 다른 비교의 정확한 인자는 각 디렉터리 `plan.json`에 보존했다.
추가5조건 회귀 결과와 웹·노션 저장 확인은 아래 완료 기록을 따른다.

## 10:43 KST — 회귀 완료 및 결과 공개

추가5조건/5원본/741tick 완료. 충돌·실제 도로 이탈0이며 기존67a4 실패를 포함한다.

| 조건 | 결과 | 거절/비상 | 행동 완료 |
|---|---|---|---|
| 67a4 AVOID→KEEP | 176tick 기록끝 | 17/7 | 회피·STOP 완료, 후속KEEP 실패 잔존 |
| 3352 FOLLOW | 147tick 목적지 | 2(REUSED)/0 | FOLLOW 주행 유지 |
| a7ca MERGE | 80tick 기록끝 | 0/0 | 합류 완료; 이후STOP는 기록끝에 미완료 |
| 82b9 STOP→KEEP | 187tick 목적지 | 2(REUSED)/0 | 정지·재출발 완료 |
| 738b AVOID→STOP→KEEP | 151tick 목적지 | 0/0 | 회피·정지·재출발 완료 |

기존 자동평가에 있던4조건(67a4/a7ca/82b9/738b)은 tick수·자차XY·제어출처가 저장된
이전 결과와 정확히 같다. 이전 자동평가의 코드hash는 현재와 다르므로 동일소스 대조군으로
부르지 않는다. 핵심11e6/c6a3의 보완 전후와 Rule/SAC에는 현재소스 대조를 따로 확보했다.

현재 산출물14보고서/20반복주행/2,859tick, 고유7원본(개발validation6 + train진단1).
이 분모에는 반복 대조가 포함되며 전체성공률/독립scene 수로 환산하지 않는다.
동일상태 재생·PPO 연결60tick은 이 연속주행 합계와 별도다.

웹 `http://localhost:8765`에서 실행
`sac_five_behavior_integration_candidate1000_20261201`을 선택하면 최신 표와4영상그룹이 표시된다.
주 비교는 Rule/SAC KEEP11e6, AVOIDc6a3 평균, FOLLOW3352 평균이다.
추가 진단에 동일SAC 확률표본의 **실행부 보완 전후**를 구분했다.
HTTP 영상 바이트 일치·실제 Chromium4영상 로딩·JS오류0, 대표 프레임 육안 확인 완료.
기존 서버 재시작은 필요 없으며 이전 자동13평가/원본모델/기존영상은 보존했다.

전체 개발평가는43조건/19원본(KEEP18/FOLLOW13/MERGE1/AVOID3/STOP8)으로 구성한
`next-full43-plan.json`에 명시적 조건 목록/명령을 준비했다. **미실행**이다.
기존 `train_sac_five_behavior.py evaluate`는 source 전체일치 검사를 하므로
변경된 코드·설정 비교에 그대로 쓰지 않는다. 검사를 끄지 않고 고정모델 진단 입구를 사용한다.
독립test·다른seed·실제팀PPO 통합은 미완료이며 추가 학습 필요성/규모는 아직 확정하지 않았다.

노션 첫화면·01결정·02구현·03결과·04다음작업을 갱신한 뒤 각각 다시 읽어 핵심수치/승인범위/
기존이력 보존을 확인했다. 로컬 `notion-verification.json`에 재확인 시각과 항목을 보존했다.
- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4)
- [01 결정](https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525)
- [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802)
- [03 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1)
- [04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)

## 다음 단계

1. 두 실행부 보완의 비교 결과를 보고 기본/후속 학습 적용 여부를 사용자가 결정한다.
2. 67a4의 옆 차로 뒤차 예측과 지도 상한을 분리한다. 새 예측 가정 변경은 이번 승인에 포함되지 않는다.
3. 전체43개 개발 조건·다른 확률 seed·독립 test로 확대한다. 현재 반복 진단을 독립 일반화로 보고하지 않는다.
4. 팀 PPO 코드/관측 인코더/가중치를 전달받아 실제 bridge 통합을 검증한다.
   새 학습이 필요하면 근거와 수동 명령을 준비하고 사용자가 실행한다.
