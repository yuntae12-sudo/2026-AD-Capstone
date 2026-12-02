# PPO 연결 전 SAC 검증 — 2026-12-02

## 사용자 요청과 상태

사용자 “ㅇㅇ 그렇게 해보자. PPO 연결 전까지 진행하고 결과 분석 후 정리해서 알려줘”.
앞서 확인한 KEEP 생성 뒤차 제약과 AVOID 전체검사 잔차 탐색을 **이번 통합 후보**에 적용하고,
최종 모델 고정 평가·원인 분석·PPO 연결 전 인계 준비를 수행한다. 전역 기본규약/새 학습/실제팀PPO
연결 승인은 아니다. commit/push/서버 시작 없음.

후속 “진행방향 보완 비교 허용 — 결과 보고 채택 결정”은67a4의 별도 예측 비교만 허용한다.
기존 평가와 분리하고 비교 성과를 확인하기 전 통합 후보에 합치지 않는다.

코드 `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋.
기존 미커밋443개 항목을 유지했다. 평가 중 canonical runtime을 변경하지 않는다.

## 재현 입력

- 모델: `outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000`.
  learner SHA `d624af1e333147e20219358919c6cd3626bfee67f42dcef3707053c659e10699`.
- 통합 후보 설정: `configs/experiments/sac_five_behavior_preppo_candidate_20261202.json`.
  `training_permitted=false`, 통합후보 적용=true/전역기본=false/성능합격=false.
  이전 비교설정·완료학습 설정은 수정하지 않았다.
- manifest: `outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json`.
- seed0, CPU, 평균 경로, 각200tick 상한/원본끝 우선. SAC·Rule 각각43조건/19원본.
  KEEP18/FOLLOW13/MERGE1/AVOID3/STOP8, 초기행동 이후의 전환을 포함한다.
- Rule reference는 같은 명령 참조의 잔차0, 동일7후보/검사/PD이며 FrenetTeacher가 아니다.
- 실행: `python -u outputs/sac_preppo_20261202/run_matrix.py`.
  2분할×2정책을 소유한 foreground 자식프로세스4개로 실행한다. 각 정확한argv와PID는plan/progress에 보존.
  학습update/replay0·고정모델상태불변을 각 실행기가 확인한다.
- 결과/로그/집계는 로컬 `outputs/sac_preppo_20261202/`.
  `progress.json`, `summary.json`, `{sac,rule-reference}-part{1,2}/{report,plan}.json`.
  집계 재현 `python outputs/sac_preppo_20261202/summarize.py`.

## 67a4 관측 분석과 별도 작업 공간

첫 실패tick125/frame147 뒤차64의 관측 속도는[-0.380859,14.516602]m/s,
현 차로 기준 자차 쪽 횡속도0.360223m/s. 직전1초 위치 변화속도는[-0.007813,14.360840]m/s,
차체 방향과 순간 속도 방향은 약2.038도 차이다. 현재 뒤차는 옆 차로522 중심에서0.134692m,
자차 경로 중심에서3.203122m 떨어져 있다. 기존3초직선 예측과 실제 원본 미래 위치오차1.8867m.
미래 기록은 오차 측정에만 쓰며 새 예측/정책 입력에는 넣지 않는다. 이 관측 불일치를 모든
미래 차선변경 부재나 방향 보완의 안전성 증명으로 보지 않는다.

별도작업공간 `/tmp/sac-preppo-direction-20261202`에 현재src/scripts/configs/tests를 복사했다.
outputs/data는 기존로컬 경로를 참조한다. 현재43조건 평가의 source는 그대로다.
`prediction_direction.py`는 기존11개 과거 위치의 선형회귀 **방향**만 사용하고 순간 속력은
보존한다. 가감속/차체크기/마진은 유지하며, 앞차·불완전이력·무방향/역방향이력은 원래속도를 유지한다.
기존 전체속도회귀 대안은 지우지 않고 별도model 이름으로 분기한다. 변화지연/선회 오차 가능성은 남는다.

비교설정 `sac_five_behavior_direction_compare_20261202.json`, 환경
`sac_five_behavior_direction_environment_20261202.json`은 현재 위 분리공간에만 있다.
단위6개 통과. 저장된67a4의125tick을 기존설정으로 정확 재생한 뒤 동일상태에서 기존/새 방향 예측
SAC·Rule 제안의 검사 결과를 비교한다. 연속주행 성능과 구분한다.
근거 `67-observation-audit.json`, `direction-workspace.json`, `67a4-direction-witness.json`.

## 진행 상태

전체43조건 쌍 비교와67a4 동일상태 재현 진행 중. 기본성능 합격·실제PPO연결·새학습은 미실행.
완료/실패와 다음 인계조건은 후속 완료 절에 기록한다. 기존개발장면을 반복 사용하므로 독립test가 아니다.

## 12:30 KST 중간 분석 — 한 상태 통과와 연속주행 개선을 구분

- 진행방향 비교의 동일상태125tick 재생은 XY오차0이고 SAC/잔차0 모두 통과했다.
  하지만 67a4 연속주행은 SAC176tick 기록끝, NEW148/REUSED2/EMERGENCY2/BRAKE18/HOLD6,
  정지(speed<0.1)32tick. Rule176tick, NEW147/REUSED2/EMERGENCY2/BRAKE17/HOLD8, 정지38tick.
  비상 감소만 보고 채택하지 않는다. `direction67-{sac,rule-reference}`가 완료 근거다.
- 3146 초기KEEP에서는 생성용 station envelope가 옆으로 비켜 있는 정지차493까지 겹침으로
  투영하여0.1초 뒤4.61293m 전진을 요구했다. 제한 없는 기존 생성 경로는 동일상태 전체검사를
  통과한다. `3146-keep-comparison-witness.json`은 이 충분조건의 과도한 제한을 확인한 것이며
  안전한 모든 경로의 존재/부재를 입증한 것은 아니다.
- 별도 `checker_forecast_with_reference_fallback_v2`는 이 제약 LP 실패 때 기존기하후보를
  다시 생성하고 전체안전검사를 그대로 실행한다. 그러나3146 연속주행 SAC정지75tick/
  비상4/일반제동1, Rule정지79tick/비상2로 후속정지가 증가했다. **미채택**.
  11e6 목적지/비상0/REUSED1은 양쪽 유지. `reference-keep-*` 보고서.
- 방향 비교 후67a4 tick133의 새 최초거절은 도로 끝의 비스듬한 cap에서 발생한다.
  기준경로는 안쪽이지만 차체+.1m 앞왼쪽모서리는 밖이다. 동일Trajectory 재구성 오차<1e-8,
  최초교차시 밖거리0.00024508m. 작은 수치라는 이유로 마진을 완화하지 않는다.
  기존 route.length-half_length scalar는 cap 각도/폭을 반영하지 못한다.
  `67-direction-footprint.json/png`, 재현 `audit_67_footprint.py`.
- `/tmp/sac-preppo-footprint-20261202`에서 기존 저속지도끝KEEP 범위에 현재차체+.1m의
  전방 sweep가 실제polygon에 포함되는 최대거리를 생성 상한으로 쓰는 별도 옵션을 구현했다.
  고정방향 생성 bound일 뿐 곡선/virtual PD 전체검사를 대체하지 않는다. 21테스트 통과.
  첫 실행 `footprint-sac67`는 동시9개 numerical프로세스가16GiB 메모리를 압박하여
  에이전트가 해당 신규자식만 SIGTERM했다. 보고서는 INTERRUPTED/0episode/0update,
  주행실패로 집계하지 않는다. 기존43조건/다른진단은 중단하지 않았다. 후속은 자원 확보 후 실행.
- 방향+fallback 결합 설정의 확률 seed1/2는 평가난수 seed이며 신규학습 seed가 아니다.
  c6a3(train) seed1/2 각각171tick 목적지·REUSED3·비상/제동0,3352(validation) seed1
  147tick 목적지·REUSED2·비상0 확인. 나머지3352 seed2 진행 중. 이 결과를 원래43설정의
  확률성능으로 바꾸어 기록하지 않는다. 모든 기존 모델/학습update0.

분리공간 source는 테스트/진단 중 동결했다. 초기 snapshot의 requirements 파일2개 누락으로
네 번의 시작전 오류가 있었으며, 파일 복사 후 input check 통과했다. 주행실패와 구분한다.
`isolated-implementation.json`, `isolated-comparison.patch`에 구현/검증/오류를 보존한다.

## 연결 준비와 보존

현재 통합후보 config로 `scripts/check_ppo_sac_handoff.py` 실행:5행동 각6tick/총30tick,
COMPLETE·model_unchanged=true·학습0. 실제PPO 대신 SCRIPTED_STAND_IN_NOT_TEAM_PPO다.
`tests/five_behavior/test_ppo_sac_bridge.py` 11테스트 통과. 명령번호/마스크/token/물리step
연결 확인이며 전체주행 성공을 의미하지 않는다. 인계목록 `handoff.json`, 실행근거
`ppo-handoff/{plan,report}.json`, `ppo-handoff.log`.

비교 코드가 임시폴더에만 남지 않도록 `*-comparison-source.tar.gz`를 outputs에 보존했다.
`comparison-source-archives.json`에SHA와포함범위가 있다. 이 파일은 미채택 비교 코드다.
원본과data/outputs는 아카이브에 포함하지 않았으며 복원 시 동일경로를 별도 연결해야 한다.

footprint v2는67a4 저속구간에서 Route에 없는 area속성을 참조해 FAILED했다.
현재Route.polygon으로 명시적Polygon을 만들도록 분리공간만 수정하고, 실제Route계약을
사용하는 wrapper테스트를 추가했다. 관련7테스트 통과 후 별도v3출력에 재실행했다.
v2 실패보고서와 최초메모리중단 보고서는 보존한다. v3소스아카이브는 최종단계에서 별도저장한다.

웹 기존14개 진단arm/4영상그룹을 보존하면서 전체4분할arm과 남은실패2GIF를 추가했다.
현재5그룹/6GIF를 HTTP바이트 일치·Chromium 실제로딩·JS오류0으로 확인했다.
`web-verification.json`, `web-preppo.png`; 최종집계 후 다시 검사한다. 서버재시작 없음.

## 별도 비교 종료와 잔여 원인

차체 경계v3: SAC/Rule 각각176tick 기록끝, NEW161/REUSED2/EMERGENCY2/HOLD11,
정지23tick. 방향 단독의 일반제동18/17은 없어졌으나 최초거절151·첫비상153이 남는다.
AVOID와 후속STOP 완료를 확인했지만 전체목적지 도달/무제동 성공으로 보고하지 않는다.

`67-footprint-virtual-witness.json`은151tick 저장 경로의 가상PD 최초실패 위치를 오차0으로
재구성했다. 그 시점 기준경로와 가상PD의 위치차이는0.001393309m, yaw차이도 존재한다.
차체+.1m가 기준경로에서는 도로 안이지만 가상PD에서는 밖이다. 같은경로를1ms 간격으로
진단한 `67-clearance-summary.json`의 최소 모서리 여유는 기준+2.648629mm, 가상PD−0.164413mm.
이1ms진단은 새로운 합격 기준/연속안전 증명이 아니다. `67-clearance.png`에 확대 표시했다.

가설 검증: 기존 next-anchor에서 쓰는 float32 위치 ULP norm 여유를 지도끝 생성 상한에도
동일 적용하는 roundoff 비교를 `/tmp/sac-preppo-roundoff-20261202`에서 수행했다.
검사마진/보상/PD/속도목표는 그대로다. 관련14테스트 통과. SAC 첫거절152/REUSED2/비상2,
Rule 첫거절153/REUSED1/비상2, 양쪽 정지22tick/176tick 기록끝. 첫 거절을1~2tick 늦췄지만
실제비상2회는 같아 **단순 위치정밀도 여유만으로는 해결되지 않았다**. 더 큰 임의 여유를
추가해 통과시키지 않았다. PD 추종 중 차체 방향/위치까지 반영한 생성제약의 일치가 남는다.

세 종류 추가 보완과 정밀도 대안은 모두 현재 통합후보에 미채택이다. 그 안에 포함됐던
실패한 KEEP fallback을 제외한 clean candidate 설정은 작성만 했고 실행하지 않았다.
선행 비교의 비상제동이 남았으므로 무의미하게 회귀/학습 규모를 늘리지 않았다.
모든 실험 hash·행동 수·source일치 확인은 `comparison-summary.json`을 따른다. 동일공간의
Rule/SAC는 source/environment/selector/model/seed가 일치한다. footprint와 앞선
baseline은 별도source이며 이를 source일치 대조쌍으로 표시하지 않는다.

비교소스의 최종보존본은 `roundoff-comparison-source.tar.gz` 등이며SHA목록을 따로 보존했다.
테스트 경로 오타(exit4/no tests), float32 기대값 계산 테스트 실패와 수정, 실행 예외 이력은
`comparison-development-log.json`에 별도 기록했다. 완료한 비교들은 학습0·replay0·모델불변이다.

## 최종 저장·종료 확인

2026-12-02 13:08:38 KST에 지정된 노션5페이지를 다시 읽어 최신수치·상태·주변 과거기록/링크를 확인했다.
노션 미반영 없음. 정확한URL/검증문장/수정시각은 `notion-verification.json`.
웹6그룹7GIF HTTP바이트/Chromium로딩·JS오류0, canonical136파일 hash변화0, 소유평가프로세스0을 확인했다.
새학습/실제PPO연결/서버재시작/commit/push 없음.

<!-- FINAL_PREPPO_RESULT -->
## 최종 결과 — 2026-12-02T13:04 KST

**PPO 연결부 준비 완료 · 실제 팀 PPO 미연결 · 전체 주행 성능 합격은 아님.**

정책당43조건/19고유 원본의 동일조건 개발validation을 완료했다. 동일 가중치·seed0 평균 경로,
SAC/Rule 총86회 반복을86개 독립 장면으로 세지 않는다. 각200tick 상한이나 원본종료가 먼저 적용된다.
평가 동안 canonical runtime hash 변화0, 학습/replay0·모델상태 전후동일을 확인했다.

| 지표 | SAC | Rule reference |
| --- | ---: | ---: |
| 목적지 도달 | 13 | 13 |
| 기록 종료 | 30 | 30 |
| 충돌 | 0 | 0 |
| 실제 도로 이탈 | 0 | 0 |
| 제동/비상 개입 조건 | 17 | 19 |
| HOLD 외 정지 tick | 458 | 458 |
| 경로 거절/decision | 138/5687 (2.43%) | 130/5730 (2.27%) |
| 비상제동/tick | 67/6193 | 64/6194 |
| 일반 제동/tick | 16/6193 | 16/6194 |
| 정지 비중(speed<0.1m/s) | 15.57% | 14.89% |
| episode 평균 보상 | -0.085341 | -0.083560 |

초기 명령ID의 실제 완료를 tick과 대조한 행동별 결과:

| 초기 행동 | SAC 완료/조건 | Rule 완료/조건 |
| --- | ---: | ---: |
| MERGE | 1/1 | 1/1 |
| AVOID | 3/3 | 3/3 |
| STOP | 6/8 | 6/8 |

KEEP/FOLLOW는 지속 행동이므로 위 완료 개수 대신 경로 목적지·제동·주행 상태를 본다.
STOP 미완료는42bc(목표10.80m 전/0.064m/s/신호사유169/선행49)와e311(26.42m 전/0.018m/s/신호사유315/선행709)이다.
e311 초기STOP은134tick 예측충돌 거절·비상1도 있으므로 정체 대기만으로 전체 문제를 설명하지 않는다. 마지막 관측 근거는stop-incomplete-details.json이다.
초기행동 이후 STOP/KEEP 전환을 포함하므로 AVOID조건의 제동을 회피 자체 실패로 일괄 해석하지 않는다.
Rule은 공통 명령 참조에 SAC잔차0을 사용한 기준으로 FrenetTeacher가 아니다. 현재 비교로 SAC 우월성은 입증하지 못했다.
SAC의 제동개입17조건은 모두Rule에서도 개입했다. Rule에만 추가2조건이 있다. 같은조건의 개입이 같은원인을 증명하는 것은 아니며 tick단위 분석이 필요하다.

별도67a4 비교: 방향만 변경하면 비상7→2지만 일반제동0→18. 차체 경계 생성까지 함께 적용하면
SAC/Rule 모두 비상2·일반제동0·정지23tick으로 일부 개선되나 완전 해결은 아니다.
tick151에서 기준차체는 안쪽2.649mm이나 가상PD 차체는 최대0.164mm 밖(기존.1m마진 포함)으로 간다.
저장된 가상PD 최초실패 위치를 오차0으로 재현했다. 기준 경로 검사와 실제 추종 예측의 차이다.
기존float32 정밀도 여유 적용도 첫거절1~2tick 지연·비상2유지로 미채택. 임의 여유/검사마진 조절로 통과시키지 않았다.
3146 KEEP LP실패의 기존참조 fallback은 정지 SAC47→75/Rule23→79tick으로 악화되어 미채택.

추가 확률평가는 방향+fallback 비교설정의 c6a3(train)/3352(validation), 평가seed1/2 각각 목적지·비상0.
이는 새학습seed나 전체43조건의 확률검증이 아니다. 후속 차체/정밀도 설정은 이 결과에 포함되지 않는다.

### PPO 연결 전 전달 범위와 다음 순서

1. 현재 후보의 KEEP11e6/FOLLOW3352/MERGEa7ca/AVOID738b/STOP82b9를 첫 연결 점검 조건으로 전달한다.
   모두 같은 설정 SAC/Rule 비상·일반제동0이며 MERGE는8초 기록 안의 합류 완료만 확인했다.
   실제 팀 PPO의 행동 선택·전환은 새 검증 대상이며 이 결과를 그대로 실제PPO성능으로 옮기지 않는다.
2. 67a4의 생성기 기하 제약을 가상PD 전체차체까지 일치시키는 보완, 초기KEEP/FOLLOW의 반복제동 원인 분리를 진행한다.
   Rule에서도 나타나는 공통 실행부 문제를 SAC 학습 부족만으로 설명하지 않는다.
3. 실행부 보완이 확정된 후 같은 조건 Rule 대조·확률경로 회귀를 하고, 필요할 때 다음 제한학습 명령을 준비한다.
   새학습은 사용자 직접 실행이다. 별도예측/경계 비교는 현재 후보에 자동 채택하지 않았다.

상세 근거: summary.json, tick-attribution.json, record-end-details.json, comparison-summary.json,
67-footprint-virtual-witness.json,67-clearance-summary.json, handoff.json, conclusions.json.
웹 기존결과/영상 보존·서버재시작/실제PPO/새학습/commit/push 없음. 독립test·다른학습seed·PPO실제연결은 미실행.


## 2026-12-02 선별 커밋 준비와 회귀검증

기록 시각: 2026-12-02 14:15 KST. 사용자가 앞서 선별한 개발 파일의 커밋·푸시를 명시적으로 요청했다.
기준은 `feature/yuntae-sac-training` / HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`와
누적 미커밋 변경이다. 아래 검증은 이번에 새로 실행했으며 앞 절의 주행 평가와 구분한다.

- **범위:** 변경902개 중 개발528개를 선택했다. src104, tests103, configs216,
  scripts34, web4, requirements1, 기술문서66개다. 발표·포스터·참고자료369개,
  관련 발표기록2개, 개인 저장소 이동 스크립트2개, 개인 AGENTS.md1개는 제외·보존했다.
- **준비 변경:** 문서17개의 개인 PC 절대경로를 상대경로·환경변수로 표시하고 당시 결과는
  보존했다. 신규 파일4개의 EOF 빈 줄도 제거했다(테스트1개는 공백만 변경).
  이 커밋 준비에서 runtime src/config/scripts/web 내용은 바꾸지 않았다.
  비교 옵션의 커밋은 기본 규약 채택이나 성능 합격을 뜻하지 않는다.
- **검증 환경:** its-merge Python3.10.21, CPU, 로컬 데이터. Node26.13.1은 기본 PATH에 없어
  기존 Playwright 번들 실행파일을 직접 사용했다. 아래 경로는 공유용 환경변수 표기다.

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. WANDB_MODE=offline "${CONDA_PREFIX}/bin/python" \
  -m pytest tests/ -m 'not slow' -q --junitxml="${AUDIT_DIR}/pytest.xml"
"${NODE_BIN}" --test tests/web/*.cjs
git diff --cached --check
```

- **결과:** Python1870통과·1실패·slow3제외, 1204.82초. 웹48통과·실패0.
  Python216파일 AST와 JSON233파일 파싱도 통과했다. staged528개 및 제외374개 원본 해시 불변을 확인했다.
- **남은 기존 실패:** `tests/training/test_run_training.py::test_run_training_action_stats_only_count_policy_mask_one_rows`.
  전체 suite에서 비율 `[0,0,0.25,0.75]`를 `[0,0,0,1]`로 기대하는 assertion이 실패했다.
  현재 트리 단독 실행은1통과(25.03초). 변경 전 HEAD를 별도 detached worktree로 열고
  `JAX_ENABLE_X64=true`로 같은 단일 테스트를 실행하니 같은 assertion·같은 값으로1실패(23.73초).
  기존 `test_sac_learning.py`/`test_sac_fixed_policy_critic.py`도 수집 시 전역 x64를 켠다.
  따라서 기존 PPO 테스트의 정밀도 설정 의존 실패를 이번 개발 변경의 신규 실패와 구분한다.
  PPO 구현이나 검증 기준을 임의 수정하지 않았으며 **전체 회귀 통과로 보고하지 않는다**.
- **재현:** 실패 단독 비교는 위 pytest 명령의 대상을 해당 node ID로 바꾸고,
  baseline에서는 `JAX_ENABLE_X64=true`를 추가한다. 실제 원본 로그/XML과 선택 목록은
  Git 제외 로컬 `outputs/sac_commit_verification_20261202/`에 보존했다.
  `docs-before/`는 경로 표기 변경 전 문서의 로컬 백업이다.
- **남은 범위:** PPO 테스트의 전역 JAX 설정 격리/초기 정책 의존 가정은 별도 보완 대상이다.
  새로운 장기 학습·주행 성능평가·서버 재시작은 하지 않았다. 주행상의 기존 한계와 다음 순서는
  앞 절을 유지한다. 본 절은 커밋 직전 기록이며 최종 커밋 SHA와 실제 push 확인은 Notion04에 기록한다.
