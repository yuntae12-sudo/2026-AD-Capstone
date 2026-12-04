# 실제 PPO와 SAC 추론 통합 기록

2026-12-04, Asia/Seoul. 사용자가 전달 검토 계획 전체를 승인하고 **전체 구현·검증 종료 후
한 번만 커밋·푸시**하도록 변경했다. 시작은 `refactor/yuntae_261203` /
`5a6e0291a6187257ddfe268561b7fb8524c52096`, 전달은
`a21d463ecdbee8e373cf8a54bf30334074aabfe2`다. 전체 구현·검증을 마쳤으며 이 기록과 함께 단일 병합 커밋으로 저장한다. 최종 SHA/푸시 확인은 노션 최신 기록과 Git 이력에서 확인한다.
별도 config3개 삭제·inventory 차이·paper README는 이 통합 커밋에 섞지 않는다.

## 변경과 보존

- PPO 신경망/관측 입력은 `src/autonav/decision/ppo/networks.py`, 고정 정책 로더는
  `policy.py`로 옮겼다. 전달 수식·파라미터·마스크·행동 순서·masked argmax를 유지했다.
  공유 Encoder는 `planning/sac/networks.py`를 직접 사용한다. ITS4행동 PPO는 별도 보존한다.
- PPO 모델 식별/원본 해시는 `configs/ppo/five_behavior_inference.json`으로 분리했다.
  best022/v2 Python 복사본을 만들지 않는다. 전달 소스의 Git 이력을 유지하는
  `git merge --no-commit --no-ff origin/delivery/seojun-ppo-best021` 후 예상 위치 충돌을 해결했다.
  사전 `merge-tree`와 별도 전달 소스 아카이브로 비교한 뒤 현재 브랜치에서 미커밋 병합했다.
  별도 worktree의 중간 병합 커밋은 만들지 않았다. 기존 변경은 백업·부분 staging으로 보존했다.
- SAC의 `planning/sac/inference_checkpoint.py`는 **추론 전용 이관**이다. 원본 manifest/
  learner hash·recipe와 현재 추론 소스 hash·tree/shape/dtype/유한성을 확인하고 Actor만 읽는다.
  학습 재개·critic·optimizer·replay/RNG 복원은 하지 않는다. 기존 strict 학습 loader와
  원본 metadata/hash, 신경망/보상/행동/관측/안전 기준은 변경하지 않았다.
- `evaluation/ppo_sac.py`가 실제 모델을 기존 `PPOSACBridge`로 연결하고 평가를 기록한다.
  CLI는 `scripts/evaluation/`, 실행 조건은 `configs/experiments/ppo_sac_development.json`,
  출처·이관 근거는 `experiments/`에 둔다. `python -m scripts ppo-check`, `ppo-sac`를 추가했다.
- 같은 raw scene/start에 다른 mode 라벨이 붙은 중복을 제거했다. 기존 SAC43개 scene/mode
  항목은20조건/19raw 장면이다. 원본 manifest는 바꾸지 않았다. 첫 행동부터 PPO가 선택하며
  이전 강제 초기 행동 SAC 개발평가와 같은 성능 분모로 합치지 않는다.
- 보고서에 코드 HEAD/미커밋/소스 hash, 모델·config·manifest hash, seed, 라이브러리 버전,
  분모·실제 PPO 결정·검사/fallback/HOLD·종료·예산/중단과 부분 결과를 남긴다.
  예산 종료를 episode 완료나 주행 합격으로 표시하지 않는다. 새 학습 경로는 없다.
- 웹 상단에 결합 평가의 자동 발견/진행/미평가/실패/중단 표시와 보고서 링크를 추가했다.
  기존 결과/영상은 보존했다. 웹 프로세스를 재시작하지 않았다.
- `AGENTS.md` 로컬 지침 및 공유 협업 규칙, Framework/실행/모델 안내를 갱신했다.

로컬 보관:

- `outputs/deliveries/ppo_best021_20261204/`: D ZIP 보존 복사·package·동결 소스.
- `outputs/ppo_sac_integration_20261204/`:1140파일 작업 트리 백업, `history.bundle`
  (verify 성공), 전달 Git source, 원본/현재 추론 입력·출력·로그·검증 보고서.
  첫 입력 준비 보고서는 `preparation-before/`에 보존하고 최신 준비 보고서는
  `outputs/ppo_sac_ready_20261204/report.json`에 둔다. 이전 준비본을 새 실행으로 중복 노출하지 않는다.
- SAC 엄격 복원: `outputs/compatibility/checkpoint-b79365df7caa0c1610e75c3e0beeabd17dcf5876ec44a71413351aeaf54717c3/`.
  Git7bdb0c 기준과 `outputs/sac_integration_trials_20261201/source-after`의 기록 바이트로
  원본135소스 확인. 이것은 새 구조 추론 이관과 별개다.

ZIP SHA `f7044b3fe13c11ee6f357a9569dce39a7a703d177d9e7257fd675551bfca2190`,
체크섬17항목/CRC/동결 원본 소스120매핑 모두 일치. PPO state SHA
`6e223e378171e42893ba53291174005ca1e7c744fbf3fddbdfaad02a1ea7a114`, SAC learner SHA
`d624af1e333147e20219358919c6cd3626bfee67f42dcef3707053c659e10699`를 유지한다.

## 실행한 검증과 범위

아래 Python은 기존 `its-merge` 환경이다. 새 환경 설치·패키지 업그레이드 없음.
모델 비교는 CPU, `JAX_ENABLE_X64=true`, seed0이다. SAC는 각5행동 case마다 seed0으로
초기화한 평균/확률 정책으로6관측씩 비교했다. 현재 인계 후보1000update/BC0 가중치를 읽었고
이번 학습 업데이트는0이다.

| 검사 | 이번 결과 | 범위 |
| --- | --- | --- |
| PPO 원본/정식 구현 | native9관측·297입력텐서와 logits/value/action 정확히 일치 | 독립 프로세스의 native reset 비교, 무작위 episode UUID prefix만 제외; 정책 입력은 모두 비교 |
| PPO 마스크 | 합성 빈 core의 비어 있지 않은31마스크 출력/선택 정확히 일치 | 자발적 주행 행동 표본이 아님 |
| SAC 원본/이관 |30관측 mean/sample60출력 오차0,48파라미터 leaf tree/dtype/value 동일 | strict 원본 복원 후 읽은 기준, 학습 재개 이관이 아님 |
| 기존 경로/검사/PD |5행동30틱 정확히 일치 | prescribed raw action 합성 회귀 |
| 연결·catalog·웹 Python 집중 |62통과 | 실제 가중치2틱 합성 연결, 강제5행동 계약, 기존 bridge mask/COMMITTED/HOLD 거부·token 검사 포함 |
| 후속 수정 검사 |30통과, 중단 처리 추가 후 별도10통과 | 중단 부분 결과·덮어쓰기 거부·대시보드 분모/상태 |
| Node 웹 |50통과 | 최신 화면 집계 함수/기존 웹 회귀 |
| wheel |빌드·정식6모듈 포함 확인 | 실제 모델/데이터는 wheel에 포함하지 않음 |
| 원본 구현/파일 보존 |1140기존 파일 누락0, bridge/PD/안전/SAC 계산/학습 loader 바이트 유지 | 동결 PPO 추론4정의와 공용 Encoder/ItemMLP/masked_pool AST도 동일 |
| 전체 일반 pytest |2021통과·기존 실패1·slow3제외,1262.23초 | 기존 PPO 행동 통계 실패 동일; 새로운 회귀 실패0 |
| 실제 PPO+SAC WOMD 주행 |미실행 | 기존 사용자 직접 실행 원칙; 실행 준비만 완료 |
| 현재 GPU·독립 test·새 학습 |미실행 | 이번 코드/CPU 추론 통합 범위 밖 |

기존30틱 SHA는 `784c4e5475eb742965086f74cb56ebc267d14ca95fc360071f7b8115d99cf604`로 유지됐다.
전체 회귀의 유일한 실패는 `tests/training/test_run_training.py::test_run_training_action_stats_only_count_policy_mask_one_rows`다.
기대 `[0,0,0,1]`, 실제 `[0,0,0.25,0.75]`로 이전 구조 리팩토링 때의 실패와 같다.
관련 기존 코드/테스트 바이트는 변경하지 않았다. 전체 실행 중 추가한 중단 처리/웹 테스트는
별도10검사에서 통과했으며 겹치는 테스트 수를 합산하지 않는다.

집중 검사 최초3실패는 새 테스트의 잘못된 가정이었다. WaypointProposal의 필드명은
`observation_token`이며 revision은 tick마다 다시 시작하고 KEEP/FOLLOW는 선택 직후에도
PPO 변경 가능 경계다. 계약·운영 코드를 바꾸지 않고 테스트를 실제 계약에 맞춰 수정했다.
기존 잘못된 기대값/원본 golden을 결과에 맞춰 덮어쓰지 않았다.

실행 명령/증거:

```bash
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true WANDB_MODE=offline
python -m tests.reference_baseline \
  --output outputs/ppo_sac_integration_20261204/behavior-after.json \
  --compare outputs/canonical_refactor_baseline_20261204/behavior-before.json
python -m pytest tests/ -m 'not slow' -q \
  --junitxml=outputs/ppo_sac_integration_20261204/full.xml
node --test tests/web/*.cjs
python -m pip wheel . --no-deps --no-build-isolation \
  --wheel-dir outputs/ppo_sac_integration_20261204/wheel
python -m scripts catalog verify --require-local
python -m scripts ppo-sac prepare --output outputs/ppo_sac_ready_20261204
python -m scripts web-status
```

원본 PPO는 전달 `delivery-source`만 PYTHONPATH에 둔 별도 프로세스에서
`capture_ppo.py`/`capture_panel_original.py`/`ppo_mask_matrix.py original`로 읽었다.
현재 구현은 `capture_current_native.py`/`capture_panel_current.py`/`ppo_mask_matrix.py current`,
SAC는 원본 복원 트리에서 `capture_sac.py`, 현재 구조에서 `verify_inference.py`로 비교했다.
프로브와 입력·출력은 모두 위 로컬 evidence 디렉터리에 보존했다. `inference-parity.json`의
PPO2관측 결과는 최초 검사이며 `expanded-ppo-parity.json`의9관측 결과에 포함된다.
두 결과를 더해11독립 관측으로 계산하지 않는다.

## 첫3조건 실행 후 분석 (2026-12-04 22:08 KST)

아래 기존 `미실행` 표와 사용자 실행 계획은 통합 완료 당시 이력이다. 사용자가
21:51:36~21:56:33 KST에 첫3조건을 실행했고, 이번에는 저장된 결과만 분석했다.
코드/설정/모델 변경·새 평가·학습·커밋·푸시는 하지 않았다. 분석 기록만 미커밋이다.
현재/실행 HEAD는 `95977eccf6942e09b0c944c3725a6f8bcda79ae9`, 브랜치는
`refactor/yuntae_261203`. 실행 보고서는 `code_uncommitted=true`이며 기존 별도
config3삭제·inventory·paper README 변경을 보존했다. source270개와 입력10개는
현재 파일의 SHA와 실행 보고서가 전부 일치한다.

조건은 `configs/experiments/ppo_sac_development.json`, seed0, CPU,
PPO masked argmax/SAC deterministic mean, `--limit 3`, tick 제한0이다.
환경·selector·manifest·모델과 전체 해시는 로컬
`outputs/ppo_sac_development_first3/report.json`에 있다.
43개 source mode조건을 raw/start로 묶은20조건 중 앞3조건/3raw 장면이며
개발 validation이다. 공식 training_20s 출처의 프로젝트 validation으로 독립 test가 아니다.

| scene/start | tick (시뮬레이션 시간) | 종료 | PPO KEEP/FOLLOW | 비상 tick |
| --- | --- | --- | --- | --- |
| 11e688db089d222 /62 |102 (10.2초)|ROUTE_GOAL|14/7|5|
| 24240293b71e6198 /102 |48 (4.8초)|ROUTE_GOAL|1/9|0|
| 2d4149e85c157525 /102 |83 (8.3초)|ROUTE_GOAL|8/9|0|

총233tick/48결정, 실제 collision/offroad/event flag0, NEW228/EMERGENCY5.
ROUTE_GOAL은 매 tick 실제 실패 검사 후 route.goal_s에 도달한 종료이며
20초 전체 주행이나 MERGE/AVOID/STOP 완료를 뜻하지 않는다.
학습0, inputs_unchanged=true, performance_qualified=false.

새 분석 결과:

- FOLLOW가 허용된25결정 모두 FOLLOW 선택. KEEP23은 전부 KEEP만 허용된 mask다.
  MERGE/STOP 허용0, AVOID 허용1(첫 장면 pre_tick25)·선택0.
  따라서 KEEP/FOLLOW의 균형 잡힌 선택이나 5행동 성능을 입증하지 않는다.
- 첫 장면 실행 tick19~23(pre_tick18~22), FOLLOW 대상486 유지 중 비상5tick.
  각 tick의 7후보에서 0/±0.2m는 PREDICTED_COLLISION, ±0.4/±0.6m는
  PREDICTED_OFFROAD. 최종 selector 검사35건=충돌15/이탈20이며 환경 거절은5tick이다.
  내부 residual projection 검사는 이35건 분모에 포함하지 않는다.
  충돌 예상은 약2.72~2.91초 후, 실제 충돌 발생과 구분한다.
- 5tick 모두 `BASE_INFEASIBLE_ORIGINAL_RECHECKED`, 내부14검사/2trial이다.
  `src/autonav/planning/references/sac_residual_kinematics.py`에서 잔차 포함7후보와
  잔차0 기준7후보 모두 실패했을 때 기록하는 상태다. 따라서 잔차 축소만으로
  안전 경로를 확보하지 못한 상태는 확인됐지만 PPO/SAC 단독 원인으로 단정하지 않는다.
  FOLLOW 대상486이 곧 충돌 예측 대상이라는 근거는 로그에 없다.
- tick19 전 anchor 속도11.6809→tick24 전8.6809m/s, 0.5초 동안 약3m/s 감소.
  tick24에서 중앙 후보 수락 재개. 기준 경로/주변차 예측이 왜 실패했는지는 미확정.
- 전233tick에 COMMAND_AWARE_REFERENCE/rule_assistance가 있고 수락228tick은
  모두 offset0 중앙 후보다. 측면 fan 후보가 수락된 경우는0이다.
  `adapter_changes=233`은 selector의 객체 identity 비교이므로 그 수치만으로
  좌표 변경량이나 SAC 기여도를 평가할 수 없다. SAC 단독 성공으로 보고하지 않는다.
- CLI가 JAX CPU를 명시하고 TensorFlow GPU를 숨긴다. 현재 CPU 실행 완료와
  GPU 라이브러리 경고는 모순되지 않으며 GPU 검증은 미실행이다.

실행한 검증: `python outputs/ppo_sac_integration_20261204/first3-analysis/analyze.py`.
report/JSONL 행수·종료·source/행동 집계·tick 연속성·280파일 해시 일치 assertion 통과.
분석 스크립트/수치/원본 artifact SHA는 같은 로컬 폴더의 `analyze.py`/`analysis.json`에 보존.
코드 변경이 없어 pytest/웹 테스트는 미실행이며 과거 통과 수치를 이번 실행으로 합산하지 않는다.
기존 대시보드 실행/결과 형식 변경0, 서버 시작·재시작0.

다음은 동일 첫 장면/start의 주변차 예측·실패 표본/차량 ID·기준/잔차0 경로와
실제 PD 감속을 재현 비교해 생성/예측/검사 원인을 분리하는 것이다. 안전 기준 완화나
학습을 먼저 하지 않는다. 전체20조건 평가는 범위 확대일 뿐 이 문제 해결의 증명이 아니다.
새 실행은 기존 사용자 직접 실행 원칙을 유지한다.

## SAC 단독과 PPO 결합의 비교 범위·원인 분리 (2026-12-04 후속 분석)

사용자 질문: 기존5행동 SAC 경로는 나왔는데 통합 후 행동이 선택되지 않은 원인이
WOMD 부족인지 PPO 문제인지 구분한다. 현재 HEAD95977ec/브랜치 동일, 새 주행·학습0.

- 기존 `outputs/sac_preppo_20261202/sac-part{1,2}/report.json`은 초기 mode를
  지정하고 `native_stop_priority_then_task_or_follow_keep_v1` 공급기를 사용했다.
  초기 행동이 주어졌을 때의 SAC+공통 실행부 평가이며 PPO의 행동 선택 시험이 아니다.
  과거 완료 MERGE1/1·AVOID3/3·STOP6/8, 비상67tick 이력은 그대로다.
- `NativeScenes.evaluation_rows`는 행동별/scene 정렬 뒤 평가 대상을 만들고 결합
  `select_rows`는 raw/start 중복 제거 후 앞 N개를 자른다. `--limit 3`은 행동별
  대표 샘플링이 아니다. 준비 report의20조건에서 첫3조건은 시작 후보 KEEP/FOLLOW뿐.
  manifest에 기록된 초기 후보의 조건수는 KEEP20/FOLLOW18/MERGE1/AVOID4/STOP8.
  이는 현재20조건의 실제 mask 재실행 결과가 아니다. STOP 후보는4번째부터,
  AVOID9번째부터, MERGE19번째(a7ca/start10)에 있다. 이미 평가 목록에 다른 행동
  조건이 있으므로 이번 미선택만으로 WOMD 원본 부족을 단정하지 않는다.
- 동일 scene/start11e6/62의 과거 SAC KEEP은93tick 목표/NEW92·REUSED1/비상0,
  이번 PPO는 FOLLOW 시작→KEEP 등 전환,102tick 목표/비상5. 초기명령과 행동열이
  달라 직접 전후 회귀 비교가 아니다. 현재 코드에서 고정KEEP/고정FOLLOW/PPO의
  동일 조건 비교가 있어야 선택 문제와 FOLLOW 실행부 문제를 나눌 수 있다.
- 동일2d41/start102의 과거 초기FOLLOW는 FOLLOW45/KEEP38,83tick 목표/비상0으로
  이번 집계와 같다. 집계 일치는 경로 바이트 동일성 증명이 아니다.
- 전달 모델 카드 `outputs/deliveries/ppo_best021_20261204/package/docs/models/ppo-best021.md`:
  학습 실행부는 `frenet-five-behavior-v2`이며 SAC 결합 학습 모델이 아니다.
  원본17조건 기록은 도달9/충돌5, MERGE선택0·AVOID2·STOP3이고 충분한 행동 성능
  표본이 없다고 명시한다. 전달 기록 인용이며 이번 재실행이 아니다.
  네트워크/관측 추론 동등성 통과와 선택 성능·Frenet→SAC 실행부 적합성은 별개다.
  checkpoint metadata의 update2는 블록021 내부 수치로 총학습2회라고 해석하지 않는다.
- 후보 생성(`environment/five_behavior/environment.py::candidates`)과
  관측 slot binding(`observation.py::ppo_observation`)이 먼저 mask를 만들고,
  PPO는 허용 logits의 argmax만 선택한다. mask0은 PPO가 거절한 결정이 아니다.
  실제 필요한 행동인데 mask0이라면 데이터/지도/후보 생성/slot binding을 조사하고,
  mask1인데 필요한 행동을 선택하지 않으면 PPO 점수/관측/학습을 조사한다.

검증은 위 저장 JSON/모델 카드/소스 읽기와 Python 표준라이브러리 집계만 실행했다.
설계 제안: 기존 MERGE/AVOID/STOP 성공 조건에서 후보→mask→logits→선택→실행 결과를
대조하고,11e6 동일조건 행동 고정 비교로 비상 원인을 분리한다. 행동 빈도를 고르게
만드는 것을 목표로 하지 않고 장면상 필요한 행동을 고르는지 판단한다. 데이터 추가·
재학습·mask/안전 기준 변경은 원인 확인 전 채택하지 않는다.

## 행동 비교 구현과 초기 실제 관측 검사 (2026-12-04 22:22 KST)

사용자가 앞 절의 원인 분리 작업 진행을 승인했다. 기존 AGENTS 7절의 평가 프로세스
사용자 직접 실행 원칙을 유지하면서 비교 실행기·준비·초기 관측 추론 검사를 수행했다.
**9회 실제 비교 주행은 아직 미실행**이다. 새 학습0, 모델/환경/selector/안전 기준 변경0.
브랜치 `refactor/yuntae_261203`, HEAD95977eccf6942e09b0c944c3725a6f8bcda79ae9 위
미커밋 변경. 기존 config3삭제·inventory·paper README와 앞선 분석 기록을 보존했다.
관련 구현은 `src/autonav/evaluation/ppo_sac.py`, CLI는
`scripts/evaluation/evaluate_ppo_sac.py`, 비교 조건은
`configs/experiments/ppo_sac_behavior_diagnostic.json`이다.

비교 분모는 고유4조건/4raw·9episode이다.11e6/start62는 KEEP/FOLLOW/PPO,
a7ca/start10·738b/start2·82b9/start2는 각각 초기MERGE/AVOID/STOP 지정 대 PPO.
KEEP/FOLLOW는 매 선택 경계에서 지정하고, FOLLOW가 이후 mask0이면 KEEP을 명시적으로
사용한다(첫 경계에서 불가능하면 오류). INITIAL_*는 첫 선택만 지정하고 이후 PPO로
돌아간다. COMMITTED/HOLD와 행동 mask를 우회하지 않는다. 과거 규칙 공급기의 전체
행동열을 재현하는 실험이 아니며 같은 scene/start 반복을 독립 표본으로 늘리지 않는다.

실행한 초기 검사:

```bash
python -m scripts ppo-sac prepare \
  --diagnostic-plan configs/experiments/ppo_sac_behavior_diagnostic.json \
  --inspect-initial --output outputs/ppo_sac_behavior_diagnostic_ready
```

its-merge/CPU/seed0, 모델4개 입력/환경·selector·manifest 해시 유지. 실제 raw reset4회와
PPO추론4회를 실행했고 물리 step0이다. 상태 PREPARED_NOT_RUN, 학습0. 기준 source/input
SHA·9case는 로컬 `outputs/ppo_sac_behavior_diagnostic_ready/report.json`에 보존했다.
이 준비 후 진행 중 shadow 집계를 보완했으므로 해당 report의 evaluator 소스 해시는
준비 실행 시점이며 이후 수정된 소스로 덮어쓰지 않는다. 정책/환경/초기 관측 구현은 동일하다.

| scene/start | 실제 초기 허용 행동 | PPO argmax | 허용 행동 관련 logits |
| --- | --- | --- | --- |
| 11e6 /62 |KEEP,FOLLOW|FOLLOW|KEEP -1.3977, FOLLOW 2.5722|
| a7ca /10 |KEEP,FOLLOW,MERGE,AVOID|FOLLOW|FOLLOW 2.5950, MERGE -1.1183, AVOID -0.3569|
| 738b /2 |KEEP,FOLLOW,AVOID|FOLLOW|FOLLOW 3.1249, AVOID -0.5862|
| 82b9 /2 |KEEP,STOP|STOP|KEEP -2.0733, STOP -1.8717|

MERGE/AVOID/STOP 후보가 정책까지 전달되는 것은 이4개 초기 상태에서 확인됐다.
후보 생성 후 binding 때문에 추가 mask0인 항목은0. a7ca/738b에서 다른 행동이 허용돼도
FOLLOW를 선택하는 사실은 확인했지만, 그것이 잘못된 판단인지와 이후의 행동 완료는
주행 결과가 있어야 판단한다. STOP을 전혀 고를 수 없는 모델은 아니다. 로짓은 확률이나
정답 적절성 점수가 아니다. 이 결과를4episode 주행 성공이나 전체 원인 확정으로 쓰지 않는다.

계측: decisions는 생성 후보·slot/mask·logits·실제 action·PPO 예측과 forced를 기록한다.
`ppo_decisions`는 실행한 PPO 결정, `shadow_ppo_predictions`는 지정 행동 시 실행하지 않은
예측, `executed_decisions`는 전체 실행 결정이다. 진단 ticks에는 현재 관측 주변차,
명령 수락 후 검사기 예측 객체, 자차 전후 상태·실제 제어를 기록한다. 미래 GT를 정책에
주입하지 않는다. 기본 자발적 평가 동작은 유지한다.

검증(이번 실행):

- `JAX_PLATFORMS=cpu JAX_ENABLE_X64=true WANDB_MODE=offline python -m pytest -q tests/five_behavior/test_frozen_policy_integration.py tests/five_behavior/test_ppo_sac_bridge.py tests/training/test_ppo_sac_dashboard.py`:26통과.
  최초13.11초, live shadow 집계 보완 후12.98초/26통과로 재검사(합산하지 않음).
  실제 가중치 합성2tick에서 진단 계측 유무의 경로/상태 집계 동일, 강제 선택의 PPO
  집계 분리, mask 준수·첫 선택 종료·중단 보존·웹 분모 검사를 포함한다.
  최종 XML은 준비 폴더 `focused-tests.xml`이다. 이 합성 테스트를 WOMD 주행으로 세지 않는다.
- `/tmp/sac-video-audit-tools/playwright/driver/node --test tests/web/*.cjs`:51통과.
  실제 준비 보고서로 backend 집계 및 화면 표시 함수 대조:0/9회, 고유4조건/4장면,
  강제비교 포함, 주행 미실행. `dashboard-summary.json`, 후속 집중2검사 `web-tests.log` 보존.
- CLI help·git diff --check 통과. 전체 pytest·GPU·독립test·HTTP/브라우저·서버 재시작 미실행.
  기존 2021통과/기존1실패는 과거 결과이며 이번 재실행이 아니다.
- 초기 Node 경로 `/tmp/sac-dashboard-browser-qa/.../node`는 존재하지 않아 exit127,
  기존 사용 가능한 video-audit-tools Node로 위51검사를 실행했다. 첫 backend 집계는 base
  Python의 autonav 미설치로 실패했고 기존 its-merge Python에서 성공했다. 패키지 설치0.

웹 `scripts/web/update_sac_dashboard.py`·`web/sac_dashboard/app.js`에서 준비/실행/종료,
반복9회와 고유4조건, 실제 PPO와 shadow 집계를 구분한다. 현재 실행 중 case의 값도 합산.
기존 서버를 자동 시작/재시작하지 않았다. 필요 시 사용자 웹 터미널에서 기존 서버 종료 후
`python scripts/web/serve_sac_dashboard.py`로 새 backend를 적용한다.

다음 사용자가 실행할 명령(기존 output 덮어쓰기 금지):

```bash
python -m scripts ppo-sac run \
  --diagnostic-plan configs/experiments/ppo_sac_behavior_diagnostic.json \
  --output outputs/ppo_sac_behavior_diagnostic_run
```

case 종료마다 터미널에 결과를 출력하며 중간 report/JSONL도 저장한다. 실행 후 첫 장면의
고정KEEP/FOLLOW/PPO 차이와 성공 장면의 초기지정/PPO 결과를 대조하고 비상 구간의
실패 표본/주변차 예측/PD 감속을 조사한다. 기본 채택·학습·커밋·푸시는 이번 수행하지 않았다.

## 2026-12-05 01:25 KST — 행동 비교 9회 종료 분석

사용자 실행은 00:53:45.926~01:18:30.223 KST, PID241830, CPU/seed0,
`outputs/ppo_sac_behavior_diagnostic_run/`의 COMPLETE이다. 고유4raw/4조건을
9회 비교했고 1,058물리tick, 목표 도달7회/TASK_LOST2회, 실제 충돌·이탈 이벤트0.
9회 모두 episode 종료이며 tick 예산 소진을 완료로 바꾼 것이 아니다. 독립 test가
아니고 7/9를 독립 장면 성공률로 사용하지 않는다. 새 학습0/성능 합격 아님.

| case | 결과 | tick | 검사 거부 tick | NEW / REUSED / EMERGENCY | 행동 완료 |
| --- | --- | ---: | ---: | --- | --- |
| 11e6-keep | ROUTE_GOAL | 93 | 1 | 92 / 1 / 0 | 해당 없음 |
| 11e6-follow | ROUTE_GOAL | 102 | 5 | 97 / 0 / 5 | 해당 없음 |
| 11e6-ppo | ROUTE_GOAL | 102 | 5 | 97 / 0 / 5 | 해당 없음 |
| a7ca-merge | TASK_LOST | 64 | 0 | 64 / 0 / 0 | MERGE1 |
| a7ca-ppo | TASK_LOST | 64 | 0 | 64 / 0 / 0 | 없음 |
| 738b-avoid | ROUTE_GOAL | 130 | 0 | 130 / 0 / 0 | AVOID1 |
| 738b-ppo | ROUTE_GOAL | 129 | 0 | 129 / 0 / 0 | 없음 |
| 82b9-stop | ROUTE_GOAL | 187 | 2 | 185 / 2 / 0 | STOP1 |
| 82b9-ppo | ROUTE_GOAL | 187 | 2 | 185 / 2 / 0 | STOP1 |

KEEP/FOLLOW는 선택 경계마다 지정하고 FOLLOW 후보가 없으면 KEEP으로 간다.
MERGE/AVOID/STOP은 첫 선택만 지정하고 이후 PPO와 기존 행동 lifecycle을 따른다.
실제 PPO135결정=FOLLOW76/KEEP58/STOP1, 지정 시 실행하지 않은 shadow43결정은
FOLLOW16/KEEP26/STOP1이다. 강제 실행을 PPO가 자발적으로 선택했다고 세지 않는다.

### 확인한 원인과 미확정 범위

1. **11e6 비상 제어는 FOLLOW 실행 경로에서 재현된다.** FOLLOW 지정/PPO의102tick
   자차 전후 상태·실제 제어·원본 SAC proposal 좌표·경로 출처·검사 결과·종료/이벤트가
   정확히 같다(UUID/실행 시간 등 식별 메타데이터 제외). tick19~23에서 중심/±0.2m
   후보는 충돌 예측, ±0.4/0.6m는 이탈 예측으로 모두 거부되고 -6m/s² 제동이 실행됐다.
   저장된 중심 후보를 동일 보간으로 재구성해 첫 실패 위치 오차0으로 재현했고,
   같은 검사기 객체 예측·차체 margin0.3m·거리/다각형 검사를 적용했다. **5tick 모두
   충돌 예측 상대는 뒤차488**이며 FOLLOW 대상 앞차486이 아니다. 최초 뒤차는21.50m
   뒤에서15.84m/s, 자차11.68m/s; 2.912초 뒤 예측 충돌이다. 실제 충돌 발생과 구분한다.
   `src/autonav/planning/references/longitudinal.py:284`의 일반 KEEP에는 후방 예측
   최소 진행량 제약이 있으나 일반 FOLLOW 분기에는 없다. KEEP tick19에서 이 제약은
   active/feasible(rear1/front1, 3초 최소31.33m), FOLLOW는inactive였다. 생성/검사 간
   차이가 확인됐으며 FOLLOW 제약 보완의 효과는 아직 동일 상태 비교로 검증하지 않았다.
   PPO가 FOLLOW를 선택한 이유와, 선택된 FOLLOW 경로가 거부되는 이유를 분리한다.
   모델 단독 결함/잘못된 예측/개선 효과를 이 분석만으로 확정하지 않는다.

2. **a7ca TASK_LOST는 합류 미선택 때문이 아니라 FOLLOW 대상의 일시 관측 공백이다.**
   MERGE 지정에서는 MERGE1회를 완료했다. 두 실행 모두 이후 FOLLOW 대상id2가
   raw frame71까지 유효하고72~74에서invalid,75에서 다시valid였다(원본pb 해시 확인).
   `environment/womd_control/environment.py:478`은 마지막 관측 후2tick까지만 추정하고,
   `_advance`는3번째 부재 tick64(frame74)에 TASK_LOST를 종료 판정한다. 직전 PPO
   재선택은tick60, 다음 예정tick65(frame75)보다 먼저 종료됐다. 두 경우 검사 거부·
   비상 제어·실제 충돌 이벤트는0. 이는 특정3frame 관측 공백과 현재 대상 유실/재선택
   계약의 결합이지 WOMD 전체 수량 부족을 입증하지 않는다. 유실 허용기간 증가나
   다른 행동 자동 전환은 기존 계약 변경 여부를 먼저 검토해야 하며 이번에는 변경0.

3. **738b는 AVOID 지정도, PPO의 FOLLOW도 목표에 도달했다.** AVOID는1회 완료하고
  130tick, PPO는FOLLOW로129tick. 두 경우 검사 거부·비상0. AVOID를 고르지 않았다는
   사실은 확인되지만 이 장면에서 오판/성능 열화라고 결론내릴 근거는 없다. 행동을
   반드시 다양하게 선택해야 하는지와 주행 목적 달성은 다른 평가 기준이다.

4. **82b9는 PPO가 STOP을 자발적으로 선택·완료했다.** 초기STOP 지정/PPO의187tick
   상태·실제 제어·원본 proposal 등 위 비교 항목이 정확히 같다. 각각 경로 재사용2tick,
   비상0으로 목표 도달. STOP 연결 자체가 막혔다는 가설은 이 조건에서 배제된다.

### 코드·모델·검증 근거

실행 기준은 report의 HEAD `95977eccf6942e09b0c944c3725a6f8bcda79ae9`+당시 미커밋.
분석 현재는 `refactor/yuntae_261203`/HEAD `01788d6f7f9ec5960538d7f26a075d8914b7d3f8`.
실행 보고서의 소스270개와 입력11개의 SHA256을 현재 파일과 대조해 모두 일치했다.
이번 분석 기록은 이 HEAD 위 미커밋이며 구현·모델·안전/종료 규약 변경0, commit/push0.
PPO state SHA256 `6e223e378171e42893ba53291174005ca1e7c744fbf3fddbdfaad02a1ea7a114`,
SAC learner SHA256 `d624af1e333147e20219358919c6cd3626bfee67f42dcef3707053c659e10699`.
설정/override는 위 준비 명령과 동일한 diagnostic plan, max_ticks0(추가 예산 제한 없음).
manifest/모델 경로와 원본 데이터 식별자는 실행 report의 rows/input_sha256을 보존한다.

이번 실행 명령:

```bash
/home/autonav/miniconda3/envs/its-merge/bin/python outputs/ppo_sac_behavior_diagnostic_analysis/analyze.py
```

저장 로그/원본pb 읽기·해시·정확 일치·실패 표본 재구성 assertions 통과. 산출물은
로컬 `outputs/ppo_sac_behavior_diagnostic_analysis/{analyze.py,analysis.json,dashboard.json}`.
분석 초안은 candidate xy만 교체해 raw_u 불일치 ContractError가 발생했으며, 좌표를
정식 encode_waypoints로 다시 인코딩해 바로잡았다. 외부 waymo_open_dataset import도
설치되어 있지 않아 실패 후 저장소의 vendored protobuf로 수정했다. 실행기 실패가 아닌
분석 스크립트 준비 오류이며 설치/원본 수정0. 대시보드 기존 backend `ppo_sac_runs`를
실제 보고서에 적용해 COMPLETE/9회 종료/4조건/1,058tick/프로세스 종료/강제·실제PPO
분리 집계 일치를 확인했다. 웹 코드 변경·HTTP 화면 검사·서버 재시작0.
새 평가/학습·전체pytest·독립test는 미실행(저장된 결과 분석만 수행).

기록 마감 시 작업 트리에 별도 소스 정리 변경이 유입된 것을 확인했다. 위270/11 일치는
분석 스크립트가 통과한 시점의 결과다. 이후 재대조에서는 소스66개 변경/삭제,
입력11개는 계속 일치했다(`concurrent-changes.json`). 이번 원인 근거인 longitudinal/
womd_control/trajectory 코드는 변경 목록에 없다. 다른 작업 변경은 수정/복원하지 않았다.
현재 재실행은 전체 소스 일치 assertion에서 멈출 수 있으므로 실행 당시 보관 소스와
분석 기록을 사용해야 하며 report 해시를 갱신해 통과시키지 않는다. 전체 diff 검사는
다른 변경의 `tests/test_framework_moves.py:63` EOF 빈 줄을 보고했다. 이번 기록 파일만
대상으로 한 `git diff --check -- docs/records/ppo-sac-integration-20261204.md`는 통과했다.

**다음 제안:** FOLLOW의 후방 예측 제약과 기존 전방 간격 제약을 같은 상태에서 비교하고,
대상3frame 유실/2tick 추정/5tick 재선택의 계약을 문서와 대조한다. 규약 변경이 필요하면
변경 전후/실험 영향을 제시해 사용자 동의 후 구현한다. 그 뒤 같은4조건 비교를 회귀로
재실행하고, MERGE/AVOID 선택 적절성은 행동 필요성이 명확한 조건에서 별도 평가한다.
WOMD 추가 수집·PPO 재학습을 먼저 해야 한다는 결론은 아직 근거가 부족하다.

## 남은 사용자 실행과 제한 (통합 완료 당시 계획)

사용자 실행 순서/명령은 [실행 안내](../onboarding/ppo-best021-handoff.md)를 따른다.
우선 `python -m scripts ppo-sac run --limit 3 --output outputs/ppo_sac_development_first3`로
대표 조건을 실행하고, 결과를 확인한 뒤20조건 전체를 실행한다. 중간 상태 resume는 없고
중단 결과를 보존한 새 output으로 재실행한다. 대시보드 backend 반영은 사용자 웹 재시작 필요.

팀원 원본17조건 중 outputs/data의 `.pb`6,066개(8,293,970,961bytes)를 내용 해시로
대조해9조건 경로를 찾았다. 나머지8조건은 로컬 raw 경로 미확보이며 TFRecord shard 전체
검색을 수행하지 않았다. `scene-content-search.json`에 범위/목록, `ppo-scene-paths.json`에
scene_id→경로를 남겼다. 원본17조건 전체 재현과 현재 GPU 성능은 주장하지 않는다.
팀원 PPO+Frenet17/10/12조건 과거 성능 기록과 현재 PPO+SAC 결과는 분리한다.


## 구조 정리 이후 재현 기준 (2026-12-05)

위 01:25 KST 분석은 별도 작업에서 저장한 기록으로 보존했다. 구조 정리 작업에서는
같은 완료 report의 COMPLETE/9회/1058틱/ROUTE_GOAL7/TASK_LOST2와 입력 보존을
확인했다. 실패 원인 분석과 구조 변경의 동일 입력 검증을 혼동하지 않는다.

이후 [ITS 퇴역 작업](its-retirement-20261205.md)에서 옛 실행 소스66개를 제거했으므로
보고서의 소스270개를 현재 checkout 전체와 대조하면 의도한 차이가 난다.
원본 해시를 갱신하지 말고 정리 직전 Git `01788d6` 또는
`outputs/its_retirement_20261205/source-before.tar.gz`의 소스로 분석을 재현한다.
현재 핵심 실행 소스104개는 그대로이며 PPO/SAC 고정 입력 추론과5행동30틱의 출력이
정확히 일치함을 별도로 검증했다. 모델·입력·완료 결과는 보존했다.
