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

## 2026-12-05 14:08 KST — 4일 비교 Goal 착수와 첫 구현

사용자가 앞서 설명한 순서대로 Goal 설정·진행을 승인했다. 목표는 실행 문제 검증,
SAC 고정 PPO 추가 학습 연결, 공정한 Rule-Based 비교와 실제 결과 분석이다. 착수 후
96시간을 일정 목표로 두며 우월성/일정 달성을 검증 없이 보장하지 않는다. Goal active.
실제 학습·평가·웹 프로세스는 사용자 직접 실행하고 중간 커밋·푸시하지 않는다.
HEAD759a421b4cb02ccf593f548038dd93c1811e7991 / refactor/yuntae_261203,
착수 전 기존 미커밋519항목 보존. 과거 구조 정리의 새 학습 금지와 승인된 후속 작업을 구분했다.

### FOLLOW 같은 상태 비교

`evaluation/sac/follow_snapshot.py`와 `scripts/diagnostics/compare_follow_snapshot.py`는
저장된 raw/현재 자차/주변차/검사기 예측을 사용한다. PD memory는 tick1부터 실제 선택된
경로와 제어를 재계산하며, Waymax에 적용된 float32 제어와 정확히 일치해야 진행한다.
명령 교체의 errors_valid reset도 적용한다. 첫 초안의 float64 대조는 실패했고 실제
float32 적용/메모리 갱신을 반영해 해결했으며 허용 오차를 늘리지 않았다.

11e6-follow tick19~23의5개 상태에서 기존7후보 좌표 최대 오차0, 검사 사유 동일을 확인했다.
기존 중앙/±0.2m는 예측 충돌, 나머지4개는 예측 이탈이었다. 기존 비교 구현
`evaluation/sac/keep_progress_trial.py`를 동일 상태에 적용하면5개 모두 중앙 후보가
변경 없는 전체 안전 검사에 통과했다. 그 비교 구현은 전후방 진행 제약과 속도 상한을
함께 적용하므로 단일 수치의 독립 효과로 해석하지 않는다. 물리step0/학습0, 재주행 성공 아님.
로컬 `outputs/ppo_sac_goal_preflight/follow-tick19.json`~`follow-tick23.json` 보존.

재현(새 출력 폴더):

```bash
python scripts/diagnostics/compare_follow_snapshot.py \
  --run outputs/ppo_sac_behavior_diagnostic_run --case 11e6-follow \
  --ticks 19 20 21 22 23 --output outputs/ppo_sac_follow_snapshot_review
```

현재 평가 CLI에 `--current-lane-bounds-trial`을 추가했다. 기본 옵션false, 평가 보고서와
웹에서 별도 생성기 비교로 표시한다. 안전 기준·SAC raw action·가중치 변경0.
준비 명령은 실제 실행해 `outputs/ppo_sac_follow_bounds_ready/report.json`의
PREPARED_NOT_RUN/4조건·4장면·9회 계획을 확인했다. 실제9회 주행은 미실행이다.

**다음 사용자 실행:**

```bash
python -m scripts ppo-sac run \
  --diagnostic-plan configs/evaluation/behavior_comparison.json \
  --current-lane-bounds-trial \
  --output outputs/ppo_sac_follow_bounds_run
```

대상 유실 규약은 `docs/architecture/womd-control.md:91`과
`configs/contracts/driving.json`에2tick 추정/3번째TASK_LOST로 명시돼 있으므로 유지했다.
따라서 a7ca의 유실 종료가 이 비교에서 해결될 것으로 약속하지 않는다. 변경이 필요하면
기존 조항·변경 전후·비교 영향을 설명하고 동의받는다. 현재 실패를 삭제/성공 처리하지 않는다.

### SAC 고정 PPO 학습 연결

정식 `training/ppo/{configuration,learner,returns,rollout,checkpoint,runner}.py`와
`configs/training/ppo_sac.json`, `scripts/training/train_ppo_sac.py`를 추가했다.
원본5행동 PPO `loss/update_minibatch/create_state` AST 동일 및 returns 파일 byte 동일을
확인했다. 원본 source 해시와 역할 대응은 `experiments/ppo-training-migration.json`에 보존한다.
옛 ITS4행동이나 Frenet 실행기를 재생성하지 않았다. 기존 신경망/관측/보상 수식을 유지한다.

원본 PPO 정책·value 가중치를 로드하고 optimizer는 새로 초기화한다. 실제 SAC/fan/PD와
강제 HOLD tick의 보상을 하나의 PPO 결정에 누적하며 할인은0.99^실제tick수,
GAE lambda0.95/결정이다. 종료 시 bootstrap0, live batch 경계에는 다음 관측 value 사용.
환경 선택 후 route를 기준으로 보상을 계산한다. bootstrap용 reset 관측을 섞지 않는다.
PPO2048결정/업데이트·10epoch·64minibatch 등 고정 계약과 설정이 다르면 준비를 거부한다.
현재 예산4업데이트는 성능 보장이 아니며 실제 수집 속도에 따라 재판단한다.

`PPOSACBridge.execute`로 이미 선택된 명령을 실행해 PPO 중복 호출을 피했다.
checkpoint에는 PPO state/optimizer/key와 원본/실행/SAC fingerprint를 보존한다.
새 학습 모델의 별도 형식·model_identity/evaluation.json을 생성하고 기존 `ppo-sac` 평가기로
검증된 해시를 통해 읽는다. 원본 모델 식별 파일·해시는 수정하지 않았다.
checkpoint 복원은 state/RNG 확인이며 환경·수집 중 batch를 포함하는 정확한 중간 재개는
미지원이다. `exact_resume_supported=false`; CLI에 resume를 제공하지 않는다.

합성 검사: 마스킹된 PPO 업데이트·변동 tick GAE·forced tick 보상·checkpoint 복원/손상 거부,
실제 전달 가중치로 합성1결정 수집(업데이트0), 합성2결정/1업데이트 후 저장 모델 추론과
SAC parameter 불변을 확인했다. 합성2결정은 unit-test 예산이며 실제2048계약을 바꾸지 않는다.
첫 통합 테스트는 합성 시작frame0이 native 최소history2 조건에 걸려 실패했고 테스트 시작을
frame2로 수정했다. 실제 코드의 원본 시작점 검사 기준을 완화하지 않았다.

학습 준비에서 native manifest의64개 train 라벨을raw/start로 합쳐28조건/27장면을 얻었다.
행동을 강제하지 않고 장면을 균등 선택한 후 해당 장면의 시작점을 선택한다. 개발validation
19장면과raw/scene/group 교차0을 확인했다. 이 manifest에 독립test는 없고 봉인 평가 자료도
준비 전이다. 원본 PPO/SAC가 보았던 전체 데이터와의 독립성까지 입증한 것이 아니다.
기존4장면을 최종독립test로 바꾸지 않는다. 기존 Rule-Based의 정확한 구현은 사용자 확인 중;
현재 `rule-reference`는 기준 경로+fan7/학습 residual0으로 옛 Frenet과 구분한다.

학습 CLI(실제 네이티브 실행은 사용자 직접; 먼저9회 비교 결과 검토):

```bash
python -m scripts ppo-train prepare --output outputs/ppo_sac_training_inputs
# 학습 업데이트 없이32결정 수집 속도·실패 분포 확인
python -m scripts ppo-train collect --decisions 32 --output outputs/ppo_sac_training_probe
# 수집 속도/회귀 결과와 실행 설정을 확인한 뒤 사용
python -m scripts ppo-train train --output outputs/ppo_sac_training_run
```

현재 학습 설정의 current_lane_bounds_trial=false이며 비교 승인/검증과 기본 채택을 구분한다.
대규모 학습 전에9회 결과를 검토해 실행 설정을 확정한다. 모든 명령은 새output을 사용한다.
실행 중 source/model/data가 바뀌면 보고서를FAILED로 남긴다. 학습을 시작한 뒤 코드를
수정하지 않는다. 웹도 수집 예산 종료/학습 예산 종료/성능 미평가·실제PPO/SAC 업데이트 수와
27장면/28조건·독립test 미준비를 별도로 표시한다. 서버 자동 시작/재시작0.

이번 집중 검사는 최종6통과(20.22초), 별도 bridge/dashboard 포함19통과(11.16초),
웹53통과였다(합산하지 않음). XML과 전체 회귀 결과는 로컬
`outputs/ppo_sac_goal_preflight/`에 보존한다. 실제 WOMD 주행/학습·GPU 학습·최종 성능
평가·HTTP 화면 검증은 아직 미실행이다. 전체 회귀 결과는 아래 후속 기록에서 확정한다.

### 14:36 KST — 최종 회귀와 실행 준비 확인

`JAX_PLATFORMS=cpu JAX_ENABLE_X64=true PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
/home/autonav/miniconda3/envs/its-merge/bin/python -m pytest tests/ -m 'not slow' -q
-p no:cacheprovider --junitxml=outputs/ppo_sac_goal_preflight/regression-final.xml`
결과 **911 passed, 17 warnings, 222.71초**. 로그는 같은 폴더 `regression-final.log`.
첫 전체 회귀는909통과/1실패였으며, 퇴역 경로 검사가 새5행동 학습 모듈의 동일 위치 사용까지
거부했다. 새 이관 근거에 명시된 `training/ppo/{__init__,checkpoint,rollout}.py` 3개만
현재 역할로 구분하고 ITS/Frenet 의존 금지를 검사했다. 수정 후 관련17검사와 위 전체 회귀 통과.
주행·안전·학습 수치 기준 완화0. 웹53검사 통과는 앞선 실행 결과이며 중복 합산하지 않는다.

`python -m scripts catalog verify --require-local`은49artifact 모두MATCH,
`outputs/ppo_sac_goal_preflight/catalog-final.json`에 보존했다. `git diff --check` 통과.
`python -m scripts ppo-train prepare --seed 0 --updates 4
--output outputs/ppo_sac_training_ready_final` 실행 결과PREPARED_NOT_RUN,
train27장면/28조건·validation19장면·독립test0·실제tick/학습업데이트0을 재확인했다.
`python -m scripts.web.update_sac_dashboard`로 상태JSON 갱신했고 준비 보고서의 분모와
학습/주행 미실행 표시를 확인했다. HTTP/브라우저·서버 재시작은 하지 않았다.

다음 사용자 실행은 위9회 FOLLOW 전후방 제약 비교 명령이다. 기존 기본값·대상 유실
계약은 유지한다. Goal은 계속 진행 중이며 실제 비교 주행·수집 속도 확인·본 학습·독립 평가와
Rule-Based 비교가 남았다. 이번 커밋·푸시0, 기준HEAD와 기존 미커밋 변경 보존.


## 2026-12-05 14:40 KST — 모델 데이터 노출 조사와 비교 범위

이전 Goal 턴은 구현·회귀 완료에 따른 진행이었다. 후속 시작 시 `ps -eo pid,args`로
`scripts ppo-sac run`, `scripts ppo-train`, 역할별 실행기를 확인했으며 관련 실행 중 프로세스는
없었다(검색 명령 자신 제외). 사용자 비교 실행을 대신 시작하지 않고 저장 자료를 조사했다.
노션 첫 화면/04/03을 읽고 실제 모델 metadata·manifest·과거 평가와 대조했다.
기준은 `refactor/yuntae_261203`/HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋.

로컬 산출물 `outputs/ppo_sac_goal_preflight/data-exposure-audit.json`은 Python 표준 라이브러리
`json`, `hashlib`, `pathlib`로 입력10파일의SHA256, scene/raw/group 집합 교집합을 계산한 결과다.
물리step/학습업데이트0. 원본 manifest·모델·실행 코드·설정은 수정하지 않았다.

| 확인 범위 | 근거와 결과 | 해석의 한계 |
| --- | --- | --- |
| 현재 manifest 분할 | train64행=28scene/start·27장면, validation48행=21scene/start·19장면. scene/raw/group 값 교집합0 | 행은 행동별 중복을 포함. 실제 평가 선택 조건 수와 구분 |
| 원본 PPO 기록 학습 풀 | checkpoint metadata의run.data124조건·123장면. 현재validation과scene/raw/group교집합0, 현재train과4장면 중복 | 등록 풀이지 모든 조건이 실제 업데이트에 기여했다는 증거가 아님. 이전 복원 모델의 전체 노출은 미확인 |
| 원본 PPO 평가 패널 | original17과현재validation의중복2장면:738b41cf13a785f8/a7ca30004525fc17. supplemental10/heldout12와중복0 | 2장면은 이미 개발 평가에 사용. 전달된heldout12의결과도 공개·확인된자료여서 신규봉인test로재분류하지 않음 |
| 현재/부모 SAC 학습 manifest | integration_candidate1000 및 mapped1000_resumed의plan에기록된manifest해시와실제파일일치. 각train27장면과현재validation교집합0 | 더이전SAC초기화·replay·모델선택노출전체증명은아님 |
| 더 이전 SAC 관측 로그 | control10000/report.json의episode70개·51장면과현재validation교집합0 | 실제episode부분목록만검사. 상속replay/초기화전체는미확인 |
| 녹화 그룹 | 현재manifest의group_status=scenario_fallback_overlap_unverified,112행모두group_id=scene_id | 기존 'group교집합0'은문자열분리만뜻함. 서로다른장면의녹화단위독립성은미입증 |

PPO 원본 프로젝트 `/home/autonav/projects/2026-AD-Capstone-ppo-v3`는 이 환경에 없었다.
더 이전 SAC manifest 해시 `1f254359864bff2bc610497f5c78430b91433bb88302c1931daec9056c48257f`의
전체 계보 연결도 남았다. `data/womd/scenario_proto/validation/`에 파일150개는 있으나
존재만 확인했으며 독립성·길이·행동별적합성 검증이나 새test선정은 하지 않았다.
현재 개발validation은 WOMD 공식training shard에서 나눈 장면과 공식validation shard 장면을
함께 포함하므로 폴더 이름이나split 문자열만으로공식독립test라고 설명하지 않는다.

### 공정 비교 설계 제안 — 최종 비교군 확인 전, 실행 미구현 범위 포함

`scripts/evaluation/evaluate_sac_policy_comparison.py`의 `rule-reference`는 raw_u=0인
현재command reference+fan7이다. 초기과제를지정하고 `evaluation_supplier`가 STOP우선/
기존과제또는FOLLOW/KEEP를유지하므로, 자발적5행동 Rule-Based 정책의존재를뜻하지않는다.
옛ITS/Frenet실행기는개발종료상태를유지한다. 사용자가뜻한기존Rule-Based의코드/명령확인은대기중이다.

비교를 다음 두 질문으로 분리하는 안을 준비했다. 기본규약채택이나최종비교군확정이 아니다.

1. PPO 추가학습효과: 원본PPO+고정SAC와추가학습PPO+같은SAC를비교한다.
   원본과새모델에같은생성기옵션·안전검사·PD·주변차모델·장면/start·seed·완료기준을적용한다.
   원본에는기존제약,새모델에는보완제약을적용한차이를PPO학습효과로보고하지않는다.
2. Rule-Based대비효과: 사용자확인된Rule구현의행동선택/경로생성범위를먼저명시한다.
   같은행동을강제한raw_u=0경로비교는SAC경로의기여를검사할수있지만PPO판단우월성의근거는아니다.
   전체시스템비교와선택기만바꾼비교를구분하며새로운Rule정책을임의로기존기준선으로이름붙이지않는다.

지표는 rawscene/start별짝비교로목표도달·실제충돌·실제이탈·TASK_LOST·RECORD_END를먼저보고,
비상/검사거절tick비율·목표진행량·주행시간을함께낸다. 충돌예측거절과실제충돌을분리한다.
MERGE/AVOID/STOP은선택가능기회·자발적선택·시도·완료를구분하고,강제행동횟수를PPO선택으로세지않는다.
동일raw의시작점/반복/seed는독립장면수로증가시키지않는다. 작은표본에서는장면별차이와분모를함께보고,
검증된그룹이없다면녹화그룹단위통계적독립성/유의성을주장하지않는다. 개선된장면만선별해최종평가하지않는다.
공통지표·비교실행기/독립split봉인·원본모델노출추적은후속구현/확인대상이며현재완료로분류하지않는다.

이번에는분석/기록만갱신했다. 기존911Python/53웹검사는직전턴결과이며재실행하지않았다.
다음사용자실행은앞서준비한9회FOLLOW비교이고,그동안원본모델노출목록과Rule기준선을확정한다.

## 2026-12-05 14:50 KST — 저장된 통합 결과 짝비교 구현

이전 Goal 턴은 모델 데이터 노출 조사로 진행했다. 이번 시작에도 실행 중인 PPO/SAC 평가·학습
프로세스가 없음을 확인하고, 다음 실제 결과 분석에 필요한 공용 비교 기능을 구현했다.
브랜치 `refactor/yuntae_261203`, HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋이다.
기존 변경 보존, 커밋·푸시0, 새 시뮬레이션/학습/서버 실행0.

`src/autonav/evaluation/paired_reports.py`가 저장된 report/ticks/decisions를 검증한다.
정식 CLI는 `scripts/diagnostics/compare_ppo_sac_reports.py`, 메뉴는 `ppo-compare`다.
PPO 축에서는 고정 SAC·환경/selector·migration 해시·경로 제약 옵션·seed·실행 소스·패키지·플랫폼을
비교하고, generator 축에서는 PPO도 고정한다. 모델/config 경로가 달라도 저장된 역할별 내용
해시로 비교하며, 식별이 안 되거나 다른 설정은 제한 사유로 남긴다. 과거 해시를 수정하지 않는다.
여기서 source_sha256 일치는 실행 준비 시 기록된 소스 기준이며 실행 중 모든 소스가 불변이었다는
별도 증명이 아니다. 독립 test·우월성·통계적 유의성을 자동 승인하지 않는다.

틱 순서/분모·실제 종료 사유·경로 출처/검사 거절·마스크/실제 PPO 선택 수를 로그와 대조한다.
손상된 로그, 중복 raw/start/supplier, 보고되지 않은 episode, 읽는 중 파일 변경은 거부한다.
원본이 완료되지 않았거나 계획된 장면 누락·조건/코드 차이가 있으면 `DESCRIPTIVE_ONLY`로
짝비교와 누락 목록을 함께 남긴다. 조건이 모두 맞으면 `MATCHED_DEVELOPMENT_COMPARISON`이다.
현재 비교축이 실제로 같은 모델/옵션이면 `changed_axis=false`이며 개선 실험으로 표시하지 않는다.

raw/start/supplier별 목표 도달·실제 충돌·실제 도로이탈·corridor 위반·종료 사유·틱 수·비상/거절
틱 비율과 오른쪽-왼쪽 차이를 제공한다. 강제 supplier별 집계와 실제 PPO 선택/강제 선택/허용 기회를
분리한다. 원본 장면 수는 raw hash로 집계하며 반복을 독립 표본으로 늘리지 않는다. 행동 완료는
보고서의 횟수이고 시도 분모가 없으므로 완료율로 바꾸지 않는다. 정책에 따라 방문 상태가 달라져
허용 기회도 변할 수 있다. 공통 진행량·지연/승차감 자료는 현 보고서에 없어 이번 비교에서 제공하지
않으며, Rule-Based 전체 시스템 실행기와 최종 독립 평가 준비는 여전히 남아 있다.

실제 저장 로그 검증 명령(새 주행이 아닌 같은 결과의 자기 비교):

```bash
python -m scripts ppo-compare \
  --left outputs/ppo_sac_behavior_diagnostic_run \
  --right outputs/ppo_sac_behavior_diagnostic_run \
  --output outputs/ppo_sac_comparison_selfcheck_final
```

결과는 MATCHED_DEVELOPMENT_COMPARISON,9쌍/원본4장면, 모든 수치 차이0,
changed_axis=false. PPO만의4회는 ROUTE_GOAL3/TASK_LOST1이며 강제5회와 별도 집계된다.
이는 분석기 검증이지 새 주행 개선 결과가 아니다. report.json에 입력 로그와 분석 소스 해시를 기록했다.
초기 selfcheck 산출물도 보존했고 위 final이 마지막 분석 코드 기준이다.

검증: `pytest tests/training/test_paired_reports.py tests/training/test_ppo_sac_dashboard.py
tests/scripts/test_canonical_entrypoints.py tests/scripts/test_project_catalog.py tests/test_architecture.py
-q -p no:cacheprovider` 42통과(3.04초), `node --test tests/web/*.cjs` 54통과.
누락 장면·예산 종료·모델/코드/seed 차이·강제 선택·충돌 예측과 실제 충돌·종료 사유 변조를 검사했다.
근거는 `outputs/ppo_sac_goal_preflight/{paired-report-tests.xml,paired-report-web-tests.log}`.
이전 전체911 회귀를 이번에 재실행한 것은 아니다. `git diff --check` 통과.

웹은 `ppo_comparisons`로 새 보고서를 자동 발견하고 9쌍/4장면·비교 제한·동일 대상/개선 실험 아님·
독립 test 아님을 표시한다. `scripts/web/update_sac_dashboard.py`, `web/sac_dashboard/app.js`와
검사를 함께 갱신했다. `python -m scripts.web.update_sac_dashboard`를 실행해 상태JSON을 갱신했다.
서버 재시작/HTTP 화면 확인은 미실행이며 기존 서버에는 사용자 웹 터미널 재시작이 필요하다.
CLI 목록/역할 안내와 `experiments/inventory.json`도 갱신했다. 실제 사용자9회 결과가 들어오면
기존 실행과 기술적으로 비교하되 과거/현재 소스 차이를 숨기지 않는다. PPO 학습 효과의 통제 비교에는
원본 PPO도 새 모델과 동일 실행 소스·환경에서 평가한 결과가 필요하다.

## 2026-12-05 14:55 KST — 대상 유실 규약과 재선택 경계 확인

이전 Goal 턴은 저장 결과 비교 기능 구현·검증이었다. 이번에는 대상 유실을 단순 임계값 조정으로
넘기지 않도록 원본 raw/저장 로그와 현재 계약·경계 구현을 대조했다. 기준 HEAD/브랜치는 위와 같고
실행 코드·규약·모델 변경0, 커밋·푸시0이다.

`configs/contracts/driving.json`의 `target_grace_ticks=2`, `behavior_interval_ticks=5`와
현재 환경 설정의 `command_interval_ticks=5`를 확인했다. 이 JSON이 실행기에 자동 주입된다는
뜻은 아니다. 실제 `_refresh_target()`도 관측 경과2틱까지만 추정하며 `_advance()`는 유효 대상이
없으면 TASK_LOST로 종료한다. 5행동 `_boundary()`와 `submit_behavior()` 양쪽에서 5틱 간격을
검사한다. 종료를 막는 것만으로 즉시 PPO 재선택이 가능해지지 않는다.

| 두 a7ca 실행의 tick | 원본 frame | 대상id2 관측 | 현재 동작 |
| --- | --- | --- | --- |
| 60 | 70 | 유효 | 마지막 실제 PPO 선택 FOLLOW |
| 61 | 71 | 유효 | FOLLOW 계속 |
| 62 | 72 | 무효 | 유예1틱 |
| 63 | 73 | 무효 | 유예2틱 |
| 64 | 74 | 무효 | TASK_LOST 종료, 다음 정규 선택tick65에 도달하지 않음 |

원본frame75에서 다시 나타나는 것은 오프라인 진단용 미래 정보다. tick64의 정책에 그 사실을
알려주거나 그 장면만 종료를 예외 처리할 수 없다. MERGE 지정 실행도 합류 완료 후 FOLLOW에서
같은 방식으로 종료했다. 이를 MERGE 미학습이나 PPO 호출 누락으로 분류하지 않는다.

검토한 대안은 FOLLOW 유실 시 새 행동 선택을 요청하는 방식이다. 이는 (1) 현재 TASK_LOST 종료,
(2)5틱 선택 경계, (3)수락된 대상 명령의 취소/재수락, (4)관측이 끊긴 차량의 안전 검사 의미를
함께 바꾸므로 단순 연결 수정이 아니다. 사라진 대상을 검사에서 제외한 채 KEEP으로 바꾸면 검사
통과가 쉬워질 수 있어 그것만으로 안전성 개선이라 할 수 없다. 또한 terminal 보상/GAE bootstrap과
episode 분모가 달라진다. 구체적인 관측 불확실성 처리와 비교 규약을 정하기 전에는 구현·승인 요청을
서두르지 않는다. 이 대안은 미채택이며 기존 규약을 유지한다. 새 사용자 결정으로 기록하지 않는다.

실제로 실행한 검증:
`pytest tests/environment/test_womd_control.py::test_follow_target_grace_never_rebinds -q
-p no:cacheprovider --junitxml=outputs/ppo_sac_goal_preflight/target-loss-contract-test.xml`
→1통과(5.51초). 합성 환경에서2틱 추정/3번째 종료와 대상ID불변을 확인한 검사이며 native 성능
주행이 아니다. 별도 Python JSON/protobuf 읽기에서 두 저장 실행의tick/frame/대상valid/마지막PPO
선택을 대조했다. `outputs/ppo_sac_goal_preflight/target-loss-contract-audit.json`에 원본/코드/규약
해시와 타임라인을 보존했다. 이 읽기 분석의 native 물리step·학습업데이트는0이다.

14:40/14:50 이후 이번 확인에서도 PPO/SAC 실제 평가·학습 프로세스는 없고,
`outputs/ppo_sac_follow_bounds_run`, `ppo_sac_training_probe`, `ppo_sac_training_run`의 report는
없다. 사용자 직접 실행 원칙에 따라 대신 시작하지 않는다. 기존 Rule-Based 코드/명령 확인도
아직 답변이 없으며, 원본 PPO의 이전 모델까지 포함하는 전체 장면 목록은 추가로 경로를 요청했다.
다음 실제 진행에는 사용자9회 실행 결과와 비교 기준선 식별이 필요하다. 독립성 증명을 위해서는
모델 계보의 데이터 노출 목록도 필요하며 현재 개발 자료를 독립test로 바꾸지 않는다.

14:56 KST Goal 상태를 `blocked`로 전환했다. 연속 세 번 이상 같은 사용자 실행/기준선 입력
대기 조건이 확인됐고, 독립적으로 준비한 진단·학습 연결·저장 결과 비교 이후 실제 효과 판정과
학습 예산 결정은 외부 실행 결과 없이는 진행할 수 없다. 전체 목표는 유지하며 완료로 표시하지
않는다. 새 결과/필수 입력을 받으면 해당 근거를 확인하고 재개한다. 노션 첫 화면/03/04에 분석과
대기 상태를 갱신한다. 중간 커밋·푸시는 계속 하지 않는다.

## 2026-12-05 16:54 KST — 사용자 승인으로 9회 비교 실행 재개

사용자가 작업 계속 진행을 요청했고, 실행 주체만 확인하는 질문에
**“9회 평가 직접 실행 허용”**으로 답했다. 따라서 이 명령에 한해 에이전트가 직접 시작했다.
이는 이후 학습·서버 실행이나 기본 규약 변경의 포괄 승인이 아니다. 기존 14:56 대기 상태는
승인 이전 이력으로 보존한다.

```bash
/home/autonav/miniconda3/envs/its-merge/bin/python -m scripts ppo-sac run \
  --diagnostic-plan configs/evaluation/behavior_comparison.json \
  --current-lane-bounds-trial \
  --output outputs/ppo_sac_follow_bounds_run
```

시작16:54:45.442097 KST, PID592913, exec세션37902. 첫 확인15tick/11e6-keep,
후속74tick으로 증가했다. 상태RUNNING, 고유4조건/4raw장면·예정9회,seed0/CPU,
current_lane_bounds_trial=true. 모델은 고정이고 학습업데이트0, 독립test=false.
실행 중 소스·설정·모델은 수정하지 않으며 새 기본 규약을 채택하지 않는다.
결과 report/ticks/decisions와 입력·모델·소스 해시는 같은 출력 폴더에 기록된다.

`python -m scripts.web.update_sac_dashboard` 실행 후16:55:47 상태JSON의 해당 실행
RUNNING/process_alive=true를 실제 report와 대조했다. 서버 재시작/HTTP 화면 검사는 하지 않았다.
종료 후 기존9회 결과와 비상·검사 거절·실제 사건·종료/행동 완료를 비교하고, 과거/현재 코드 차이를
별도로 보고한다. 현재 중간 진행을 성능 개선/학습 준비 완료로 해석하지 않는다.

### 17:18 KST — 9회 종료·실제 결과 검증

17:18:34.266250 KST 정상 종료(exit0), 소요1,428.824초(약23분49초),1,040tick.
원본4장면/9회 개발 비교이며 목표 도달7/TASK_LOST2는 기존과 같다. 실제 충돌·도로이탈·
FOLLOW_OVERTAKING 등을 포함한 event_flags 합계는 빈 집합이다. 학습업데이트0.

| 사례 | 기존→이번 tick | 기존→이번 비상tick | 기존→이번 검사거절 | 종료/완료 |
| --- | --- | --- | --- | --- |
| 11e6 KEEP | 93→93 | 0→0 | 1→1 | 목표 도달 |
| 11e6 FOLLOW 지정 | 102→93 | 5→0 | 5→1 | 목표 도달 |
| 11e6 PPO | 102→93 | 5→0 | 5→1 | 목표 도달 |
| a7ca MERGE 지정/PPO | 각각64→64 | 0→0 | 0→0 | 둘 다TASK_LOST; 지정MERGE완료1 |
| 738b AVOID 지정/PPO | 130→130/129→129 | 0→0 | 0→0 | 둘 다목표 도달; 지정AVOID완료1 |
| 82b9 STOP 지정/PPO | 각각187→187 | 0→0 | 2→2 | 둘 다목표 도달·STOP완료1 |

합계 비상10→0, 검사거절15→7, 총tick1,058→1,040. 반복9회를 독립9장면으로 세지 않는다.
첫 FOLLOW/PPO의19~23tick 비상 구간은 이번에 모두NEW/OK다. 남은 거절은 첫 장면의
KEEP/FOLLOW/PPO 각각tick46 KEEP 실행에서REUSED1, STOP두 실행에서각각REUSED2다.
이번 FOLLOW 지정과 PPO 실행의93tick 자차 전후 상태·실제 제어는 정확히 같다.
KEEP과의 상태/제어는 같지 않으며 같은tick/종료를 전 상태 동일성으로 확대하지 않는다.

완료 report의inputs_unchanged=true, 현재 실행소스162개와준비시해시일치, raw4개해시일치,
틱로그1,040행과report분모일치를 확인했다. 원본 가중치·규약·기본설정 변경0.
근거는 로컬 `outputs/ppo_sac_follow_bounds_run/{report.json,completion-audit.json,ticks.jsonl,decisions.jsonl}`.
`python -m scripts ppo-compare --left outputs/ppo_sac_behavior_diagnostic_run
--right outputs/ppo_sac_follow_bounds_run --axis generator
--output outputs/ppo_sac_follow_bounds_comparison`로 로그 정합성과짝비교를 수행했다.
과거/현재 소스·일부 설정기록 차이를 별도 제한으로 표시하며 PPO/SAC 재학습 성과나
Rule-Based보다 우월한 결과로 해석하지 않는다. 이것은 명시한4개 개발 장면의 실행 비교다.

웹 상태JSON을 완료 상태로 갱신한다. 비교 경로와 실제 report를 보존하며 HTTP/서버재시작은
하지 않는다. 다음은 같은 옵션의32결정 수집으로 native 처리 속도·실패 분포 확인이다.
기존 승인은9회평가에 한정되므로 `ppo-train collect --decisions 32 --current-lane-bounds-trial
--output outputs/ppo_sac_training_probe`의 에이전트 직접 실행을 별도로 요청했다.
수집은학습업데이트0이며 기본옵션채택·대상유실규약변경·본학습승인은별도다.

## 2026-12-05 17:57 KST — native 수집 완료·PPO 학습 및 후속 평가 연결

사용자가 “시간이 급하니까 계속 작업 진행해. 단 토큰을 최대한 아끼면서”라고 지시했다.
이를 준비된 다음 실행을 계속 위임한 것으로 적용하고 반복 승인 대기 없이32결정 수집과
기존 목표/계약 범위의 학습을 이어 시작했다. 기본 규약 변경이나 새 옵션 기본 채택으로 해석하지 않는다.

수집:17:51:49 시작, PID604558/세션16058, `outputs/ppo_sac_training_probe`.
COLLECTION_BUDGET_COMPLETE/exit0,32결정·160tick·196.521초, 업데이트0.
inputs_unchanged/sources_unchanged/sac_parameters_unchanged 모두true.
실제32결정은 첫 c6a3b61571635ed5 장면에서 수집됐고 episode는 아직 끝나지 않았다.
따라서 여러 장면의 실패 분포나 주행 성공을 검증했다고 하지 않는다. 이 속도의 단순 외삽은
2048결정×4회 약14시간이며 장면·행동별 실행 길이와 업데이트 비용에 따라 달라진다.

학습은17:56:56.153741 KST 시작, PID605892, 상위 세션38482.
`python -m scripts ppo-train train --seed 0 --updates 4 --current-lane-bounds-trial
--output outputs/ppo_sac_training_run`. 기존2048결정/rollout,10epoch,64minibatch 등
계약 유지, SAC고정, 원본PPO 가중치에서 시작하는 새 optimizer 학습이다.
train27장면/28조건 풀을 사용하고 독립test는 미준비다. 첫11tick/2결정 RUNNING 확인.

로컬 실행 산출물 `outputs/ppo_sac_training_pipeline/run.sh`에 다음 순서를 실제 연결했다.
`set -euo pipefail`이므로 앞 단계가 실패하면 뒤를 실행하지 않는다.

1. 위4회 PPO 업데이트를 수행하고 각 회 checkpoint를 저장한다.
2. 마지막 `checkpoints/update-000004/evaluation.json`으로 같은9회 행동 진단을
   `outputs/ppo_sac_trained_behavior_run`에 실행한다. 같은 경로 비교 옵션을 유지한다.
3. `outputs/ppo_sac_follow_bounds_run`을 원본모델 기준선으로 삼아 `ppo-compare --axis ppo`를
   `outputs/ppo_sac_learning_comparison`에 저장한다. 학습 전후 모델만의 비교이며 Rule 전체 비교가 아니다.
4. 웹 상태JSON을 갱신한다. 서버를 새로 시작하지 않는다.

각 로그는 pipeline 폴더의 training.log/evaluation.log/comparison.log/dashboard.log에 남는다.
이미 실행 중이므로 같은 출력으로 다시 시작하지 않는다. 현재 optimizer 업데이트/최종 평가/개선
입증은 아직 완료되지 않았다. 실행 중 학습·평가 소스/설정/모델을 수정하지 않는다.

수집 중 웹의 개별 PPO 카드는process_alive=true였지만 전체 작업 수는0으로 표시되는 누락을
발견했다. 수집 종료 후 `scripts/web/update_sac_dashboard.py`의 프로세스 이름 목록에
train_ppo_sac의collect/train을 추가했다. 학습 구현/보상/모델은 변경하지 않았다.
관련 dashboard검사4통과(0.03초). 웹 재시작/HTTP 확인은 미실행이다.
후속 확인에서 공용 entrypoint 목록에도 새 학습 파일이 없어 전체 작업 수가 여전히0이었다.
학습 소스를 건드리지 않고 웹의 process 조회가 현재 CLI 메뉴의 정식 경로도 인식하게 수정했다.
관련 dashboard/CLI검사7통과(0.84초),17:59:55 웹상태의실행작업1/PID605892 확인.
이후32결정/162tick RUNNING과 학습의기록소스전체SHA불변을재확인했다.
사용자의 토큰 절약 요청에 따라 장시간 학습을 매틱 대화로 감시하지 않고 실제 자동 실행 사슬과
보고서/PID로 재개 가능한 상태를 남긴다. 커밋·푸시0, 기준HEAD759a421b/미커밋 상태 유지.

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

## 2026-12-06 13:04 KST — 재부팅 후 실제 종료 상태 확인

변경과 이유: 실행 재시작 없이 E: 원본 보고서·로그·프로세스를 점검했다. outputs는 root:000 보호 마운트 지점이고 현재 bind mount가 없다. 자료는 로컬 `/mnt/e/2026-AD-Capstone-storage/outputs/`에서 확인했다. 삭제로 판단하지 않는다.

코드 기준: `refactor/yuntae_261203`, HEAD `759a421b4cb02ccf593f548038dd93c1811e7991`, 미커밋 변경 유지. 구현·설정 변경 및 커밋·푸시 없음.

검증: `ppo_sac_training_run/report.json`은 FAILED. 실행 2026-12-05 17:56:56~19:50:24 KST, 6,808.459초(1시간53분28초), 700결정/5,502기록틱, PPO 업데이트0/4, SAC 업데이트0, latest_checkpoint=null, 체크포인트 없음. decisions.jsonl 700행/ticks.jsonl 5,502행과 일치. 미완료 rollout 700결정 폐기. inputs/sources/SAC 불변=true. 종료 episode37회(독립 장면 수 아님): RECORD_END24/ROUTE_GOAL9/TASK_LOST3/COLLISION1. 학습 개선 근거가 아니다.

오류: training.log에 `ValueError: DATA_CORRUPTION: discard this unfinished rollout`, `src/autonav/training/ppo/rollout.py:55`. 마지막 기록은 scene `104202f4f2590dff`, start_frame42, episode_index37, tick107 KEEP/OK. 해당 검사는 sample_valid 또는 보상 유한성 실패를 함께 처리하므로 원본 파일 손상으로 단정하지 않는다. 실패 틱은 검사 뒤 observer에 도달하지 않아 로그에 없으며 세부 원인은 재현 필요. 보고서에는 정상 예외 처리로 FAILED가 기록되어 있다. 컴퓨터 종료 시각은 확인하지 않았다.

후속 상태: 현재 학습·평가 프로세스 없음. `ppo_sac_trained_behavior_run/report.json`, `ppo_sac_learning_comparison/report.json` 및 후속 단계 로그 없음. 파이프라인은 학습 오류에서 중단됐다. 기존9회 FOLLOW 비교 결과는 보존되어 있으며 새 학습 결과와 구분한다.

다음 작업: `bash scripts/activate_sac_storage_on_e.sh --activate`로 기존 E: 연결 복원(이번에는 미실행), 실패 장면의 상태/보상 유효성 오류를 재현·수정·검증한 후 원본 PPO에서 새 실행을 준비한다. 정확한 중간 재개 미지원이고 신규 학습 체크포인트 없음. 기존 실패 산출물은 보존한다. Rule-Based 전체 비교 및 독립 test도 미완료.

## 2026-12-06 13:14 KST — PPO 수집 실패 원인 재현·수정 검증

- 변경과 이유: scene 104202f4f2590dff/start_frame42/episode_index37/seed37을 기록된 행동으로 재현했다. 기존 107tick 보상 오차0, tick108/source frame150에서 동일 DATA_CORRUPTION. reactive rear 77은 sim_valid=true인데 원본 log_valid=false가 되며 _advance의 source geometry 복원이 length/width를0으로 덮어썼다(직전4.7598609924m/2.1040461063m). 원본 protobuf 손상이나 PPO 선택 오류로 판정하지 않는다.
- 구현: src/autonav/environment/womd_control/environment.py에서 dynamics가 valid로 유지하는 객체의 log가 invalid일 때만 직전 sim length/width/height/z를 유지한다. 현재 valid log의 값과 신규 객체의 geometry는 계속 원본을 사용한다. 경로 끝 invalidation, 진짜 손상 데이터 중단, PPO/SAC/PD·보상·안전 기준은 유지한다. src/autonav/training/ppo/rollout.py 오류에 scene/tick/frame/validity/terminal을 추가하여 실패 전이 위치를 남긴다. 웹은 FAILED 오류·폐기 결정·체크포인트 유무를 표시한다.
- 코드 기준: refactor/yuntae_261203, HEAD 759a421b4cb02ccf593f548038dd93c1811e7991와 별도 미커밋 수정. 기존 변경 보존, 커밋·푸시0. 추가 검사에서 이전 웹 프로세스 검색의 scripts.__main__ import가 구조 규칙을 위반함을 발견했고, src/autonav/paths.py의 기존 entrypoint_paths에 PPO trainer 정식 위치를 등록하여 CLI 역참조를 제거했다.
- 실제 검증: 수정 후 동일 장면 156tick RECORD_END, 기존107tick 보상오차0, frame150 이후 rear77의 크기 유지. prefix는 기록 행동 재생, 이후 KEEP 진단이며 PPO 새 학습/성능 평가가 아니다. 원본 train27장면/147,977 valid object frames geometry 검사에서 부적합0·raw hash 일치. 모델/원본 데이터는 수정하지 않았다.
- 검사 명령: JAX_PLATFORMS=cpu JAX_ENABLE_X64=true PYTHONDONTWRITEBYTECODE=1 python -m pytest -q tests/environment/test_womd_control.py tests/five_behavior/test_reactive_rear.py tests/five_behavior/test_mapped_rear.py tests/training/test_ppo_training.py tests/training/test_ppo_sac_dashboard.py tests/test_architecture.py -k 'not native_preparation_records_overrides and not synthetic_runner_collection_or_update' -p no:cacheprovider →64passed/3deselected/5warnings(33.38s). node --test tests/web/test_ppo_sac_dashboard.cjs →6passed. 최초 검사63passed/4failed 중3개는 outputs PermissionError,1개는 위 구조 위반으로 수정. 저장소 의존3검사는 연결 후 재실행 필요. git diff --check exit0, 마운트 미복원으로 outputs tracked files 접근 경고는 남음.
- 근거(로컬 E:): /mnt/e/2026-AD-Capstone-storage/outputs/ppo_sac_training_failure_diagnosis/{reproduction.json,invalid-actors.json,trajectory.npz,source-before.json,post-fix-replay.json,raw-geometry-audit.json}; 수정 전 관련 소스도 보존했다. 진단 중 실행 소스는 고정했고, paths.py의 프로세스 경로 수정은 실제 재생 종료 후 수행했다.
- 실행 장벽: bash scripts/activate_sac_storage_on_e.sh --activate를 시도했으나 sudo 비밀번호/터미널 요구로 실패했다. 권한 변경·우회·마운트 복원·웹 서버 재시작·새 학습은 하지 않았다. 사용자에게 터미널 복원을 요청한 상태다. 웹 코드/실제 report 직접 대조는 완료, 전체 dashboard snapshot 갱신은 연결 후 필요.
- 준비한 후속: outputs/ppo_sac_training_recovery_pipeline/run.sh (현재 실제 위치 E: 동일 하위 경로), bash -n 통과. 저장소 확인→대기 중3검사→원본 PPO에서 seed0/4업데이트/2048결정/SAC고정·기존 bounds 비교옵션 학습→수정 코드로 원본 PPO9회 평가→학습 PPO9회 평가→짝비교. 새 outputs/ppo_sac_training_recovery_run, ppo_sac_recovery_baseline_run, ppo_sac_recovery_trained_run, ppo_sac_recovery_comparison 사용. 기존 실패 산출물 불변. 종료/실패 시 웹 snapshot 갱신을 시도한다. 아직 미실행이며 독립test/Rule-Based 우월성 미입증.

## 2026-12-06 13:20 KST — 저장소 복원·재학습 시작

사용자가 `bash scripts/activate_sac_storage_on_e.sh --activate`로 outputs/data/womd의 E: 연결을 복원했고 findmnt로 확인했다. 남은 검사3개 모두통과(21.93초,1warning), git diff --check 통과. 기존64개와 합쳐 관련Python67개·웹6개 통과이며 전체회귀 재실행은 아니다.

`bash outputs/ppo_sac_training_recovery_pipeline/run.sh` 실제 실행, 세션32591, 학습PID7468, 시작13:20:11.492752 KST. `outputs/ppo_sac_training_recovery_run/report.json` RUNNING, 초기1결정/6tick/업데이트0 확인, source hash 전체불변. seed0/CPU,train28조건27장면,SAC고정,2048결정×4회 업데이트,기존 전후방 제약 비교옵션true. 정확한 중간재개가 아니라 원본 PPO에서 새 실행이며 이전 실패 결과를 보존한다. 실행 중 학습 소스·설정·모델 변경없음. HEAD759a421b4cb02ccf593f548038dd93c1811e7991/브랜치refactor/yuntae_261203,미커밋.

후속 자동 단계는 수정된 동일 코드에서 원본PPO9회(`ppo_sac_recovery_baseline_run`)→학습PPO9회(`ppo_sac_recovery_trained_run`)→짝비교(`ppo_sac_recovery_comparison`)이며 현재는 미실행이다. 단계실패 시 중단,종료 시웹snapshot 갱신. 웹snapshot을 재생성하고 실제 학습 작업 발견을 확인한다(웹서버 재시작 아님). 성능 개선/Rule-Based 우월성/독립test 미입증. 확인 명령: `watch -n 5 'grep -E "status|decisions|physical_ticks|training_updates|elapsed_s" outputs/ppo_sac_training_recovery_run/report.json'`. 로그는 recovery_pipeline/{preflight,training,baseline,evaluation,comparison,dashboard}.log.

## 2026-12-06 19:19 KST — 재학습 프로세스 소멸 확인

`outputs/ppo_sac_training_recovery_run/report.json` 마지막 갱신16:43:00 KST, elapsed12,168.705초(약3시간23분),1,282결정/10,530기록틱/PPO업데이트0/4/latest_checkpoint=null. PID7468 및 recovery pipeline 프로세스 없음. report는 RUNNING 그대로여서 정상완료가 아니라 INTERRUPTED_NO_PROCESS로 판정한다. 첫 업데이트2048결정 이전이고 새 체크포인트가 없어 정확한 중간재개 불가. 후속 원본/학습9회평가·짝비교 report 없음.

training.log에 traceback/정상완료 기록 없고 커널로그 OOM/kill/segfault 검색 결과도 없음. WSL 부팅시각12:59:44로 이번 학습 시작 후 WSL 재부팅 근거는 없다. 종료 원인과 정확한 종료 시각은 미확인;16:43은 마지막 기록 시각이다. 이전 DATA_CORRUPTION 재발로 단정하지 않는다.

원본 report/log는 변경하지 않고 웹snapshot을 재생성해 프로세스 없음 상태를 반영한다. 코드·모델 변경/재실행/커밋·푸시 없음. 브랜치refactor/yuntae_261203, 기준HEAD759a421b4cb02ccf593f548038dd93c1811e7991(미커밋 구현). 다음은 프로세스 종료 경로와 장시간 실행 유지 방법 확인 후 새 실행 준비이며, 이번 확인에서는 재학습을 시작하지 않았다. 학습완료·성능개선·Rule-Based 우월성 미입증.

## 2026-12-06 20:00 KST — 세션 종료 증거와 독립 서비스 재학습

종료 조사: Codex 로컬 logs_2.sqlite에서16:43:02 해당 thread의 operation=shutdown/‘Shutting down Codex instance’를 확인했다. 확장 로그에는16:42:02 inactive_thread_unsubscribed가 있다. 학습 마지막 기록16:43:00과 맞물린다. 대화 실행 세션과 함께 관리되던 프로세스가 정리된 것으로 판단하되, 자식 종료코드/정확한 signal은 남아 있지 않아 미확인이다. OOM/학습 traceback 근거는 없으며 이전 DATA_CORRUPTION 재발로 단정하지 않는다. 관련 발췌는 로컬 outputs/ppo_sac_service_pipeline/termination-evidence.json에 보존.

실행 변경: `autonav-ppo-sac.service` systemd 사용자 transient 서비스로 분리했다. 부모PID340(systemd),서비스bash PID96895,별도 app.slice cgroup으로 Codex 실행 세션 자식이 아님을 확인했다. RuntimeMaxSec=infinity,Restart=no,RemainAfterExit=yes,KillSignal=SIGINT,TimeoutStopSec=60. 성공/실패용 소규모 서비스에서 종료0/7과failed 판정을 확인하고 검사 unit은 정리했다. 실제 서비스는 실행 중이다. 컴퓨터/WSL 종료 후 자동 재개·재부팅 자동시작을 설정한 것은 아니다.

사전검사3passed/4deselected/1warning(23.89s). 20:00:00.004640 KST 학습 PID97395 시작, 초기RUNNING/1결정/6tick/업데이트0,소스hash전체불변. 기존 source/config/model 수정 없이 원본PPO에서 새 실행(seed0/CPU,train28조건27장면,SAC고정,2048결정×4업데이트,bounds 비교옵션true). HEAD759a421b4cb02ccf593f548038dd93c1811e7991/브랜치refactor/yuntae_261203,기존미커밋보존,커밋·푸시0. 이전1282결정은 정확한 중간재개 자료가 아니며 새checkpoint없음.

새실행 `outputs/ppo_sac_service_training_run`; 후속 동일코드 원본9회→학습9회→짝비교는 `ppo_sac_service_baseline_run`, `ppo_sac_service_trained_run`, `ppo_sac_service_comparison`에 자동 연결했다. 모두 현재 미실행. 기존실패·중단자료보존. 실행 스크립트/서비스정의/단계별log/status.json은 `outputs/ppo_sac_service_pipeline/`. status.json에 단계·시작/갱신시각·exit_code 기록,서비스관리자에도 종료결과 남김. SIGKILL 등으로 shell 기록이 불가능하면 systemctl 결과와 report 프로세스 유무를 함께 확인한다.

확인: `systemctl --user status autonav-ppo-sac.service --no-pager`; 진행은 `watch -n 5 'grep -E "status|decisions|physical_ticks|training_updates|elapsed_s" outputs/ppo_sac_service_training_run/report.json'`. 이전 recovery_run 경로는 갱신되지 않는다. 웹snapshot20:00 갱신/작업1 확인(서버재시작아님). 학습완료·성능개선·독립test/Rule-Based 우월성은 아직 미입증.

## 2026-12-07 20:27 KST — PPO 4회 업데이트 완료·원본 비교 평가 진행

실제 종료: `ppo_sac_service_training_run/report.json` TRAINING_BUDGET_COMPLETE,12월6일20:00:00~12월7일20:21:25 KST(약24시간21분). 8,192결정/65,230tick/PPO업데이트4/SAC업데이트0. decision/tick 로그행수 일치. inputs_unchanged/sources_unchanged/sac_parameters_unchanged 모두true. seed0/CPU/train28조건27장면/2048결정씩4rollout/기존bounds 비교옵션true. 실행HEAD와현재HEAD759a421b4cb02ccf593f548038dd93c1811e7991,refactor/yuntae_261203,미커밋수정유지/커밋푸시없음.

최종 모델: 로컬 `outputs/ppo_sac_service_training_run/checkpoints/update-000004/`의state.msgpack/metadata.json/model_identity.json/evaluation.json 확인. metadata training_updates4 및 state SHA256 `1fa08561cf68e1b832fc32cd4ccbe74d4ef5c684300be60598eb6c7ef874e709` 일치. exact_resume_supported=false 유지. optimizer steps는41/57/320/274,KL제한 조기종료는1/2/4업데이트에 적용됐고 전체rollout예산4회는 완료됐다.

학습 중 종료episode436회(반복 포함,독립장면수 아님): RECORD_END320/ROUTE_GOAL86/TASK_LOST9/COLLISION16/CORRIDOR_VIOLATION5. 이 분포나loss를 별도 평가 성능으로 사용하지 않는다.

후속: systemd autonav-ppo-sac.service는baseline 단계 실행중. 원본PPO평가PID437325/20:21:37 시작,확인시점2/9회·249tick·ROUTE_GOAL2. 고유4장면9회(행동지정 포함) 개발진단이며 독립test 아님. `ppo_sac_service_baseline_run` 완료 후 `ppo_sac_service_trained_run`→`ppo_sac_service_comparison` 자동진행. 학습PPO평가·최종비교는 아직미실행. 웹snapshot20:27 갱신/작업1확인. 학습 완료는 확인됐지만 개선/Rule-Based 우월성은 미판정. 기존실패·중단기록보존,평가중코드수정없음.

## 2026-12-07 21:29 KST — 9회 비교 완료·AVOID 실패 재현·전체 개발 평가 재개

실제 비교 종료 21:10:23 KST. 로컬 outputs/ppo_sac_service_{baseline_run,trained_run,comparison}/report.json 확인. MATCHED_DEVELOPMENT_COMPARISON/comparable=true/reasons=[]/PPO 모델만 변경. seed0, bounds 비교옵션true, 동일 코드·SAC·장면/start, 9쌍/원본4장면(행동지정 포함), 각1,040tick. 양쪽 ROUTE_GOAL7/TASK_LOST2, 검사거절7, 비상·충돌·이탈0, 모든 비교지표 차이0. 독립test 아님.

자발 PPO만 분리하면4장면/4회, 각473tick, 목표3/TASK_LOST1, 81결정 FOLLOW46/KEEP34/STOP1/MERGE0/AVOID0으로 완전히 동일. 전체174로그의 logits는 모두 달라졌지만 argmax 선택은 동일했고, 전체1,040tick의 상태·제어·종료도 동일했다. 최종 모델 hash와 입력 불변 확인: 잘못된 모델 재사용이 아니라 점수 변화가 선택 변경으로 이어지지 않은 결과다. 이4장면의 개선 없음이며 전 범위 효과 없음으로 일반화하지 않는다. 근거: comparison/completion-audit.json.

학습8192결정은 KEEP1721/FOLLOW6270/MERGE6/AVOID25/STOP170. AVOID25 중 TASK_LOST9/COLLISION4/CORRIDOR_VIOLATION5가 기록됐다. train28초기조건/27장면을 동일 관측으로 재검사: MERGE 가능1조건, AVOID 가능7조건; 가능조건 평균 확률은 MERGE2.985%→0.420%, AVOID3.943%→0.231%, 초기 greedy 선택 전부 동일. 이는 초기 관측 분석이며 학습 전체 행동기회 수가 아니다. 기회 부족과 실패 경험이 선택 억제에 기여했을 가능성은 있으나 인과를 확정하지 않는다. 근거: comparison/{training-action-outcomes,train-initial-policy-audit}.json.

AVOID 실제 실패 재현: scene23fe4495986c8472/start42/episode141/seed141, 기록행동 FOLLOW(tick0/5/10/15)→AVOID(20). 37tick 보상 전부 일치하고 CORRIDOR_VIOLATION 재현. tick31부터 PREDICTED_OFFROAD 거절/재사용,33부터 비상,37 종료. outputs/ppo_sac_avoid_failure_audit/{report,ticks}.json. 최초 진단 관찰기 중복키 오류는 first-attempt-error.json에 보존하고 관찰기만 수정해 재실행했다. 학습업데이트0, 정식 소스/규약 변경0. 경로 예측·PD 실행·안전 여유의 불일치 원인 추가 분석 필요.

사용자의 Goal 계속 진행 지시로 전체 개발 평가를21:14:47 시작했다. autonav-ppo-validation.service, outputs/ppo_sac_validation_pipeline/run.sh/status.json. 초기 양쪽 관측검사 완료, 원본 PPO→학습 PPO→짝비교 순서. 20조건/19원본장면, 강제행동0, seed0/bounds옵션true, 독립test 아님. 21:28 관찰 원본4/20회 완료·441tick, 이후 단계 미실행. 서비스는 대화 세션과 분리되나 컴퓨터 종료 후 자동 재개는 아니다. 실행 중 소스·설정·모델 고정.

코드 기준 refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋. 이번 core 변경·새 학습·커밋·푸시0. 웹 snapshot21:17 갱신/실행작업1 확인, 기존 결과 보존. Rule-Based 비교와 독립test는 미완료.

## 2026-12-07 21:29 KST — 기존 Rule-Based 출처 확인·ASMC + PD 연결 검토

사용자 확인: 기존 Rule-Based는 [INHA-AIM/2026-ASMC](https://github.com/INHA-AIM/2026-ASMC)의 판단·제어 로직을 사용하되 제어만 PD로 교체할 계획. 저장소 main을 ede1247b908e25884af85c8d18a8506763890f52로 고정해 인터페이스를 검토했다. 구조상 ASMC Behavior/Execution → ASMC Frenet → 현재 공통 PD 연결이 가능하다. source/메시지 근거는 로컬 outputs/asmc_pd_baseline_review/review.json. 소스 이관·빌드·주행 검증은 아직 하지 않았다.

비교 구성 제안: ASMC 판단·Frenet·PD / 원본 PPO·고정 SAC·PD / 추가학습 PPO·같은 SAC·PD. 앞의 비교는 판단과 경로 생성이 함께 달라지는 전체 시스템 비교이며 PPO 판단만의 효과로 해석하지 않는다. 기존 rule-reference나 임의 Rule+SAC를 사용자 기준선 대신 사용하지 않는다.

구현 전 해결할 경계: ROS/MGeo→WOMD/Waymax 입력·좌표·객체/차로 ID, ASMC 7행동과 PPO 5행동, ASMC 판단10Hz/계획20Hz와 현재 물리0.1초의 시간 처리, command_id/유효기간/비상정지/경로실패 처리. LANE_CHANGE/EMERGENCY_STOP을 다른 행동으로 임의 치환하거나 정수enum을 직접 공유하지 않는다. 공통 안전·성공 지표를 유지하며 시간·행동 계약을 바꿔야 한다면 구체 변경안을 별도 확인한다.

현재 환경에서 ROS/cmake 설치·ASMC 빌드 확인은 안 됐으며 즉시 실행 가능한 기준선이 아니다. 진행 중 PPO 평가 소스는 고정한다. 퇴역 ITS 4행동 경로를 되살리는 작업과 구분한다. 코드 기준 refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991, 미커밋, 커밋·푸시0.

### 평가와 병행할 ASMC 준비 — 의존성·PD 인터페이스 확인

2026-12-07 KST: 고정 ASMC ref의 CMakeLists.txt/package.xml과 현재 src/autonav/control/pd.py를 읽었다. 생산 behavior_module/execution_core는 catkin·ROS 메시지에 의존하고 Frenet은 별도 라이브러리지만 yaml-cpp/Boost 및 공통 신호 정책 연결이 있다. 파일 하나 복사로 이관되지 않는다. 현재 PD는 trajectory.evaluate(time, derivative), yaw(time), end 및 tick*DT 시간축을 소비하므로 ASMC 점열의 dt·계획 시작시간·속도/방향을 보존하는 변환 경계가 필요하다. 기존 PD 이득·제한·상태 메모리는 그대로 사용할 계획이다.

병행 가능한 다음 작업은 (1) ASMC 입력/출력·빌드 의존성 분리 설계와 고정 입력 검증 준비 (2) 저장된 AVOID 실패에서 예측/실제 궤적 대조 (3) 공통 비교 지표·분모 점검이다. 실행 중 평가 소스·설정·모델은 수정하지 않았다. 포팅/빌드/새 주행 미실행. HEAD759a421b4cb02ccf593f548038dd93c1811e7991/refactor/yuntae_261203, 미커밋. 근거 로컬 outputs/asmc_pd_baseline_review/dependency-audit.json.

## 2026-12-07 21:40 KST — AVOID 비상 전환 원인 분리 재현

원본 scene23fe4495986c8472/start42/seed141 기록행동을 다시 실행했다. 37tick/CORRIDOR_VIOLATION/보상 최대오차0, 학습업데이트0. 로컬 outputs/ppo_sac_avoid_failure_audit/audit_execution.py와 execution-audit/{report,ticks,summary}.json에 재현 스크립트·진단을 보존했다. 정식 소스 수정 없이 실행 직전 상태·후보별 검사·가상 대안을 관찰했다.

확인된 실패 사슬: pre_tick29에서 생성한 마지막 새 경로는 통과. pre_tick30/31 새 후보는 PREDICTED_OFFROAD, 이전 경로는 재검사 통과 후 재사용. pre_tick32에서 새 후보는 다시 이탈 예측, 이전 경로는 생성 후3tick이므로 OLD_PLAN_EXPIRED. 동일 현재 상태에서 나이 제한만 제외하고 별도 안전 재검사하면 이전 경로는 여전히 OK였다. 실제 실행의 제한을 해제한 것은 아니다.

같은 pre_tick32의 제동 후보는 KINEMATIC_LIMIT: 시작 곡률 변화율2.5866457436 > 고정 제한0.5 1/(m*s), lateral_acceleration 위반도 함께 기록. 따라서 마지막 곡률을 유지하는 emergency(-6m/s²)로 전환했고5tick 후 실제 corridor 이탈. 순수 가상 비상제동도5tick 후 이탈, 이전 경로 PD 추종 가상20tick은 corridor 내 유지했다. 대안은 물리 환경의 반사실 주행 성공 결과가 아니며 동적 객체·전체 성능 검증을 대신하지 않는다. pre_tick28~36 한 단계 예측/실제 위치 오차 최대0.0001753m로, 큰 운동모델 불일치가 직접 원인이라는 근거는 없다.

해석: 이번 표본은 PPO가 AVOID를 못 고르는 문제만이 아니라, AVOID 실행 중 새 경로 생성 실패·재사용 만료·부적합 제동 후보가 겹친 실패다. 새 경로의 LP_INFEASIBLE 근본 원인과 제동 후보 곡률 불연속 원인은 추가 분석 필요. docs/architecture/womd-control.md의2tick 재사용 규약과 configs/contracts/driving.json의곡률 변화율 제한은 유지했다. 우선 기존 규약 안에서 생성기/제동 후보를 고칠 수 있는지 확인하고, 기한 연장은 자동 채택하지 않는다.

명령: JAX_PLATFORMS=cpu JAX_ENABLE_X64=true PYTHONDONTWRITEBYTECODE=1 /home/autonav/miniconda3/envs/its-merge/bin/python outputs/ppo_sac_avoid_failure_audit/audit_execution.py (출력 폴더가 존재하면 중복 실행 거절). 분석 요약 첫 시도는 시스템 Python의 numpy 부재로 실패했으며 표준 math로 재실행해 완료했다. ASMC 소스 일괄 저장 첫 시도는 OS 인자 길이 제한으로 시작되지 않았고 분리 저장 후 원본 검증 완료. 주행 재현 자체는 정상 종료했다.

코드 기준 refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋. 실행 소스 hash 불일치0, 모델/설정 변경0, 커밋·푸시0. 전체 개발 원본 평가는21:39 관찰6/20조건·724tick RUNNING, 독립test 아님. 기존 실패 이력 보존.

### 2026-12-07 21:40 KST — 병행 준비 결과와 구현 시작점

ASMC 고정 ref ede1247b908e25884af85c8d18a8506763890f52의 인터페이스/빌드/경로 소비 원본17파일을 로컬 outputs/asmc_pd_baseline_review/source-review에 저장했고 Git blob SHA 전부일치. manifest.json은 부분 소스 검토용이며 완전한 빌드 checkout이 아니다. interface-plan.json에 입력·상태·시간·7행동 lifecycle·PD 경로 변환·비교 분모와 검증 관문을 정리했다. 상태는 ADAPTER_DESIGN_PREPARED_NOT_IMPLEMENTED, ASMC 빌드/주행 미실행.

확인: ASMC는 계획 원본시각과 현재 차량시각의 차이를 보정하고 XY/v/곡률은 선형, yaw는 최단각으로 보간한다. 현재 PD는 trajectory.evaluate(time,1)의 크기를 목표속도로 사용하므로 단순30개 XY변환은 ASMC 경로/속도를 바꿀 수 있다. 원본 위치·속도·방향과 시간 지연을 보존하는 고정 입력 비교부터 필요하다. PlanningPort는 ROS 결합이 남아 있어 바로 부를 수 있는 headless API가 아니다.

다음 구현 준비 순서: (1) 고정 입력에서 원본 경로 샘플과 PD 소비 표현 대조 (2) 현재 관측만 사용하는 WOMD→ASMC 지도/객체/신호 어댑터 (3) native7행동/명령 수명·피드백을 보존하는 독립 실행 경계 (4) 동일 장면/목표/교통/PD 조건 smoke 및 전체 비교. 20Hz 계획과10Hz 물리의 조율, 추가 안전검사 개입 방식은 설계 미확정이며 변경 동의 없이 계약을 바꾸지 않는다.

AVOID는 새 경로 거절→2tick 재사용→만료→제동 후보 곡률 변화율 위반→비상중 이탈까지 재현했다. 우선 기존 재사용 기한/안전 기준 안에서 새 경로와 제동 후보 생성 원인을 분석한다. 상세03 및 execution-audit/summary.json. 백그라운드 autonav-ppo-validation.service 평가는 계속 유지하고 실제 source 변경은 완료 이후 별도 검증한다. 이번에는 진단·원본 보관·연결 설계를 완료했고 제품 포팅/성능 개선은 아직이다.

## 2026-12-07 — 1~4단계 연속 진행 승인

사용자 확정: 전체 개발 평가 분석, AVOID 실행 문제 수정·검증, ASMC 판단/Frenet+PD 구현, 동일조건 최종 비교까지 별도 단계 승인을 기다리지 않고 이어서 진행한다. 각 작업이 끝날 때 자가피드백과 재검토를 수행하며 토큰을 절약해 핵심 결과만 보고한다. 실행 범위 내 후속 작업의 승인을 반복 요청하지 않는다. 중간 커밋·푸시 금지와 결과/실패 보존은 유지한다. 아직 성능 개선이나 전체 완료를 승인·확정한 것은 아니다. 상세 진행은03/04, 이 기록 갱신은22:09 KST.

## 2026-12-07 22:09 KST — 병행 진단 재검토·ASMC 원본 계산부 빌드

전체 개발 평가는 systemd 서비스에서 계속 실행 중이다. 22:07 원본 PPO16/20조건·2,202tick, 이후 학습 PPO/짝비교 미실행. 느린 장면에서도 report 수정시각이 갱신되고 PID450968이 CPU를 사용함을 확인했다. 분석 턴 중단과 백그라운드 평가 중단을 구분한다. 현재 source hash 불일치0.

AVOID 추가 진단: 동일37tick 재현에서 pre_tick29~32의 최적화 행렬과 실제 상태/원본 경로/제동 후보를 저장했다. lp-group-audit.json의 제약군 제거 실험은 원인 조사 전용이다. tick30은 곡률 변화율 또는 횡방향 기울기 제약을 제거하면 계산 가능, tick31/32는 기울기 제약 제거에서 계산 가능했다. 그러나 해당 기울기 제한을 뺀 후보는 기존 전체 안전 검사에서 PREDICTED_OFFROAD여서 채택하지 않았다. LP 해 존재와 주행 안전을 구분했다.

제동 후보의 이산 좌표 적분과 현재 C2 anchor 연결을 조사했다. 연속 적분, 횡가속도 제한 포함 적분, 이동거리 기준 시간변환, C2 anchor 보정 시간변환 후보를 고정4상태에서 검사했으나 모두 운동 제한 또는 경계 검사 미달. 규약/임계값을 완화하지 않았고 제품에 적용한 수정은0이다. 진단기의 inspect 이름 충돌, raw_u/xy_world 불일치, 시간변환 2차 미분식 오류는 진단에서 수정했고 이전 실패 산출물 보존. 최종 후보 결과는 lp-state-complete/{candidate-checks,bounded-braking-candidate-checks,arc-braking-candidate-checks,retimed-braking-corrected-checks}.json. 다음은 불연속 원인을 반영한 후보 생성 검증이며, 실패 사유 변화만으로 해결이라 보고하지 않는다.

ASMC: 원본 ede1247b908e25884af85c8d18a8506763890f52를 outputs/asmc_pd_baseline_review/upstream에 sparse checkout(원본 수정0). 기존 환경에 설치하지 않고 Boost1.83/yaml-cpp0.8 Ubuntu 패키지를 toolchain/sysroot에 추출했다. native-build/build.py로 원본 계산부68파일 컴파일 및 --no-undefined 공유 라이브러리 연결 성공. ROS 로깅을 stderr로 보내는 shim과 사용하지 않는 PlanFeedback overload의 불완전 형 선언만 사용했다. ROS 생산 실행기/전체 lifecycle 연결 완료를 의미하지 않는다.

원본 테스트5종 실행 성공: merge_gap_test, request_native_generator_test, follow_gap_recovery_test, highway_speed_policy_test, highway_lane_change_policy_test(41checks/0failures). 마지막 테스트는 최초 source-dir macro 누락, 다음 원본 지도 자산 미포함으로 실패했고 원본 CMake 정의/고정 버전 지도 파일을 갖춘 뒤 정상 통과했다. native-build/{report,checks,behavior-checks,lane-change-check}.json과 각 log에 초기 실패 포함 보존, 최종 lane-change 성공은 highway-lane-change-retry.log/재실행 종료0으로 구분한다. 이것은 ASMC 원본 계산/정책 검사이며 WOMD+PD 통합 주행 성능은 미실행이다.

현재 브랜치 refactor/yuntae_261203, HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋. 정식 평가 소스/설정/모델 변경0, 중간 commit/push0. 자료와 재현 스크립트는 모두 로컬 outputs 아래다.

### 2026-12-07 22:09 KST — 승인된 1~4단계 계속 진행

사용자가 전체평가 분석→AVOID 수정/검증→ASMC+PD 연결→최종 동등조건 비교를 단계마다 재승인 없이 진행하고 자가검토하도록 승인했다. 별도 권한 확인을 반복하지 않는다. 우월성·일정 달성을 보장하거나 미검증을 완료 처리하지 않는다.

현재 전체 평가는 autonav-ppo-validation.service에서 원본16/20조건까지 진행(22:07). 학습 PPO→짝비교 자동 연결은 유지. AVOID 후보들은 원래 안전 검사를 통과하지 못해 미채택, root 소스 고정. 입력 상태/LP 행렬은 outputs/ppo_sac_avoid_failure_audit/lp-state-complete에 있어 추가 물리 재생 없이 후보를 검토할 수 있다.

ASMC 원본 계산부68파일 빌드/연결 및 원본 테스트5종 통과. 재개는 outputs/asmc_pd_baseline_review/native-build/{build.py,check.py,check_behavior.py}, 고정 upstream, toolchain/sysroot. ROS 전체 실행기는 없고 headless 계산부 범위다. 다음은 WOMD 지도/객체/신호 입력 변환과 원본 command transaction/lifecycle 경계 연결, ASMC 시각 기준 경로를 공통 PD에 전달하는 고정입력 검증이다. 기준선 주행/최종비교를 실행했다고 보고하지 않는다.

재현 스크립트에 실패 산출물 덮어쓰기를 피하는 출력 디렉터리 검사가 있다. 검사·설정·원본 소스 hash를 바꿔 통과시키지 않는다. 수정안을 채택할 때 동일 실패 재현 및 다른 행동 회귀를 먼저 확인하고, 평가 코드 변경은 실행 중인 비교와 분리한다.

## 2026-12-07 22:36 KST — 원본 전체 평가 완료·AVOID 후속 검사

원본 PPO 개발 validation은 22:19:29 KST COMPLETE: 20조건/19고유장면, 2,671tick, ROUTE_GOAL7 / RECORD_END11 / TASK_LOST2. RECORD_END는 목표 성공으로 세지 않는다. 자발 선택 FOLLOW374/KEEP126/STOP3/MERGE0/AVOID0. seed0, current_lane_bounds_trial=true, 강제 선택0, 독립test 아님. 근거 로컬 outputs/ppo_sac_validation_baseline_run/report.json 및 outputs/ppo_sac_validation_pipeline/baseline-audit.json. 학습 후 PPO의 동일조건 평가는 계속 실행 중이며 최종 짝비교는 아직이다.

20조건 시작 관측 대조: logits는20개 모두 바뀌었지만 argmax 선택은20개 모두 같고 mask도 같다. 초기 선택만의 결과이며 전체 주행 비교를 대신하지 않는다. 근거 initial-paired-audit.json.

AVOID scene23fe4495986c8472/start42/seed141 저장 상태 pre_tick30/31/32: 참조 경로의 실제 회전 차체와 비선형 PD 추종 차체를 반영해 lateral LP를 반복 보정한 후보3개가 원래 전체 안전 검사 OK. 근거 lp-state-complete/bulk-pd-footprint-refinement-checks.json. moving slope 근사 제약만 진단에서 제거했으며 실제 안전 임계값/2tick 재사용 규약은 유지했다. 기준 경로 검사와 실제 PD 추종 검사를 구분했다.

통과 후보를 tick30에 딱1회 주입하는 실제 재생도 수행: 첫30tick 공통 trace 필드·보상 동일, tick31 NEW/OK였으나 후속 원본 생성 실패가 계속돼 tick37 CORRIDOR_VIOLATION 유지. 단일 후보 수락은 실패 해결이 아니다. 로컬 single-intervention-replay/report.json. 주행 후 비교 스크립트가 baseline에만 있는 추가 진단 필드까지 dict 전체 일치를 요구해 assertion 실패했으나 공통 필드 전부 대조해 후처리만 복구했고 재주행하지 않았다. 실패 log 보존.

다음은 저장 후보 재주입 없이 현재 상태마다 생성기를 보정하는 격리 재생이다. outputs/ppo_sac_avoid_failure_audit/replay_generator_refinement.py 및 staging/에서 실행하며 정식 평가 소스는 수정하지 않았다. 실행 중인 전체 비교/모델/설정 hash 변경0. 기준 refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋, commit/push0.

## 2026-12-07 22:36 KST — ASMC 경로·차체의 공통 PD 연결 검증

고정 원본 ASMC ede1247b908e25884af85c8d18a8506763890f52의 ToReferencePath를 C++ oracle로 사용해 경로 시각·샘플간격·XY/속도/곡률·최단각 yaw 보간과 공통 PD 제어 출력을 대조했다. staged ASMCReference 검사27개 통과(0.65s). 원본 계산부68파일/5종 테스트 성공과 별도 검증이다. 예외: 미래/소진된 경로·REAR_AXLE 표기 입력은 거절한다.

기준점 차이를 확인했다. ASMC 기본 차체는 후륜축 기준(length4.635,width1.892,rear_overhang0.79), WOMD/현재PD는 BOX_CENTER다. native VehicleShape의 rear_overhang을 실제 length/2로 공급하고 actual width를 사용하면 원본 MakeEgoFootprint와 현재 box가3방향×3margin에서 일치한다. 실제20조건의 초기 SDC 크기는5.285999774932861×2.3320000171661377m. ASMC AVOID 설정에도 같은 rear 거리 적용이 필요하다. 아직 baseline 실행 설정에 채택/주행한 것은 아니다.

로컬 outputs/asmc_pd_baseline_review/staging/src/autonav/integration/asmc_reference.py 및 staging/tests/test_asmc_reference.py, native-build/{reference_oracle.cpp,geometry_oracle.cpp}, vehicle-reference-audit.json에 보존. 실행 명령은 conda its-merge Python의 pytest로 staged 테스트 파일을 실행한 것이며 실제 WOMD+ASMC 주행은 미실행. 이 참조 표현은 제어기 입력이며 C2 경로/안전 인증으로 재사용하지 않는다.

지도 읽기 감사: 20조건/19장면 모두 WOMD entry/exit를 MGeo endpoint node로 표현할 때 허구 연결0. 그러나 전 장면에 구간별/복수 인접 차선이 있어 전체 lane에 단일 left/right ID를 넣는 단순 변환은 정보를 잃는다. map-representability-audit.json. 지도 구간·차선 폭·신호·명령 수명 연결은 남아 있다.

현재 root 평가가 실행 중이므로 제품 src 변경 없이 staging에서 준비했다. HEAD759a421b4cb02ccf593f548038dd93c1811e7991/refactor/yuntae_261203 위 미커밋, 중간 commit/push0. 실행기/웹에 새 완료 상태를 허위 등록하지 않았다.

### 2026-12-07 22:38 KST — AVOID 실제 구간 재생 개선, 전체 검증 계속

격리 생성기 시험은 저장 경로를 재주입하지 않고 현재 상태마다 LP/비선형 차체·PD 제약을 풀었다. 같은 scene23fe4495986c8472/start42/seed141, 기록된 FOLLOW4회→AVOID 선택을 재생했고 첫30tick 공통 trace 정확히 동일. 기존37tick CORRIDOR_VIOLATION과 달리50tick까지 NEW50/REUSED0/EMERGENCY0으로 다음 PPO 판단 경계 도달. 그때 episode_ended=false이므로 목표 성공/전체 주행 완료로 세지 않는다. 생성기 보정5회, 정식 소스/안전기준/모델 변경0.

로컬 outputs/ppo_sac_avoid_failure_audit/generator-refinement-replay/report.json 및 refinements.json. staging/{corridor_refinement.py,install_refinement.py}를 해당 진단 프로세스에만 연결했다. LP가 원래 해를 반환하는 경로는 유지하며, AVOID의 LP 실패 때만 moving slope 근사 제약을 제외한 후보를 기존 full checker로 검증해 반환했다. SAC 잔차/최종 실행 검사는 기존 경로 그대로다. 계산시간 증가는 추가 측정할 위험이다.

다음 검증은 동일 강제 이력 이후 학습 PPO greedy로 episode의 실제 끝까지 재생하고 다른 행동/장면 회귀를 확인하는 것이다. FULL_EPISODE=1로 replay_generator_refinement.py 실행을 시작했으며 결과 경로 generator-refinement-full-replay/report.json. 이 역시 학습 장면의 진단이며 독립 성능 평가는 아니다.

노션 02/03에 같은 내용을 반영했으며 저장 후 재확인은 이번 작업 말에 수행한다.

### 2026-12-07 22:41 KST — AVOID 생성기 격리 전체 재생 완료·회귀 시작

동일 학습 장면 scene23fe4495986c8472/start42/seed141에서 기록된 FOLLOW4회→AVOID 선택 이후 학습 PPO greedy로 자연 종료까지 재생했다. 원본37tick CORRIDOR_VIOLATION → 후보155tick RECORD_END. 충돌/이탈 event0, NEW139/REUSED2/EMERGENCY2/BRAKE12. 목표 도달은 아니다. 첫30tick은 원본과 같고 첫50tick은 직전 구간 시험과 정확히 같다. 이후 COMMAND_VIOLATION15/운동 제한1 및 후반 FOLLOW 제동이 남아 있으므로 전체 해결로 보고하지 않는다.

근거 로컬 outputs/ppo_sac_avoid_failure_audit/generator-refinement-full-replay/{report.json,ticks.json,audit.json}, generator-refinement-provenance.json. 보정5회, 학습0, 기존 source hash 불일치0. 저장 후보1회 주입 실패와 현재 상태별 생성기 보정 효과를 구분했다.

자가검토 후 autonav-avoid-regression.service에서 학습 PPO+동일 SAC의4장면/9회 행동 회귀를 실제 시작했다(22:41 확인0/9완료·6tick RUNNING). 원래 안전 기준·2tick 재사용/대상 유실·정책 가중치 유지, bounds 비교 옵션true. outputs/ppo_sac_avoid_failure_audit/run_refinement_regression.py, regression.log, behavior-regression-run/report.json. staged override 해시는 report의 candidate_generator_override 및 input/source_sha256에 추가해 원본 실행과 혼동하지 않게 했다. 회귀·성능 합격은 아직이다.

이 실행은 nested 진단 산출물이며 현재 웹의 정식 실행 목록에 등록하지 않았다. 웹의 process 판독이 canonical CLI만 지원하므로 custom runner를 실행 종료로 오표시하는 것을 피했다. 실제 제품 반영 시 정식 실행 옵션/진행 표시와 웹 검증을 함께 수행할 남은 작업이며, 실행 중 비교 소스는 변경하지 않는다. 기존 전체 학습 PPO 평가는6/20완료·704tick RUNNING, 이후 기존 pipeline의 짝비교 자동 실행 예정.

### 2026-12-07 22:41 KST — 현재 실행 2개와 다음 검토

1. 전체 개발 비교: 원본20/20조건·19장면 평가 완료(목표7/기록종료11/대상유실2), 학습 PPO6/20완료·704tick 실행 중. autonav-ppo-validation.service가 학습 PPO 종료 후 짝비교를 자동 실행한다.
2. AVOID: 같은 실패 학습 장면에서 원본37tick 이탈 → 격리 후보155tick 기록종료, event0. 목표 도달 아님, 후반 FOLLOW 제동 남음. 현재 autonav-avoid-regression.service의4장면/9회 회귀 진행. 로그 outputs/ppo_sac_avoid_failure_audit/regression.log, 보고서 behavior-regression-run/report.json. 실제 프로세스/PID와 COMPLETE·분모·기존9회 결과를 대조해야 한다.
3. ASMC+PD: 원본 계산부68파일/원본 테스트5종 및 경로·차체·PD 비교27검사 통과. staged 연결부, native oracle, 원본 source pin은 outputs/asmc_pd_baseline_review에 있다. 실제 지도/객체/신호/command lifecycle 연결은 남았다. HdLaneMap의 실제 polygon 입력과 LaneReference의 runtime_road_footprint 경계가 있으므로 MGeo nominal width만으로 도로를 대신하지 않는다. 구간별/복수 인접 차선 정보를 보존해야 한다.
4. 최종 비교: ASMC 기준선 실제 주행 연결 후 공통 장면·목표·교통·PD로 수행. Rule-Based 우월성·독립test는 아직 입증되지 않았다.

정식 src/설정/모델은 전체 비교 동안 동결한다. AVOID prototype은 staging/과 명시한 별도 프로세스에서만 적용했다. 회귀 후 정식 구현·웹 실행 표시/분모를 함께 반영하고 원래 실패와 다른 행동을 재검증한다. 새 학습은 이 검증 결과를 확인한 뒤 연결한다. 단계별 재승인을 요청하지 않으며 기본 안전 규약은 유지한다. 상세 결과03, 연결부 구현 범위02. HEAD759a421b4cb02ccf593f548038dd93c1811e7991/refactor/yuntae_261203 위 미커밋, commit/push0.

노션 첫 화면/02/03/04 저장 후 재조회로 핵심 수치와 이전 기록 보존을 확인했다.

## 2026-12-07 22:49 KST — 평가와 병행한 ASMC 지도 입력 준비

평가 종료를 기다리지 않고 staging의 asmc_map_input.py를 구현했다. WOMD 정적 lane centerline·속도 제한·entry/exit·경계 참조·구간별 인접 차선 정보를 보존한다. 인접 차선을 전체 lane의 단일 ID로 축약하지 않으며 미래 차량 궤적/신호 타임라인을 입력으로 요구하지 않는다. 연결은 공간 거리로 추정하지 않는다.

원본 ASMC MGeoLoader를 사용하는 C++ map_oracle을 빌드해 실제20조건/19고유장면의 lane ID와 directed edge 전부를 왕복 대조했다. 누락/허구 연결0. 합성4검사에서는 비대칭/유실 연결과 공유 node로 잘못된 연결이 추가되는 junction을 거절하고 입력 순서에 독립적인 node ID를 확인했다. pytest24통과(4.13s), 물리 주행0. 이전 PD 경로/차체27검사와 별도 범위다.

근거 로컬 outputs/asmc_pd_baseline_review/staging/{src/autonav/integration/asmc_map_input.py,tests/test_asmc_map_input.py,map-tests.log,map-input-audit.json}, native-build/map_oracle.cpp. 실행: conda its-merge Python -m pytest outputs/asmc_pd_baseline_review/staging/tests/test_asmc_map_input.py -q -p no:cacheprovider.

이것은 정적 입력 준비와 native topology 대조이며 실제 ASMC 지도/주행 연결 완료가 아니다. topology 전용 native fixture의 width0은 주행에 쓰지 않는다. 실제 도로 polygon·차선 표시·구간별 인접 차선 소비, 현재 차량/신호 입력 및 command lifecycle 연결은 남았다. 별도 승인 대기 없이 계속 진행 가능하다.

기준 refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋. 실행 중 평가의 source hash 변경0, commit/push0. 정식 실행기/설정/웹 형식은 변경하지 않았다.

### 2026-12-07 22:49 KST — 기다리는 동안 ASMC 입력 연결 병행

ASMC 지도 입력 보존 및 원본 MGeoLoader 연결 왕복 검사를 새로 구현했다. 실제20조건/19장면과 합성4검사, pytest24통과. 물리 주행0이며 실제 ASMC 주행 완료가 아니다. 상세02 및 로컬 outputs/asmc_pd_baseline_review/staging/map-input-audit.json.

평가와 독립적으로 다음 작업을 진행할 수 있다: 구간별 인접 차선/도로 polygon 전달 → 현재 관측 차량·신호 입력 → command lifecycle 연결 → 공통 PD 주행 smoke. 현재 평가 소스는 유지하고 staging에서 검증한다. 전체 PPO 비교 결과 분석과 AVOID 회귀의 최종 채택 판단만 실행 종료 결과가 필요하다. 22:49 관찰 전체 학습 PPO8/20조건, 별도 AVOID 회귀4/9회가 RUNNING이었다.

노션 02/04 저장 후 재조회로24검사/20조건/19장면·미완료 범위·이전 기록 보존을 확인했다.

### 2026-12-07 23:13 KST — ASMC 현재 입력·원본 명령 처리 연결 검증
현재 simulated 객체와 신호를 전달하는 staged 입력 연결을 추가했다. 미래 기록 궤적 대신 현재 ego/reactive 객체를 사용하며 실제 차체 크기·세계 속도를 보존한다. 알 수 없는 신호·분류는 UNKNOWN으로 유지한다. 실제 도로 polygon의 분리 영역을 보존하고 native가 표현하지 못하는 hole은 거절한다.

공식 ROS 의존성을 outputs 아래에 고정하여 원본 ASMC CommandExecutionManager·명령 검증·transaction 관련5소스를 빌드했다. OS/Conda 설치나 ROS 서버 실행은 없다. Python 연결은 원본 C++ 상태 처리를 호출하며 주행 성공·commit 사실을 임의 생성하지 않는다. 원본 ede1247b908e25884af85c8d18a8506763890f52 유지.

검증: 현재 입력42·도로22·명령 연결12 = 새 Python76검사 통과. 원본 명령 관리자202 assertion 통과는 별도 집계다. 실제20조건/19개 개발 장면과 추가 저장 AVOID 기하에서 도로 footprint10,192회 일치. 물리 주행0. 초기 bridge 빌드는 원본 멤버 이름 불일치로 실패했으며 수정 후 성공; 실패 기록도 보존했다.

로컬 근거: `outputs/asmc_pd_baseline_review/staging/scene-road-execution-audit.json`, staged `asmc_scene_input.py`·`asmc_road_input.py`·`asmc_execution.py`, `native-execution/build-report.json`·`bridge-build.json`·`command_execution_manager_test.log`. 재검사: its-merge Python으로 `python -m pytest outputs/asmc_pd_baseline_review/staging/tests/test_asmc_scene_input.py outputs/asmc_pd_baseline_review/staging/tests/test_asmc_road_input.py outputs/asmc_pd_baseline_review/staging/tests/test_asmc_execution.py -q -p no:cacheprovider`; 실제 이번 검사는 파일별 실행이었다.

정식 src 반영과 ASMC 실제 주행은 미완료. 구간별 lane/marking 지도 조립, 원본 Behavior→Frenet→공통 PD 조율, planner20Hz/physics10Hz 연결과 invalid-input 처리가 남았다. 현재 평가 소스를 바꾸지 않은 staging 검증이며 Rule-Based 성능 결과가 아니다. 코드 기준 refactor/yuntae_261203, HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋; commit/push0.

### 2026-12-07 23:13 KST — AVOID 9회 회귀 완료와 검증 한계
23:05:39 KST 종료한 격리 후보 회귀는4장면/9회·1,040tick, 목표7/대상유실2. 기존 `outputs/ppo_sac_service_trained_run`과 episode 요약이 정확히 같고 짝비교 지표 차이는 모두0이다. 공용 소스 hash 변경0, 후보 runner/staged 코드3개만 추가했다. 공식 비교기는 source_sha256 차이로 DESCRIPTIVE_ONLY이며 해시를 강제로 맞추지 않았다.

핵심 한계: refinement_attempts=0. 기존 경로에 영향을 주지 않았다는 근거이며 새 보정의 다른 장면 효과는 검증하지 못했다. 기존 학습 실패1장면의37tick 이탈→155tick RECORD_END 결과도 목표 성공/일반화로 해석하지 않는다. 로컬 `outputs/ppo_sac_avoid_failure_audit/behavior-regression-audit.json`, `behavior-regression-run/report.json`, `behavior-regression-comparison`.

이에 서로 다른 추가 학습 실패2장면 episode66(c6a3b61571635ed5/start2/seed66, 원본167tick COLLISION)·episode130(243a5afb864425fd/start22/seed130, 원본122tick CORRIDOR_VIOLATION)을 원본→후보 순서로 재생하기 시작했다. 원본 tick trace가 완전히 일치해야 후보 실행; 후보의 기록 행동 경계가 달라지면 최종 학습 PPO greedy로 진행하고 강제 prefix를 기록한다. 독립test나 자발 선택 성능 비교가 아니다. 학습0, 동일 SAC·bounds trial true, 안전 기준 유지.

실제 실행 `autonav-avoid-additional.service`, parent PID482057; `outputs/ppo_sac_avoid_failure_audit/replay_additional_failures.py`, `additional-failure-replays/status.json` 및 각 episode report/log. 23:13 관찰0/4완료·첫 baseline 진행. 기존9회 서비스는 active(exited)로 종료되어 실행 중으로 세지 않는다.

전체 PPO 비교는 별도 서비스에서 학습 PPO17/20조건·2,262tick까지 관찰됐으며 아직 RUNNING. 원본20/20완료와 구분한다. 코드 기준 HEAD759a421b4cb02ccf593f548038dd93c1811e7991/refactor/yuntae_261203 위 미커밋. 정식 source/모델 변경0.

### 2026-12-07 23:13 KST — 실제 실행 2개와 남은 구현
실제 백그라운드 실행은 전체 PPO 개발 비교(`autonav-ppo-validation.service`, 학습17/20조건 관찰, 끝나면 짝비교 자동 실행)와 추가 AVOID 실패 재생(`autonav-avoid-additional.service`, 2학습장면×원본/후보4회, 원본 재현 실패 시 중단)이다. 이전9회 회귀는 완료했으며 서비스 active(exited)는 실행 중을 뜻하지 않는다.

확인 경로: `outputs/ppo_sac_validation_trained_run/report.json`, `outputs/ppo_sac_validation_pipeline/status.json`, `outputs/ppo_sac_avoid_failure_audit/additional-failure-replays/status.json`과 각 episode report/log. 추가 진단은 nested 출력이며 웹 정식 실행 목록에는 아직 등록하지 않았다.

ASMC는 현재 객체·신호·도로 및 원본 명령 처리 연결 검증을 마쳤다(새 Python76검사, native202assertion, 물리 주행0; 상세02). 이후 작업은 구간별 실제 지도 조립→원본 Behavior/Frenet/공통PD 실행 조율→주행 smoke→동일 조건 최종 비교다. 이 구현은 자동 실행되는 백그라운드 작업이 아니다. 전체 평가 동안 정식 src/설정/모델을 유지하고 staging에서 작업한다.

AVOID9회는 기존 지표 유지지만 보정 호출0이므로 후보 채택 근거는 부족하다. 추가2실패장면의 원본 재현/후보 효과를 확인한 뒤 정식 구현·웹 진행 표시를 함께 반영하고 재검증한다. 공통 안전 규약 변경·독립test·우월성 입증은 없음. 로컬 상세 `docs/records/ppo-sac-integration-20261204.md`; HEAD759a421b4cb02ccf593f548038dd93c1811e7991/refactor/yuntae_261203 위 미커밋, commit/push0.

노션 첫 화면/02/03/04를 저장 후 재조회해23:13 기록·수치·미완료 범위 반영과 상세 페이지의 이전 기록 보존을 확인했다. 첫 화면은 현재 요약만 교체했다. 추가 재생은 첫 baseline56tick, 전체 학습 PPO17/20조건·2,341tick RUNNING까지 관찰했다. 로컬 기록 git diff --check 통과.

### 2026-12-07 23:41 KST — 전체 PPO 비교 완료·AVOID 후보 미채택
전체 개발 비교 pipeline은23:22:48 KST COMPLETE, 공식 비교기 MATCHED_DEVELOPMENT_COMPARISON이다. seed0, 강제 행동 없음, bounds trial true, 동일 SAC/환경에서 원본 PPO와 update-000004를20조건/19고유장면씩 비교했다. 각2,671tick, 목표7/기록종료11/대상유실2, 충돌·도로이탈 episode0. 모든 짝지표 차이0.

503번 모두 logits/value는 변했지만 실제 선택과 mask는 전부 같다: FOLLOW374/KEEP126/STOP3/MERGE0/AVOID0. MERGE 후보가 허용된 선택 지점은1회, AVOID13회였다. 따라서 추가 학습의 행동·주행 개선은 입증되지 않았으며 데이터 부족만 또는 PPO 코드 오류만으로 원인을 단정할 수 없다. 종료 사유가 RECORD_END인11조건을 목표 성공으로 세지 않는다. 독립test 아님. 로컬 `outputs/ppo_sac_validation_comparison/report.json`, `outputs/ppo_sac_validation_pipeline/final-paired-audit.json`.

추가 AVOID2학습장면×원본/후보4회도 COMPLETE. 원본 두 경우의 기록된 전체 tick trace 재현은 정확히 일치했다. episode66(scene c6a3b61571635ed5/start2/seed66):167tick COLLISION→167tick COLLISION, 보정0회. episode130(scene243a5afb864425fd/start22/seed130):122tick CORRIDOR_VIOLATION→129tick COLLISION, 보정8회. 후자는 후반 재사용·비상 경로와 UNRESOLVED_SWEEP/운동 제한 거절이 남았다. 도로이탈이 충돌로 바뀐 것을 개선으로 처리하지 않으며 후보는 미채택이다.

기존9회 회귀의 동일 결과/보정 호출0 및 최초1실패장면37→155tick RECORD_END는 그대로 보존한다. 로컬 `outputs/ppo_sac_avoid_failure_audit/additional-failure-replays/audit.json`와 각 report/ticks/refinements. 학습0, 안전 규약 변경0, 실행 당시 공용 입력 불변. 현재 두 서비스는 exited/exit0, 백그라운드 평가·학습 없음. HEAD759a421b4cb02ccf593f548038dd93c1811e7991/refactor/yuntae_261203 위 미커밋.

### 2026-12-07 23:41 KST — 원본 Behavior→Frenet→공통 PD 연결 검사·웹 결과 표시
staging에 원본 FeatureBuilder→BehaviorDecision→V2CommandManager 연결을 구현하고, 원본 validator/명령 변환/KEEP·FOLLOW Frenet 생성기를 호출했다. Python에 판단 규칙을 재작성하지 않았다. KEEP/FOLLOW 명령 수락, 명령 ID 유지, RED/YELLOW의 STOP pose, UNKNOWN 보존, 잘못된 입력·시간 역행 거절을 검사했다.

최종 관련9검사 통과(7.37s). 이 중 원본 K-City 지도에서 합성 현재 관측으로 KEEP/FOLLOW 각각 native 경로→공통 PD 출력1회를 확인했다. 물리step0, WOMD 실제 주행 아님. 합성 차체5.286×2.332m/BOX_CENTER에 맞춘 후륜 거리length/2와 원본 road boundary reserve·안전 임계값을 사용했다. BehaviorInput 전체 ROS 설정과 신호 runtime/피드백은 아직 연결하지 않아 기본 native core 검사로 한정한다. 이 fixture에서 UNKNOWN 신호는 UNKNOWN을 유지하지만 core가 KEEP을 선택한다; GREEN으로 바꾼 결과가 아니다.

자가검토에서 shared library 검색 경로 누락, ROS uint8 bool의 문자열 전달, 테스트 control 필드명 오류를 수정했다. FOLLOW 통합 검사에서 역사적 route_links.yaml과 현재 글로벌 경로의 불일치로 선행차가 누락돼, 원본 behavior_params.yaml이 지정하는 route_links_1.yaml로 수정했다. 초기 실패 로그를 보존했고 원본 upstream 소스 변경0.

로컬 근거 `outputs/asmc_pd_baseline_review/staging/behavior-pipeline-audit.json`, `staging/behavior-tests.log`, `native-execution/behavior_bridge.cpp`·`behavior-build.json`, `staging/src/autonav/integration/asmc_behavior.py`. 명령: its-merge Python `-m pytest outputs/asmc_pd_baseline_review/staging/tests/test_asmc_behavior.py -q -p no:cacheprovider`.

WOMD 주행을 막는 구체 경계도 확인했다. 원본 `Frenet/Map/AvoidRoadMap.cpp`는 K-City 지도ID/원점/3085×7232·0.2m 격자를 고정 검사한다. 새 지도 ID를 원본인 것처럼 위조하거나 검사를 끄지 않는다. WOMD 지도 입력 지원, 구간별 차선/표시·STOP·횡행동 lifecycle·20Hz planning/10Hz physics 조율은 남았다.

웹에 완료된 nested 실패/9회 회귀 진단과 PPO 짝비교의 목표·충돌·이탈 수치를 표시했다. `scripts/web/update_sac_dashboard.py`, `web/sac_dashboard/app.js` 정식 파일 수정. Python7·JS25검사 통과, 실제 snapshot과 진단2개(4회/2장면,9회/4장면)를 대조했다. 첫 Node 명령은 PATH 미설치로 실패; 공식 Node22.15.0 archive를 SHA256 검증해 /tmp에서 실행했으며 시스템 설치는 없다. `python -m scripts.web.update_sac_dashboard`로23:39 snapshot 갱신, 확인된 실행0. 브라우저 실제 화면은 미검증, 웹 서버는 미실행; 확인하려면 `python -m scripts web`. 결과/영상을 보존하며 진단 완료를 채택·성능 합격으로 표시하지 않는다. HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋, commit/push0.

### 2026-12-07 23:41 KST — 실행 종료 후 다음 구현 지점
전체 PPO 비교와 추가 AVOID4회는 모두 종료했다. 현재 백그라운드 평가·학습은 없다. 원본/학습 PPO의503선택·짝지표가 같아 개선 미입증이며, AVOID 후보도 추가2장면에서 실패해 미채택이다(상세03). 추가 학습을 무조건 반복하기 전에 희소한 MERGE1/AVOID13 허용 지점과 실패 발생 이후 생성·검사·fallback을 구분해 진단해야 한다.

ASMC는 원본 지도의 합성 관측에서 KEEP/FOLLOW 판단→Frenet→공통PD 출력 연결까지 검사했다(9검사, 물리step0; 상세02). 다음 우선순위:
1. WOMD 정적 지도/구간별 인접 차선/신호 stop 위치를 native map으로 연결하고, K-City 고정 AvoidRoadMap 입력 경계를 별도 데이터 어댑터로 처리한다. 원본 identity를 위조하거나 안전 검사·미확정 규약을 임의 변경하지 않는다.
2. 원본 BehaviorInput 유효 설정, STOP 투영, PREPARE/READY/COMMIT·MERGE·invalid-path 처리와20Hz planning/10Hz physics를 연결한다. 현재 probe의 기본 core 설정을 완전한 기준선으로 보고하지 않는다.
3. AVOID 미해결2장면의 마지막 정상 계획 이후 실제 충돌/이탈 원인을 재현해 수정 효과와 다른 행동 회귀를 확인한다. 현재 후보를 정식 기본값으로 올리지 않는다.
4. 실제 ASMC 폐루프 실행을 확인한 뒤 동일 장면·목표·교통·PD의 최종 시스템 비교를 수행한다. Rule-Based 우월성/독립test는 아직 없다.

재개 근거: `outputs/asmc_pd_baseline_review/staging/behavior-pipeline-audit.json`, `native-execution/behavior_bridge.cpp`, `staging/tests/test_asmc_behavior.py`, `outputs/ppo_sac_validation_pipeline/final-paired-audit.json`, `outputs/ppo_sac_avoid_failure_audit/additional-failure-replays/audit.json`. 웹 코드·snapshot 갱신 완료/서버 미실행/브라우저 미확인. 실행하려면 `python -m scripts web`. 구현 작업은 백그라운드 자동 실행과 다르다. 별도 단계 승인 대기 없음, commit/push0.

노션02/03/04 저장 후 재조회로23:41 기록과 기존23:13 이력 보존을 확인했다. 첫 화면은 작업 중 다른23:38 갱신으로 최초 exact replace가 거절됐다. 재조회 후 기존 평가 결과·이력을 보존하고 현재 ASMC 연결/웹 상태 문단과 갱신 시각만 수정, 다시 읽어9검사·평가 결과·기존 이력 보존을 확인했다. 로컬 관련 git diff --check 통과.

### 2026-12-07 23:38 KST — 전체 PPO 비교·추가 AVOID 재생 완료 확인

사용자의 다음 작업 질문에 서비스/저장 보고서를 확인했다. 전체 pipeline은23:22:48 COMPLETE/exit0, 원본22:19:29·학습 PPO23:22:43 종료. 추가 AVOID도4/4 COMPLETE. 두 서비스 모두 success/active(exited)이며 실행 중이 아니다.

동일19장면/20조건씩·seed0·bounds trial true·강제행동0·동일 SAC의 개발 비교다. 양쪽 각각2671tick, ROUTE_GOAL7/RECORD_END11/TASK_LOST2, 충돌/이탈/통로위반0, 비상38tick·검사거절76tick. FOLLOW374/KEEP126/STOP3/MERGE0/AVOID0. MATCHED_DEVELOPMENT_COMPARISON/comparable=true 및20쌍 보고 지표 delta 모두0, inputs_unchanged=true. 전체 trace 수치 동일성은 이번 미검증. 추가학습 개선 미관찰이며 기록종료11건을 목표 성공으로 세지 않는다. 독립test/성능 합격 아님.

추가 실패2학습장면 원본 재현 exact_recorded_trace=true. episode66(c6a3b61571635ed5/start2/seed66)은167tick COLLISION 그대로·보정0회. episode130(243a5afb864425fd/start22/seed130)은122tick CORRIDOR_VIOLATION→129tick COLLISION·보정8회. 기록 행동 prefix 강제 진단으로 자발 정책 성능과 구분한다. audit의 candidate_adopted=false 유지, 학습0.

근거는 로컬 outputs/ppo_sac_validation_{baseline_run,trained_run,comparison}/report.json, outputs/ppo_sac_validation_pipeline/status.json, outputs/ppo_sac_avoid_failure_audit/additional-failure-replays/{status,audit}.json 및 각 report.json. 평가 설정 configs/evaluation/ppo_sac.json / outputs/ppo_sac_service_training_run/checkpoints/update-000004/evaluation.json. pipeline dashboard.log는23:22:48 snapshot 갱신·확인된 작업0을 기록하며 이번 브라우저 확인은 미실행.

다음: PPO 선택 불변의 mask/logits/학습 업데이트 원인 대조, AVOID episode130 충돌·episode66 미개입 원인 분석, staged ASMC 구간별 지도·Behavior/Frenet/공통PD 실행 조율 및 smoke, 공통 조건 최종3자 비교. ASMC scene-road-execution-audit.json은 입력/명령 Python76검사 및 원본202assertion의 과거 검증이고 physical_ticks0이다. 초기 interface-plan.json의 미구현 상태는 과거 계획이며 현재 staged 검증 범위와 구분한다. 비교 공통 코드/환경이 바뀌면 이전 PPO 결과를 그대로 섞지 않는다.

코드 기준 refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋. 이번 실행은 systemctl --user show, git branch/rev-parse/status, Python JSON 집계·20쌍 delta 검사 및 파일 읽기다. 새 pytest/학습/평가/서버 실행·소스/설정/모델 수정·commit/push0. 노션 첫 화면/03/04에 완료 상태·실패 보존·다음 작업을 반영했다.

### 2026-12-08 00:27 KST — ASMC 실제 폐루프·경로 끝 예측 실패 분석
- 원본 ASMC BehaviorInput→PlanningPort/RunV2→공통 PD→공통 WOMD physics가 실제로 연결됐다. 20 Hz planning / 10 Hz behavior·physics, ROS 시간은 episode+1초 고정 offset. 새 학습 없음. 정식 구현은 `src/autonav/integration/asmc/`, 실행은 `python -m scripts asmc-pd`.
- 첫 1장면/20tick: FOLLOW6·KEEP14 선택, native 충돌 예측 거부20회→긴급제동20tick, 실제 충돌/이탈0. 목표 성공이 아니라 TICK_BUDGET이다. 짧은 평가 경로의 끝에 open-reference Interpolate가 고정되고 8초 coast 예측과 후방 차량이 겹치는 입력 범위 문제를 확인했다.
- 개선: 평가 목적지는 고정하고, WOMD 정적 지도에 명시된 유일한 successor와 실제 동일 endpoint가 있는 centerline만 참조 경로에 추가했다. 분기·끊긴 좌표·없는 도로는 생성하지 않는다. 같은 장면/20tick 재검사는 선택 FOLLOW6·KEEP14 유지, 경로 거부20→0·실제 event0. 한 장면 결과이며 전체 해결 증거는 아니다.
- 이후 최초3조건 실행: 첫 장면60tick ROUTE_GOAL, 다른2조건은 주변의 1점 lane 입력 오류로 물리0tick 중단. 실패 보고서는 보존했다. 해당 lane은 가짜 점/연결을 만들지 않고 원본 geometry와 사용 불가 표기를 유지하도록 수정했다. 새 전체20조건·19고유장면 실행은00:27 관찰 시3조건 목표 종료,207tick,4번째 조건 실행 중이다.
- 검증: 공통 physics 분리 회귀108통과; native 통합24통과 후 1점 lane 추가 검사 포함 lane 검사8통과. 원본 K-City road reader 비교 및3종 바이트 변조 거부4통과. 웹 Python6/JS8통과, ASMC 진행/종료/예산 종료·기준선 미검증 표시 추가. 서버 미실행.
- 비교 제한: K-City MERGE 임무/동적 임무 범위, WOMD stop-sign 정책, native lateral와 reactive rear 대상 lane 대응은 미완료/미검증. **현재 ASMC는 개발 진단이며 완전한 Rule-Based 기준선 적합성·PPO 우월성 미입증**. 기존 PPO 결과를 이 진단과 정식 동일조건 비교로 혼합하지 않는다.
- 로컬 근거: `outputs/asmc_pd_native_smoke`, `outputs/asmc_pd_connected_reference_smoke`, `outputs/asmc_pd_development_first3`, 실행 중 `outputs/asmc_pd_development_run/report.json`·`ticks.jsonl`, `outputs/asmc_pd_baseline_review/{shared-physics-tests,native-integration-tests}.log`.
- 코드 기준: `refactor/yuntae_261203` / HEAD `759a421b4cb02ccf593f548038dd93c1811e7991` 위 미커밋, ASMC pin `ede1247b908e25884af85c8d18a8506763890f52`. commit/push0.

### 2026-12-08 00:47 KST — ASMC 전체 진단·조건별 참고 비교 완료

- 실행: seed0, 강제행동0, 새 학습0. `outputs/asmc_pd_development_run/report.json` COMPLETE, 20조건/19고유장면/2258tick. 목표4·충돌6·기록종료9·정지표지 위반1, 도로이탈0. 저장 학습 PPO는 같은20조건/19장면/2671tick, 목표7·충돌0·기록종료11·대상유실2. 기록종료는 목표 성공이 아니다.
- 비교: `outputs/asmc_ppo_development_comparison/report.json`은 DESCRIPTIVE_ONLY/comparable=false. ASMC의 K-City 합류·동적 임무 매핑, reactive rear 대상 차선, 정책별 종료 조건이 미정렬이다. 원본 HardRuleFilter의 정지는 신호 적/황색과 위험·동적 객체를 다루며 WOMD 정지표지의 정지·재출발 규칙 연결은 확인되지 않았다. 이것을 단순 변환만으로 해결됐다고 하거나 원본 판단을 임의 추가하지 않는다. 전체 Rule-Based 우월성/독립test 미입증.
- 충돌 재현: `outputs/asmc_pd_development_run/contact-audit.json`, 6조건 저장 제어의 모든 ego 필드 최대오차0, 실제 event 동일. 정지 상태5건(후방 중심4·측방 중심1), 주행 상태 전방 중심1. 반응형으로 지정된 차량과 실제 접촉 상대가 일치한 것은1건뿐이다. 전체를 후방 IDM 문제로 단정하지 않는다.
- 추가 수정·검증: 최종 lane의 실측 잔여점0.5~1.48m 누락을 수정한 영향3조건(원본 index4/8/18)을 `outputs/asmc_pd_reference_tail_check`에서 재검사.417tick, 기록종료195/176tick·충돌46tick으로 기존 종료 결과 유지. 새 실행은 prestart 소스/설정/native 해시를 저장하고 종료 시 입력불변=true를 확인했다. 이전20조건 결과의 원본 해시는 덮어쓰지 않았다.
- 검증: native 통합·구조40통과, 웹 Python7+비교1통과/JS9통과. 이전 공통 physics 회귀108통과와 구분. dashboard snapshot에 ASMC 완료 결과·참고 비교·미검증 표시 반영, 서버 미실행/브라우저 미확인.
- 코드: refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋. ASMC pin ede1247b908e25884af85c8d18a8506763890f52. runtime-snapshot.tar.gz와 during-run-source-audit.json은 실행 중 보존이며 사전 attestation으로 소급 표시하지 않는다.
- 남음: 원래3번 AVOID 실패2장면의 마지막 정상 경로 이후 접촉 계측을 별도로 진행 중. 아래00:27/28의 ASMC 실행 중 표기는 당시 이력이다.

### 2026-12-08 00:57 KST — AVOID 추가 접촉 계측 완료·규약 변경 전 대기

- 3회/학습2장면/418tick 추가 계측 완료. episode66 원본167tick, episode130 원본122tick·후보129tick의 저장 trace가 직전 진단과 바이트 동일하다. 새 학습0·후보 미채택. 기준 HEAD759a421b/refactor/yuntae_261203 위 미커밋. 학습 당시 source와 다른 파일은 공통 physics를 추출한 `src/autonav/environment/womd_control/environment.py` 1개이며 원본 소스불변으로 보고하지 않는다. 현재 재현 동일성으로 별도 검증했다.
- episode66: 마지막 NEW131tick(1.40m/s),132~133 REUSED,134부터 운동 한계 실패와 제동,138tick 정지.167tick 후방 차량5와 충돌. reactive rear는 끝까지 미선정이다. 기존 후보도 trace 동일·보정0회였으므로 이번에는 후보를 중복 실행하지 않았다. 생성 보정의 비개입과 기록 재생 차량의 비반응성을 구분한다.
- episode130 원본: 마지막 NEW109tick, 이후 통로 예측 거절·재사용·제동 뒤122tick CORRIDOR_VIOLATION. 후보: 보정8회, 마지막 NEW125tick.120/121tick의 주변 최대 속도37.6118m/s로 요구 sweep간격1.9007ms<지원2ms,123tick도1.9191ms라 UNRESOLVED_SWEEP.126~128tick은 곡률변화율0.5017/0.5207/0.7199>0.5 등 운동 한계 위반.129tick ego0.952m/s에서 후방 차량72와 충돌했으며 반응형 rear 활성화는127tick으로 늦었다. 단일 원인이나 전체 해결로 단정하지 않는다.
- 원본 지도/관측 재검토: 고속 객체66은 해당119tick에 ego약39.1m 거리에 실제 관측된다. 이를 임의로 삭제하거나 먼 객체라며 안전 검사에서 빼지 않았다. 현재 문서 `docs/architecture/womd-control.md`의2ms미만 거절은 실제 구현과 일치한다.
- 로컬 근거: `outputs/ppo_sac_avoid_failure_audit/contact-replays/audit.json`, 각 `contact-audit.json`, 후보의 `check-details.json`. 대시보드 완료 진단과 기존 실패 기록을 보존한다. 안전 임계값·PPO/SAC 가중치·반응형 차량 규약 변경0.
- 다음 제안(미채택): 기존2ms 기본값을 유지하고1ms까지 더 촘촘히 실제 검사하는 별도 비교. 충돌/도로/운동 한계는 유지하며, 그 아래 요구 간격은 계속 거절한다. AGENTS.md8절에 따라 해당 규약 비교 변경만 사용자 확인 요청. 이 변경만으로 후방 충돌/운동 한계가 해결된다고 약속하지 않는다. 전체 Rule-Based 적합성·독립test·3번 실패 수정 완료·4번 정식 우월성 결론은 미완료.

### 2026-12-08 00:57 KST — 모든 진단 실행 종료·남은 결정

ASMC20조건/19장면 진단·영향3조건 재검사·AVOID 추가3회/2장면 접촉 계측은 모두 종료됐다. 현재 학습/평가 프로세스는 없다.1번 지도 어댑터와2번 native 실행 연결은 실제 실행 확인 범위이며 K-City MERGE/동적 임무 대응은 남는다.3번은 실패 원인을 추가 확인했지만 수정 합격은 아니고,4번은 비교 보고서 작성까지 진행했으나 DESCRIPTIVE_ONLY다. 상세03.

우선 확인 요청: 2ms 미만 무조건 거절을 기본값으로 유지하면서, 별도 비교에서1ms까지 실제 검사하도록 허용할지. 근거는 episode130의 요구1.9007ms·주변37.6118m/s와 후보 `check-details.json`이다. 이는 안전 거리/물리 한계를 완화하는 제안은 아니지만 기존 문서화된 검사 간격 규약의 비교 변경이므로 AGENTS8절 동의가 필요하다. 미승인 상태에서는 코드/규약을 바꾸거나 비교 실행하지 않는다.

허용 시 원본2ms/비교1ms의 동일 상태·원본/후보 장면 재현과5행동 회귀를 먼저 확인한다. 후방 반응 차량 선정 조건 변경은 별도 문제이며 자동 변경하지 않는다. 정식 Rule-Based 비교에는 ASMC 원본이 지원하는 임무 범위와 공통 종료 판정을 확정하고 필요한 양쪽 재평가가 남는다. 새 학습으로 문제를 덮지 않으며 성능 우월성·독립test는 미입증. commit/push0. 아래는 이전 시점 이력이다.

### 2026-12-08 01:10 KST — 사용자 승인으로 1ms 비교 착수

사용자가 남은 세 묶음 작업의 연속 진행을 승인하여1ms 별도 비교를 시작했다. 기본2ms·충돌/도로/운동 한계·후방 반응 규약은 유지한다. `safety/trajectory.py`의 scoped 비교, 정식 `evaluation/recorded_failure.py`와 `python -m scripts ppo-replay`, PPO 평가의 `--minimum-sweep-interval` 및 비교축 sweep을 추가했다. 설정은 실행 보고서에 명시하고 기본 채택과 분리한다.

현재 `outputs/ppo_sweep_reference_run`(2ms)와 `outputs/ppo_sweep_fine_run`(1ms)에서 동일 학습 episode130·seed130·동일 경로보정 후보·SAC고정으로 실행 중. 기록 행동 prefix 이후 경계가 달라지면 동일 학습 PPO greedy를 사용하며 자발적 정책 성능과 구분한다. 실행 중 입력·소스 변경을 검사한다. 관련26검사/웹 Python8·JS10통과, dashboard 진행 표시 반영. 성능 결과는 아직 없다.

별도 범위 질문: ASMC 원본 판단을 유지한 공통 지원 범위 비교인지, 원본 판단을 확장하는5행동 전체 비교인지 확인 중이다. 지원 기준은 결과에 따라 장면을 골라내지 않고 지도·입력 계약으로 고정하며 전체 미지원/실패 결과도 보존한다. 현재 HEAD759a421b/refactor/yuntae_261203 위 미커밋, commit/push0. 아래00:57의1ms 승인 대기는 이번 사용자 지시로 해소됐다.

### 2026-12-08 02:00 KST — WOMD ASMC 확장 및 정식 보정 검증 진행

사용자는 ASMC를 WOMD 인지 입력에 맞춰 판단하도록 확장하는 방향을 확정했다. 4조건(3장면) 입력 점검 범위를 최종 비교 대상으로 채택하지 않는다. 원본 native 판단/경로 및 공통PD를 유지하되 WOMD 운동 관측 이력, 동적 판단 route ID, 정지표지/신호 통제, 합류 구간/거리 좌표를 연결했다. 확장분이 있으므로 무수정 원본 ASMC라고 표현하지 않는다.

- 1ms episode130: 기존2ms129tick COLLISION→128tick ROUTE_GOAL/128검사OK. episode66은1ms만으로167tick COLLISION 유지. LP 성공 뒤에도 full footprint가 경로 끝 도로 밖으로 나가는131~133tick을 확인했고 동일 제약 보정3상태 모두OK. 실제 feasible-LP 보정은196tick RECORD_END, NEW187/EMERGENCY8/REUSED1, 보정23회, 입력불변true. 목표 성공·PPO학습 개선이 아니다.
- 2ms/1ms 각각4장면9회 회귀: COMPLETE1040tick, 목표7/TASK_LOST2, 충돌·이탈0, 보고 지표 차이0. `outputs/ppo_sweep_behavior_comparison/report.json` MATCHED_DEVELOPMENT_COMPARISON.
- 보정 후보를 `planning/references/sac_footprint_refinement.py`로 정식 이관했다. 기본 비활성 비교 옵션이며 기존 LP 실패 때 이동 방향 heuristic 재시도, LP 성공/full footprint 실패 보정 모두 기존 전체 검사 합격을 요구한다. 이전 저장3상태와 정식 helper 출력오차0. 기본2ms 유지, 후보 미채택.
- ASMC native 합류 입력 검사에서 raw/native station 차이,1점 표시,공통 끝점 연결 누락,공유 곡선 경계 샘플링으로 생긴 raster 틈을 확인했다. 공통 규칙대로 측정 끝점·raw 경계 꼭짓점을 복원했고 native MERGE 선택/접수까지 확인했다. 정지표지·합류 조건11/18 40tick smoke COMPLETE/TICK_BUDGET2, 실제event0, 입력불변true. 합류는20tick 중native경로 거부18로 성능 합격이 아니다.
- 관련69검사, 별도reactive/map35검사, 웹JS10검사 통과(중복 집합 합산 금지). 웹 옵션·WOMD확장·실행 발견 표시 갱신, 서버 미실행.
- 현재 `outputs/asmc_womd_development_run` 전체20조건, `outputs/ppo_footprint_avoid{66,130,141}_run` 정식 재현, `outputs/ppo_footprint_behavior{,_reference}_run` 9회 짝회귀 진행 중. ASMC 중간3/5/6조건에서 route 입력/단일점 참조 오류가 발생해 `outputs/asmc_womd_input_audit`로 원본 예외를 보존하는 계측 재현을 시작했다. 실행 중 소스는 수정하지 않는다. 완료/우월성 미판정.

기준 HEAD759a421b4cb02ccf593f548038dd93c1811e7991/refactor/yuntae_261203 위 미커밋. 과거 native 소스보관 `outputs/asmc_pd_baseline_review/womd-adaptation-before.tar.gz`, SHA2569e86e090ca092c674d8eaeba7a0b8b7d22767c3363eb4f9e9c2390ebfd341c70. 노션02/03에 구현·결과,04에 사용자 방향 확정,첫화면에현재상태를 저장 후 재확인했다. 새 학습·commit/push0.

### 2026-12-08 02:42 KST — ASMC 제어 입력·거리 좌표 수정안과 전체 비교 실행

- 사용자 확정은 WOMD 인지 입력으로 ASMC를 확장하는 방향이다. 대상20조건·19장면은 유지한다. 기준 HEAD759a421b4cb02ccf593f548038dd93c1811e7991 / refactor/yuntae_261203, 미커밋.
- 첫 정식 전체 `asmc_womd_development_run`은1663tick, 목표4/ADAPTER_ERROR11/기록종료4/충돌1. 조기 오류로 낮아진 충돌을 개선으로 해석하지 않는다.
- 원인 재현: 동일 경로에서 source_link만 바뀌는데 mapped_route 재구축해 prefix를 잃음; native 한 점 STOP_TRAJECTORY를 일반 경로로 거부; native 속도 -2.842170943040401e-14 입력을 원본도 거부하지만 어댑터는 실행 중단. 원본 MessageConverter/Control의 거부·정지 처리를 공통 제어에 연결하는 수정안을 준비했다. 음수 속도를 정상 경로로 보정하지 않는다.
- `asmc_womd_input_audit/validated-input-run`과 `staged-formal-run`은2547tick·20조건 완료, 목표5/충돌6/기록종료9, 오류0. 모든2547tick의 ego/제어/source/event 일치. staged 실행의 실제 거부 참조1회는 비상제동하고 이어 실행했다. 첫 한 조건 점검은 인덱스16을 선택해 미완료 조건15와 달랐으며, 최종 전체 실행으로 조건15의88tick 충돌을 확인했다. 중간 실패·오선택 점검은 보존한다.
- 정지 거리 좌표 재검토: 공통 route와 native behavior RouteManager 시작점 차이가 최대36.65256697784501m. `stop-coordinate-audit.json`은8조건의 관측값을 기록한다. 새 수정안은 세계좌표 command_xy를 native RouteManager에 투영한 station으로 정지 우선순위를 비교한다. `stop-coordinate-fix/run` 전체2547tick 결과 수는 같고 조건7 마지막3tick 정지 목표와 실제 주행이 달라졌다. 수치 오류 수정과 성능 개선을 구분한다.
- 공통 종료 규칙: 과거 ASMC는 MAP_COVERAGE_EXIT 후 계속 달려 조건10은107tick 지도 범위 이탈 뒤149tick 충돌, 조건19는154tick 이탈 뒤156tick 기록종료였다. 준비한 `formal-protocol-fix.json`은 공통 실제 실패 우선순위로 종료하고, accepted native MERGE의 source+target 통로는 공용 LaneChangeCorridor로 연결한다. `common-protocol/run`에서 분리된 메모리 수정안 검증 중. 실행 중 PPO source는 아직 수정하지 않았다.
- native MERGE 관측 전용 bridge 결과: 전체46tick 물리 trace 유지. 최초 후보는 candidate_collision, 이후 rear_gap_ttc_or_required_braking/no_safe_corridor_maintenance 등이 기록됐다. failure_reason2는 FAILURE_GENERATION이다. 합류 선택·접수·실패 실행을 확인한 것이며 합류 성공은 아니다.
- 정식 footprint 전후9회 회귀는 양쪽1040tick·목표7/대상유실2·충돌/이탈0. `ppo_footprint_behavior_comparison/report.json` MATCHED_DEVELOPMENT_COMPARISON. 처음 CLI에 report.json을 잘못 전달한 호출은 실패했고 올바른 run 디렉터리로 재실행했다.
- PPO 전체 평가를 시간 절약을 위해 고정 분할했다. `ppo_womd_comparison_run`은 입력·source 불변을 확인하며 SIGINT/INTERRUPTED로 보존. 완료 처음5조건만 재사용하고 진행 중6번째는 고정5:10 구간에서 재실행. 나머지10:15/15:20과 함께 세 CLI 실행 중. `ppo_womd_partitions/plan.json`이20조건 전체와 분할을 보존한다. `assemble.py`는 source/model/seed 및 전체 tick/decision/mask/terminal 정합·20조건 중복/누락 검증 후 별도 결과에 집계한다. 중단 원본의 상태나 해시를 덮어쓰지 않는다.
- 수정안 회귀13검사 통과, 변경 웹10검사 통과. 웹에 공통 종료 기준·잘못된 참조 제동 횟수 표시 추가. 서버 시작/재시작0, 새학습0, commit/push0. 전체 PPO 분할 종료 후 staged sha 확인→정식 source 적용/native bridge 빌드→관련 검사→ASMC20조건 정식 실행→비교/제한 사항 정리가 남는다.
- 모든 outputs 경로는 로컬 산출물이다. 분리된 runtime patch/관측 bridge 실행을 현재 정식 파일 실행으로 표현하지 않는다. 노션03에 연결 오류, 첫 화면/04에02:40 진행·재개 지점 기록 및 재조회 확인. 기본2ms/footprint 미채택, 독립test·전체 우월성·추가학습 개선 미입증.

### 2026-12-08 03:07 KST — 정식 적용·20조건 개발 비교 최종 확인

이번 입력 수정·AVOID 진단/회귀·20조건 개발 비교 실행은 종료했다. 연구 목표인 전체5행동 우월성·독립test 성능은 미입증이다. ASMC는 WOMD 입력에 맞춘 확장 기준선이며 무수정 원본으로 표현하지 않는다.

| 종료 결과 | PPO–SAC | WOMD ASMC–PD |
| --- | --- | --- |
| 목표 도달 | 7 | 5 |
| 충돌 | 0 | 5 |
| 지도 범위 종료 | 0 | 2 |
| 대상 유실 | 2 | 0 |
| 기록 종료 | 11 | 8 |
| 실제 tick | 2671 | 2503 |

- 분모20조건/19고유장면, seed0, validation. 같은 raw scene/start/SHA·공통52소스·환경설정·주요 패키지 일치. 양쪽 도로 이탈/신호/정지표지 위반0. 기록 종료를 목표 성공으로 세지 않는다.
- PPO는 처음5조건+고정3분할을 조립해 canonical paired report 판독기로 모든tick/decision/mask/terminal·중복/누락 검증. `outputs/ppo_womd_comparison_complete/assembly-verification.json` VERIFIED. 순차 원본은 INTERRUPTED로 보존하고 부분6번째는 같은 입력으로 재실행했다. 재사용한 완료조건을 독립 장면으로 늘리지 않는다.
- 정식 source6파일 적용/native bridge 재빌드 후 `python -m scripts asmc-pd --reference-report outputs/ppo_womd_comparison_complete/report.json --limit 0 --max-ticks 0 --output outputs/asmc_womd_comparison_run` 실행. COMPLETE20조건2503tick, 오류0, 전체/조건별 source·native·설정·생성 입력 불변. `formal-source-verification.json`에서 수정안2503tick의 ego/제어/source/event/command가 전부 일치함을 확인했다.
- 공통 지도 종료 이전 ASMC2547tick·충돌6에서 충돌5로 감소한 것은107tick 지도 범위 종료가149tick 충돌보다 먼저 적용된 영향이다. 조건19도154tick 범위 종료가156tick 기록종료보다 먼저다. 종료 전2503tick 물리 prefix 모두 동일하므로 이를 회피 성능 개선으로 부르지 않는다.
- `outputs/asmc_ppo_womd_comparison/report.json`: DESCRIPTIVE_ONLY, common_physical_terminal_protocol=true, shared_world.matched=true. 실제 MERGE 수락46tick·공통후속284와 접근차선278·reactive rear 대상 대응이 확인돼 초기 입력 미확인2항목을 해소했다. native 합류 성공이나 전체행동 기준선 적합성으로 확대하지 않았다. `interpretation.json`에 실제 행동 분포/마스크 기회·범위 한계 기록.
- PPO 선택은 FOLLOW374/KEEP126/STOP3=503회. MERGE 가능1시점/1조건, AVOID 가능13시점/4조건에도 자발선택0. `ppo_execution_change_audit.json`: 이전 학습후20조건 지표 차이0, action/mask/logit503행 차이0, 이번전체 footprint 호출0. 2ms→1ms+footprint 묶음 변경의 관찰 결과이며 단일 원인 성능 기여나 추가학습 개선을 주장하지 않는다.
- AVOID 정식 진단130은128tick 목표,66은196tick 기록종료,141은155tick 기록종료. 기록 행동 prefix를 포함한 실패 재현이며 이번자발20조건과 다른분모다. footprint 전후9회 회귀는 각각1040tick·목표7/대상유실2, 충돌/이탈0으로 동일. 기본2ms와 footprint 미채택 유지.
- 관련정식58검사 통과, 이후 비교 분석 함수3검사·웹10검사 통과(중복 집합). 마지막 비교 함수는 ASMC 종료 뒤 적용했다. runtime 당시 source해시는 그대로 두고 분석 코드 SHA는 interpretation.json에 저장했다. `git diff --check` 해당파일 통과. 웹 실제JSON의2671/2503tick·분할집계·공통입력일치·활성평가0 대조 확인. 실제브라우저 재생/서버재시작은 미실행.
- 기준 refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991·미커밋. 새학습/commit/push0. 이전 source183파일/bridge는 `pre-application-source.tar.gz` 및 SHA목록, 정식 적용본은 `formal-review-fix.json`, 종료후비교도구는 `comparison-coverage-fix.json`으로 연결해 복원 가능하게 보존했다. outputs 경로는 모두 로컬이다.
- 다음 연구 단계: 마스크가 열린MERGE/AVOID 시점의 점수·관측·보상 진단, 성능 결과를 보기 전 미사용 장면 고정, native AVOID/실제성공합류/완료규약 대응 검증. 임의로 기본규약/학습예산을 바꾸지 않았다.
- 노션 첫화면·02구현·03결과·04다음작업에03:04최종상태 저장 및 재조회 확인. 이전 결과·실패·중단 이력 보존, 최신기록 중복없음. URL은 프로젝트 AGENTS.md의 정확한 기존4페이지를 사용했다.

### 2026-12-08 03:29 KST — 선택 희소성 진단과 미사용 장면 사전 선정

사용자가 남은1~3단계 연속 수행 승인. 기준 refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋, commit/push0. 학습8192결정 재분석: FOLLOW6270/KEEP1721/STOP170/AVOID25/MERGE6. GAE 복원상 AVOID22/25 음의 정규화advantage. 같은 현재 초기관측28조건을 원본 및업데이트1~4로 검사(주행0): MERGE가능1조건,AVOID7조건. 가능조건 평균선택확률 MERGE2.985%→0.420%,AVOID3.943%→0.231%,greedy변경0/28. MERGE6선택은 모두같은21f584ad2dd5d7b8의tick5,실행45tick,최종RECORD_END. 서로다른상태/지속시간의행동평균은인과적우열이아님. 전체학습마스크미기록으로그분모는복원불가.

실행 로컬 outputs/ppo_selection_followup/{initial_policy_audit.py,initial-policy-audit.json,training-action-audit.json}. 실제 학습/평가 실행 변경 없이 runner에 mask/logits/probabilities/policy_update/start_frame와available/selected분모 기록을 추가, 웹collector/UI동기화. 기존실험미기록은0으로꾸미지않음. 테스트명령 `OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true /home/autonav/miniconda3/envs/its-merge/bin/python -m pytest tests/training/test_ppo_training.py tests/training/test_ppo_sac_dashboard.py -q`:15passed26.19s. Node10passed. 새WOMD학습0;합성테스트의2결정학습은실제추가학습과구분.

scripts/dataset/freeze_ppo_comparison_cohort.py는정책결과를보지않는선정진입점. 기존JSON12373개에서기록scene/group ID15721개제외,원본hash검사. 최초900이아닌990~999shard721record에서일반8만확보,MERGE/AVOIDquota미달. 이최초prefilter는base설정,실제reset은development설정으로서그제한을보존한다. 최초selector-source.py/plan.json/report.json변경안함. 아직성능실행전,별도보충계획은900~989shard/development동일prefilter/reset/일반0/MERGE2/AVOID2로선정중(outputs/ppo_unseen_lateral_cohort). 최초8은유지. 알려진기록만배제하며지리그룹/미기록노출불명이라독립test아님. 03노션에단계결과저장후재조회확인.

### 2026-12-08 04:13 KST — 미사용10장면 평가·선택 진단·실행 연결 수정

새 일반8/AVOID가능2의 update-000004 자발평가 완료: 목표3/충돌3/기록종료4,1323tick. 알려진 train/raw/group 기록과 중복 없지만 개발 validation, 독립test 아님. MERGE보충 quota2는 미확보. `outputs/ppo_unseen_{general,lateral}_run` 원실행/오류와 선정 근거 보존.

`outputs/ppo_unseen_failure_diagnostic`은 실제 PPO 충돌5561400d18380a96(161tick),fee3128d7a67af59(94tick)를 재현했다. 동일255tick의 경로 후보·검사·물리입력·종료 일치(`counterfactual-verification.json`). fee 시작에 첫AVOID만 지정하면48tick ROUTE_GOAL/AVOID완료1. 한 상태에서 선택 문제 근거이며 자발학습 개선이 아니다. 두 자발실패 모두 후기 KEEP만 가능, 곡률/곡률변화율 거부 후정지; 세번째충돌/전체해결 미확인.

정식 training/ppo/{configuration,runner}.py, 학습CLI, 평가CLI/prepare에 명시1ms/footprint trial 전달과 checkpoint 평가조건상속 추가. 기존기본2ms/footprint비활성, PPO hyperparameter/보상/SAC고정 유지. 실제새학습 전 source보관 `before-runtime-application.tar.gz`, 적용목록 `runtime-application.json`, 최종준비 `training-final-prepared/report.json`. 이전준비는 이후소스변경으로 오래된 plan이므로 실행하지 않는다. 초기모델 원본best021+새optimizer에서1update2048결정 계획이며 이전4update exact resume가 아니다. 같은실행조건 새/기존4update 고정10장면 비교를 `train_and_compare.py`에 연결. 학습이력/예산 차이가 있으므로 학습개선의 단일원인 비교로 표현하지 않는다.

ASMC 새624c7676cad52e78/start42 실패는 공유 measured connector의 차선분류누락·native target 마지막공동후속오연결·PREPARE수락을 실행으로 오해한 adapter가 원인. merge_missions.py의실제공유polygon분류/target공동후속, traffic_input.py의COMMITTED4/EXECUTING5만측방corridor전환으로수정. 전체physical road union/raster 유지. 단일조건실제156tick RECORD_END/오류0/전체WAITING으로서합류성공아님. 기존03:07의accepted MERGE46tick을실제실행으로해석하지않도록 comparison이accepted/preparing/active를구분,웹동기화. 기존source/실패해시를덮어쓰지않음.

실행 `OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true /home/autonav/miniconda3/envs/its-merge/bin/python -m pytest tests/training/test_ppo_training.py tests/training/test_ppo_sac_dashboard.py tests/integration/asmc/ tests/test_architecture.py -q`:79passed47.79s. 비교해석수정후별도11passed0.04s(중복집합),Node10passed. 관련git diff --check통과. 실제브라우저/서버재시작미실행.

수정native 새10조건 완료: 목표2/충돌4/기록종료3/지도범위종료1,1088tick,오류0. `asmc_unseen_{general,lateral}_verified_run`/`asmc_ppo_unseen_{general,lateral}_verified_comparison` 보존. 기존20조건 `asmc_womd_lifecycle_verified_run` 회귀진행중. source동결, 새학습아직0. 기준refactor/yuntae_261203/HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위미커밋,commit/push0. 노션02/03에04:11단계기록저장후재조회확인.

### 2026-12-08 04:17 KST — 전체회귀 종료·실제 PPO 재학습 및 자동비교 시작

기존20조건 native회귀 COMPLETE2505tick, 목표5/충돌5/기록종료8/지도범위종료2,오류0,입력불변true. 이전2503tick과결과수동일; a7ca30004525fc17/start10의충돌시점46→48tick만종료지표차이. `native-lifecycle-regression.json` 및 `asmc_ppo_womd_lifecycle_verified_comparison` 보존. MERGE48tick 모두준비/대기,실행/완료0; 과거수락46tick을실행성공으로읽지않는다. 새10장면 PPO선택 KEEP145/FOLLOW117/STOP2,AVOID가능3/MERGE가능0에도둘선택0(`unseen-policy-action-audit.json`).

웹상단작업수0·실제native카드는RUNNING인불일치를확인했다. `src/autonav/paths.py`에정식 ASMC/실패재현 진입점2개의위치를등록,공용process발견에반영했다. 실제평가모두종료뒤수정. canonical entrypoint/architecture14검사2.03초통과. 이수정후최종 source181개/input39개해시검증을갱신준비 `training-frozen-prepared/report.json`으로수행. 과거두prepare는당시source인채로보존,현재실행에사용안함. 동결소스 `frozen-runtime-source.tar.gz`/SHA목록보관. source/application 기록별기준혼동금지.

04:17:07 KST 사용자연속진행승인으로자동연결실제시작. orchestrator PID571561,학습 PID571562,실행식별/시작tick/hash는 `learning-launch.json`. 현재 `learning-pipeline.json` RUNNING/TRAINING 및 `outputs/ppo_sac_execution_retraining_run/report.json` RUNNING확인. 실제명령 `python -m scripts ppo-train train --updates 1 --seed 0 --current-lane-bounds-trial --minimum-sweep-interval 0.001 --footprint-refinement-trial --output outputs/ppo_sac_execution_retraining_run` (its-merge절대Python, OPENBLAS_NUM_THREADS=1/JAX_PLATFORMS=cpu/JAX_ENABLE_X64=true). 원본best021+새optimizer,train28조건27장면,1update2048결정,고정SAC,독립test아님. 완료/주행개선미판정. 이전평균6.1시간/update이며새실행시간보장은아니다.

연속프로세스는학습완료후해시/파라미터변경/SAC불변을검사하고 `ppo_{reference,retrained}_{general,lateral}_run` 4평가→각짝비교→검증native비교→선택/가용/행동완료분모와한계집계를자동실행한다. 상태/에러는learning-pipeline.json,진행은learning-pipeline.log,학습상세는execution-retraining.log. 입력변경/실패시FAILED로보존하며미완료를성공으로표시하지않는다. 성능비교모델은미리정한유일업데이트이며실패장면배제없음. 현재core수정금지. commit/push0.

04:18 실제36tick/7결정/update0·학습PID571562 확인. 웹snapshot process_alive=true/RUNNING·상단training1개 확인. 노션첫화면/04에실제시작·자동순서·training-frozen-prepared를저장후재조회,03에04:19최종비교/회귀·시작기록저장후재조회확인. 02의04:11구현기록보존. 추가학습완료·우월성아직미판정.

### 2026-12-08 04:50 KST — 제출용 결과 확정 마감

사용자마감은2026-12-10 목요일00:00 KST(수요일밤종료)까지최종결과확보,목요일포스터제출이다. 04:49학습169/2048결정·1006tick·update0·RUNNING,마감까지43.2시간. 누적속도단순추정학습잔여6.1시간+평가시간이며보장아님. 목표일정:12/8 15시현재학습/비교1차결과→12/9 정오까지근거기반수정·재검증/포스터구조병행→수요일정오제출실험고정→18시그림·표·결론확정→22시포스터검토완료목표(자정까지2시간여유). 추가연구수정/포스터제작은현재자동연결스크립트에포함되지않는다.

검증된개발비교/한계정리는마감내가능성이있으나모든5행동성공·독립test·통계적우월성이나완벽한개선은보장불가. MERGE/AVOID선택개선이핵심위험. 고정장면의실패를제외하지않고기존20조건/새10장면/강제진단분모분리. 학습/평가도중core수정금지,규약변경승인원칙유지. Goal도구목적은기존4일통합/비교준비이며status는과거blocked로남아있음. 실제학습연속실행과구분하며Goal메타데이터를재개/완료했다고보고하지않음. 노션04에마감/목표일정/범위저장후재조회확인: https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32 . 이번실행변경/재시작/commit/push0.

## 2026-12-08 12:40 KST — 재학습·자동 비교 종료, 주행 개선 미확인

사건시각: 학습10:06:00,전체비교10:28:32 KST 종료. 12:38~12:40 보고서/로그 재확인. learning-pipeline.json은 COMPLETE_NOT_PERFORMANCE_QUALIFIED,5개하위프로세스 returncode0. 현재이연결의실행작업없음. PPO2048결정/16103tick/1update,SAC0update,source/input/SAC불변true. 원본best021+새optimizer에서학습,기존4update연속재개아님. 가중치hash변경확인. PPO optimizer41step 후KL보호조기종료(kl_at_stop0.0319065),보고상1update예산완료이며장애중단아님. 학습중선택KEEP458/FOLLOW1535/MERGE2/AVOID9/STOP44,가능분모각2048/1556/4/321/555. footprint보정231회. 샘플링학습선택을greedy평가성공으로해석하지않는다.

고정10고유장면(일반8·AVOID가능2),seed0·개발validation: 기존4update PPO와새1update PPO 모두목표3/충돌3/기록종료4,각1323tick. ASMC목표2/충돌4/기록3/지도종료1,1088tick. 두PPO는KEEP145/FOLLOW117/STOP2,MERGE/AVOID0으로동일. 비교264결정의logits는모두달라졌지만최종행동변경0. 두계층짝비교 MATCHED_DEVELOPMENT_COMPARISON,comparable=true,changed_axis=true,reasons빈목록. 가중치가실제로갱신되고새모델도평가됐지만이10장면에서주행개선은확인되지않았다. 전체5행동·독립test·통계적우월성미입증.

AVOID가능3결정의softmax확률: 기존4update0.310/0.437/0.389%→새모델4.012/2.880/3.595%. 동시에FOLLOW95.35/96.75/95.86%여서greedy선택유지. 학습이력/예산이달라원본대비인과적학습개선으로확대하지않는다. 실패fee장면도AVOID확률0.389→3.595%지만FOLLOW선택·충돌유지. 강제AVOID진단목표도달은별도근거로보존.

로컬근거: outputs/ppo_sac_execution_retraining_run/report.json 및 checkpoints/update-000001, outputs/ppo_selection_followup/{learning-pipeline.json,retraining-choice-audit.json}, outputs/ppo_retraining_{general,lateral}_comparison/report.json. 체크포인트/실패/기존결과보존. 다음은추가학습을반복하기전희소행동보상·확률/학습진행분석과포스터용현재검증결과정리. 12/10 00시마감유지,이번확인에서새학습시작안함. 기준refactor/yuntae_261203/HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위미커밋,commit/push0.

노션 첫화면·03·04 저장 후 재조회 확인. 실제 재검사로 가중치 변경 및 paired report/264개 결정 로그를 대조했다. 과거 수치·실패 기록 보존, 새 학습·코드 변경·commit/push0.

## 2026-12-08 13:34 KST — 학습 신호 감사·실패 재생·포스터 근거 자료

기준 refactor/yuntae_261203/HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋. 새 학습/commit/push0. 학습·안전·보상 규약 변경0.

`scripts/diagnostics/analyze_ppo_training.py`로 2048결정/16103tick의 보상·discount·GAE·float32 정규화·mask/logp 재구성 검증. 28훈련+10개발 동일 초기관측에서 원본/기존4update/새1update 총114추론(물리step0), 원본→새 greedy변경0/38. MERGE훈련 초기확률 평균2.985→1.006%(가능1조건), AVOID훈련3.943→2.892%(7조건), 개발4.873→3.804%(2조건). 이전4update보다 높다는 사실과 실제 출발 원본 대비 개선을 구분한다.

AVOID9개 모두 normalized advantage 음수(6개 raw양수→음수), MERGE2개도 양수→음수. rawGAE 평균1.273474/std2.866459. 기존 중심화 계산으로서 정규화 오류/제거 효과 입증 아님. AVOID기대선택9.7117/실제9, MERGE가능4결정은1장면. 원본/현재 reward /100 동일, 단순100배누락 근거 없음. episode9/98/101은 회피완료보상 후 KEEP 충돌이 앞선 AVOID의 장기신호에 포함됨; 보상귀속 오류로 단정하지 않는다.

로컬 `outputs/ppo_retraining_selection_audit/verified/{report.json,decisions.jsonl,credit-assignment-cases.json,analysis-source.py}` 보존. 처음 두 분석 실패(원본proto경로 미해결/NumPy bool JSON 직렬화)도 보존. full audit 후 replay도구 변경은 원소스 `recorded_failure_before.py`와 `post-analysis-provenance.json`에 구분; 과거 hash 수정0. `log_recheck/report.json`의 updates/lateral_decisions 원audit과 동일. 현재 분석기는 실제 불러온 의존/learner/returns 변경을 거부하며 무관한 과거소스 차이는 명시 기록한다.

`recorded_failure.py`의 update-000004 하드코딩을 실제 report.latest_checkpoint/model_identity 또는 원본plan checkpoint/specification으로 수정. 실제 plan의 current_lane_bounds_trial 사용, 관련입력hash 포함. 웹 collector/화면은 기록 경계 이탈 시 초기/해당실행 학습정책 fallback을 구분. 테스트 `tests/training/test_ppo_sac_dashboard.py tests/test_architecture.py` 19passed, Node `tests/web/test_ppo_sac_dashboard.cjs` 10passed, 관련 diff --check 통과. 브라우저/서버재시작 미실행.

실제 재생 명령: `OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true /home/autonav/miniconda3/envs/its-merge/bin/python -m scripts ppo-replay --training outputs/ppo_sac_execution_retraining_run --episode 9 --minimum-sweep-interval .001 --footprint-refinement-trial --output outputs/ppo_retraining_postavoid_replay`. 13:26:35~13:30:49 KST, scene3164f239951863c2/start2/seed9,195tick COLLISION,exact_recorded_trace=true,inputs_unchanged=true,학습0. 기록이탈 fallback 분기는 이번에 실행 검증되지 않음.

세부:172tick 회피완료 보상 추론(전용flag 아님),175KEEP,179첫 PREDICTED_OFFROAD(미래1.948초),180~195 KINEMATIC_LIMIT.185정지,195뒤쪽 actor1573 접촉. 처음 운동학거절이 제동원인이라는 해석은179tick 원로그로 정정한다. 후속은179tick 후보/측정도로/차선좌표 대조→원인수정 및 동일재생·비개입회귀→추가학습 필요성 판단. 임계값 완화/보상 변경 미적용, 전체 해결 미입증.

`scripts/visualization/prepare_ppo_comparison_figures.py --audit outputs/ppo_retraining_selection_audit/verified/report.json --output outputs/ppo_poster_evidence`로 그림5종(SVG/PDF/300dpi PNG),5쪽PDF,비교/확률CSV,한글index.html,evidence.json,생성기snapshot,전체ZIP 준비. 시스템/10장면결과/학습신호/동일관측확률/강제회피진단을 구분. 실제 수치·그림 시각검사·파일·HTML링크·ZIP CRC·원본/생성기hash 검증. 앞선 렌더도 review_before에 보존. 학교규격/저자 미정인 편집용 자료이며 최종 포스터/성능우월성 입증 아님. 사용자 지시에 따라 우선 규격독립 자료 준비 완료. 마감12/10 00시 유지.

노션 첫화면·02·03·04 저장 후 재조회로 13:34 상태·195tick 재생·자료 경로·과거 이력 보존 확인. https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4 , https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802 , https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1 , https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32 . 최종 대시보드 스냅샷 갱신 exit0, 포스터 파일·링크·ZIP·입력/생성기 hash 재확인 통과.

## 2026-12-08 14:04 KST — 추가 분석1~3: 종방향 제약 충돌과 회피 시점 검증

사용자 승인으로 연속 진행. 기준 refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋, commit/push0. 실제 새 학습0, 보상/안전/PD/정책 가중치 변경0.

상태 저장 진단을 `evaluation/recorded_failure.py` 및 CLI `--capture-tick`에 추가했다. JAX backend/cache와 raw scenario는 reset으로 재구축하고 나머지 수치 상태/selector 상태/실제 SAC proposal을 신뢰할 수 있는 로컬 pickle로 저장·복원한다. 두 저장 실패(178tick JAX compiled cache,0tick cache/proto)와 원소스는 `outputs/ppo_postavoid_path_capture{,_verified}`에 보존. 수정 후 `outputs/ppo_postavoid_path_capture_complete`는195tick COLLISION/COMPLETE,exact_recorded_trace=true,inputs_unchanged=true. 초기/178/179tick 후보와 선택경로 복원 오차0, 거절 이유 동일. 별도 그림분석 초기실패(area 없는 Route)도 로그 보존; 측정 polygon 자체를 사용하도록 진단을 수정했다.

`scripts/diagnostics/analyze_recorded_path.py` 격리 비교 결과: 178tick 기존 경로는 PD_REFERENCE_INFEASIBLE로 횡방향/차체 보정 전에 실패하여 SAC 원출력 사용. 3초 뒤 최소전진19.9080620745m > 최대19.3080829213m(차량/지도 여유 포함), 부족0.5999791532m. 7후보 중4예상이탈/3예상충돌. 차체 보정을 KEEP에도 연장한 가설은 효과0. 뒤차 생성 제약만 제외하고 완전한 최종 안전검사는 유지한 비교도4충돌/3이탈로 전부거절. 검사한 범위의 실패이며 모든2D행동의 충돌 불가피성 증명 아님. 가설 후보 미채택.

`outputs/ppo_postavoid_path_audit/{before_brake,after_brake,bound_conflict}/report.json`,그림 및 `earlier-avoid-evidence.json` 보존. 기존episode9/98/101에서 AVOID 최초가능115tick,실제선택140/125/115tick,최종충돌195/195/193tick. 원9와98/101의 전125/115tick 기록 전체키가 동일하다. 단순한 조기회피만으로 해결된다고 볼 근거 없음. 새 실행이나 독립장면3개로 계산하지 않는다.

정식 `sac_predictive_progress.ProgressEnvelope.conflict_witness`와 `longitudinal.py`, `command_reference.py`, `evaluation/sac/keep_progress_trial.py`에 충돌한 생성 제약의 시간·최소/최대·부족거리 진단을 추가. 계산식/solver/주행 후보 변경0. replay보고서/웹에는 상태저장건수·제약충돌틱수/최초틱 표시. 변경전 소스는 `outputs/ppo_postavoid_path_audit/before/`, before-hashes/diagnostic-change-before JSON 보존. Python 넓은검사353passed/4failed 중3건은 빈진단필드 추가에 따른 고정fixture 불일치여서 불필요한 필드를 제거(원본fixture변경0);1건은 기존중단시험의source_sha256누락을 실제 sourcehash로 보완. 영향범위 재검사34passed34.59s,웹10passed,관련diff --check통과. 실제브라우저/서버재시작미실행.

14:04 실행 중으로 기록: `outputs/ppo_postavoid_diagnostic_regression`에서동일195tick회귀, `outputs/ppo_origin_{initial,retrained}_part{0,1}_run`에서출발원본/새1update 비교. 기존 사전고정10장면(일반8+측방2)을 index짝/홀5개씩 나누었으며 제외/추가0. `fixed-ten-{manifest,provenance,part-0,part-1}.json`은로컬감사폴더. 모델별10고유장면·2모델20회,seed0·1ms/footprint/current-lane trial 동일. 새모델 최초CLI는 기본원본identity와의 체크포인트불일치로 실행전 차단; 모델자체 evaluation.json을 사용해 재실행했고 hash우회0. 초기실패로그 `/tmp/ppo-origin-retrained-{0,1}.log` 보존. 새모델 가중치 변경·추가학습0. 최종비교 및 추가학습 판단은 실행종료 후 기록.

노션 첫화면·02·03·04 14:04 단계 저장 후 재조회로 현재실행/원인/과거기록 보존 확인. 실행중 core/config 변경 없음.

### 2026-12-08 14:16 KST — 반응형 뒤차1대 규약의 적용 범위

진단 추가 후195tick 회귀 COMPLETE/COLLISION, exact_recorded_trace=true,inputs_unchanged=true. 제약충돌17tick/최초179tick. 실제충돌 actor1573은반응형아님:178tick 원로그와위치/속도완전동일(13.611m/s),반응형 actor1540은FOLLOW81tick활성화후유지(원로그대비34.515m차이,1.809m/s).1573만으로전진최소제약전체가재현됨. `reactive-rear-coverage.json` 근거. 이는 planning.md155~162의한대고정규약에맞는구현으로서버그라단정하지않음. 새차선뒤차추가/기존반응차유지제안은규약변경이며 `reactive-scope-proposal.json`에미승인/미구현으로정리,사용자동의질문을요청. 기존비교는계속진행. 추가학습·안전/보상/모델변경0.1573의IDM1회계산만한미적용probe도보존(물리0,초기속도사실상동일,성능효과미입증). 노션03/04에단계저장,재조회별도확인.

### 2026-12-08 14:22 KST — 1~3단계 분석·검증 종료, 성능 수정은 미채택

1. **원인 확인:** 회피 후 KEEP의 3초 전진 최소19.908m와 유한지도 최대19.308m가 충돌하여 종방향 경로 생성이 실패한다. 원출력 경로7개도 안전검사를 통과하지 못해 급제동·후방 충돌로 이어진다. 실제 충돌차1573은 반응형 제어 대상이 아니고, 원래 차선의1540만 계속 반응한다. 기존 한 대 고정 규약의 적용 범위 제한이다. 차체 보정 연장·뒤차 생성 제약 제외 비교는 효과가 없었고 채택하지 않았다.
2. **진단 수정과 회귀:** 실패 원인을 정확히 보고서/웹에 노출했다. 동일195tick 재생은 기존 기록과 정확히 일치, 입력불변 확인. 고정출력 fixture와5행동/중단처리를 포함한 영향범위 재검사34passed, 추가 비교·웹·구조검사35passed(집합중복 포함), 웹10passed. 초기 넓은 회귀353passed/4failed의 원인·수정은 위에 보존. 안전·제어·학습 기준과 주행 후보 생성 방식은 변경하지 않았다.
3. **재학습 판단:** 실제 출발 원본과 새1update를 사전고정10장면에서 같은 코드·seed0·1ms/footprint/current-lane 조건으로 비교 완료. 2분할×2모델 모두 COMPLETE, sources_unchanged/inputs_unchanged=true. 두 모델 모두 목표3/충돌3/기록종료4,각1323tick. 원본 비상제동164/검사거절184 → 새모델172/190. 원본KEEP147/FOLLOW117/STOP1 → 새KEEP145/FOLLOW117/STOP2, 양쪽MERGE/AVOID0. scene105f36304e73e471/start2의95tick에서KEEP→STOP, 원본에만100tick 선택1회가 있고 종료결과는같다. 264개 공통 **선택시점** 비교이며 분기 이후 관측까지 동일하다는 뜻은 아니다. 이전4update와새1update264개행동동일 결과와 구분한다. 이번 출발원본 대비 주행 개선도 확인되지 않았다.

근거 `outputs/ppo_postavoid_path_audit/origin-comparison.json` 및 `origin-comparison-part{0,1}.json`. 두 부분 모두 MATCHED_DEVELOPMENT_COMPARISON/comparable=true/changed_axis=true/reasons빈목록. 모델별10고유장면·20회실행을20독립장면으로계산하지 않는다. 개발validation이며 독립test/전체5행동우월성 미입증.

비교기 도구 수정: 같은 실제1ms/footprint 옵션이 CLI에만 주어진 원본과 JSON에있는새모델을 서로 다른 설정으로 오판했다. 실제 실행의 top-level 옵션은이미따로검사하므로 해당2개만JSON표현차이비교에서제외했다. 실행값차이·미기록nondefault·알수없는설정변경은계속거부한다. 오류재현2failed→수정후관련35passed. 실제주행4개가모두끝난후 `evaluation/paired_reports.py`만수정했고, 실행당시sourcehash/원본report는변경하지않았다. 변경전비교 DESCRIPTIVE_ONLY/different:configuration도보존했다. 현재 비교기hash는최종보고서에별도로있다.

저장상태 복원은 **정적 경로 검사 전용**이며 시뮬레이션/학습 중간 재개가 아니다. 반응형 runtime 재활성화를 복원하지 않으므로 반환 환경에서 physics step을진행하면안된다는docstring을명시했다. 이번snapshot비교와뒤차IDM1step미적용probe의physics step은0이다.

현재 이번 학습/평가/재생 프로세스는 모두 종료. 추가학습은 시작하지 않았다. 다음은 새 차선의 뒤차도 반응하도록 별도 비교하는 제안에 대한 사용자 결정이다. AGENTS8절과 planning.md155~162의규약변경이므로동의전실험교통코드/규약은미변경. 허용되어도먼저기존실패·비개입회귀·교통물리/소실검사를하고효과확인후새학습의필요성/예산을판단한다. 성공보장이나기본채택아님. 노션03/04의14:16저장내용은재조회확인했으며14:22최종상태동기화는별도확인한다. commit/push0.

## 2026-12-08 14:30 KST — 명령 차선별 뒤차 비교 승인·구현 착수

사용자가 “새 차선 뒤차까지 별도 비교 허용”으로 확정했다. 이전 14:22 제안 대기는 종료하며,
기존 교통 기본값을 유지한 별도 선택 범위 옵션·회귀·실패 재현을 진행한다. 새 학습은 하지 않는다.
이전 14:22 노션 4개 페이지 저장 후 재조회 및 대시보드 갱신(exit 0)을 확인했다.
코드 기준 `refactor/yuntae_261203`, HEAD `759a421b4cb02ccf593f548038dd93c1811e7991`, 미커밋.

### 14:32 KST — 실행·검증 기준 고정

- 47개 관련 검사, 21개 통합/수집 검사(중복 포함), PPO 추가 교통 학습 금지 검사1개, Node웹10개 통과.
- 실패 이력: 첫 검사5건 실패는 단일 뒤차 경로에서 불필요하게 lane_ids를 읽은 원인으로 수정.
  두 번째 검사1건 실패는 합성 fixture의 SimulatorState를 실제 PlanningAgentSimulatorState로 수정.
- 실제 replay: `ppo_lane_rears_episode9_run`, `ppo_lane_rears_episode98_run`,
  `ppo_lane_rears_episode101_run`; 동일 원본1장면, seed9/98/101, 새 학습0.
- 실제 회귀: `ppo_lane_rears_single_regression_run`, `ppo_lane_rears_multiple_regression_run`;
  각각4장면·9회, seed0, 원본 PPO/SAC 고정. 검사1ms·footprint/current-lane 옵션 동일.
- 별도 평가 설정과 승인은 로컬 `outputs/ppo_lane_rear_comparison_audit/`에 보존.
  원본 제안 JSON은 수정하지 않고 승인 JSON에서 hash로 연결했다. 실행 중 소스/설정 변경0.
- 대시보드에 새 교통 범위·선택 차량 표시, 기존 노션 페이지에 승인·실행 중 상태를 저장·재조회했다.

### 14:38 KST — 대표 실패3회 결과 및 기존 활성화 jerk 제한

- episode9/98/101은 모두 기존 COLLISION(195/195/193tick)에서 RECORD_END(각196tick)로 변경.
  같은 원본1장면의 기록 행동 반복이며 목표 도달·독립 test·정책 우월성으로 해석하지 않는다.
- 비상 제동18→1,17→0,15→0tick. 전진거리 충돌 진단0. 원기록과 첫 차이는173/174/173tick.
- 모두 기존1540 활성화81tick 유지, 새1573을172tick KEEP 차선672에서 추가.
  새1573의 실제 가감속/jerk 위반0(수치허용1e-3), 무효화/충돌/도로이탈0, 미선택 차량 위치오차0.
- 기존1540은 활성화 직후82tick jerk -26.419m/s³. 새 설정뿐 아니라 현재 실행 중인 기존 설정
  대조 재현에서도 같은 수치를 확인했다. 기존 구현의 이전 가속도 clip(-6,2)와 실제 로그
  가속도 차이로 인한 활성화 경계 문제이며, 새 차선 추가 효과와 구분한다. 이번 비교에서는
  IDM 수식·한계를 바꾸지 않았고 전체 교통 물리 검증 통과라고 주장하지 않는다.
- 근거: 로컬 `outputs/ppo_lane_rear_comparison_audit/failure-replays-audit.json`,
  `recorded-prefix-comparison.json`, `failure_comparison.png/pdf/svg`.
- 4장면·9회씩 회귀는 실행 중. 첫3건(동일11e6장면의 KEEP/FOLLOW/PPO)은 모두93tick 목표 도달.

### 14:48 KST — 회귀 분할 재실행과 중단 보존

- 새 교통 원래9회 실행은4건 완료 후 SIGTERM/exit143, Python 예외 없이 종료. 원인은 미확인.
  원본report는 RUNNING 기록 그대로 보존하고 `interruption.json`에 프로세스 소멸·완료분·
  전체 source/input hash 재검증(true)·부분5번째 폐기를 기록했다. 웹은 프로세스 부재로 중단 표시한다.
- 기존 교통은5건 완료 뒤 나머지 독립 장면을 동시에 검증하도록 명시적으로 SIGINT/exit130로
  분할했다. 보고서 INTERRUPTED, inputs_unchanged/sources_unchanged=true. 진행 중6번째 부분은 제외.
- 새 교통 남은5건은 middle(3)/stop(2), 기존 교통 남은4건은 avoid(2)/stop(2) 새 실행.
  동작 중간 상태 재개가 아니라 해당 에피소드 reset부터 재실행이다. 완료된 사례를 중복 집계하지 않는다.
- 명령·분할 이유·PID·로그는 로컬 `outputs/ppo_lane_rear_comparison_audit/`의 launch/partition JSON에 보존.
  `analyze_reactive_traffic.py --completed-only`는 중단 실행의 소스/입력을 확인하고 완료 episode만 집계한다.
- 기존195tick 실패 대조는 정확히 재현: COLLISION, exact_recorded_trace=true, 입력 불변.
  기존/새1540 활성화 jerk 모두26.419179m/s³. 상세 수식 근거는 `activation-jerk-boundary.json`.
- STOP 두 supplier는 모두187tick 목표 도달. 실제 기록의 반응형 뒤차 선택0이며 교통 개입이 없는 회귀다.

## 2026-12-08 14:53 KST — 승인한 차선별 뒤차 비교 완료

**결과:** 기록 실패9/98/101(같은 원본1장면)은 충돌3→0, 각196tick 기록 종료. 목표 도달은 아님.
비상제동18/17/15→1/0/0tick, 새1573 활성화172tick, 기존1540 활성화81tick 유지.
원본 대조195tick은 원기록과 정확히 일치하고 같은 충돌·전진거리충돌17tick을 재현했다.

**회귀:** 사전 고정4장면·9쌍(각1040tick)은 기존/새 모두 목표7·대상유실2, 충돌0.
9/9쌍에서 자차 pose/실제제어/명령/안전판정/소스/종료가 모든tick 동일했다.
완료분만 합산하고 중단 episode 부분은 제외했으며 모든 소스/입력/모델/seed/옵션 동일성을 검증했다.
근거 `outputs/ppo_lane_rear_comparison_audit/regression-comparison.json` 및 `regression-traffic-audit.json`.
회귀의 선택 뒤차 관측708건에서 가감속/jerk·도로이탈·충돌·무효화 후 재등장·미선택 위치 변화0.
선택 차량이 없는 STOP 등은 교통 개입 없는 회귀이며 새 교통 효과의 표본으로 세지 않는다.

**남은 제한:** 대표 실패 기존1540의 활성화 jerk26.419m/s³는 두 교통 설정에 공통으로 남는다.
실제 prior acceleration2.641917을2로 clip한 뒤 jerk를 제한한 원인과 수정 가능 구간
[0.641917,2]m/s²를 `activation-jerk-boundary.json`에 기록했다. 이번 비교에서 기존 IDM 식은 바꾸지 않았다.
새 학습0·기본채택0·독립test0, ASMC와 같은 새 교통을 적용한 시스템 비교는 이번에 실행하지 않았다.
전체5행동 자발적 선택과 PPO 우월성은 미입증이며 기존4장면 회귀의 강제행동과 자발선택을 구분한다.

**다음:** 기존 뒤차 활성화 jerk의 실제 이력 기반 제한 수정·회귀 → 동일 교통조건 PPO/ASMC 비교.
추가 PPO 학습은 그 결과와 별도 교통 학습 승인 후 판단한다. 기존 교통 경험 exact resume는 하지 않는다.

**검증/보존:** 관련47검사·통합/수집21검사(중복 포함), 새 교통 학습 차단1검사, 최초Node10 통과.
최종 대시보드에9쌍/4장면 집계와 기록 실패3회/1장면을 추가하여 웹 검사 재수행했다.
실행 소스 아카이브·해시, 설정, launch/중단/분할 이력, 원/새 보고서·tick 로그·그림을 보존했다.
브랜치 `refactor/yuntae_261203`, HEAD `759a421b4cb02ccf593f548038dd93c1811e7991`, 미커밋/커밋·푸시0.
이번 평가 프로세스는 모두 종료했고 브라우저 실사용 검사는 미실행, 서버 재시작0이다.
노션 최종 갱신 및 저장 재조회 결과는 아래에 이어 기록한다.

**저장 확인(14:56 KST):** 노션 첫 화면·01/02/03/04를 저장 후 재조회해 승인·최종수치·기존14:22 결과 보존을 확인했다.
최종 웹 Python9/Node11 통과, 대시보드 정적 current.json에9쌍/4장면/동일9쌍과3회/1장면 표시 확인.
localhost:8765 API 확인은 timeout, serve_sac_dashboard.py 프로세스 미발견으로 실제 서버 반영은 미확인이다.
필요하면 웹 터미널에서 `python scripts/web/serve_sac_dashboard.py`로 시작한다(이번 작업에서는 서버 시작0).
최종 요약·아카이브/분석코드/로그 hash는 `outputs/ppo_lane_rear_comparison_audit/final-summary.json`,
`artifact-sha256.json`. 이번 평가 PID들은 모두 종료 확인했다.

## 2026-12-08 16:35 KST — 후속1~3 연속 진행 승인·jerk 수정

사용자가 jerk 수정·회귀, 동일 교통 PPO/ASMC 비교, 추가학습 판단까지 연속 진행을 승인했다.
`mapped_rear.py` 및 `reactive_rear.py`에서 실제 이전 가속도를 clip하는 줄을 제거했다.
기존 가속도[-6,2]/jerk20 수치는 그대로이며 원본 가속도와 허용 jerk 범위의 교집합이 없는 상태는
이 수정으로 해결됐다고 주장하지 않는다. 원인 검사 수정 전2실패/2통과, 수정 후 관련43검사 통과.
ASMC에도 실제 교통 snapshot을 기록하도록 진단 필드를 추가했다.
실제실행: `ppo_jerk_single_episode9_run`, `ppo_jerk_multiple_episode9_run`,
`ppo_jerk_regression_0/1/2_run`. 동일4장면9사례를3분할, 새 학습0.
다음 비교는 기존전체20조건19장면을4분할하고 최신PPO(update1)·SAC 고정/ASMC에 같은 확장교통 적용.
로컬 `outputs/ppo_rear_jerk_comparison/`에 원소스/새소스아카이브·명령·설정·모집단근거 보존.
브랜치 refactor/yuntae_261203, HEAD759a421b4cb02ccf593f548038dd93c1811e7991, 미커밋, 커밋/푸시0.

### 16:42 KST — 실제 jerk 수정 효과와 학습 기회 분석

대표episode9: 기존교통195틱 COLLISION, 새교통196틱 RECORD_END 유지.1540의82틱 jerk
-26.419→-19.9999997m/s³, 가속도0.6419175m/s². 선택 뒤차 가속도/jerk 위반0(허용1e-3),무효화0.
근거 `outputs/ppo_rear_jerk_comparison/replay-traffic-audit.json`. 회귀9건은 계속 실행 중.
기존2048결정/1update에서 MERGE가능4/선택2, AVOID가능321/선택9. train27장면28조건의
초기MERGE가능은1장면1조건, 실제해당장면수집2episode다. 균등 장면 추출만 더 반복하면
횡방향 행동 경험이 여전히 희소할 수 있다. 출처는 동일폴더prior-training-coverage/training-opportunities.json.
새 교통 학습은 critic/value 초기화·optimizer 재시작 경로와 데이터 기회 개선 검증이 필요하므로
guard를 우회하지 않는다. 시스템비교 결과를 보고 단계3의 최종판단을 작성한다.

### 16:45 KST — 1단계 완료·2단계 전체20조건 시작

4장면9회 회귀는 총1,040tick, 자차실행9/9 동일. 선택 뒤차 물리/도로/충돌/로그보존 검증 통과.
`jerk-regression-audit.json`, `regression-traffic-audit.json` 생성. 단계2 조율PID737028로 시작.
`ppo_jerk_system_part0..3_run` 각각5조건 PPO실행 뒤 같은입력 `asmc_jerk_system_part0..3_run`을 실행한다.
각5조건 비교 후 합산하며 독립장면수19/조건20으로 유지, 강제PPO행동0, 모델동결, 학습0.
과거최신전체비교(update4)와 이번(update1+교통수정)을 PPO단독개선 비교로 섞지 않는다.
이번 비교의 목적은 같은현재교통에서 PPO/SAC/PD와 ASMC/PD 전체시스템 차이 측정이다.

### 16:52 KST — 기존 추가10장면의 같은 조건 비교

기존20조건과 별도로 과거충돌3건이 있던 고정10장면도 같은확장교통/jerk수정/최신PPO와ASMC로
비교한다.20조건과scene/start 및원본장면 중복0. 원래manifest를 그대로 사용하고 결과별제외0,
두묶음분리보고(합계30조건29장면), 독립test아님. stress-launches.json에 명령/PID/log보존.
`ppo_jerk_stress_part0/1_run`→`asmc_jerk_stress_part0/1_run` 순서, 새학습0.

### 17:12 KST — 요청1~3단계 실행·분석 종료

모든 비교 실행12개 COMPLETE, 입력/소스 불변 확인. 기존20조건19장면과 사전 고정 추가10조건10장면은
원본 장면 중복0, 합계30조건29장면의 개발 validation(seed0)이다. 최신동결PPO update000001/SAC와
WOMD ASMC/PD에 같은 확장교통·공통물리 적용. 강제행동0, 결과별제외0, 새학습0.

| 묶음 | 시스템 | 목표 | 충돌 | 대상유실 | 기록종료 | 지도종료 | tick |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 기존20 | PPO/SAC/PD | 7 | 0 | 2 | 11 | 0 | 2671 |
| 기존20 | ASMC/PD | 5 | 5 | 0 | 8 | 2 | 2505 |
| 추가10 | PPO/SAC/PD | 3 | 3 | 0 | 4 | 0 | 1323 |
| 추가10 | ASMC/PD | 2 | 4 | 0 | 3 | 1 | 1088 |

기록종료는 목표성공이 아니다. 독립test·전체5행동우월성·PPO단독효과 미입증.
ASMC 합류/뒤차 대응 완전검증 미완료로 공식 비교 DESCRIPTIVE_ONLY/performance_qualified=false 유지.
PPO 자발적 MERGE/AVOID 선택0; 기존20의 MERGE가능1/AVOID가능13결정, 추가10은0/3결정이다.
행동 이름을 모두 선택했다는 사실 자체를 성공 기준으로 사용하지 않는다.

뒤차 jerk 위반은 전체 비교13샘플. 활성화 직전 과도한 원본 감속과 정지 직전 비음수 속도/jerk
동시불가능을 구분했다. 이는 직전 상태의 제약 충돌이며 더 이른 감속으로 예방할 수 없다는 의미는
아니다. 대표 clipping앵커 버그수정/9회 회귀 통과와 전체교통 물리검증은 구분한다.
PPO 추가10의 충돌3건 상대는496/1116/33으로 모두 LOG_REPLAY. 실제자차·반응형snapshot과
동일프레임 원본차량 접촉 재구성이며 단독원인확정/새물리재실행은 아니다.

추가학습 판단 DEFER_NEW_TRAINING: 이전2048결정1update 약5.93시간, MERGE가능4/선택2 및
초기기회1train장면, AVOID선택9회. 같은균등수집 반복보다 교통물리·로그차량충돌 분석과
train행동기회 확보가 선행해야 한다. 새교통 actor/shared이관+새value/optimizer 초기화 경로도
검증되지 않았다. 규약/학습guard 변경0, 새학습0, 기본채택0, 커밋/푸시0.
다음: 활성화/정지전감속 검증→3충돌 기여분석→train기회·초기화·작은수집 검증.

로컬 결과: outputs/ppo_rear_jerk_comparison/{final-summary,training-decision,physical-feasibility-audit,
remaining-failure-inspection}.json 및 system_comparison/action_coverage의PNG/PDF/SVG, system_metrics.csv.
집계는 outputs/ppo_asmc_jerk_system_comparison/report.json 및 ppo_asmc_jerk_stress_comparison/report.json.
실행명령/설정/seed/소스는 stage1-launches.json, stage2-launch.json, stress-launches.json, cohort.json,
execution-source.tar.gz에 보존. aggregate_system.py --stress, audit_physical_feasibility.py,
inspect_completed_failures.py, finalize_evidence.py, plot_system_comparison.py 실행 완료.
정식 analyze_reactive_traffic.py로4개stress실행 감사 완료. 합산 전 모집단일치·장면중복·입력불변 검사.

관련43/연결14검사 통과. 최종 웹수집에서 case_details 회귀9건을0건으로 표시하는 문제를 찾아
scripts/web/update_sac_dashboard.py의집계fallback을 수정했다. 웹9검사 재통과(앞14와중복),
정적current.json에동일9/9·완료PPO/ASMC·20/10집계 확인. 실제브라우저/서버는 미검사·시작0.
노션 첫화면/02구현/03결과/04다음 갱신 후 재조회로 핵심결과·이전기록 보존 확인.

## 2026-12-08 18:35 KST — AVOID 집중1~4단계 연속 실행 승인

기존30조건29장면을 먼저 초기관측 검사하고 AVOID가능6장면과 사전규칙의FOLLOW대조2장면을 고정했다.
6장면 각각PPO/INITIAL_AVOID/FOLLOW, 대조2장면PPO/FOLLOW로22회/8원본장면이다. train27장면과
raw/scene중복0. 독립test아님. AVOID가능≠필수이며 초기대상6대는 모두이동중(약4.74~13.18m/s)이다.
앞선채팅의‘추월해야완료’설명은현행safe_evasion_v2와달라정정했다. 완료규약변경0,
완료후관측구간안전을별도로집계한다. 평가진단에completion_event와기존학습reward기록추가,
동작불변포함22검사통과. 잘못된테스트경로호출은0검사였고정정명령결과와분리보존.

실행 outputs/ppo_avoid_focus_part0/1/2_run, 명령/PID/로그는 outputs/ppo_avoid_focus_study/launches.json.
같은확장교통/최신동결PPO+SAC/1ms+footprint+current-lane옵션으로비교. 실행중core/config고정.
과거9회AVOID선택의GAE분석:321기회중9선택,3회는같은3164장면충돌,선택9회평균advantage -1.796.
6회advantage양수와3회큰음수를구분하며단독원인으로확정하지않는다. 기존학습교통의과거신호이다.
로컬 initial-contexts.json, training-signal.json, split-audit.json, predeclared-design.json에보존.

웹수집과app.js에AVOID진단의지정실행/자발적선택분리표시추가. Python9검사통과(앞22와중복).
PATH의node부재후기존로컬Node22경로로재실행하여12검사통과. 정적대시보드실행중3건발견.
새학습0,기본교통채택0,규약/보상/마스크/PPO하이퍼파라미터변경0,커밋/푸시0.

## 2026-12-08 19:10 KST — AVOID 집중 진단·수정·재평가 종료

사전 고정 6개 AVOID 기회 + 2개 FOLLOW 대조의 22개 비교 사례를 완료했다.
회귀 포함 실제 완료 24회와 최초 오류중단 44틱은 별도 보존한다. 독립 장면은 8개이며
train 27장면과 raw/scene 중복 0, seed 0, 개발 validation이다. 독립 test가 아니다.
기회 6장면에서 자발적 PPO는 목표1/충돌1/대상유실1/기록종료3, 첫 AVOID 지정은
목표2/충돌0/대상유실1/기록종료3. 지정 AVOID는 5/6 완료했고 이후 관측 21~147틱 동안
자차 안전 실패가 없었다. 기록 종료를 목표 성공으로 세지 않는다. fee3128d7a67af59는
PPO/FOLLOW 94틱 충돌에서 첫 AVOID 지정 48틱 목표도달로 바뀌었다. 자발적 AVOID는 여전히 0회.

실제 오류: sac_footprint_refinement.py가 stationary_suffix 쌍을 ndarray.item()으로
읽어 ValueError를 냈다. 메타데이터를 직접 전달하는 두 줄 수정으로 해결했다.
재현 검사 수정 전 1실패/1통과, 수정 후 stationary_suffix/linear_candidate_model/
finite_map_launch/frozen_policy_integration/architecture 관련 34검사 통과.
a7ca 수정 후 최초 44틱은 정확히 동일하고 64틱 TASK_LOST로 정상 종료했다. 원본 대상2가
62~64틱 연속 invalid여서 기존 유실 규약에 따른 실패이며 회피 성공으로 보고하지 않는다.
738b 성공 사례 130틱 전체 및 자발적 PPO 8조건의 실행도 기존과 정확히 동일했다.
PPO/SAC 가중치·보상·안전 기준 변경 0. 새 PPO 학습 및 학습 후 정책 비교는 미실행이다.

ASMC는 새 실행이 아니라 기존 결과에서 같은 8조건을 추출했다. 공통 소스/설정/패키지와
raw/scene/start/seed 일치를 확인했다. 6기회 조건의 ASMC는 목표1/충돌3/기록1/지도범위1.
강제 AVOID와 자발적 ASMC를 같은 정책 성능으로 순위화하지 않는다. 전체5행동 우월성 미입증.
과거 선택9회 학습 신호와 현재 할인 반사실 보상(AVOID 우세5/6)은 별도 저장했고,
validation 경험을 PPO 학습 데이터로 전용하지 않았다. 현재 대상6대는 모두 이동 차량이다.

로컬 outputs/ppo_avoid_focus_study/에 final-summary.json, avoid-audit.json,
asmc-comparison.json, refinement-failure.json, observation-regression.json,
remaining-task-loss.json, training-decision.json 및 비교/경로 PNG·PDF·SVG와 CSV를 저장했다.
실행 명령·환경·PID는 launches.json/fixed-launches.json, 전후 소스는 execution-source*.tar.gz.
수정 후 verify_fix.py, analyze.py, verify_observation_only.py, compare_baseline.py, plot.py
분석 완료. 최초 오류 보고서 outputs/ppo_avoid_focus_part1_run/report.json은 보존했다.
웹 Python9/Node12 통과, 정적 current.json의 22회/8장면/지정 안전완료5/6/실행중0 확인.
브라우저/서버 실사용은 미검사, 서버 시작 0. 코드 기준 refactor/yuntae_261203,
HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋; 커밋/푸시 0.

다음은 train 전용 7개 AVOID 기회와 비회피 대조에서 실행/교통 타당성 검사 후,
새 교통의 명시적 학습 설정과 초기화 검증·작은 수집을 거쳐 PPO 추가학습하는 것이다.
training-proposal.json은 설계 제안이며 구현·실행되지 않았다. 확장 교통 학습 guard와
기본 설정은 유지했다. 재학습 완료나 정책 개선을 약속하지 않는다.

노션 첫 화면/02 구현/03 결과/04 다음 작업의 19:10 갱신을 재조회하여 핵심 수치·한계·
이전 기록 보존을 확인했다. 각 페이지:
https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32

## 2026-12-09 15:56 KST — AVOID 제한 학습 후속 연결·train 진단 시작

사용자가 E: 재연결 후 남은 학습 준비·학습·재평가의 연속 진행을 지시했다. 저장소 mount 정상,
이전 결과 35개 SHA 일치 확인. 기존 미커밋 보존, refactor/yuntae_261203 / HEAD759a421b.
configs/training/ppo_avoid_learning.json의 명시적 multi_lane_rears_frozen_sac 실험만 허용하고
비교 환경을 기존 설정에 붙인 경우 학습 거절은 유지했다. 기본 교통 채택·SAC 학습은 아니다.
7개 기존 AVOID 가능 train 조건+정렬상 첫 FOLLOW 대조 2조건을 결과 확인 전에 고정했다.
기존 uniform scene/start sampler를 유지한다. actor/shared 이관·새 value/optimizer 초기화 후
행동 logits 동일성을 검사한다. 학습 보상·하이퍼파라미터·SAC·안전 기준 변경0.
train 조건 필터에 validation/중복/없는 조건을 넣으면 거절한다.

평가기는 명시적 frozen diagnostic_plan이 있을 때만 train 진단을 허용하며 split을 유지한다.
학습 로그에 완료 사건·차량별 교통 snapshot 및 episode 식별자를 추가했다. 웹에 train 진단과
차선별 뒤차 실험 학습 초기화/AVOID 완료 수 표시를 연결했다.
검사: OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true its-merge python -m pytest
 tests/training/test_ppo_training.py tests/training/test_ppo_sac_dashboard.py
 tests/five_behavior/test_frozen_policy_integration.py tests/test_architecture.py -q
45passed/3warnings. Node22.15.0 SHA 검증 후 /tmp 임시 복원, 웹13passed. git diff --check 통과.
실제 초기관측9개 재검사 통과(물리step0). 소스/검사/코호트는 outputs/ppo_avoid_learning_study/.

train 9장면16case(자발적PPO9,첫AVOID지정7) 진단을3분할 실행했다.
outputs/ppo_avoid_train_diagnostic_0/1/2_run/report.json, PID3575/3576/3577,
정확한 명령·로그·시각은 diagnostic-launches.json. 첫행동지정 진단은 on-policy 경험에 넣지 않는다.
실제 PPO학습/업데이트는 아직0. 다음은 교통·주행 결과 검토→작은수집→2048결정1update→고정8장면재평가.
이번 실행 중 core/config 고정, 서버·커밋·푸시0. 노션04 착수 기록 저장·재조회 확인.

## 2026-12-09 16:16 KST — 소량 수집에서 정지 jerk 재현, 수정 후 같은 조건 재실행

첫 64결정 수집 완료:312틱/597.70초, AVOID가능20/선택0, optimizer update0,
초기 actor logits 동일·optimizer step0·입력/소스/SAC 불변 확인. 여러 진단과 동시에 실행한
시간이므로 단독 학습 ETA가 아니다. c6a3b61571635ed5의 뒤차5에서 tick192/193에
jerk25.939/34.061m/s³를 확인해 학습 준비를 NOT_READY로 기록했다.
뒤차5와 로그 차량8의 접촉은177~192틱이며 원본 로그 두 차량은 같은 시점에 접촉0.
이는 확장 범위 밖 로그 차량 상호작용의 한계이며 자차 충돌과 구분한다.

기존 진단3개와 학습전 기준선은 SIGINT로 종료하여 완료분/부분 결과를 보존했다.
각 report의 INTERRUPTED와 sources_unchanged/inputs_unchanged=true 확인 후 core를 수정했다.
완료된 train 진단11case와 validation2case는 pre-fix-completed-traffic.json에 감사했고,
pilot 전체는 pre-fix-pilot-traffic.json. 정확한 중단 이유/PID는 stop-for-physics-fix.json.
첫 조율 실행은 before 중단으로 FAILED, 새 PPO 학습0. 이 결과를 완료 평가로 집계하지 않는다.

원인: 마지막 비음수 속도 clipping 전에 감속 해제 가능성을 보장하지 않아 jerk 위반.
두 실제 제어기 재현 검사 수정 전2failed. rear_physics.bounded_rear_speed에 현재 속도와
기존 ±20 jerk에서 가능한 정지 감속 구간을 계산해 기존 [-6,2] 가속도/jerk 구간과 교차한다.
새 물리 한계/미래 교통/추가 반응 차량/보상 변경0. 불가능한 원본 이력은 과거를 고치지 않는다.
첫 구현은 float32 경계에서 구간이 수 ulp 역전되어3failed/56passed였고, 연산오차 범위에서
jerk 끝점을 선택하도록 수정 후 관련59passed/8warnings. 실제 WOMD 효과는 아직 재검증 중이다.

같은16case와64결정을 outputs/ppo_avoid_train_stopping_fixed_0/1/2_run,
outputs/ppo_avoid_learning_stopping_fixed_pilot_run에서 재실행했다.
새 baseline/학습/재평가/분석/그림 조율은 outputs/ppo_avoid_learning_fixed_pipeline/progress.json.
학습 진입은 readiness-after-stop-fix.json의 실제 준비 검토를 기다린다. 초기4프로세스
PID10378/10379/10380/10381, 조율PID10382. 명령·시각은 stopping-fixed-launches.json,
소스는 execution-source-after-stop-fix.tar.gz. 실행 중 core/config 고정, 기존 보고서 보존.

조율 코드 scripts/training/run_ppo_study.py는 완료/입력·소스·SAC불변/저장모델 확인 후
다음 단계를 실행하고 실패를 기록한다. 관련 조율/교통 감사7검사 통과.
기존 prepare_ppo_comparison_figures.py에 paired 입력을 추가하여 전체조건 CSV/PNG/PDF/SVG를
생성한다. 과거 generator 비교로 그림형식 검사를 했으며 새 학습 성과로 사용하지 않는다.
노션02/04/첫화면 착수·구현 기록 저장 후 재조회 확인. 현재 새 학습 업데이트0.

## 2026-12-09 16:30 KST — 수정 후64결정 수집·분할 분리 확인

같은 seed/64결정/312틱 수집이609.55초에 완료됐다(다른 진단과 병렬, 단독 ETA 아님).
뒤차150관측에서 가속도/jerk/도로이탈 위반0. c6 뒤차5 snapshot190틱까지 동일,
191틱부터 감속 해제하여192/193틱의25.939/34.061 jerk 위반이 사라졌다.
뒤차5/로그차량8 접촉16틱은 남으므로 전체 교통 물리 검증 통과가 아니다.
새 PPO/SAC 업데이트0, 초기 actor logits 동일·optimizer step0·입력/소스/SAC 불변.
AVOID가능20/선택0이며 정책 개선 증거가 아니다. RECORD_END1/ROUTE_GOAL1,
진행중부분episode35틱을 완료episode로 세지 않는다.
근거: outputs/ppo_avoid_learning_study/{fixed-pilot-traffic,actual-stopping-fix,split-verification}.json,
stopping_bounds.png/pdf/svg. train9와 고정validation8 및 전체validation30 사이
scene/raw/group중복0을 확인했다. 전체train16case/기준선8평가는 계속 진행 중.
노션03 수정 후 소량 수집 문단 저장·재조회 확인.

## 2026-12-09 16:42 KST — 제한 학습 준비 검토 완료·연속 학습 시작

수정후 train16case/9장면/2046틱과 validation8조건/923틱 COMPLETE.
train회피기회7조건: PPO 목표2/기록5/자발적AVOID0; 첫AVOID지정 목표4/기록2/대상유실1,
회피완료6. 대조2조건은 모두기록종료. 모든case·실패포함, 마스크·로그정합·입력/소스불변
확인. preflight에만 의존하지 않고 실제16case의 초기mask와 선택유효성을 확인했다.
고정validation8은 목표2/충돌1/대상유실1/기록4. train과합산하지않는다.

교통감사 train624관측: 가속도/도로이탈/무효화후재출현0, jerk1건. 104202/차량77의
원본 직전 a14.9414에서 다음 a의jerk허용범위[12.9414,16.9414]와 고정[-6,2]가
양립불가, tick85 jerk-129.414. 정지오류재발이아니며 이력/한계를수정하지않았다.
소량수집150관측·기준선520관측 종방향가속도/jerk위반0. 배경접촉 및 원본polyline의
꺾임/변위-경로속도차이(train최대0.157,baseline1.309m/s)는남는다. 종방향검사나
도로이탈0으로 전체교통/횡방향물리검증통과를주장하지않는다.

readiness-after-stop-fix.json에218근거해시, READY_FOR_LIMITED_TRAINING,
traffic_physics_qualified=false/performance_qualified=false를기록했다.
이는 승인한1회한정학습의실행준비이며 완전한교통적합성/성능판정이아니다.
강제진단을학습경험으로쓰지않고,고정train9장면에서기존균등샘플링·확률정책수집한다.
16:42 조율PID10382가 PPO학습PID17815를실제시작, actor초기logits동일·optimizer0확인.
SAC고정,2048결정1update뒤 동일8조건평가/짝비교/보상GAE감사/교통감사/그림자동연결.

ASMC PID17138은같은8조건888틱을161.955초에완료: 목표2/충돌3/기록2/지도범위종료1.
학습전PPO와의별도비교는outputs/ppo_avoid_learning_asmc_before_comparison/report.json,
학습후비교보조실행은계속새PPO평가완료를기다린다.
로컬outputs/ppo_avoid_learning_study/{train-readiness-evidence,fixed-readiness-traffic,
fixed-activation-limit,split-verification,readiness-after-stop-fix}.json.
노션첫화면03/04에실행준비완료·실제학습시작·남은한계를저장하고재조회확인했다.
서버/커밋/푸시0,실행중src/config고정유지.

16:45 KST 추가확인: 학습 RUNNING/26결정132틱169.90초, optimizer update0(경험수집중).
초기actorlogits동일/optimizer0, 대시보드새학습process_alive=true·train9분모확인.
ASMC학습전비교는공통소스53개/환경/패키지/입력일치, DESCRIPTIVE_ONLY.
노션첫화면03/04를ASMC완료·학습실행중으로갱신후재조회확인,이전결과보존.
조율/학습/ASMC후속대기는백그라운드에서계속실행하며후속평가결과는아직미산출.

## 2026-12-09 21:32 KST — 학습 완료·자동 연결 조회 오류 복구

21:28:37 학습 TRAINING_BUDGET_COMPLETE:2048결정/11095틱/84완료episode/1update.
입력/소스/SAC불변과 현재파일hash재검증, update-000001 저장확인.
AVOID가능601/확률선택14/완료9,MERGE가능14/선택3/완료3은 업데이트전수집경험이다.
새모델의자발적평가개선으로사용하지않는다.

조율은20:21:13 exists확인뒤report.json read에서FileNotFoundError로FAILED.
자식학습은계속완료했지만후속평가는미시작이었다.OS차원순간조회실패원인은미확정.
원본progress.json/traceback/정확hash소스(pipeline-before-recovery.py)를보존했다.
정식scripts/training/run_ppo_study.py의비필수진행poll만FileNotFound를다음주기재확인,
손상JSON/최종보고서누락/무결성실패는계속실패시킨다. --continue-after-training은
원본조건/readiness와완료학습·기준선현재입력/소스를검증후새평가부터실행한다.
실패저널보존·학습재실행없음·변조차단·조회경합포함10검사통과.

21:31:22 복구PID83422→평가PID83424 실제RUNNING/11틱확인.
진행 outputs/ppo_avoid_learning_fixed_pipeline/recovery-progress.json.
원본progress.json은FAILED이력을유지하며고쳐쓰지않는다. 기존ASMC보조실행은
학습후평가완료를기다린다. 새학습/core/config/model변경0,커밋/푸시/서버0.
재현명령·소스hash·로그는outputs/ppo_avoid_learning_study/pipeline-recovery-launch.json,
pipeline-recovery-tests.log,pipeline-recovery.log. 대시보드정적갱신진행.
노션첫화면03/04에학습완료·조회오류·복구평가시작을기록했다(재조회는별도확인).

21:33 KST 노션첫화면03/04저장후재조회:복구PID/시각·과거기록보존확인.
대시보드정적생성완료. 학습완료와재평가실행중을구분해표시한다.

## 2026-12-09 22:03 KST — 이번 학습·비교 최종 완료 및 포스터 전환

추가학습후8조건재평가923틱21:54:25완료,후속분석·그림21:54:51COMPLETE.
전후모두목표2/충돌1/대상유실1/기록4,AVOID자발선택/완료0.188개행동·마스크,
923틱자차상태/제어/주변상태/판정비교동일. 6개초기AVOID확률1.2~4.0→4.5~9.4%,
모두FOLLOW. 모델실제변경확인,주행개선미관찰. 학습확률선택14/완료9는전후평가와구분.
학습AVOID정규화advantage9/14음수·평균-2.229이며단독으로보상버그를뜻하지않는다.
교통학습5323관측,jerk11은모두원본차량77활성화84→85반복. 배경접촉173관측.
평가전후각520뒤차관측jerk0/배경접촉9동일,전체교통적합성으로확대하지않는다.
ASMC후속대기도report조회FileNotFound로중단됐기에완료보고서끼리비교직접마무리,
원본오류보존+asmc-followup-recovery.json. 같은8조건ASMC목표2/충돌3/기록2/지도종료1,
공통53소스/환경/패키지일치·DESCRIPTIVE_ONLY. 새시뮬레이션0. 최종관련실행중프로세스0.
final-summary.json/짝비교/학습감사/교통감사/그림PNG/PDF/SVG확인,대시보드정적최종갱신.
노션첫화면03/04최종결과저장재조회확인·이전결과보존. 전체연구우월성목표달성과구분.

사용자가포스터제작우선으로전환하고양식을따로올리겠다고답했다.
학습시간부족을확정원인으로쓰기보다제한된예산에서확률상승·행동변화미달을관찰결과로,
예산/회피경험확대와학습신호검증을향후과제로제시하는문구안을준비했다.
outputs/ppo_avoid_poster_pack에한국어내용JSON/최신시스템비교·확률그림2종/
기존구조·전후결과·이전지정회피경로/CSV/해시manifest/zip생성및새그림시각확인.
Canva가이드읽음·도구발견만수행,실제생성/업로드/편집0. 사용자양식대기.
새학습/서버/커밋/푸시0. 노션첫화면04에우선순위전환과준비경로기록.

포스터전환노션첫화면04저장후재조회확인,이전22:03결과보존. 포스터묶음파일hash/ZIP무결성확인.

## 2026-12-09 22:30 KST — 원본 양식 유지 포스터 수정

- 사용자 제공 `paper/Capstone/캡스톤 디자인_성과발표회 포스터.pptx`의 남색 프레임·보라색 제목·둥근 소제목·좌 Process/우 Result·로고/제목/저자 표기를 유지했다. 최초 별도 디자인은 사용자 피드백으로 미채택, `outputs/poster_layout_review/rejected_layout/`에 보존했다. 원본은 SHA256 d2663b28dbee3f4cd3821b83b135477f0e79b9bbba51c619bc3236c55838e214 불변.
- 생성기 `scripts/visualization/prepare_capstone_poster.py`, 브랜치 refactor/yuntae_261203 / HEAD 759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋. 원본 약A1 배치를 학교 A0(841×1189mm)로 비례 확대하고 표/캡션 겹침·줄바꿈을 정리했다.
- 기존 Result에 같은8조건 PPO/ASMC 전체 종료결과 표, 별도 첫AVOID지정 진단5/6, 1회PPO업데이트 전후 자발적AVOID0→0 및6초기관측 평균확률2.77→7.33%를 반영했다. 제한예산2048결정/1update, 후속학습·보상/가치 검증을 명시. 시간부족 단독원인·전체우월성·독립test 주장은 하지 않는다.
- 실행: `PYTHONPATH=/tmp/autonav-poster-python OPENBLAS_NUM_THREADS=1 /home/autonav/miniconda3/envs/its-merge/bin/python scripts/visualization/prepare_capstone_poster.py --output 'paper/Capstone/캡스톤 디자인_성과발표회 포스터_원본양식수정.pptx' --assets outputs/poster_layout_review/original_style_assets`. Windows PowerPoint COM으로 `outputs/poster_layout_review/render_original_style.ps1` 실행·PNG/PDF 출력 후 시각검토. 상위 텍스트상자51개 영역넘침0, PDF1쪽 약841×1189mm, 제목/저자/최신문구 대조. 그래프 수치는 래스터라 PDF 텍스트 추출이 아닌 원본JSON 평균 및 렌더 시각검토로 확인했다.
- 최종 로컬 PPTX/PDF/PNG: `paper/Capstone/캡스톤 디자인_성과발표회 포스터_원본양식수정.*`. 근거 `outputs/poster_layout_review/original-style-verification.json`, `original_style_assets/build-manifest.json`. 새그래프320dpi, 기존그림·로고는원본해상도보존. 전체이미지300dpi 충족/최종인쇄승인을 주장하지 않는다.
- 다음: 사용자 문구·배치 최종 확인 및 제출/인쇄. 새학습/평가/서버/commit/push0. 노션 첫화면·04 저장 후 다시 읽어 수정본 경로·원본 유지 및 기존 이력 보존을 확인했다.

## 2026-12-09 — 원본 주행 Figure·소형 비교표 중심 포스터 재정리

- 사용자 후속 확정: 원본 Figure가 더 적합하며 AVOID 강조가 목적이 아님. 포스터는 연구·결과·결론만, 한계/향후과제 삭제. PPO–SAC System Comparison은 Result에 작은 표로 유지.
- 최종 로컬 `paper/Capstone/캡스톤 디자인_성과발표회 포스터_그림중심_비교표포함.{pptx,pdf,png}`. 원본 FOLLOW/AVOID/STOP 이미지3개 byte/hash 보존, 겹침 수정, Result 하단 3행×3열 소형표와 두 문단 결론. 원본 및 이전안은 보존. 중간 성과강조안은 미채택 검토본으로 outputs에 보존.
- 원본 시연과 최신8조건 시스템 비교를 구분. FOLLOW3.67955m/추월0, AVOID0–8s clearance1.20189m 및170tick 충돌/이탈/비상0, STOP 고정가중치·목표/2사례·372tick씩 비상11→0을 historical CSV/QA와 대조. 최신표 PPO목표2/충돌1, ASMC목표2/충돌3은 final-summary.json의8조건 수치와 셀 단위 대조. 원본 그림을 최신 PPO 학습 개선으로 재분류하지 않음.
- 생성기 scripts/visualization/prepare_capstone_poster.py, refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 미커밋. 같은 명령의 output을 위 PPTX, assets를 outputs/poster_layout_review/figure_comparison_assets로 지정. Windows PowerPoint render_figure_comparison.ps1 실행·시각검토, 상위텍스트50개 overflow0, PDF1쪽 약841×1189mm, 원본/이미지3개 hash불변. 검증 outputs/poster_layout_review/figure-comparison-verification.json.
- 다음: 사용자 최신PDF 검토 후 제출. 새학습/평가/서버/commit/push0. 노션 첫화면·04 저장 후 다시 읽어 최신파일·원본Figure 복원·소형표와 기존 이력 보존을 확인했다.

## 2026-12-09 — GPT 포스터 수정 ZIP 전달

- 사용자 요청으로 `paper/Capstone/포스터_GPT_수정자료.zip` 생성: 21파일 / 6,369,931bytes. 수정프롬프트·안내, 최신PPTX/PDF/PNG·원본PPTX, 통합FOLLOW/STOP PNG/PDF/SVG, representative_cases.md, 원본CSV/QA, 최신8조건 비교CSV/JSON, manifest 포함. 추가학습·한계·향후과제 설명 제외 지시와 원본시연/통합사례/최신비교의 구분을 명시했다.
- Python zipfile로 생성 후 testzip CRC 및 모든 멤버 SHA256 대조 PASS. ZIP SHA256 `775b6479f974ff02ab8ce488a5a2a4c7a99c07b197c90db2ab16e5c86d1a6190`. 검증 `outputs/poster_gpt_handoff/zip-verification.json`. 원본자료 변경0.
- refactor/yuntae_261203 / HEAD759a421b4cb02ccf593f548038dd93c1811e7991 위 기존 미커밋 보존. 새학습/평가/서버/commit/push0. 다음은 GPT에 ZIP 첨부 후 동봉 프롬프트 적용. 노션04 저장 후 다시 읽어 ZIP 크기·SHA 및 기존 기록 보존을 확인했다.
