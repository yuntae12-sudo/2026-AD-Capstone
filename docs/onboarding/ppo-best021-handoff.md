# 5행동 PPO와 SAC 고정 모델 실행 안내

현재 브랜치는 `refactor/yuntae_261203`이다. 팀원 전달 이력
`a21d463ecdbee8e373cf8a54bf30334074aabfe2`를 현재 Framework로 통합한다.
모델 이름은 설정·출처로 관리하며 다음 모델을 위해 Python 버전 복사본을 만들지 않는다.
기존 ITS4행동 PPO는 개발 종료에 따라 현재 경로에서 제거했다. 현재 5행동 PPO 추론은
`src/autonav/decision/ppo/`에 유지한다. [수정 목적별 코드 안내](code-navigation.md)를 먼저 본다.
원본 PPO 학습 루프는 로컬 동결 소스에 보존한다. 현재 `training/ppo/`는 SAC 고정 PPO
학습 연결·합성 검사와 실제 WOMD 개발 학습·재평가까지 수행했다. 최신 제한 실험은
추가학습 후 행동 선택·주행 결과가 같았으며 독립 test 성능은 미검증이다. 실행과 분석은
[통합 기록](../records/ppo-sac-integration-20261204.md)에 보존한다.

## 보관 위치와 환경

D 드라이브 원본을 보존하고 아래에 복사·추출했다. 사용자가 다시 이동할 필요는 없다.
모델·동결 소스는 로컬 전용이며 Git에는 넣지 않는다.

- ZIP: `outputs/deliveries/ppo_best021_20261204/PPO_best021_five_behavior_20261204.zip`
- PPO checkpoint: `outputs/deliveries/ppo_best021_20261204/package/checkpoint/`
- 당시 전체 소스: `outputs/deliveries/ppo_best021_20261204/frozen-source/`
- SAC checkpoint: `outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000/`
- 모델 출처/원본 성능: [모델 카드](../models/ppo-best021.md), [원본 provenance](../models/ppo-best021-provenance.json).

기존 `its-merge` 환경의 핀 버전이 전달 요구와 일치해 재설치하지 않았다.
`requirements-ppo-best021.txt`는 전달 당시 환경 재현 목록이다. 기존 GPU 환경에
덮어 설치하지 않는다. 실행은 저장소 루트, 기존 editable 설치 기준이다.

```bash
conda activate its-merge
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true PYTHONDONTWRITEBYTECODE=1
```

## 어떤 파일을 수정하나

| 책임 | 정식 파일 |
| --- | --- |
| PPO 관측 텐서·신경망 | `src/autonav/decision/ppo/networks.py` |
| PPO 가중치 검증·masked argmax | `src/autonav/decision/ppo/policy.py` |
| PPO 모델 식별·원본 해시 | `configs/ppo/model_identity.json` |
| SAC 추론 이관 로더 | `src/autonav/planning/sac/inference_checkpoint.py` |
| SAC 원본→현재 구현 대응·검증 근거 | `experiments/sac-inference-migration.json` |
| 행동 경계·새 token·SAC·PD 연결 | `src/autonav/integration/ppo_sac.py` |
| 평가 패널·진행·결과 기록 | `src/autonav/evaluation/ppo_sac.py` |
| 실행 조건 | `configs/evaluation/ppo_sac.json` |
| 실행 CLI | `scripts/evaluation/{check_ppo_policy,evaluate_ppo_sac}.py` |

SAC 이관 로더는 원본 manifest/learner hash와 기록된 recipe, 현재 추론 소스 hash,
파라미터 tree/shape/dtype/유한성을 검사한다. Actor만 사용하며 optimizer·critic·replay·
학습 RNG를 재개하지 않는다. 학습 재개는 기존 strict loader와 당시 소스 복원을 따른다.
현재 추론 구현을 바꾸면 소스 hash 불일치로 거부한다. **해시만 새로 적어 통과시키지 말고**
동일 입력의 원본/새 구현 출력 비교를 다시 수행해 별도 이관 근거를 남긴다.
PPO 추론은 학습 당시 네트워크 수식·마스크·고정 행동 순서를 유지한다.

## 단일 PPO 추론

```bash
python -m scripts ppo-check \
  --checkpoint outputs/deliveries/ppo_best021_20261204/package/checkpoint \
  --scenario outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/candidates/51922b317fa0152dd17af9d03e1fa8cb8dd2fa175fbc4ccf664e806fa714b249.pb \
  --start-frame 2 --platform cpu
```

원본 raw Scenario protobuf가 필요하며 TFRecord shard 자체는 받지 않는다.
`--start-frame`은 해당 manifest의 실제 프레임을 사용한다. GPU 옵션은 단일 PPO
명령에만 있으며 이번 통합에서 GPU 검증은 수행하지 않았다.

## 결합 평가: 사용자가 직접 실행

현재 SAC 인계 후보의 환경·7후보 selector와 SAC deterministic mean을 유지하며
PPO가 첫 행동부터 직접 선택한다. 이전 SAC 평가의 강제 초기 행동과 구분한다.
기존43개 scene/mode 항목은 동일 raw scene/start를 묶어 **20조건·19원본**이 된다.
독립 test를 열지 않으며 scene 반복을 독립 표본으로 늘리지 않는다.

입력·파일 준비만 확인하는 명령:

```bash
python -m scripts ppo-sac prepare --output outputs/ppo_sac_inputs_check
```

정렬된 앞3조건부터 시작하는 실제 주행 명령(5행동 대표 샘플링이 아님):

```bash
python -m scripts ppo-sac run --limit 3 --output outputs/ppo_sac_development_first3
```

첫3조건 결과를 검토한 후 전체 개발 패널을 실행한다.

```bash
python -m scripts ppo-sac run --output outputs/ppo_sac_development_all20
```

출력 폴더가 이미 있으면 덮어쓰지 않고 거부한다. `--max-ticks N`은 진단 예산이며
예산 종료를 정상 episode 완료로 표시하지 않는다. 중단된 실행은 기존 폴더를 보존하고
새 폴더로 같은 명령을 재실행한다. 중간 시뮬레이터 상태 재개 기능은 없다.

- `report.json`: 코드 HEAD/미커밋 여부·소스 해시, 모델/설정/manifest 해시, seed,
  원본/시작 조건/기록 group 분모, 진행·중단·완료, 실제 선택과 종료 사유.
- `decisions.jsonl`: 실제 PPO 호출 시점의 token·mask·logits·value·선택.
- `ticks.jsonl`: 갱신 token, 실행 명령, SAC raw action/경로, selector, 검사·fallback·HOLD·종료 사유.
- 새 학습0. `COMPLETE`는 명시한 개발 평가 실행 완료이며 성능 합격을 뜻하지 않는다.

### 행동 선택 원인 분리

`configs/evaluation/behavior_comparison.json`은 고유4조건/4raw 장면을9회
반복한다. 첫11e6/start62는 KEEP·FOLLOW·PPO, 기존 MERGE(a7ca/start10)·
AVOID(738b/start2)·STOP(82b9/start2) 성공 조건은 초기 행동 지정과 PPO를 비교한다.
독립 test가 아니며 반복 횟수를 독립 장면 수로 세지 않는다.

KEEP/FOLLOW 비교는 각 선택 경계에서 지정 행동을 사용한다. FOLLOW가 이후 허용되지
않으면 KEEP을 사용하고 이유를 기록하며, 첫 선택부터 불가능하면 오류로 중단한다.
INITIAL_MERGE/AVOID/STOP은 첫 선택만 지정하고 이후 PPO에 맡긴다. 기존
COMMITTED/HOLD와 mask는 그대로 따른다. 과거 규칙 공급기의 전체 행동열 재현이 아니다.

초기 후보·slot 연결·PPO 점수만 확인(환경 reset/추론, 물리 step0):

```bash
python -m scripts ppo-sac prepare \
  --diagnostic-plan configs/evaluation/behavior_comparison.json \
  --inspect-initial --output outputs/ppo_sac_behavior_diagnostic_ready
```

위 준비 결과는 `PREPARED_NOT_RUN`이고 `initial_observation_audit`에 고유4조건의
예측을 저장한다. 실제9회 비교는 사용자가 별도로 실행한다:

```bash
python -m scripts ppo-sac run \
  --diagnostic-plan configs/evaluation/behavior_comparison.json \
  --output outputs/ppo_sac_behavior_diagnostic_run
```

이미 존재하는 output은 새 이름으로 바꾼다. `--limit`와 진단 계획은 함께 쓰지 않는다.
진단 실행은 각 case 종료 시 터미널에 결과를 출력하고 매 tick 보고서를 갱신한다.
첫3조건의 기존 모델·환경·selector·seed0·CPU를 유지하며 새 학습은 없다.
PPO 가중치/마스크/안전 기준을 바꾸지 않는다.

`decisions.jsonl`은 case_id·supplier·실제 action·PPO 예측·강제 여부와 후보 생성/관측
연결 상태를 기록한다. report의 `ppo_decisions`는 실제 실행한 PPO 선택,
`shadow_ppo_predictions`는 지정 선택 시 실행하지 않은 PPO 예측,
`executed_decisions`는 모든 실행 선택이다. `ticks.jsonl`은 진단에 한해 현재 주변차,
명령 수락 후 검사기 예측 객체, 자차 전후 상태와 실제 제어를 추가 기록한다.
대시보드는9회/고유4조건/원본4장면과 강제 비교 포함을 구분한다. backend 변경 반영은
사용자가 웹 터미널에서 `python scripts/web/serve_sac_dashboard.py`로 재시작한다.

팀원 PPO의 원본17조건은 별도 manifest다. 현재 outputs/data의 raw .pb 6,066개 내용 해시 검사에서9조건의 경로를
확보했으며8조건은 추가 raw 파일 위치가 필요하다. 전체17조건 재현을 완료했다고
표시하지 않는다. `--manifest <원본17조건 manifest> --scene-paths <scene_id→로컬.pb 경로 JSON>`을
사용하면 원본 raw hash를 확인한 후 해당 패널로 평가한다. 누락 파일을 임의의 장면으로
바꾸거나 PPO+Frenet 과거 성능을 PPO+SAC 결과에 합치지 않는다.

## 대시보드와 검증 범위

대시보드 상단에서 새 PPO+SAC 보고서를 자동 발견하며 준비·실행·중단·예산 종료·실패,
완료 조건 수/원본 수/틱 수와 실제 PPO 선택을 표시한다. 기존 SAC 연구 결과·영상은 유지한다.
기존 서버에 새 backend를 반영하려면 **해당 웹 터미널에서 사용자가** 서버를 종료한 뒤 실행한다.

```bash
python scripts/web/serve_sac_dashboard.py
```

고정 입력 CPU 비교: PPO9관측/297입력텐서와 logits/value/선택 오차0,
추가 합성 마스크31종의 PPO 출력 동일,
SAC30관측×mean/sample60출력 오차0, SAC48파라미터 leaf 동일.
기존 prescribed-action5행동30틱 경로/검사/PD 회귀도 정확히 일치한다.
합성 장면의 실제 가중치 연결 검사는 WOMD 주행 성능을 대신하지 않는다.
2026-12-05 정정: 위 고정 입력 비교와 별도로 실제 WOMD 결합 주행은 이미 수행됐다.
`outputs/ppo_sac_behavior_diagnostic_run/report.json`의 01:18:30 KST 완료 기록은
고유4조건/원본4장면을 반복한9episode·1,058틱, ROUTE_GOAL7/TASK_LOST2다.
강제 행동 비교를 포함한 개발 진단이며 성능 합격은 아니다. 이 결과는 이번 구조 정리에서
다시 주행한 결과가 아니다. 독립 test·새 강화학습·현재 GPU 검증은 미실행이다.
이번 구조 변경 뒤 CPU 추론9/30관측과5행동30틱의 동작 보존을 다시 확인했다.
