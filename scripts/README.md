# 실행 명령

기존 환경에서 `python -m pip install -e . --no-deps --no-build-isolation`로 설치한다.
저장소 루트에서 `python -m scripts`로 명령 목록을 확인한다. 인자·환경 변수·작업 디렉터리와
종료 신호는 기존 CLI와 같다. 공통 진입점은 별도 장기 프로세스를 만들지 않고 실제
스크립트로 프로세스를 교체하므로 웹의 PID/실행 감지도 그대로 사용한다.

| 공통 명령 | 기존 진입점 | 용도 |
| --- | --- | --- |
| `catalog` | `scripts/project_catalog.py` | 기록 목록·파일 hash 검사 (읽기 전용) |
| `sac` | `scripts/training/train_sac_five_behavior.py` | 5행동 학습·평가·상태 |
| `ppo`, `ppo-smoke` | `scripts/training/{train_ppo,smoke_ppo}.py` | 기존 ITS 4행동 PPO |
| `handoff` | `scripts/evaluation/check_ppo_sac_handoff.py` | 임시 PPO 공급기 연결 검사 |
| `compare` | `scripts/evaluation/evaluate_sac_policy_comparison.py` | SAC/Rule 고정 모델 개발평가 |
| `diagnose` | `scripts/diagnose_sac_replanning.py` | 기존 SAC 재계획 진단 |
| `render` | `scripts/visualization/render_sac_policy_comparison.py` | 비교 평가 시각화 |
| `render-evaluation` | `scripts/visualization/render_sac_evaluation.py` | 기존 hybrid 평가 영상 |
| `visualize-ppo` | `scripts/visualization/visualize_ppo.py` | ITS PPO 시각화 |
| `dataset` | `scripts/dataset/reselect_sac_five_behavior.py` | 데이터 재선정 |
| `legacy` | `scripts/compat/legacy_runtime.py` | 과거 소스 복원·실행 |
| `web`, `web-status` | `scripts/web/{serve_sac_dashboard,update_sac_dashboard}.py` | 서버 직접 실행·개발 상태 저장 |

각 행은 `python -m scripts <명령> <기존 인자>` 형식이다. 예를 들어:

```bash
python -m scripts sac --help
python -m scripts sac status --output outputs/sac_five_behavior_integration_candidate1000_20261201
python -m scripts catalog show preppo-20261202
python -m scripts catalog verify preppo-20261202 --require-local
python -m scripts compare --help
python -m scripts diagnose --help
python -m scripts render --help
```

`--help`, catalog, `sac status`는 새 학습을 시작하지 않는다. 나머지 실행 명령은 각 도구의
기존 동작을 수행하므로 목적·입력·출력 경로를 확인한 뒤 사용자가 직접 실행한다.
공통 진입점은 새로운 학습 허가나 과거 모델의 source 검증 우회 수단이 아니다.

## 과거 모델

현재 인계 모델은 당시 source/factory hash를 엄격히 검사한다. 새 코드에서 곧바로
`python -m scripts sac resume ...`를 실행하면 불일치로 거절될 수 있다.
당시 소스135개를 준비하는 예시는 다음과 같다. **학습 시작 명령이 아니다.**

```bash
python -m scripts legacy \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/latest-checkpoint.json \
  --source-files outputs/sac_integration_trials_20261201/source-after \
  --prepare-only
```

실행 단계에는 `--entry scripts/train_sac_five_behavior.py -- <당시 CLI 인자>`를 명시한다.
학습 재개에는 학습 당시 config를 사용한다. 인계 config는 평가 전용이다.
[원본 실행 안내](../docs/architecture/framework.md#과거-체크포인트와-실행)의 구분을 따른다.

## 나머지 스크립트와 새 코드

모든 진단 스크립트를 공통 메뉴에 무리하게 넣지 않았다.
[전체 스크립트 분류](../experiments/inventory.json)에서 기존 경로를 찾고 직접 호출할 수 있다.
호환 wrapper는 과거 CLI·pickle·소스 보관본 참조 때문에 유지한다.
과거 연구 코드를 이동/삭제하려면 import·설정·실행 명령·hash 의존성과 복원 경로를 먼저 확인한다.

새 일반 실행기는 목적에 맞는 `training/`, `dataset/`, `evaluation/`, `visualization/`, `web/`에 둔다.
`scripts/diagnostics/`의 기존 ITS 분석과 Capstone 진단을 혼동하지 않는다.
재사용 계산은 `src/autonav/`에 두고 그 패키지에서 scripts를 import하지 않는다.
새 주요 진입점은 `scripts/__main__.py`의 명시적 목록과 필요시
`autonav.paths.ENTRYPOINT_GROUPS` 및 프로세스 감지 검사를 함께 갱신한다.

웹은 사용자가 기존 웹 터미널에서 직접 재시작한다.

```bash
python -m scripts web
```

기존 `python scripts/web/serve_sac_dashboard.py`도 동일하다. 같은 포트에 서버를 중복 시작하지 않는다.
