# 프로젝트 Framework — Phase 1

2026-12-03, `refactor/yuntae_261203`. 기준 커밋은
`7bdb0cbb7926d5868f246b4369dcecbc25acf589`이다.
이번 단계는 파일 이동·패키징·실행 경로 변경이다. 함수 책임 분리, 알고리즘 변경,
레거시 삭제, 실험 정리는 다음 단계의 별도 승인 대상이다.

## 현재 배치

```text
src/autonav/
├── contracts/                       # 관측·행동·경로 계약
├── scenarios/{merge,vendor}/         # ITS 합류 데이터와 공통 WOMD 로딩
├── environment/
│   ├── its_merge/rewards/            # 기존 ITS 환경·보상
│   ├── womd_control/                 # 현재 PD·차량·경로 검사 포함, 내부 분리 보류
│   └── five_behavior/                # Capstone 5행동 환경
├── decision/ppo/its_merge/           # 기존 ITS 4행동 PPO, 팀원 5행동 PPO와 별개
├── planning/{frenet,fan,references}/  # ITS Frenet / Seven-Fan / 버전별 SAC reference
├── control/mpc/                     # 기존 ITS LTV-MPC
├── integration/                     # 외부 PPO와 SAC 연결 계약
├── training/{ppo,sac,common}/        # 학습·추론 혼합 파일은 구현을 그대로 보존
├── visualization/
├── safety/                          # 다음 단계 분리용 경계만 선언
└── evaluation/                      # 다음 단계 분리용 경계만 선언
scripts/{training,dataset,evaluation,visualization,web,compat}/
configs/  tests/  data/  outputs/  docs/  web/  results/  paper/
```

원래 `src/` 206개 Python 파일과 주요 CLI 20개를 이동했다.
[파일별 정확한 이동표](phase1-file-map.json)를 기준으로 찾는다. `src/__init__.py`는
이전 import의 클래스·모듈 정체성을 유지하는 호환 진입점이다. 새 코드에서는
`from autonav...`를 사용한다. 수치 라이브러리는 패키지 import 시 초기화하지 않는다.

`experiments/` 관리 체계는 Phase 3에서 도입한다. 이번 단계에서 기존 config와 결과를
이동하거나 중복 등록하지 않는다. `tests/`는 기존 분류·테스트 식별자를 유지하고
각 테스트의 import를 이동표에 맞게 수정했다. 전후 회귀 비교를 위해 물리적인
테스트 재분류는 보류했다. `tests/test_packaging.py`는 새 패키징·실행 호환성을 검증한다.

## 설치와 실행

기존 환경에서 저장소 루트 기준으로 설치한다.

```bash
python -m pip install -e . --no-deps --no-build-isolation
python scripts/training/train_sac_five_behavior.py --help
python scripts/training/train_ppo.py --help
python scripts/evaluation/check_ppo_sac_handoff.py --help
python scripts/web/serve_sac_dashboard.py --help
```

기존 `python scripts/train_ppo.py ...` 등 주요 루트 명령도 새 모듈로 연결된다.
일반 import에 `PYTHONPATH=.`는 필요 없다. config와 output의 상대 CLI 인자는
기존처럼 실행 디렉터리 기준이므로 작업 명령은 저장소 루트에서 실행한다.
editable 설치는 저장소 리소스를 자동으로 찾는다. 별도 wheel 설치에서는
`AUTONAV_PROJECT_ROOT`를 config/data/outputs가 있는 checkout으로 지정해야 한다.

## 과거 체크포인트와 실행

파일 경로·import 변경은 소스 SHA-256을 바꾼다. 기존 strict loader의 해시 비교,
버전 일치, replay 검사 기준은 유지한다. 과거 metadata를 새 코드의 것으로 재작성하거나
과거 결과를 새 구현에서 측정한 결과로 표시하지 않는다.

과거 실행은 당시 Git 소스를 **새 로컬 폴더**에 복원해 수행한다.

```bash
python scripts/compat/legacy_runtime.py --prepare-only
python scripts/compat/legacy_runtime.py \
  --entry scripts/check_ppo_sac_handoff.py -- \
  --configuration configs/experiments/sac_five_behavior_preppo_candidate_20261202.json \
  --manifest outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/latest-checkpoint.json \
  --output outputs/my_original_handoff_check
```

기본 소스는 위 기준 커밋이며, `--source-ref <commit>`으로 명시할 수 있다.
`outputs/compatibility/<commit>/`에 Git 원본을 검증하고 실행한다. outputs와 로컬 데이터·locator는 기존 위치에 연결하고, Git에 동결된 manifest는
당시 바이트를 유지한다. 복원 폴더의 Git HEAD도 당시 커밋으로 고정한다. 모델·manifest·결과 원본은 변경하지 않는다. 출력은 새 경로를 지정한다.

최종 SAC checkpoint의 학습 당시 소스는 기준 커밋보다 이전이다. 학습 당시와 다른
`src/planning/sac_command_reference.py` 1개와 나중에 추가된
`src/planning/sac_keep_forecast_reference.py` 1개가 확인됐다. 정확한 학습 재개를 위한
소스 준비는 아래와 같다. **이 명령은 학습을 시작하지 않는다.**

```bash
python scripts/compat/legacy_runtime.py \
  --checkpoint outputs/sac_five_behavior_integration_candidate1000_20261201/latest-checkpoint.json \
  --source-files outputs/sac_integration_trials_20261201/source-after \
  --prepare-only
```

도구는 checkpoint에 기록된 135개 소스 해시와 맞는 바이트만 받아들인다.
보관본이 없거나 다르면 실패한다. 원래 소스 지문에 없던 파일은 새로 만든 복원 폴더에서만
제외한다. 원본 연구 파일은 유지한다. 복원 내역은 그 폴더의
`source-reconstruction.json`에 남는다. 다른 컴퓨터에는 Git 외에 해당 로컬 checkpoint,
원본 소스 보관본, 데이터가 필요하다.

실행할 경우 같은 옵션에 `--entry scripts/train_sac_five_behavior.py -- ...`를 붙인다.
학습 시 사용한 config는 `configs/experiments/sac_five_behavior_integration_candidate1000_20261201.json`이다.
인계용 `preppo_candidate` config와 구분한다. 새 학습·재개는 이번 단계에서 실행하지 않았다.

이것은 **기존 소스의 복원**이다. 새 패키지로 checkpoint를 이관하는 기능은 구현하지 않았다.
새 패키지의 strict 복원에서 과거 source/factory 해시 불일치가 발생하는 것은 의도된 검증이다.
기존 루트 CLI wrapper도 이 검사를 우회하지 않는다.

## 웹과 과도기 파일

웹 명령은 새 주요 CLI 경로를 가리킨다. 프로세스 확인은 이전·새 CLI 및 원본 소스
복원 폴더의 정확한 경로를 인식한다. PID·시작 시점·output 식별 검사는 유지한다.
과거 보고서의 소스와 현재 코드가 다르면 불일치를 계속 표시한다.
서버는 사용자가 직접 재시작해야 Python 변경이 반영된다. 기존 실행과 영상을 보존한다.

Phase 2에서 PD/차량/안전성, SAC runner/평가/추론의 책임을 나누고
`src → scripts` 의존성과 중복을 정리한다. 현재는 버전별 reference, 진단 helper,
과거 실행 스크립트를 유지한다. 이를 미사용 또는 삭제 가능으로 단정하지 않는다.
