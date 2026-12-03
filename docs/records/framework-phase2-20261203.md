# Framework Phase 2 — 내부 책임 분리

2026-12-03 KST, `refactor/yuntae_261203`. 사용자 요청 “Phase 2 진행하자”에 따라
Phase 1 HEAD `8bb698bb92a66e518da5cb375e1537a2724bbb98`에서 시작했다.
기준 작업트리는 깨끗했다. 아래는 이 문서와 함께 커밋하는 Phase 2 변경이며,
과거 학습 실행 당시 커밋과 구분한다. 검증은 20:15~20:36 KST 사이 전체 회귀와
관련 검사를 수행했다. 실제 원격 반영 SHA는 완료 보고와 노션에 기록한다.

## 무엇이 달라졌나

Phase 1은 파일을 폴더에 배치한 단계였다. 이번에는 파일 안의 역할을 나눴다.
수식·정책망·보상·gain·안전 마진·7후보 선택·상태 전이 의미를 유지했다.

| 이전의 혼합 파일 | 현재 구현 위치 (`src/autonav/` 기준) |
| --- | --- |
| `environment/womd_control/control.py` | `contracts/control.py`, `planning/trajectory.py`, `control/{pd,vehicle_model,tracking}.py`, `safety/{types,trajectory}.py` |
| 환경 내 보간·도로 기하 | `planning/interpolation.py`, `scenarios/road_geometry.py` |
| `training/sac/{policy,networks}.py`, scripts 모델 factory | `planning/sac/`의 추론·공유 신경망·actor/critic factory |
| PPO 추론 폴더의 loss/state | `training/ppo/{loss,state}.py` |
| `five_behavior_data.py` | `scenarios/five_behavior_manifest.py`, `training/sac/{configuration,provenance}.py`, `io.py`, `provenance.py` |
| `five_behavior_runner.py` | 학습은 runner 유지, 사전 확인은 `training/sac/preflight.py`, 추론은 `planning/sac/inference.py`, 평가·지표는 `evaluation/sac/` |
| `sac_command_reference.py`의 긴 버전 선택문 | `planning/fan/configuration.py`, `planning/references/registry.py` |
| 9개 진단 파일의 동일 사례 선택 | `evaluation/sac/diagnostics.py` |
| 같은 residual speed 구현 2개 | 기존 `planning/references/sac_residual_speed.py` 하나를 공유 |

[현재 구조와 행동별 탐색 안내](../architecture/framework.md),
[46개 이동 그룹 및 중복 통합 목록](../architecture/phase2-symbol-map.json).
Reference 46종의 클래스·버전 선택값·오류 메시지와 옵션 적용 순서는 보존했다.
비슷해도 검증 조건과 전역 의존성이 다른 진단 audit 함수는 통합하지 않았다.

기존 import·CLI·pickle용 export를 유지한다. 새 코드와 계측은 구현 소유 모듈을 사용한다.
특히 `_scene_checks` 계측은 호환 `control` 파일이 아닌 `safety.trajectory`에서 한다.
SAC/PPO 추론 import는 training/scripts를 초기화하지 않는다. `src/autonav → scripts` import는
0개다. 평가는 runner와 분리됐지만 collection·초기화·preflight는 기존 학습 모듈과 공유한다.

## 기준선과 보존

로컬 감사 폴더: `outputs/refactor_phase2_20261203/` (Git 제외).
`baseline.json`은 시작 HEAD, tracked 1,127개, 개인 389개, 보호 입력 5개 및 exclude 해시를 보관한다.
`baseline.tar` SHA는 `a96012adcdff4e53e9e3889f72584a7c9ad1552a90f01706ca5caf77d697b281`이다.
비교 사본 `baseline/`은 그 Git archive와 해당 Git HEAD를 사용하고 로컬 데이터/outputs를 연결했다.

검사 결과 config/data 246개, 개인 389개, 보호 입력 5개, `.git/info/exclude` 불변.
requirements와 `pip freeze` 전후도 동일하다. 모델·manifest·원본 결과를 수정하거나 삭제하지 않았다.
Phase 1 검사 스크립트를 재사용하다 Phase 1의 `strict-restore.json`을 같은 결과로 한 번 다시
저장했으며 이후 Phase 2 전용 경로로 분리해 재실행했다. 연구 모델·실험 결과 원본과는 별개다.

## 검증 명령과 결과

기존 `its-merge` Python 3.10.21, JAX/JAXlib 0.6.2, CPU에서 수행했다.
Node는 기존 설치 v24.22.1을 사용했다. 수치 라이브러리 업그레이드 없음.

```bash
python -m pip install -e . --no-deps --no-build-isolation
python -m pip wheel . --no-deps --no-build-isolation \
  --wheel-dir outputs/refactor_phase2_20261203/wheel
JAX_PLATFORMS=cpu WANDB_MODE=offline python -m pytest tests/ -m 'not slow' -q \
  --junitxml=outputs/refactor_phase2_20261203/pytest.xml
JAX_PLATFORMS=cpu WANDB_MODE=offline python -m pytest -q \
  tests/test_architecture.py tests/test_packaging.py \
  tests/visualization/test_sac_evaluation_media.py \
  tests/training/test_sac_replanning_diagnostic.py tests/five_behavior/test_joint_runner.py
node --test tests/web/*.cjs
git diff --check
```

| 검사 | 실제 결과 |
| --- | --- |
| 전체 일반 pytest | **1,891 통과 / 기존 실패 1 / skip 0 / slow 3 제외**, 1,237.09초 |
| 최종 관련 검사 | 53 통과, 7.79초, NumPy 기존 deprecation 경고 1 |
| 패키징 | 10 통과; frozen 소스와 config 우선 사용 및 변조 거절 포함 |
| 웹 Node | 48 통과, 실패 0 |
| editable / wheel | 설치·빌드 성공 |
| Python 구문 / 의존 관계 | 735파일 AST 파싱; autonav 251모듈에서 scripts import 0, 정적 최상위 직접 import 순환 0 |
| 추출 구현 AST | 95개 정의 중 import 제외 91개 일치. 차이 4개는 selector 선택 구조와 provenance/factory 해시 경로 |
| Reference 선택 | 정상 설정·46버전·잘못된 입력 총171경우에서 객체 구성과 오류 종류·문구 일치 |
| 보호 파일 | config/data246·개인389·보호입력5 및 exclude·requirements 불변 |

전체 검사 시작 뒤 추가한 media/packaged-runtime 사례는 최종 관련 검사에 포함된다.
검사 집합이 겹치므로 숫자를 합산하지 않는다. 전체 수집 당시 선택된 검사는 1,892개다.
기존 실패는 `tests/training/test_run_training.py::test_run_training_action_stats_only_count_policy_mask_one_rows`이며,
기대 `[0,0,0,1]` / 실제 `[0,0,0.25,0.75]`가 Phase 1 결과와 같다. 기존 JAX x64 전역 설정
의존 실패로 기록하고 전체 설정이나 assertion을 바꾸지 않았다. 이번에 단독 x64=false 검사를
재실행하지는 않았다. Phase 1의 단독 통과 이력과 이번 전체 실패를 구분한다. 정적 의존 검사에서 함수 내부 지연 import와
동적 호환 alias는 순환 그래프 범위 밖이다. 모든 동적 순환이 없다는 증명은 아니다.

초기 분리 작업에서 ROOT/MODES import 연결 오류가 수집 단계에 드러나 수정했다.
첫 관련 검사는 53통과/2실패: 소스 지문의 독립 기대 목록과 안전 검사 monkeypatch 소유 모듈을
새 위치로 맞춘 후 동일 검사 55개가 통과했다. assertion·gain·안전 기준은 낮추지 않았다.
`collect.log`, `targeted-first.log`, `targeted-second.log`에 초기 실패와 수정 후 결과를 보존한다.

## 고정 모델의 수치 대조와 복원

비교 기준은 Phase 1 Git 사본, 대상은 Phase 2 작업트리다. 모델은 다음 원본을 사용했다.

- SAC: `outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000`
- learner SHA: `d624af1e333147e20219358919c6cd3626bfee67f42dcef3707053c659e10699`
- checkpoint manifest SHA: `b79365df7caa0c1610e75c3e0beeabd17dcf5876ec44a71413351aeaf54717c3`
- config: `configs/experiments/sac_five_behavior_preppo_candidate_20261202.json`
- 장면 manifest: `outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json`
- 장면 manifest SHA: `cfdba3331040bd844fbdd4db3400daa36888f45918e13389128d27cc33029639`

`JAX_PLATFORMS=cpu JAX_ENABLE_X64=true`에서 `parity_probe.py`를
`PHASE2_SOURCE=outputs/refactor_phase2_20261203/baseline`과 `PHASE2_SOURCE=.`로 각각 실행했다.
위 config/manifest/checkpoint를 인자로, `--output`은 `parity-before`/`parity-after`로 지정했다.
각 행동의 train 첫 조건 5개 × 6tick = 코드별 30tick, 실제 고유 원본은 3개다.
KEEP/FOLLOW는 `1040032268476ad1` frame102, MERGE/AVOID는 `21f584ad2dd5d7b8` frame56,
STOP은 `13aa35ab0bfd6381` frame2를 썼다. 독립 test 또는 새 주행 성능 평가가 아니다.

seed0 평균 행동과 별도 확률 seed0/42에서 SAC 출력·waypoint·fan 후보/선택/검사,
PD 제어·메모리·Waymax 자차 상태·피드백이 정확히 일치했다.
무작위 episode UUID와 처리 시간만 대조에서 제외했다. 30틱 모두 NEW 경로였다.
고정 가중치를 검사 harness에서 읽었으며 모델 바이트는 불변이다. 이는 production strict loader로
새 코드에 과거 체크포인트를 이관했다는 뜻이 아니다.

거절·fallback은 별도 합성 직선 장면의 코드별 5틱에서 대조했다. EMERGENCY →
새 reset의 NEW → REUSED → REUSED → BRAKE 결과와 제어·검사·자차 상태·메모리가
정확히 일치했다. episode UUID만 제외했다. `fallback-summary.json`과
`fallback-before.json`/`fallback-after.json`에 보존했다.
보조 출력 직렬화에서 mappingproxy·ExecutionAttempt 처리 오류가 발생해 검사 harness의
중첩 자료형 JSON 변환을 보완했다. 최종 명령은 두 PHASE2_SOURCE에 대해
`JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python outputs/refactor_phase2_20261203/fallback_probe.py <결과.json>`이다.
해당 초기 오류 로그도 보존하며 실행 알고리즘은 변경하지 않았다.

SAC 엄격 복원은 Phase 1에서 마련한 원본 source135개 복원 폴더에서 이번에 다시 실행했다.
원래 `prepare()`의 versions 전체와 원본 metadata가 일치한 뒤 원래 strict loader로
update1000/BC0/replay6120/policy RNG `[4217175382,29624187]`/scene RNG를 복원했다.
별도 새 학습 실험은 시작하지 않았다. 일반 pytest의 소규모 학습 단위 검사는 이와 구분한다.

ITS PPO의 `outputs/checkpoints/full_seed0_step000017.pkl`도 양쪽 소스에서 복원했다.
원본 SHA `eab142f3e75e58e5617f1360529ebf0983e727616d7aa0c7fbbab8c5b5961e2a`,
정책·가치망·optimizer·난수 56leaf SHA
`6899ae5c4f711b7bfaef9dae6c6756ba3f205075f3c979a82eb8ad4e8f2919b6`가 같다.
env35812step/PPO17update/seed0 유지. 과거 실행 git SHA는 `46a01df6c6d8485ad15a30e7b0575dbb53d4edfe`다.

세부 근거: 로컬 `parity-summary.json`, `parity-before/report.json`, `parity-after/report.json`,
`strict-restore.json`, `strict-restore-final.log`, `its-old.json`, `its-new.json`, `ast-parity.json`,
`reference-before.json`, `reference-after.json`, `preservation-check.json`.

## 호환성과 웹

새 소스 지문에 실제 분리 모듈을 포함했다. 기존 해시를 새 해시로 번역하거나 과거 모델의
factory 검사·원본 metadata를 바꾸지 않았다. 과거 SAC 모델을 새 코드에서 직접 strict 복원하면
원래와 같이 source/factory 불일치로 거절된다. 당시 소스 복원 경로는
[Framework 안내](../architecture/framework.md#과거-체크포인트와-실행)를 따른다.
패키징 이후 커밋도 해당 사본의 src와 frozen config를 사용하도록 복원 실행기를 보완했다.

대시보드의 구현 존재 목록과 영상의 공통 runtime 해시 검사도 분리된 모듈을 반영했다.
새 증거에서 PD/차량/안전 구현 누락 또는 변경을 감지하며 과거 증거 집합은 보존한다.
실제 integration_candidate1000 보고서를 backend로 읽어 COMPLETE/update1000/평가 항목2개와
새 구현 존재를 확인했다. 과거 source135와 현재 소스의 MISMATCH, 설정 차이0도 확인했다.
`dashboard-readcheck.json`은 로컬 읽기 결과이며 2개 항목을 2개 독립 장면으로 해석하지 않는다.

기존 웹 서버를 재시작하지 않았다. 새 backend 적용은 사용자가 기존 웹 터미널에서
서버를 종료한 뒤 저장소 루트·기존 환경에서 실행한다.

```bash
python scripts/web/serve_sac_dashboard.py
```

새 서버·브라우저 화면 검사는 미실행이다. 실제 서버 적용과 코드·단위 검증을 구분한다.

## 남은 작업

실제 팀원 PPO 통합, GPU, slow 전체 데이터 검사, 독립 test, 전체43조건 주행 성능 재평가는
미실행이다. 구조 변경만으로 기존 주행 실패·제동 한계가 해결됐다고 판단하지 않는다.
과거 ITS 설명은 README/HANDOFF 아래에 이력으로 보존하고 상단에 현재 구조를 표시했다.

Phase 3에서는 같은 브랜치에서 현재/과거 config와 실행 명령·실험 산출물 연결을 정리한다.
연구 파일의 삭제·archive 이전은 의존 관계·복원 방법을 제시한 뒤 별도 승인 대상이다.
Phase 2에서 연구 파일 삭제, Phase 3 착수, PR 생성·main 병합은 하지 않는다.

## 커밋과 기록

아래 제목·본문으로 이 단계의 구현과 검증을 커밋한다. 원격 반영 여부와 실제 SHA는
push 후 `git ls-remote origin refs/heads/refactor/yuntae_261203 refs/heads/main`으로 확인한다.

```text
refactor(internal): 모듈별 책임 분리 및 코드 의존 관계 개선

[Phase 2 - Internal Refactoring]

변경 목적:
- 혼합 파일의 역할을 나누고 실제 구현 위치와 의존 방향을 명확히 함

주요 변경:
- PD·차량 모델·경로 보간·안전 검사와 공통 상태형을 분리
- SAC 추론·모델 factory, PPO 학습 상태·loss, 평가·지표·데이터·provenance 분리
- src에서 scripts로 향하는 import 제거, 동일 진단 함수와 residual speed 구현 통합
- Reference 46종을 보존하고 선택 registry와 옵션 적용 로직을 분리
- 새 구현의 소스 해시·원본 소스 복원·웹 증거 검사를 함께 반영

호환성 및 검증:
- 전체 pytest 1891통과, 기존 x64 의존 실패1, slow3제외; 최종 관련53통과·웹48통과
- 고정 SAC 5행동 30틱과 합성 fallback 5틱 전후 결과 일치, Reference171경우 일치
- SAC 원본 소스135개에서 replay6120·RNG 엄격 복원, ITS PPO 실제 pickle 상태 일치
- editable·wheel 빌드 성공, 모델·설정·데이터·개인 자료·라이브러리 보존

남은 범위:
- 과거 모델의 새 코드 migration은 미구현이며 원본 소스 복원으로 실행
- 실제 팀원 PPO·GPU·slow·독립 test·주행 성능 재평가·새 학습 실험은 미실행
- 기존 웹 서버 적용은 사용자 재시작 필요, Phase 3 정리는 다음 작업
```

지정 노션의 02에는 진행 중 구현을 기록했다. 완료 결과는 첫 화면·02·03·04의 기존 페이지에
갱신하고 다시 읽어 확인한다. 이전 Phase 1 및 실험 실패 이력은 보존한다.
