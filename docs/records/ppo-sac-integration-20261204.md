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

## 남은 사용자 실행과 제한

사용자 실행 순서/명령은 [실행 안내](../onboarding/ppo-best021-handoff.md)를 따른다.
우선 `python -m scripts ppo-sac run --limit 3 --output outputs/ppo_sac_development_first3`로
대표 조건을 실행하고, 결과를 확인한 뒤20조건 전체를 실행한다. 중간 상태 resume는 없고
중단 결과를 보존한 새 output으로 재실행한다. 대시보드 backend 반영은 사용자 웹 재시작 필요.

팀원 원본17조건 중 outputs/data의 `.pb`6,066개(8,293,970,961bytes)를 내용 해시로
대조해9조건 경로를 찾았다. 나머지8조건은 로컬 raw 경로 미확보이며 TFRecord shard 전체
검색을 수행하지 않았다. `scene-content-search.json`에 범위/목록, `ppo-scene-paths.json`에
scene_id→경로를 남겼다. 원본17조건 전체 재현과 현재 GPU 성능은 주장하지 않는다.
팀원 PPO+Frenet17/10/12조건 과거 성능 기록과 현재 PPO+SAC 결과는 분리한다.
