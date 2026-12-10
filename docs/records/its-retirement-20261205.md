# ITS 개발 종료와 현재 실행 경로 정리

2026-12-05 KST. 사용자가 기존 ITS 개발 종료와 불필요 파일의 재확인 후 삭제를
승인했고, 진행 중이던 행동 비교 평가가 종료됐다고 알려왔다. 종료 상태를 확인한 뒤
옛 구현을 현재 개발 경로에서 제거했다. 현재 5행동 PPO·SAC·PD 동작은 유지한다.

## 기준과 복원

- 브랜치: `refactor/yuntae_261203`.
- 정리 직전 복원 커밋: `01788d6f7f9ec5960538d7f26a075d8914b7d3f8`.
- 현재 변경은 이 문서와 같은 작업 단위로 관리한다. 과거 실험 실행 커밋과 구분한다.
- 원본 소스·설정·테스트 996파일을 로컬
  `outputs/its_retirement_20261205/source-before.tar.gz`에 보관했다.
  SHA-256: `b1cd97ca85ce9aa2f9a064495c59065b43bc5cc26088672063ad91537ff41bf1`.
- `experiments/historical.json`의 `its-retirement-20261205`에 삭제 파일별 경로,
  Git 소스·로컬 소스 해시를 기록했다. 삭제 전에 두 복원 경로의 바이트를 확인했다.
- 복원 커밋은 퇴역 직전 개발 소스다. 옛 checkpoint의 **학습 당시 소스**와 같다는
  주장은 아니며, 모델 이관·학습 재개·성능 검증은 별도다. 원본 모델 해시는 유지했다.

```bash
python -m scripts catalog history its-retirement-20261205
python -m scripts catalog verify-history its-retirement-20261205 --require-local
# 새 경로에 소스만 복원하며 설치·학습·평가를 실행하지 않는다.
python -m scripts catalog restore its-retirement-20261205 \
  --snapshot --output outputs/its_source_restore_review
```

실제 복원 검사는 별도 로컬 `outputs/its_retirement_20261205/restore-proof/`에서
수행했다. 996파일 복원과 제거 대상 269파일 해시 일치를 확인했다.

## 제거 및 유지 범위

| 위치 | 제거 파일 | 내용 |
| --- | ---: | --- |
| `src/autonav/` | 66 | ITS 4행동 PPO·환경·보상·Frenet·MPC 47파일, 전용 학습 공통·시각화, 이에 의존하는 옛 SAC teacher/runtime/진단 |
| `scripts/` | 111 | 위 구현을 import하거나 하위 프로세스·동적 해시로 요구하는 옛 학습·평가·진단·그림 실행기 |
| `tests/` | 87 | 퇴역한 실행 경로만 검증하는 테스트. 공용 기능 검증은 아래와 같이 유지·이관 |
| `configs/` | 5 | `downstream.yaml`, `observation.yaml`, `reward.yaml`, `ppo/{train,smoke}.yaml` |
| 합계 | **269** | 직전 작업의 캐시/빌드/임시 환경 삭제와 별도 집계 |

현재 `src/autonav/` Python203개, `scripts/` Python103개, 설정224개다.
숫자는 이번 작업 직후 기준이며 파일 수 자체를 완료 조건으로 삼지 않는다.

현재 결합 평가·SAC 학습이 사용하는 핵심 소스104개의 바이트를 유지했다.
새5행동 PPO `decision/ppo/{networks,policy}.py`, SAC 추론·학습·보상·관측·행동,
PD·안전 기준을 변경하지 않았다. 공용 MERGE 데이터 기하·선정 기능과 데이터셋,
현재 및 과거 checkpoint, 보고서·영상·실패 기록을 보존했다.

공용 테스트는 퇴역 테스트와 구분했다. 수집·리플레이·보상·실패 재현·영상 테스트의
옛 Frenet fixture는 기존 `scripted_proposal`로 바꿨다. SAC의 BC 없는 유한한 단일
업데이트 검사는 `test_sac_learning.py`로 이관했다. 웹의 읽기 전용 HTTP와 과거 결과
표시 검증을 유지했고, 종료한 실험 launcher 전용 테스트는 소스와 함께 복원 대상으로 뒀다.
기존 옛 PPO 통계 테스트의 실패가 알고리즘 수정으로 해결됐다는 의미는 아니다.

## 연결 코드와 안내

- `scripts/__main__.py`에서 옛 `ppo`, `ppo-smoke`, `visualize-ppo`, `diagnose` 명령을
  제거했다. 현재 명령은 `ppo-check`, `ppo-sac`, `sac`이며 공통 메뉴는 12개다.
- `pyproject.toml`에서 사라진 8개 패키지 등록을 제거했다.
  `_legacy_modules.json`의 옛 대상 58개를 제거하고, 현재 SAC 직렬화 import가 필요한
  `src.training` 부모를 `autonav.training`으로 연결했다. 현재 호환148개는 유지한다.
- 독립적으로 쓸 수 있는 과거 결과 집계·실패 분석·영상 기능은 유지했다.
  `render_sac_evaluation.py`는 소스 부재를 변경으로 판정하고, 이전과 같이 검증된
  당시 영상/소스 근거를 요구한다. 소스가 없다고 해시 검사를 생략하지 않는다.
- 실험 목록은 ITS를 현재 실행 지원에서 복원 기록으로 바꿨다. 원본 pickle은 그대로다.
  공통 웹 요약의 과거 실행기 수는 코드·테스트·설정 수와 구분해 133개로 표시한다
  (기존22 + 이번111). 루트 호환 파일70개는 별도다.
- 웹 상태 수집은 제거한 진단 대신 현재5행동 실행기의 존재를 확인한다.
  `README.md`, 실행·진단·Framework·인계·협업 안내와 로컬 `AGENTS.md`를 갱신했다.
  날짜가 있는 과거 기록은 남기고 당시 명령임을 표시했다. AGENTS는 기존 로컬 제외
  정책을 유지하므로 Git 추적 파일은 아니며, 팀 공유 규칙은 협업 문서에도 반영했다.

## 검증과 한계

기존 its-merge Python에서 CPU/x64, `PYTHONDONTWRITEBYTECODE=1`,
`WANDB_MODE=offline`으로 실행했다. 아래 `python`은 해당 환경의 Python이다.

1. 정리 전·후 `python -m tests.reference_baseline --output <새 파일> --compare <기준>`:
   5행동×6틱의 관측·경로·안전 판정·PD 제어·상태/종료 **EXACT_MATCH**.
   양쪽 SHA는 `784c4e5475eb742965086f74cb56ebc267d14ca95fc360071f7b8115d99cf604`.
2. 원본 저장 관측으로 `check_frozen_parity.py` 실행: PPO9관측/입력297텐서·logits·value·행동,
   SAC30관측의 deterministic/seed0 sampled60출력과 파라미터48leaf 정확히 일치.
   최대 절대오차0. 원본 이관 profile·checkpoint 해시를 수정하지 않았다.
   이는 CPU 고정 입력 추론이며 새 WOMD 주행이나 주행 성능 판정이 아니다.
3. `python -m pytest tests/ -q -m 'not slow' -p no:cacheprovider`:
   **1116통과/2실패**, 266.70초. 두 실패는 이동 당시 replacement가 현재에도 존재하고
   퇴역 실행기가22개라는 구조 기대값이었다. 복원 기록 및 현재133개 기준으로 갱신하고,
   현재 코드가 퇴역 구현을 import하지 않는 검사도 확장했다.
4. 이후 `tests/scripts/test_canonical_entrypoints.py`, `test_project_catalog.py`,
   `tests/test_packaging.py`, `tests/visualization/test_sac_evaluation_media.py` 집중 검사
   **30통과**. 신규 현재 PPO/SAC 호환 및 과거 영상 증거 검사2개도 포함한다.
   전체 검사를 다시 돌린 결과로 합산하지 않는다. 최종 전체 수집은 **1120개/수집 오류0**이다.
5. `node --test tests/web/*.cjs`: **51통과**.
6. catalog 현재 artifact/로컬 hash 검사, 퇴역 Git·로컬 소스 검사와 실제 소스 복원 통과.
   평가의 입력·모델·결과14파일 해시 보존 확인. 이는 모든 과거 모델의 실행 검증이 아니다.
7. `python -m scripts web-status`를 실행해 `outputs/sac_dashboard_project/current.json`을
   갱신했다. 실제 최종 보고서와 backend를 대조: COMPLETE/9회/1058tick,
   ROUTE_GOAL7·TASK_LOST2, 성능 합격 false. 서버는 자동 재시작하지 않았다.
8. 격리한 소스 사본에서 `python -m pip wheel . --no-deps --no-build-isolation`로 wheel을
   빌드했다. 현재 추론/CLI/직렬화 파일 포함과 퇴역 모듈 부재를 검사했다. 별도 폴더에
   풀어 외부 CWD에서 5행동 계약·SAC 호환과 새 메뉴를 import했다. 기존 환경 설치는
   변경하지 않았다. 첫 직접 ZIP import는 기존 호환 코드의 파일 경로 기반 JSON 읽기로
   실패했고, 실제 설치와 같은 압축 해제 형태에서 통과했다. 로그도 보존했다.

초기 수집에서 동적으로 호출되던 옛 초기화 실험 전용 테스트1개가 남아 오류가 났다.
해당 실행기와 같은 복원 목록으로 정리한 뒤 전체 검사를 진행했다. 실패 로그도 보존한다.
전체 로그·동일 입력 비교·삭제 목록·패키징 확인 자료는 로컬
`outputs/its_retirement_20261205/`에 있다. 새 학습/실제 주행/GPU/slow 검증은 수행하지 않았다.

웹 backend의 새 코드 반영은 사용자가 기존 웹 터미널에서 서버를 종료한 뒤
아래 명령으로 재시작해야 한다. 코드와 상태 JSON 갱신은 실제 서버 반영과 구분한다.

```bash
python scripts/web/serve_sac_dashboard.py
```

## 다음 작업

과거 reference 계보39개와 남은 중복 진단·전달용 호환을 기능 중심으로 정리하는 단계는
아직 남아 있다. 현재 쓰는 기능과 검증은 정식 구현에 남기고 과거 코드만 Git으로 관리한다.
이번 ITS 퇴역을 전체 Framework 리팩토링 완료로 보고하지 않는다.

동시에 진행된 01:25 KST 행동 비교 분석은 [통합 기록](ppo-sac-integration-20261204.md)에
그대로 보존했다. 뒤차 충돌 예측과 대상 관측 공백의 분석 근거는 해당 기록을 따른다.
이번 구조 정리로 TASK_LOST나 비상 구간을 수정했다고 주장하지 않는다. 후속 동작·규약
변경은 그 분석과 사용자 승인 범위를 확인해 별도로 진행한다.
