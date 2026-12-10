# Framework Phase 3 — 실험 관리·실행 명령·파일 정리

2026-12-03 KST, `refactor/yuntae_261203`에서 사용자의 “Phase 3 진행하자” 요청을 수행했다.
시작 HEAD는 `44b6e1d0b5ca382da112c231b5b3786c219ce786`, 시작 작업트리는 깨끗했다.
같은 브랜치에서 작업하며 main 병합·PR 생성은 하지 않는다. 최종 검증 결과와 push SHA는
완료 보고와 지정 노션에 기록한다.

## 변경과 이유

이전에는 설정과 결과가 여러 곳에 있고 각 CLI 경로를 직접 알아야 했다.
현재는 원본을 유지하면서 `experiments/`에서 연결을 찾고 `python -m scripts`에서 명령을 고른다.

```text
experiments/
  README.md                 현재·과거 기록의 의미와 유지 방법
  catalog.json              주요 기록5개, artifact40항목/고유파일35개
  inventory.json            설정229개·스크립트263개 분류
  update_inventory.py       검토용 목록 재생성 (catalog hash 자동 변경 없음)
scripts/
  __main__.py               공통 명령14개 → 기존 스크립트로 프로세스 교체
  project_catalog.py        읽기 전용 list/show/verify/inventory
  README.md                 명령별 대응표와 과거 모델 실행 안내
src/autonav/                Phase 2의 구현·호환 코드 그대로 유지
configs/, data/, outputs/   본문·원본 경로 유지, 빈 placeholder만 정리
```

- 현재 인계 후보 / 학습 당시 기록 / 초기 Actor 의존성 / 미채택 비교 / 기존 ITS를 분리했다.
  인계용 config와 학습 config의 selector가 다름을 명시했다. 전자는 새 학습 금지이며 후자의
  과거 제한 학습 승인을 이번 작업의 새 학습 승인으로 해석하지 않는다.
- config229개는 주요 기록 연결10 / 추가 검토가 필요한 실험 옵션208 / 공통·기존 설정11로
  구분했다. scripts263개는 공통 진입점14 / 호환24 / ITS 진단 모듈7 / 기타 연구 진입점156 /
  helper62다. 목록에 없다는 이유로 미사용·폐기라고 판단하지 않는다.
- source hash·CLI·pickle·실험 재현 의존성 때문에 과거 코드/설정은 물리적으로 archive에
  옮기지 않았다. 현재/과거의 구분은 목록과 문서에서 수행했다. 연구 원본 복원성을 우선했다.
- 공통 진입점은 하위 CLI를 import해서 실행하지 않고 `os.execv`로 실제 스크립트로 교체한다.
  인자와 CWD, PID/종료 신호, 기존 웹 process matching을 유지한다. shell 문자열을 실행하지 않는다.
- catalog 검사는 실제 파일의 SHA만 대조한다. 로컬 파일 부재·변조·저장소 파일 부재를 구분하며,
  `--require-local`에서 로컬 누락도 실패한다. runtime 호환성이나 주행 성능 검사가 아니다.
- 웹의 개발 상태에는 목록 메타데이터를, 화면에는 목록 조회 명령을 추가했다. catalog의 등록만으로
  모델이 검증됐다고 표시하지 않는다. 기존 결과·실패·영상 연결은 유지한다.

[실험 목록](../../experiments/README.md), [공통 실행 명령](../../scripts/README.md),
[최종 Framework](../architecture/framework.md), [삭제 판단·소스 미확인 파일 목록](framework-cleanup-20261203.md).

## 실제 삭제와 보존

0바이트 `configs/.gitkeep`, `data/.gitkeep`, `data/manifests/.gitkeep`, `tests/.gitkeep`만 제거했다.
각 폴더에는 실제 추적 파일이 있고 코드/설정에서 참조하지 않았다. `.gitignore`의 해당 data
예외2줄만 함께 제거했다. 연구 파일 삭제 또는 archive 이동은 하지 않았다.

캐시·빌드 생성물은 후보표만 작성했다. 원본 존재 pyc732개, 이동된 소스 대응 pyc213개,
원본 미확인 pyc51개, pytest cache1곳, build/egg-info2곳, 개인 부가정보11개다.
소스 미확인51개는 삭제 보류다. 수량은 테스트 도중 검사한 시점의 값이며 새 생성물이 늘 수 있다.
outputs 보관본·외부 데이터·다른 worktree는 이 후보 조사에서 제외했다.

`src/autonav`252파일(그중 Python251), config/data의 본문243파일, 개인389파일, 보호입력5개,
`.git/info/exclude`가 시작 기준과 같다. config/data에서 빠진3개는 위 0바이트 placeholder다.
수치 라이브러리 버전과 requirements도 유지했다. pip freeze의 editable 저장소 HEAD 표기 변화는
라이브러리 업그레이드와 구분한다. 별도의 새 학습 실험·성능 개선·안전 기준 변경은 없다.

로컬 근거는 `outputs/refactor_phase3_20261203/baseline.json`, `preservation-check.json`,
`cleanup-inventory.json`이다. 원본 모델/결과와 분리된 감사 산출물이며 Git에 넣지 않는다.

## 실제 검증

기존 its-merge Python3.10.21/JAX0.6.2, CPU, 기존 Node v24.22.1을 사용했다.

```bash
JAX_PLATFORMS=cpu WANDB_MODE=offline python -m pytest tests/ -m 'not slow' -q \
  --junitxml=outputs/refactor_phase3_20261203/pytest.xml
JAX_PLATFORMS=cpu WANDB_MODE=offline python -m pytest -q \
  tests/scripts/test_project_catalog.py tests/training/test_sac_project_status.py
node --test tests/web/*.cjs
python -m scripts catalog verify --require-local
python -m scripts sac status --output outputs/sac_five_behavior_integration_candidate1000_20261201
python experiments/update_inventory.py --output outputs/refactor_phase3_20261203/inventory-final.json
diff experiments/inventory.json outputs/refactor_phase3_20261203/inventory-final.json
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir outputs/refactor_phase3_20261203/wheel
git diff --check
```

| 검사 | 이번 결과 |
| --- | --- |
| 전체 일반 회귀 | **1,903통과 / 기존 실패1 / skip0 / slow3제외**, 1,227.47초 |
| 공통 CLI/catalog/웹 상태 관련 | 초기12통과, 최종 패키징 포함22통과, 1.48초 |
| Node 웹 | 48통과 |
| catalog의 실제 로컬/추적 파일 | 40항목/고유35파일 모두 SHA 일치, 누락0 |
| 목록 재생성 | 현재229개 설정·263개 스크립트와 JSON 동일, 명시 config 참조 누락0 |
| 공통 CLI | 14개 명령 모두 실제 --help 종료0; `sac --help` 기존 CLI와 stdout 동일, 인자/execv 교체 검사 통과 |
| wheel | 빌드 성공, 공통 CLI/catalog와 기존 구현 포함 |
| 기존 SAC 복원 | 원본135소스 strict restore, update1000/BC0/replay6120/policy·scene RNG 복원 |
| 기존 ITS PPO 복원 | 실제 pickle 복원, Phase2와 같은56leaf 지문 |
| 웹 | 기존 서버 HTTP200·신규 조회 명령 표시·JS 오류0. 새 backend 메타데이터는 서버 재시작 전 미반영 |

전체 실행 시각은 21:03:24~21:23:51 KST다. 유일한 실패는
`tests/training/test_run_training.py::test_run_training_action_stats_only_count_policy_mask_one_rows`이며
Phase2와 같은 기대 `[0,0,0,1]` / 실제 `[0,0,0.25,0.75]`다. 기존 JAX x64 전역 설정
의존 실패를 유지했고 설정/assertion을 바꿔 통과 처리하지 않았다. 새 회귀 실패는 없었다.

전체 검사는 기존 소규모 학습 단위 검사를 포함하지만 별도 새 강화학습 실험은 시작하지 않았다.
중복되는 관련 검사 수를 전체 수치에 합산하지 않는다.

SAC 복원은 `strict_restore_probe.py`를 Phase3 감사 경로로 복사해 기존 원본 source 복원 폴더에서
재실행했다. learner SHA `d624af1e333147e20219358919c6cd3626bfee67f42dcef3707053c659e10699`,
checkpoint manifest SHA `b79365df7caa0c1610e75c3e0beeabd17dcf5876ec44a71413351aeaf54717c3`.
policy RNG `[4217175382,29624187]`, scene RNG 및 replay6120 복원, 모델/metadata 원본 불변이다.
새 패키지로 과거 checkpoint를 migration한 것은 아니다.

ITS 모델은 `outputs/checkpoints/full_seed0_step000017.pkl`, 원본 SHA
`eab142f3e75e58e5617f1360529ebf0983e727616d7aa0c7fbbab8c5b5961e2a`.
복원56leaf SHA `6899ae5c4f711b7bfaef9dae6c6756ba3f205075f3c979a82eb8ad4e8f2919b6`,
env35812/PPO17/seed0 및 모델 불변을 확인했다.

Phase2의 고정 SAC30tick·fallback5tick 수치 대조는 이번에 반복 실행하지 않았다.
대신 해당 계산/호환 코드의 바이트 불변과 전체 회귀·실제 모델 복원을 확인했다.
과거 수치 대조 결과를 이번에 새로 실행한 주행으로 기록하지 않는다.

## 웹 적용과 검사 한계

현재 코드의 backend 함수를 직접 호출해 catalog5기록·현재 인계ID·verified=false와
기존 integration_candidate1000의 COMPLETE/update1000/평가항목2개를 확인했다.
평가항목2개를 독립 장면 수로 해석하지 않는다. 기존 보고서의 과거 지문도 유지한다.

브라우저 검사는 기존 PID352998/포트8765 서버에서 수행했다. 새 static 조회 명령은 보였지만,
이 서버의 예전 Python 모듈에는 새 catalog 상태가 없다. 실행 중 서버/학습을 중단하지 않았다.
새 backend를 적용하려면 사용자가 기존 웹 터미널에서 서버를 종료한 뒤 실행한다.

```bash
python -m scripts web
# 같은 기존 명령: python scripts/web/serve_sac_dashboard.py
```

초기 headless 브라우저는 libnspr4 누락으로 실패했다. 기존 `/tmp`의 보관 라이브러리를 해당
검사 프로세스에만 연결했고 프로젝트 의존성을 설치/업그레이드하지 않았다. 한글 폰트가 없는
headless 환경에는 기존 Windows 글꼴을 임시 fontconfig로 연결했다. CSP를 유지한 채 검사
harness의 대기 방식을 수정했다. 초기 도구 오류와 재검사 로그를 함께 보존한다. README의 과거 ITS 구현 링크1개도
실제 현재 경로로 고쳤으며 관련 문서의 상대 링크 대상을 확인했다.

로컬 근거: pytest.log/xml, targeted.log, web-tests.log, catalog-verify-final.json,
strict-restore.json/log, its-new.json, dashboard-readcheck.json, browser-check.json, dashboard.png,
wheel.log, environment.txt. 기존 서버 화면은 연결됨·사용자 오류 표시 없음까지 확인했다. 별도 브라우저 미리보기에서는
현재 backend 함수의 실제 응답을 `/api/project`에만 제공해 목록5개 표시·JS 오류0을 확인했다.
이 응답 미리보기는 서버에 새 backend가 적용됐다는 뜻이 아니다. `browser-preview.json`과
`dashboard-preview.png`에 구분해 보존했다. 새 backend로 재시작한 서버 화면은 미검증이다.

## 남은 작업과 기록

실제 팀원 PPO 연결, GPU, slow 전체 데이터, 독립 test, 새 학습, 전체43조건 주행 성능 재평가는
미실행이다. 연구 성능과 기술적인 구조 정리 완료를 구분한다. 원본 미확인 bytecode와
연구 자료 삭제/archive는 필요할 때 대상·근거·복원 방법을 확정해 별도 승인받는다.

Phase3가 끝나면 사용자 검토 후 최종 PR/병합 여부를 결정한다. 자동으로 PR을 만들거나
main에 병합하지 않는다. 지정 노션 첫 화면/02/03/04의 완료 상태와 실제 원격 SHA는
push 후 갱신하고 다시 읽어 확인한다. 과거 Phase1/2 및 실험 실패 이력은 보존한다.

다음 한국어 제목·본문으로 같은 브랜치에 commit/push한다. 실제 SHA와 원격 일치는 완료 보고와 노션에서 확인한다.

```text
refactor(cleanup): 실험 관리 구조 정리 및 실행 방식 표준화

[Phase 3 - Project Cleanup]

변경 목적:
- 현재 인계 후보와 과거 학습·비교의 설정, 모델, 결과를 명확히 연결

주요 변경:
- experiments에 주요 기록5개, artifact40항목/고유35파일과 전체 설정229개·스크립트263개 목록 추가
- python -m scripts 공통 명령14개 및 읽기 전용 catalog 조회·파일 해시 검사 추가
- 기존 CLI 인자·PID·신호와 원본 경로를 보존하고 웹 목록 안내·상태 동기화
- 실제 파일이 있는 폴더의 빈 .gitkeep4개만 제거, 캐시·소스 미확인51개는 판단표에 보존
- README/HANDOFF/Framework와 실행·실험·정리 문서 최신화

호환성 및 검증:
- 전체 pytest1903통과, 기존 x64 실패1, slow3제외; 최종 관련22통과·웹48통과
- 명령14개 도움말·목록 재생성·실제 artifact 해시·wheel 빌드 확인
- 원본 SAC source135개에서 replay6120/RNG 엄격 복원, ITS PPO56leaf 지문 유지
- 실제 웹 HTTP200/JS오류0, 새 backend 응답 미리보기 확인; 서버는 재시작하지 않음
- autonav252파일·설정/데이터 본문243파일·개인389파일·보호입력5개와 라이브러리 보존

남은 범위:
- 실제 팀원 PPO·새 학습·GPU·slow·독립 test·전체 주행 성능 재평가는 미실행
- 과거 모델은 당시 소스로 실행, 연구 자료 삭제/archive와 최종 PR·main 병합은 별도 검토
- 새 웹 backend 적용은 사용자 터미널에서 서버 재시작 필요
```
