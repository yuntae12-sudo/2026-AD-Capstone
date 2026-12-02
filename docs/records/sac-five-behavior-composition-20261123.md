# 본 학습 경험 구성·대시보드와 자원 사용 확인

2026-11-23 KST. 사용자 요청: 본 학습을 유지하며 행동별 수집 경험의 구성을 분석하고 웹에 표시.
작업 도중 GPU 사용률이 낮은 이유도 읽기 전용으로 확인해 달라는 요청이 추가됐다.
branch `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`,
신규 변경 미커밋. 기존 변경 보존, commit/push 없음.

## 구현과 이유

- `scripts/sac_five_behavior_composition.py`: 표준 라이브러리만 사용하는 집계/JSON export.
  `ticks/decisions/episodes.jsonl`의 완성된 prefix만 읽으며, 추가된 줄은 캐시로 증분 처리한다.
  파일 교체/축소/동일 크기 재작성 시 해당 캐시를 초기화한다. 최대4run 캐시, 중복/손상/장면 혼합/
  경로 이탈은 오류로 표시한다. 보고서보다 tick 기록이 앞설 수 있어 차이와 연결 대기 수를 표시한다.
- 실제 tick 명령으로 전이·장면·방문 수를 귀속한다. 같은 scene 반복은 고유 장면을 늘리지 않는다.
  episode 시작 모드가 전체 주행 모드라고 가정하지 않는다. 완료 episode의 종료 표는 별도로 분리한다.
- 이동/정지는 유효 물리 tick의 post-step 속도 기준이며 `<0.1m/s`를 정지로 집계한다.
  HOLD는 정책 결정/새 전이로 세지 않는다. 거절의 분모는 decision, 비상제동의 분모는 전체tick이다.
  완료 명령은 `(episode_uid,command_id)`로 중복 제거한다. KEEP/FOLLOW는 완료율을 만들지 않는다.
- STOP은 HOLD·목표 앞·목표 근처/HOLD 전·목표 범위 밖 기타·미확인으로 분류한다.
  목표 거리/위치는 post-step 기록 우선, 없으면 정확히 다음tick의 pre-step anchor를 사용한다.
  다음 위치도 없으면 미확인. 현재tick pre-step anchor를 post-step으로 오인하지 않는다.
  목표 허용 거리는 실행 report의 환경 SHA와 일치할 때만 사용한다. 목표 앞 정지 자체가 실패는 아니다.
- `scripts/serve_sac_dashboard.py`의 읽기 전용 `/api/collection`과 adapter capability를 추가했다.
  `web/sac_dashboard/{app.js,five_behavior.js,index.html,style.css}`에 경험 구성·이동/정지 막대·
  STOP 구분·명령 완료·전환·장면별 집중도·종료/거절 내역을 연결했다. 5초 갱신 중 선택/열린 상세 유지.
  기존 주행 재생/평가와 과거 KEEP/FOLLOW 화면은 유지한다.
- source/config 차이는 추가 평가·재개 명령 앞에 안내한다. 호환성 검사 우회/원본 복원/정책 변경은 없다.

## 본 학습 기록의 분석 snapshot

**01:07:08 KST, 4,005전이 / 4,005tick / 완료31episode + 진행 중1episode, SAC update0.**
로컬 `outputs/sac_five_behavior_composition_20261123/analysis-snapshot.json`과 원본 prefix를
별도 구현으로 재집계한 `independent-audit.json`으로 검산했다. 개발 validation/독립 test가 아닌
사용자 본 학습 `outputs/sac_five_behavior_joint_train_20261122`의 초기 수집 기록이다.

설정 `configs/experiments/sac_five_behavior_joint_v1.json`, seed0, fresh 모델, warmup5000/행동별64,
batch256·update예산1000, 실행 장치 `cuda:0`, 환경/물리 실행은 CPU. 설정 override 없음.
manifest `outputs/sac_merge_stop_verified_20261122/manifest.json`, SHA
`49bf22be0e7cfbc20c2a9f2a53a512de3f65ca2b037ac24f9619174bdf3d92f6`.
분모와 prefix SHA는 snapshot에 보존한다. 실제 모델 hash는 이 집계에서 새로 검증하지 않았다.

| 실제 명령 | 전이 | 고유 scene | 방문 episode | 정지 / 유효tick | 제출 거절 / decision | 완료 / 관측 명령 |
|---|---:|---:|---:|---:|---:|---:|
| KEEP | 789 | 11 | 17 | 134/789 (17.0%) | 220/789 | 해당 없음 |
| FOLLOW | 790 | 9 | 16 | 78/790 (9.9%) | 202/790 | 해당 없음 |
| MERGE | 821 | 1 | 7 | 713/821 (86.8%) | 120/821 | 0/7 |
| AVOID | 813 | 5 | 8 | 622/813 (76.5%) | 122/813 | 0/8 |
| STOP | 792 | 6 | 7 | 556/792 (70.2%) | 125/792 | 0/7 |

각 행동의 경험 개수는 약19.7~20.5%로 균등하지만, 장면/움직임 구성은 다르다.
MERGE821개는 단일 scene의7방문이다. STOP 정지556tick은 목표 앞550·위치미확인6·HOLD0,
완료/해제/실제 재출발0이다. 앞550은 다음tick pre-anchor로 post위치를 확인한 것이고 마지막6은
위치를 추정하지 않았다. 현재3행동 완료0은 아직 업데이트 전의 수집 결과이며 학습 후 실패율이 아니다.

실제 명령 전환: KEEP→STOP4, FOLLOW→KEEP96, KEEP→FOLLOW92, KEEP→MERGE1,
FOLLOW→STOP3, FOLLOW→AVOID1. tick0 배정과 같은 모드 갱신을 제외했다.
전환 횟수 자체는 전환 성공률이 아니다. 현재 manifest MERGE train1/validation0 한계는 유지된다.

## GPU 사용률 질문에 대한 읽기 전용 확인

01:09:55 확인: train PID3839817, RUNNING, 4,170/5,000 경험, update0/1000, `updates.jsonl`0byte,
plan 장치 `cuda:0`. `nvidia-smi`는 RTX4060 8GB를 인식했다. 이때는 가중치 업데이트가 시작되지 않았다.

01:10:27~01:10:39 약12.36초 동안 `/proc/PID/task/*/stat`, report와 `nvidia-smi`를1초 간격으로 읽었다.
원본은 로컬 `outputs/sac_five_behavior_composition_20261123/resource-sample.json`.

- GPU 전체 사용률12~40%, 메모리 사용1563~1582MiB/8188MiB. 화면/다른 프로그램을 포함하는 GPU 전체
  수치이며 해당 학습 프로세스 전용 사용률/할당량으로 단정하지 않는다.
- 학습 프로세스 CPU89.59%(논리 코어1개=100% 기준), 주 thread82.71%. 사용 가능한 논리CPU20개.
  스레드가165개 있어도 주요 계산은 한 스레드에 집중된 snapshot이다.
- 해당12초 report 전이4220→4230, update0→0. report가10전이 간격이어서 짧은 구간의0.81전이/초는
  양자화 오차가 있다. 실행 전체 경과 기준은 약1.24전이/초이며 초기화/컴파일/저장 등을 포함한다.
- RAM15GiB 중 available11GiB, swap53MiB snapshot. 메모리 부족으로 느리다는 근거는 확인하지 않았다.

현재 코드는 runner의 `jax.default_device(cpu)` 안에서 한 환경을 순차 진행하고,
`make_policy`의1관측 추론과 batch256 learner update를 선택된 GPU에서 수행한다.
후보 생성/검사는 NumPy·도로/충돌 기하와 반복문을 포함한다. 현재 관찰은 **GPU 미인식보다 CPU 중심
직렬 수집이 속도를 제한할 가능성**을 지지한다. 함수별 시간 비율·PCIe/전송 비중·업데이트 이후
병목은 프로파일링하지 않았으므로 확정하지 않는다. GPU 사용률을 높이는 것 자체를 목표로 삼지 않는다.
현재 `auto`가 이미CUDA를 골랐으므로 옵션을cuda로 바꾸는 것만으로 이 구조가 병렬화되지는 않는다.

후속 제안: 현재 실행의 결과를 보존한 뒤 수집 단계별 시간을 측정해 후보 검사/환경 step/추론/전송/
기록 중 실제 병목을 좁힌다. 독립 환경 병렬 수집/검사 중복 계산 절감은 검증 후 검토할 제안이다.
이번에 batch/수집량/보상/안전검사/정밀도/학습 프로세스를 변경하지 않았다.

## 실행 검증과 적용 범위

실제 실행 명령:

```bash
python scripts/sac_five_behavior_composition.py --run outputs/sac_five_behavior_joint_train_20261122
python scripts/sac_five_behavior_composition.py --run outputs/sac_five_behavior_joint_smoke_20261122
PYTHONPATH=. python -m pytest -q \
  tests/training/test_sac_five_behavior_composition.py \
  tests/training/test_sac_five_behavior_dashboard.py tests/training/test_sac_dashboard.py \
  tests/training/test_sac_hybrid_dashboard.py tests/training/test_sac_dashboard_startup.py \
  --junitxml=outputs/sac_five_behavior_composition_20261123/pytest.xml
/tmp/sac-dashboard-browser-qa/playwright/driver/node --test \
  tests/web/test_sac_five_behavior_composition.cjs tests/web/test_sac_five_behavior_dashboard.cjs \
  tests/web/test_five_behavior_trace.cjs tests/web/test_sac_dashboard.cjs
LD_LIBRARY_PATH=/tmp/sac-dashboard-browser-libs/extracted/usr/lib/x86_64-linux-gnu \
FONTCONFIG_FILE=/tmp/sac-dashboard-browser-libs/fonts.conf \
  /tmp/sac-dashboard-browser-qa/playwright/driver/node \
  outputs/sac_five_behavior_composition_20261123/browser_qa.cjs
PYTHONPATH=. python outputs/sac_five_behavior_composition_20261123/api_browser_qa.py
git diff --check
```

Python58passed/2.05초, Node32passed, 실패/오류/skip0. 실사용8765+export의7확인 PASS와
종료 보장 임시 서버+실제 원본 로그/API의7확인 PASS, pageerror0. 실제 desktop/mobile PNG를
검토했고390px 가로 overflow0, polling 후 상세/선택 유지, smoke565분모 분리·기존 영상/결과 보존 확인.
첫4,005tick 집계약0.70초, 캐시 재집계약0.013초(각1회), JAX/NumPy 미import.
원본학습/Waymax rollout/새 정책 평가/독립 test/전용 GPU 벤치마크는 미실행이다.

검증/분석 산출물은 로컬 `outputs/sac_five_behavior_composition_20261123/`.
첫 export3701과 분석4005 snapshot은 다른 시점이며 섞지 않는다. 후속 export도 생성시각과 함께 확인한다.

## 코드 기준·남은 적용

01:00:26 `source-before.json`에 실행 source55개의 현재hash를 저장했다. 이때 이미 실행 report 대비
`src/environment/womd_control/control.py`, `environment.py`, `src/training/sac/five_behavior_runner.py`
3개는 별도 진단 계측으로 달랐다. 이번 작업 중55개 현재소스의 추가변경은0으로 확인했다.
따라서 현재 작업 트리가 과거 실행 코드와 같다고 주장하지 않는다. 추가 evaluate/resume는 버전 정합이
남아 있으며 guard를 우회하지 않았다. 사용자 train PID3839817과 웹PID3853105는 유지했다.

기존 서버의 trace API는 이미 동작하지만 이번 collection API capability는 아직 없다.
새 정적 UI+내보낸 JSON은 실제8765에서 동작하며, **수집 구성 자동 갱신은 웹 터미널에서만 Ctrl+C 후
`python scripts/serve_sac_dashboard.py`를 한 번 실행해야 적용된다.** 학습 터미널은 유지한다.

현재 학습 결과의 자동 개발평가 확인, 새 진단 필드가 있는 별도 실행, 추가 평가 코드 정합성 해결,
CPU 단계별 프로파일링은 남은 작업이다. 이번 초기 수집만으로 보상/정책/검사 변경을 채택하지 않았다.
## 노션 저장과 최종 확인

01:14~01:15 KST 기존4페이지를 갱신하고 모두 다시 읽었다. 01:07 분석4005분모, 01:10 자원 샘플,
01:13 실행4440전이 snapshot을 구분했으며 이전 계측/실패 기록과 기존 링크를 보존했다.
신규 상세 절은 페이지별1개이며 중복 없이 반영됐다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 수집 구성/자원 확인과 현재 학습 상태.
- [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): 집계 정의·API·웹·검증 범위.
- [03 분석](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1): 실제 수집 분모·정지/장면 집중·CPU/GPU 관찰과 한계.
- [04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): 웹만 재시작·자동평가 확인·버전 정합·후속 프로파일링.

최종 HTTP 확인은 train RUNNING·PID3839817, 기존 웹의 collection capability 없음,
export는01:12:55의4,424전이 snapshot이었다. 사용자 웹/학습을 재시작하지 않았으며
앞의37episode/4,440전이 상태는01:13:24 report snapshot이다. 최종 source55개 추가변경0은
`final-status.json`에 보존했다. 이전 기록이나 최신 실행을 이번 정책 성능 평가로 재분류하지 않는다.
