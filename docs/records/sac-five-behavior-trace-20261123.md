# 5행동 실패 로그 분석과 기록 재생

2026-11-23 KST. 사용자 요청: 실패 로그 분석 → 5행동 주행 시각화·대시보드 연결.
branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`, 이번 변경 **미커밋**.
기존 변경 보존, commit/push 없음. 이번 분석·웹 작업은 학습·보상·관측·selector·PD·실험 설정을
변경하지 않았다. 아래 최종 점검의 작업 트리 계측 변경과 실행 당시 코드를 구분한다.

## 분석 범위와 근거

주 분석은 사용자가 완료한 `outputs/sac_five_behavior_joint_smoke_20261122`의
4 episode / 565 tick / 565 decision이다. 시작 명령은 KEEP/FOLLOW/MERGE/AVOID이고,
실제 명령별 tick은 KEEP85/FOLLOW89/MERGE120/AVOID120/STOP151이다.
STOP은 KEEP 시작 주행의 tick5부터 발생했다. 다섯 독립 평가 episode 또는 성능 평가로 세지 않는다.

`ticks.jsonl`, `decisions.jsonl`, `episodes.jsonl`, `updates.jsonl`과 SHA가 일치하는 원본
WOMD protobuf/manifest를 대조했다. 정책·물리 step을 재실행하지 않았다.
자차는 decision에 저장된 **실행 전 anchor**를 사용하고, 속도·stage·보상은 tick의 **실행 후 결과**다.
주변 차량/신호는 `start_frame + tick`의 원본 로그이며 원본 SDC 궤적을 실제 자차로 대체하지 않는다.
마지막 step 이후 자차 pose와 fallback의 실행 경로, 강제 HOLD 중 미기록 위치는 추정하지 않는다.

원본 manifest SHA256:
`49bf22be0e7cfbc20c2a9f2a53a512de3f65ca2b037ac24f9619174bdf3d92f6`.
episode별 raw SHA 및 선택된 tick/decision 줄의 SHA는 각 재생 JSON의 `provenance`에 저장했다.
과거 모델·seed·split·장면 결과를 합산하지 않는다. 이번 작업은 독립 test를 열지 않았다.

## 확인된 사실과 해석

| 대상 | 기록으로 확인한 사실 | 해석의 범위 |
| --- | --- | --- |
| KEEP→STOP | STOP151tick 모두 EXECUTING, HOLD/완료/재출발0. tick40부터 속도0.1m/s 미만, STOP 정지116tick 중 경로 검사 통과114회. 마지막 pre-step anchor에서 정지 목표까지14.636m. | 단순한 재출발 실패가 아니라 목표에 도달하지 못한 정지다. 완료 조건은 목표1m 이내·속도0.2m/s 이하를10tick 유지이며 이번에는 충족하지 않았다. 목표 도달/접근을 먼저 분석해야 한다. |
| MERGE | tick0 PREDICTED_OFFROAD, 이후 운동학 거절19회. tick20–119의100회는 정지 속도에서 경로 검사 통과. 기록 궤적10.582m, 마지막 목표 lane268 중심선 거리3.168m, 120tick timeout·완료0. | 정지에 가까운 경로도 안전/운동학 검사는 통과할 수 있다. 통과를 합류 진행/완료로 해석하면 안 된다. 목표 차로 중심선 거리는 차체 전체 corridor 수락 검사와 별도다. |
| AVOID | tick0만 후보 수락. 이후119회 실패: KINEMATIC_LIMIT101, UNRESOLVED_SWEEP18. 후보 검사834건은 OK1·운동학707·sweep126이며 첫 tick의 나머지6후보는 미검사. 기록 궤적3.541m, 목표 lane114 중심선 거리3.917m, timeout·완료0. | 모든 후보에 같은 종류의 운동학 실패가 반복되므로 회피 좌/우 우선순위만의 문제로 보기 어렵다. UNRESOLVED_SWEEP는 요구 검사 간격<2ms의 보수적 거절이며 충돌 확정이 아니다. |
| FOLLOW 시작 주행 | 실제 FOLLOW89tick + KEEP80tick, 총169tick·COLLISION. 제안 거절42회, 마지막 pre-step 속도0. 저속 보조 reference는 KEEP/FOLLOW에만 적용된다. | 이 주행 전체를 고정 FOLLOW 정책 성능으로 집계하면 안 된다. 충돌은 종료 로그로 확인되지만 마지막 post-step pose/상대 ID가 없어 최종 접촉 상대를 확정하지 않는다. |

STOP/MERGE의 마지막 SAC 제안은 anchor에서 최대 변위 약0.0001m인 사실상 정지 경로였다.
`LowSpeedFanReference.center()`는 KEEP/FOLLOW만 지원하므로 STOP/MERGE/AVOID에 그 보조를
적용한 상태가 아니다. 이는 현재 구성의 확인이며 다른 행동으로 보조를 확대하라는 채택 결정은 아니다.

### 중요한 모델 시점 차이: AVOID 첫 실행 뒤 한 번 업데이트

smoke의 최소 경험은 전체5개·행동별1개, 목표 update1이다. 기록 순서와 같은 SHA의 runner를
대조하면 **전체446번째 유효 경험, AVOID tick0 실행 뒤** 처음 업데이트 조건을 충족한다.
당시 replay는 KEEP85/FOLLOW89/MERGE120/AVOID1/STOP151이다. 이후 즉시 `policy.actor`를
새 actor로 교체하므로 AVOID tick1 이후119개 결정은 업데이트 뒤의 정책이다.

AVOID 원본 raw action L2는 tick0의0.002618에서 tick1의0.079331로 바뀌었다. 상태/표본 RNG도
동시에 변하므로 이 차이를 업데이트만의 인과 효과라고 확정하지 않는다. 다만 “모든 smoke 주행이
같은 초기 정책이었다”는 해석은 틀리다. 재생 화면에도 이 경계를 추론 근거와 함께 표시했다.

균형 replay는 batch256을 행동마다51개 또는52개씩 복원 추출한다. 당시 AVOID 저장행은1개여서
그 행동 몫은 같은 행의 반복이다(샘플링 코드에 따른 추론; sampled index 로그는 없음).
현재 본 학습의 전체5000·행동별64 조건은 이 smoke 조건과 다르므로 같은 결과를 단정하지 않는다.

### 아직 확정하지 않은 원인

관측/decoder/목표 표현 중 무엇을 바꾸면 성공하는지, 초기 업데이트가 AVOID 실패에 미친 단독
영향, 현재 본 학습 뒤에도 같은 정지가 지속되는지는 대조 실행 없이 확정하지 않았다.
현재 기록으로 직접 확인한 실패 단계는 STOP 목표 미도달, MERGE 정지 경로 반복, AVOID 반복
운동학/sweep 거절이다. 보상·검사 완화·학습 중단·재시작은 수행하지 않았다.

## 구현

- `src/visualization/five_behavior_trace.py`: JAX/Waymax/정책 import 없이 완료 episode의
  UID/scene/start/mode·raw/manifest SHA를 검증하고 지도·주변 차량·신호·기록 anchor·7후보를 만든다.
  완성된 줄만 읽고 진행 중 episode를 완료 기록으로 표시하지 않는다. 다른 scene 혼합·중복 tick·
  원본 변경·경로 이탈·독립 test 입력은 거절한다. 실제 명령별 분모와 미검사 후보를 구분한다.
- `scripts/prepare_sac_five_behavior_trace.py`: 기록 snapshot을 원자적으로 내보낸다. 기존4개 smoke와
  실행 중 train의 최근 완료5개를 준비했다. 새 episode는 live API가 준비되면 따로 export할 필요 없다.
- `scripts/serve_sac_dashboard.py`: `/api/trace-index`와 `/api/trace`의 읽기 전용 API.
  새 완료 episode 목록은 갱신하고 선택한 episode의 원본만 변환한다. 완료 기록 캐시는 최대8개다.
- `scripts/sac_five_behavior_dashboard.py`: API 지원 상태 제공.
- `web/sac_dashboard/five_behavior.js`, `app.js`, `style.css`: 행동/episode 선택, 재생/일시정지,
  속도/슬라이더, 첫 거절·정지 시작·마지막 기록 이동, 지도/차량/신호/목표/7후보/실제 기록 궤적,
  후보 검사와 실패 해설. 5초 진행 갱신 중에도 재생 위치/선택을 보존한다.

기존 웹 서버에서도 내보낸 JSON을 읽어 현재 준비된 주행을 재생할 수 있다.
새 HTTP API가 로딩된 서버에서는 완료 episode 목록을 자동 갱신한다. 화면에 두 상태를 구분한다.
기존 KEEP/FOLLOW 영상·수치·실험 선택을 유지했다.

## 검증·재현

```bash
python scripts/prepare_sac_five_behavior_trace.py \
  --run outputs/sac_five_behavior_joint_smoke_20261122
python scripts/prepare_sac_five_behavior_trace.py \
  --run outputs/sac_five_behavior_joint_train_20261122 --max-episodes 5
```

산출물은 각 run의 `visualization/five-behavior/index.json`, `analysis.json`, `<episode_uid>.json`.
원본은 덮어쓰지 않는다. export는 별도 학습/평가/물리 주행을 시작하지 않는다.

```bash
PYTHONPATH=. python -m pytest -q \
  tests/visualization/test_five_behavior_trace.py \
  tests/training/test_sac_five_behavior_dashboard.py \
  tests/training/test_sac_dashboard.py tests/training/test_sac_hybrid_dashboard.py \
  tests/training/test_sac_dashboard_startup.py \
  --junitxml=outputs/sac_five_behavior_trace_20261123/pytest-final.xml
/tmp/sac-dashboard-browser-qa/playwright/driver/node --test \
  tests/web/test_five_behavior_trace.cjs \
  tests/web/test_sac_five_behavior_dashboard.cjs tests/web/test_sac_dashboard.cjs
LD_LIBRARY_PATH=/tmp/sac-dashboard-browser-libs/extracted/usr/lib/x86_64-linux-gnu \
FONTCONFIG_FILE=/tmp/sac-dashboard-browser-libs/fonts.conf \
  /tmp/sac-dashboard-browser-qa/playwright/driver/node \
  outputs/sac_five_behavior_trace_20261123/browser_qa.cjs
PYTHONPATH=. python outputs/sac_five_behavior_trace_20261123/api_browser_qa.py
git diff --check
```

- 최종 Python **62 passed, 2.14초**, 실패/오류/skip0. Node **29 passed**, 실패/skip0.
  앞선 58/60pytest,26/28Node는 추가 guard와 병행 계측 표시 반영 이전의 중간 결과이며 합산하지 않는다.
- 실제 사용자8765·원본 저장 export 브라우저 **9확인 PASS**, pageerror0.
  다섯 행동·혼합 STOP·미검사 후보·재생/점프·5초 갱신 위치 보존·390px·기존 결과 보존.
  desktop/mobile 이미지를 실제 검토했다. 새 API는 테스트 소유 임시 HTTP 서버에서 **3확인 PASS**,
  실제 완료 train 로그와 STOP 표시를 검증했고 `finally`에서 서버를 닫았다.
- 최초 export 도중 runner 상대경로 오류(FileNotFoundError)가 발생해 수정 후 4개 smoke export를
  다시 성공했다. 브라우저 재검사 1회는 run 변경 후 고정350ms 대기가 짧아 이전 상태를 읽고
  실패했다. 실제 run/episode 응답 완료 조건으로 바꾼 최종 재검사에서 9확인 PASS다.
- 로컬 산출물: `outputs/sac_five_behavior_trace_20261123/`의 XML, `browser-report.json`,
  `api-browser-report.json`, QA 코드, desktop/mobile PNG, `read_only_audit.json`,
  `final-runtime-snapshot.json`. JAX 미import·실제 120frame 변환 약0.195초(1회 측정).
  새 학습/Waymax rollout/성능평가/독립 test는 미실행이다.

## 실행 상태와 작업 트리 구분

00:47:32 KST 본 학습 PID3839817은 RUNNING·완료episode17·유효전이2420·update0이었다.
`outputs/sac_five_behavior_joint_train_20261122/report.json`과 tick/update 로그로 후속 확인한다.
이 수집량은 시점 snapshot이며 성능 지표가 아니다. 사용자 학습과 웹 PID3840944를 중단/재시작하지 않았다.

초기 읽기 전용 감사에서는 실행 source55개 모두 일치했다(`read_only_audit.json`). 이후00:44/00:47에는
이번 웹 편집 범위 밖의 `src/environment/womd_control/control.py`, `environment.py`,
`src/training/sac/five_behavior_runner.py` **3개가 실행 report SHA와 달랐다**.
작업 트리에 첫 위반·sweep 간격·충돌 상대·post-step 위치 기록과 재생 호환 표시가 추가된 것을
보존했다. 이를 실행 중 프로세스나 이미 저장한 smoke에 적용됐다고 주장하지 않는다.
최종62/29검사는 이 시점의 호환 표시도 포함하지만 해당 계측을 사용하는 새 물리 주행은 하지 않았다.

AVOID update 경계 추론은 소스가 일치했던 분석 시점의 증거와 export에 보존했다.
현재 runner SHA가 바뀌면 동적 API는 그 추론을 새로 생성하지 않는다. 기존 모델 시점 사실을
새 코드로 재실행한 결과로 바꾸지 않는다. 이전 로그의 미기록 충돌 상대/최종 pose를 추정하지 않는다.

현재8765는 기존 Python backend여서 trace API는404, capability 없음이다. 새 JS와 준비한 export는
실제 화면에서 동작한다. **앞으로 완료되는 episode 자동 반영은 웹 터미널에서만 Ctrl+C 후
`python scripts/serve_sac_dashboard.py`를 한 번 실행해야 적용된다.** 학습 터미널은 유지한다.
이후 별도 export 없이 최근100개 완료 기록 중 선택 가능하다.

다음은 이번 관찰을 바탕으로 STOP 목표 접근/정지 경로 반복, MERGE 진행량, AVOID 업데이트 전후
동일 상태 비교를 설계하는 것이다. 현재 원인 확정·수정 정책 채택·주행 성능 개선은 주장하지 않는다.
MERGE validation0 한계도 유지된다.

## 노션 저장 확인

00:49 KST 기존 페이지를 갱신하고 네 페이지 모두 다시 읽었다. 신규 절은 각각1개,
이전 실패/실험 기록·기존 링크 보존, 핵심 분모·검증 수·웹 재시작 조건·현재 코드와 과거 실행 차이를 확인했다.
실행 snapshot은00:47:32, 문서 갱신/재확인은00:49이며 서로 구분한다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): 현재 분석/웹/학습 snapshot과 남은 작업 요약.
- [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): 기록 재생·API·표시 범위·적용 상태.
- [03 실패 분석](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1): smoke 정량 보충·모델 전환 추론·검증/실패 이력.
- [04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): 웹만 재시작·재생 링크·구체적 다음 진단.
