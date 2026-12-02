# 5행동 공동 학습 대시보드 연결

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다.

2026-11-23 00:16 KST 기록. 사용자가 수집·학습 진행을 계속 육안 확인할 수 있도록
대시보드 연결을 요청했다. 이후 의미 있는 실행/결과 변경에는 웹도 함께 갱신하라는 방침을
`AGENTS.md` §7에 추가했다. 웹·학습·평가 프로세스는 사용자가 직접 실행하는 기존 원칙을 유지한다.

## 코드 기준과 구현

branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`·이번 변경 **미커밋**. commit/push 없음.
다른 작업의 기존 변경을 보존했다. 이번 작업은 learner/collector/실행기/설정을 변경하지 않았다.

- `scripts/sac_five_behavior_dashboard.py`: 읽기 전용 adapter. smoke/train/resume 보고서,
  완료된 JSONL 마지막 tick/update, 행동별 replay/누적 수집/최소량, checkpoint와 평가를 연결했다.
  실제 script/command/output/start(기록된 경우)를 대조해 PID 재사용과 stale RUNNING을 구분한다.
  평가 checkpoint 경로·버전·update·episode boundary를 확인하고 타 run 결과를 제외한다.
  원본 데이터 오류 episode는 평가 비율 분모에서 제외하고 오류 포함 상태를 표시한다.
- `scripts/sac_dashboard_data.py`, `serve_sac_dashboard.py`, `update_sac_dashboard.py`:
  새 실행 자동 발견, `/api/project`(최대15초 캐시), 새 JS 제공, source fingerprint 대조와
  실제 실행 작업 확인을 연결했다. 실행기는 import하지 않으며 기존 hybrid/legacy API를 유지했다.
- `web/sac_dashboard/five_behavior.js`, `app.js`, `index.html`, `style.css`:
  5초 자동 갱신, 연결 점검/본 학습 구분, 전체/행동별 경험 조건과 update 진행률,
  현재 tick·명령·stage·속도·기록 경과 시간, 개발 평가 모델 선택·행동별 표·미평가 표시,
  학습 그래프와 사용자 직접 실행 명령을 추가했다. 기존 결과/GIF는 기존 run에서 유지한다.
  새 5행동 GIF는 미연결 상태를 표시한다. 학습 episode를 평가 성공률로 쓰지 않는다.

## 이번 검증

```bash
PYTHONPATH=. python -m pytest -q \
  tests/training/test_sac_dashboard.py \
  tests/training/test_sac_hybrid_dashboard.py \
  tests/training/test_sac_dashboard_startup.py \
  tests/training/test_sac_project_status.py \
  tests/training/test_sac_five_behavior_dashboard.py

/tmp/sac-dashboard-browser-qa/playwright/driver/node --test \
  tests/web/test_sac_dashboard.cjs tests/web/test_sac_five_behavior_dashboard.cjs
```

- pytest **47 passed / 1.52초**, Node **23 passed**, 실패/skip0. 이전 검사와 중복 합산하지 않는다.
  per-mode 수집 조건, 죽은/다른 PID, partial JSONL, HOLD tick 갱신, 평가 checkpoint 격리,
  외부 evaluate process, 미평가 null·오류 분모, HTTP 최신 읽기·정적 자산/읽기 전용을 확인했다.
  HTTP 검사는 test 내부의 임시 포트 서버를 끝나면 닫았다. 지속 서버를 추가하지 않았다.
- Playwright Chromium **9개 화면 확인 PASS**, console/page 오류0. 실제 저장된 smoke/hybrid
  snapshot과 명시적인 가상 학습 fixture를 사용했다. 1440px/390px, 5초 갱신, 실험 선택 유지,
  새 평가 자동 선택/과거 평가 선택 유지, MERGE 미평가, 행동 필터, 그래프, 기존 결과 전환을 확인했다.
  HTTP 요청을 browser route로 대체했으며 지속 웹 서버를 시작하지 않았다.
- Python AST, JS syntax, HTML id84개 중복 없음, `git diff --check` 통과.
  smoke report가 기록한55개 source SHA는 현재와 전부 일치했다.
- `python scripts/update_sac_dashboard.py` 실행해 로컬 개발 상태 snapshot을 저장했다.
  진행 중인 사용자 학습·웹을 시작/종료/재시작하지 않았다.

로컬 QA 산출물: `outputs/sac_five_behavior_dashboard_20261123/browser-report.json`,
`browser-inputs.json`, `browser_qa.cjs`, `smoke-desktop.png`, `smoke-mobile.png`,
`training-fixture-desktop.png`. fixture 화면은 실제 학습 성능 증거가 아니다.
Node/Chromium 및 보완 라이브러리는 기존 `/tmp/sac-dashboard-browser-*` QA 환경을 이용했다.
재실행 명령은 해당 폴더의 QA script와 함께 다음과 같다.

```bash
LD_LIBRARY_PATH=/tmp/sac-dashboard-browser-libs/extracted/usr/lib/x86_64-linux-gnu \
FONTCONFIG_FILE=/tmp/sac-dashboard-browser-libs/fonts.conf \
/tmp/sac-dashboard-browser-qa/playwright/driver/node \
  outputs/sac_five_behavior_dashboard_20261123/browser_qa.cjs
```

## 읽기 전용으로 관찰한 사용자 실행

이번에 smoke/학습을 재실행하지 않았다. 기존 사용자 smoke
`outputs/sac_five_behavior_joint_smoke_20261122`는 COMPLETE, episode4/transition565/update1,
checkpoint roundtrip true다. 이것은 연결 검증이며 주행 성능 합격이 아니다.

00:15 KST 새 사용자 본 학습 PID3839817의 실제 script/command/output을 확인했다.
`outputs/sac_five_behavior_joint_train_20261122`: RUNNING·SELF_WARMUP, 관찰 당시 transition60,
update0. 현재 카운터는 계속 바뀌므로 해당 report와 웹에서 확인한다. 대시보드 adapter의
실험 목록 맨 위에서 이 live run을 발견했다. 학습 명령/설정/진행을 이 작업에서 변경하지 않았다.
MERGE train1/validation0과 본 학습 성능 미확인 한계는 유지한다.

## 남은 적용 단계

초기00:15 점검에서 기존 사용자 웹 PID3750128의 `/api/runs`는 이전 두 run만 반환했고
`/five_behavior.js`는404였다. 당시 **코드 구현·검증 완료 / 서버 적용은 재시작 대기**로 안내했다.
새 HTML/JS 일부가 파일에서 읽히더라도 이미 import된 Python API가 갱신된 것은 아니다.

**00:19 후속 확인: 새 웹 PID3840944가8765를 사용하며 적용 완료.** `/api/runs`는 새 본 학습과
smoke를 포함한4개 run, `/five_behavior.js`는200, 해당 본 학습 API는RUNNING·SELF_WARMUP을
반환했다. 에이전트가 웹을 종료/시작하지 않았으며 이 사이의 외부 재시작 결과를 읽기 전용 확인했다.

실제 서버에 Chromium으로 접속해 API/파일 대체 없이 확인했다. 00:19:07→00:19:12의5초 갱신에서
유효 경험250→260, update0·SELF_WARMUP을 표시했고 page 오류0,1440px/390px 가로 넘침0이었다.
로컬 `live-browser-report.json`, `live_browser_qa.cjs`, `live-training-desktop.png`,
`live-training-mobile.png`, `live-training-snapshot.json`을 같은 QA 폴더에 보존했다.
추가 재시작 없이 현재 주소를 열면 된다.

추후 서버 코드 변경 시 재시작 방법은 다음과 같다. 학습 터미널은 유지하고 웹 터미널에서만 Ctrl+C 후 실행한다.

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate its-merge
python scripts/serve_sac_dashboard.py
```

[본 학습 대시보드](http://localhost:8765/?run=sac_five_behavior_joint_train_20261122)를 새로 연다.
이후 run별 카운터/새 실행/저장 평가 결과는 자동 반영된다. 별도 사용자 요청 없이 학습·평가를
자동 시작하지 않는다. 새 5행동 주행 영상 연결과 주행 성능 분석은 별도 남은 범위다.

## 노션 동기화

대상: 기존 첫 화면과01(웹 동시 갱신 사용자 결정),02(구현),03(웹 검사),04(재시작·확인 방법).
초기 갱신 후5개 페이지를 모두 다시 읽어 핵심 내용·중복 없음·기존 smoke/실험/인계 기록 보존을
확인했다. 후속00:19 실제 서버 적용 완료와 live browser 결과도 홈/02/03/04에 갱신한 뒤
모두 다시 읽어 실제 반영과 기존 상세 기록 보존을 확인했다. 노션 미반영 항목은 없다.
