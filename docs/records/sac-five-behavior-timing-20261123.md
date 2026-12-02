# 실행 중 SAC 수집·학습 시간 관찰

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다.

기록일 2026-11-23, Asia/Seoul. 관찰 시점과 문서 갱신 시점은 구분한다.
branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`, 이번 변경 **미커밋**.

## 변경과 범위

사용자가 수집/학습 병목 확인의 진행을 요청했다. 실행 중 사용자 학습 PID3839817의
로그 도착을 외부에서 관찰하는 `scripts/observe_sac_five_behavior_timing.py`를 추가했다.
정책 호출·환경 실행·학습 설정 변경·프로세스 재시작 없이 stdlib/inotify로 측정한다.
단계는 수집, 업데이트, post-tick 후처리다. 마지막 항목은 수집의 부분집합이며 합산하지 않는다.
episode 경계·불연속 tick·여러 줄이 한꺼번에 관찰된 경우·같은 inotify read batch는 제외한다.
중간에 잘린 JSONL 줄은 완성될 때까지 기다리고 기존 부분 줄은 표본에서 제외한다.

웹 `app.js`, `five_behavior.js`, `index.html`에 실행별 측정 표를 연결했다.
run/scope가 맞는 snapshot의 관찰 날짜·표본 수·평균/중앙값/95백분위를 표시하고,
미측정은 별도로 표시한다. 서버 기존 `/media`를 사용하므로 이번 시간 표는 웹 새로고침으로
반영된다. 구성 통계의 새 API를 위한 기존 웹 재시작 안내는 별개다.

학습 core55파일 중 디스크와 실행 SHA가 다른 기존 계측 파일은
`src/environment/womd_control/control.py`, `src/environment/womd_control/environment.py`,
`src/training/sac/five_behavior_runner.py` 3개다. 이번에는 이 파일들을 변경하지 않았다.
실행 당시 source SHA는 원래 `plan.json`/`report.json`의 versions를 기준으로 한다.
현재 HEAD만으로 실행 당시 미커밋 코드를 재현했다고 주장하지 않는다.

## 실제 관찰 결과

대상 로컬 실행 `outputs/sac_five_behavior_joint_train_20261122`, seed0,
`configs/experiments/sac_five_behavior_joint_v1.json`, platform auto→cuda:0,
warmup5000·batch256·update1000·행동별 최소64. 설정 override는 platform/output/manifest다.
manifest `outputs/sac_merge_stop_verified_20261122/manifest.json`, SHA256
`49bf22be0e7cfbc20c2a9f2a53a512de3f65ca2b037ac24f9619174bdf3d92f6`.
manifest의 train 시작 가능 고유 장면 KEEP26/FOLLOW15/MERGE1/AVOID5/STOP15,
validation18/13/0/3/11. 이는 이번 측정의 장면 분모가 아니다.

두 관찰 모두 같은 train episode `c8578b4c-179f-4504-bb9b-ed11dd5b3dd0`의 서로 다른
시간 구간이다. 독립 장면/seed 비교나 개발 validation/독립 test가 아니다.

| 관찰 구간 KST | update 범위 | 수집 n / 평균 / 중앙값 | 업데이트 n / 평균 / 중앙값 | 유한 update |
| --- | --- | --- | --- | --- |
| 01:23:46~01:24:30, 45초 | 128→183 | 54 / 634.8ms / 529.1ms | 55 / 178.1ms / 157.6ms | 55/55 |
| 01:24:46~01:25:29, 45초 | 196→285 | 89 / 212.5ms / 203.5ms | 89 / 240.9ms / 169.5ms | 89/89 |

첫 관찰 후 같은 inotify batch의 구간을 제외하는 방어를 추가했다. 두 번째가 그 방어를
적용한 결과이며 대시보드에도 두 번째를 표시한다. 두 번째의 수집/업데이트 p95는
240.2ms/188.5ms, update 구간 최대6.5784초(tick155)를 제거하지 않았다.
지연 원인은 미확인이다. 평균이 p95보다 큰 것은 이 긴 지연의 영향이다.
CPU 관찰 평균은 각각90.9%/145.0%(코어1개=100%, 시스템 논리 코어20개)다.
GPU query는 디스플레이와 다른 프로그램도 포함하므로 학습 전용 이용률로 해석하지 않는다.
외부 관찰의 scheduling/로그 지연도 포함되며 함수/GPU kernel 시간과 다르다.

**판단:** SAC 업데이트 증가와 기록 수치가 유한함은 확인했다. 수집이 더 긴 구간도 있었지만
같은 episode의 다음 구간에서는 차이가 작고 업데이트의 긴 지연도 있었다.
따라서 수집만이 항상 병목이라거나 GPU 사용률을 높이면 해결된다고 확정하지 않는다.
01:30:22 보고서는 RUNNING, 5510전이, update511, 완료47episode,
last_evaluation_update0이었다. 500회 평가 간격은 episode 경계에서 적용된다.
유한 수치/학습 진행은 주행 성능 합격이 아니며 MERGE validation0은 미평가다.

로컬 산출물: `outputs/sac_five_behavior_timing_20261123/observed.json`,
`observed-final.json`(원래 측정 원본 보존), `browser-report.json`, `desktop.png`, `mobile.png`.
화면 snapshot은 실행 아래 `visualization/five-behavior/timing.json`이다.

## 재현·검증

실제로 실행한 관찰 명령은 다음과 같다. 두 번째에도 `--seconds 45`를 사용했다.

```bash
python scripts/observe_sac_five_behavior_timing.py \
  --run outputs/sac_five_behavior_joint_train_20261122 \
  --seconds 45 \
  --output outputs/sac_five_behavior_timing_20261123/observed.json
python scripts/observe_sac_five_behavior_timing.py \
  --run outputs/sac_five_behavior_joint_train_20261122 \
  --seconds 45 \
  --output outputs/sac_five_behavior_timing_20261123/observed-final.json
```

완료 후 출력을 덮어쓰지 않도록 CLI를 보강하고 atomic snapshot 게시 옵션을 추가했다.
이번 snapshot은 원본을 읽어 `publish_dashboard`로 게시했다. 장시간 재측정은 미실행이다.

- `PYTHONPATH=. python -m pytest -q tests/training/test_sac_five_behavior_timing.py tests/training/test_sac_five_behavior_dashboard.py`: **25 passed**.
- Node `--test tests/web/test_sac_five_behavior_timing.cjs tests/web/test_sac_five_behavior_dashboard.cjs tests/web/test_sac_five_behavior_composition.cjs tests/web/test_five_behavior_trace.cjs tests/web/test_sac_dashboard.cjs`: **36 passed**.
- 실제 기존8765 사용자 서버에 Playwright 접속, 원본 수치·5초 갱신·열린 상세 유지·390px overflow0·미측정 smoke 분리·7후보 재생·기존 화면 확인: **5항목 PASS, pageerror0**. desktop/mobile 이미지 육안 확인.
- `git diff --check`: 통과. 새 시뮬레이터 주행·정책 성능 평가·속도 최적화는 미실행.

## 함수 단위 측정의 남은 사용자 실행

`/proc/sys/kernel/yama/ptrace_scope=1`, `/proc/3839817/mem` 읽기 Permission denied,
`sudo -n -l`은 password required였다. 별도 `/tmp/sac-five-behavior-profiler`에
uv로 py-spy0.4.4를 설치했고 version/help를 확인했다. its-merge 환경은 변경하지 않았다.
`py-spy record --pid 3839817 --duration 1 --rate 1 --nonblocking --format speedscope
--output outputs/sac_five_behavior_timing_20261123/permission-probe.json`는 실제로
**Permission Denied, exit1**이었다. 프로파일 결과를 얻지 못했고 보안 설정은 바꾸지 않았다.

현재 실행 PID가 유지된 동안 아래를 사용자가 별도 터미널에서 실행할 수 있다.
첫 줄의 프로세스가 해당 학습인지 확인한다. 학습 종료 후에는 이 PID를 재사용하지 말고
다음 실행의 report/프로세스를 다시 대조해야 한다.

```bash
cd "$(git rev-parse --show-toplevel)"
ps -p 3839817 -o pid,args
sudo /tmp/sac-five-behavior-profiler/bin/py-spy record \
  --pid 3839817 --duration 45 --rate 49 --nonblocking \
  --idle --threads --full-filenames --format speedscope \
  --output outputs/sac_five_behavior_timing_20261123/python-stacks.json
```

관리자 권한은 OS가 다른 프로세스의 스택 읽기를 제한해서 필요하다.
`--nonblocking`은 sampling을 위한 일시정지를 피하지만 정확도 제한이 있고 오버헤드가0은 아니다.
다음은 생성 파일의 **주 스레드**에서 정책/후보 검사/환경 step/저장/학습 위치를 분류하고
수집·학습·자동평가 구간을 분리하는 것이다. 모든 스레드의 idle 표본을 합쳐 시간 비율로
쓰지 않는다. Python sampling도 순수 GPU kernel 실행시간이나 정확한 호출별 시간은 아니다.
추가 평가·재개는 실행 source SHA와 현재 코드의 차이를 먼저 해결한다. 보호 검사 우회 금지.

근거: [py-spy 공식 사용법·권한 설명](https://github.com/benfred/py-spy#when-do-you-need-to-run-as-sudo),
설치된0.4.4 `record --help`. 함수 sampling/5단계 세부 원인 확정은 **미완료**다.

## 노션 기록

2026-11-23 01:34 KST에 기존 페이지 저장 후 다시 읽어 핵심 상태·수치·명령·하위 페이지
보존과 새 절 중복 없음을 확인했다. 기존 경험 구성/후방 경로 결과는 유지했다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4): update0 과거 요약을01:32 관찰561회로 갱신.
- [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802): 외부 관찰 도구·시간 표·25/36/화면5항목 검증.
- [03 분석](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1): 두45초 결과·6.5784초 지연·단일 병목 결론 보류·권한 실패.
- [04 재현](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): 사용자 함수 sampling 명령·남은 분석. 기존01:13 현재 절은 과거 기록임을 표시.
