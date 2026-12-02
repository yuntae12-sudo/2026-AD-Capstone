# 실행 중인 hybrid SAC의 웹 연결 보완

2026-11-22 KST. 실제8765포트 적용·확인00:48.
branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`·미커밋·커밋/푸시0.
기존 변경과 사용자 `AGENTS.md`를 보존했다.

## 원인과 변경

사용자가 직접 시작한 `outputs/sac_hybrid_pilot1000_20261122`는 실행 중이지만,
이전 웹은 decision.json의 두 continuation scope만 읽어 API 실험 목록에 기존
`sac_refresh_matched10000_20261121`만 나왔다. 새 hybrid는 report.json 형식이라 누락됐다.
실행기만 준비하고 웹 연결을 후속으로 남긴 범위를 이번에 보완했다.

- `scripts/sac_dashboard_data.py`: 새 HYBRID_SAC_PILOT report를 별도 실험으로 읽는다.
  INTEGRATION_TEST_ONLY·before snapshot은 제외한다. 실행 중인 실험을 우선 정렬하며,
  producer의 process_start_ticks를 기존 live 검사 start_ticks로 대응한다.
- 수집5,000개와 새SAC1,000회 및 KEEP/FOLLOW 수집 수를 분리한다. 이전actor10,000은 새
  업데이트 수에 포함하지 않는다. train 경험을 validation 성능으로 집계하지 않는다.
- 저장된 평가14job의 report를 읽어 학습 전/후×hybrid/원래SAC 출력 네 가지로 구분한다.
  출력 경로는 해당 실행 폴더 안으로 제한하며 symlink로 밖의 GIF를 읽지 않는다.
- `web/sac_dashboard/app.js`, `index.html`, `style.css`: 새 형식의 진행/설명/명령을 표시하고
 5초마다 실험 목록과 수치를 읽는다. 오래된 localStorage 선택으로 새 실행이 가려지는
  문제를 없애고 사용자가 직접 고른 과거 실험은 고정한다. URL의 run 인자도 지원한다.
- 이번 학습 모델의 GIF가 없으면 대기로 표시한다. 기존8개 fan GIF는 학습 전 모델의
  진단으로 구분한다. 기존 순수SAC/Rule-based 기록과 GIF는 보존한다.

## 실제 검증과 적용

로컬 QA: `outputs/sac_hybrid_web_20261122/`.

```bash
PYTHONPATH=. python -m pytest -q \
  tests/training/test_sac_dashboard.py tests/training/test_sac_hybrid_dashboard.py
node --test tests/web/test_sac_dashboard.cjs
```

28pytest·Node15 통과. 이 환경의 Node는 기존 QA 도구 아래 바이너리를 사용했다.
compile·JS syntax·diff check를 확인했다. 새 모델 학습·정책 평가를 이 검증으로 세지 않는다.

실제 Chromium desktop/mobile에서 새 실행 기본 선택·두 진행 막대·live PID·5초 API polling·
네 평가 그룹·현재 영상 대기·이전8GIF 표시·재생 유지·과거 실험 선택 유지·모바일 overflow없음·
pageerror0을 확인했다. 브라우저 polling 중 기록 수치210은 그대로였지만 요청3회와 확인 시각
갱신을 관찰했다. 이후 실제 API/화면에서는240→250으로 진행한 snapshot을 확인했다.
`browser-review.json`, `hybrid-desktop.png`, `hybrid-mobile.png`에 보관했다.
첫 두 browser 검사는 닫힌 details 안의 명령을 innerText로 읽는 QA 오류로 중단됐다.
페이지 오류는 없었고 textContent로 확인하도록 수정한 후 전체 검사를 통과했다.

임시 QA 서버8766/8767은 검사 후 종료했다. 기존 실제 웹PID3404826의 cmdline/cwd가
이 저장소 서버임을 확인하고 SIGTERM으로 웹만 교체했다. 새 웹PID3476254는8765에서 유지한다.
새 API의 실험 목록·실행중 상태·현재 warmup과 실제 배포 브라우저 표시를 확인했다.
`deployment-review.json`, `deployed-browser-review.json`, `deployed-overview.png`에 근거가 있다.

이 동안 학습은 같은 PID3471783/process_start_ticks83839330으로 계속 실행 중이었다.
runtime code SHA `2ab359ded3437e915a8a2c2c750205f90c6531db58be994eaa3bf0e42be60e90`와
runner SHA `c13a5f67702c433ed19f651cb7607292b201faaf5b5f6289a13a3ad90fa8229b`가
실행 report와 같음을 확인했다. 학습 코드·설정·보상·검사·학습 상태를 수정하지 않았다.
00:48 snapshot은 자기경험250/5,000, 새SAC0/1,000이며 진행 중인 수치는 웹을 기준으로 본다.

## 확인 방법과 남은 작업

[이번 실행](http://localhost:8765/?run=sac_hybrid_pilot1000_20261122)을 열거나 기존 페이지를
한 번 새로고침한다. 이후 새 실행·수치가 자동 갱신된다. 수집 중 SAC0은 오류가 아니다.

본실험 완료 후 evaluate 명령으로14job을 실행한다. 그 report는 웹에서 읽지만 실제
본평가는 아직 실행하지 않았다. GIF 생성은 별도 후속 작업이다. 안정 주행·다른seed·독립test·
MERGE/AVOID/STOP과 상위PPO 통합은 여전히 미완료다.

노션 기존 첫 화면·02 구현·04 현재 실행 상태를 갱신하고 모두 다시 읽어 실제 반영을 확인했다.
실행중 상태/PID·00:48 snapshot·웹URL·이전 기록 보존·신규 기록 중복 없음을 검산했다.
확인 근거는 로컬 `outputs/sac_hybrid_web_20261122/notion-verification.json`에 보관했다.
