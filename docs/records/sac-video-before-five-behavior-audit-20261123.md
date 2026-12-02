# 5행동 전후 주행 영상·모델 구성 대조

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. Conda 실행 경로는 `conda activate its-merge` 후의 `${CONDA_PREFIX}/bin/python`으로 표기한다.

2026-11-23 02:56 KST. branch `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`, 기존 미커밋 변경 유지.
사용자가 5행동 전후 영상이 전체적으로 이상해졌다고 요청했다.
이번 범위는 원본 로그/설정/실제 웹 대조다. 학습·모델 추론·Waymax step·운영 코드
수정·학습/웹 서버 시작/중단·commit/push는 수행하지 않았다.

## 확인된 핵심 차이

| 항목 | 기존 hybrid | 5행동 joint |
| --- | --- | --- |
| 실행 | sac_hybrid_pilot1000_20261122 | sac_five_behavior_joint_train_20261122 |
| 초기화 | control10000 actor만 이전, critic/optimizer/replay 새로 시작 | Actor/Critic/optimizer/replay 모두 새로 시작 |
| 학습 이력 | actor 10000회 상속 + 이번1000회 | 이번1000회 |
| Actor 평균 gain | 0.0001 | 기본1.0 |
| Actor 평균 basis | integrated, B 계산float64 | direct |
| Actor head LayerNorm | true | false |
| Critic 행동 좌표/초기 Q | physical_whitened / zero_output=true | raw / zero_output=false |
| 주행 영상 | 고정 학습 후 모델 개발평가·Rule 비교 GIF | train 수집 로그 Canvas 재생 |
| 평가 장면 | 3개×KEEP/FOLLOW=6회 | 10개×행동=12회, MERGE 미평가 |

기존 옵션은 별도 실험 옵션이었다. 현재 joint 기본값으로 이어지지 않았다는 것이
확인 사실이며, 해당 옵션의 기본 규약 채택이나 복구 완료로 해석하지 않는다.
평균 배율 숫자 차이가 실제 출력 전체의10000배 차이라는 의미도 아니다.
입력·초기화·모델 표현·행동 공급기·환경·평가 장면이 함께 달라져 하나의 변경이
회귀 원인이라고 확정할 수 없다. 이전 평가3scene는 새 manifest와 겹침0,
새 최종 validation10scene와도 겹침0이다.

7후보 selector 파일 SHA는 두 실행 모두
`edafe217fae20fc27a552b286f6b5f267efa1f2b09cec8700a5350e74c01b8f1`로 동일하다.
7후보 자체가 없어진 것은 아니다. 다만 저속/후방 중심 복구는
`src/planning/sac_fan_restart.py`에서 KEEP/FOLLOW에만 적용된다.
MERGE/AVOID/STOP까지 같은 복구를 자동 확대하면 목표 차로/정지 목표를 무시할 수
있으므로 단순 행동 조건 삭제를 해결책으로 채택하지 않는다.
BC/teacher replay0은 두 실행에서 유지된다.

## 실제 웹과 저장 좌표 대조

기존 서버 http://localhost:8765 에 별도 headless 브라우저로 접속했다.
기존 hybrid는 media.json의 rule_after(03-rule-after GIF)를 실제 표시한다.
5행동 화면은 `RECORDED_COLLECTION_NOT_VALIDATION`의51개 수집 episode다.
**기본 선택은 최신51번째 AVOID episode**다. 조사 초반 첫 episode를 기본값이라고
말했던 설명은 실제 웹 확인 후 사용자에게 정정했다. `traceChoices`는 역순이다.
수집 로그에는 학습 전 구간과 갱신 중 구간이 섞이고 최종 모델 고정 평가와 다르다.
5000개/행동별64개 충족은 기록 순서상44번째 episode tick109 뒤다(설정 기반 추론).
영상 각 프레임에 모델 SHA/update가 저장됐다는 뜻은 아니다.

브라우저의 7개 표본에서 자차 anchor·원래 SAC XY·7개 후보 XY가 저장 decisions와
정확히 일치했다. 표본: episode48 KEEP tick20/FOLLOW tick0,49 MERGE tick0,
51 AVOID tick0,50 STOP tick0,3 MERGE tick4,4 AVOID tick10. pageerror0.
현재 AVOID 화면과 기존 hybrid PNG를 시각 확인했다. 큰 지그재그는 실제 좌표에 있다.

저장 policy_raw_u를 현재 동일 decoder로 재계산(학습/추론/환경 실행0):

| 수집 episode | 초기 행동 | 첫 tick 후방 최대 | 3초 끝점까지 직선거리 | decoder 오차 | 검사 |
| --- | --- | ---: | ---: | ---: | --- |
| 3 | MERGE | 0m | 41.42m | 0m | OFFROAD 7/7 |
| 4 | AVOID | 0m | 15.04m | 0m | 중앙 수락 |
| 49 | MERGE | 41.06m | 28.95m | 0m | UNRESOLVED_SWEEP 7/7 |
| 51 | AVOID | 60.26m | 150.43m | 0m | UNRESOLVED_SWEEP 7/7 |

49/51은 같은 scene21f584ad2dd5d7b8/start56에서 서로 다른 행동·학습 시점이다.
원래 제안 좌표가 이상한 것이며 실제 차량이150m 이동했다는 뜻이 아니다.
UNRESOLVED_SWEEP는 시간분할 하한 때문에 안전 판정을 못한 거절이며 충돌 판정과 다르다.
이전 `fixed-state-actor.json`은 별도2고정입력의 평균만 비교한 과거 진단이며,
위 숫자는 그 수치를 재사용한 것이 아니라 이번 저장 표본 재계산 결과다.

최종 validation에서도 모든 후보 실패가 KEEP118/122·FOLLOW190/195·AVOID277/277·
STOP452/452 결정으로 확인된다. MERGE0은 미평가다. 이전 hybrid는 별도6회 중4목표/
2충돌이며, 다른 장면/조건인 만큼 이 수치로5행동 자체의 인과적 성능 하락을 계산하지 않는다.

## 별도의 재생 문제 — 재현, 아직 수정하지 않음

`traceFrameList`는 선택 행동만 남기지만 `toggleTrace`는 모든 다음 프레임에
100ms를 사용한다. 여러 명령 전환이 있는 episode에서 중간 행동을 제거한 채 이어
재생하므로 순간이동/시간 압축처럼 보일 수 있다. 전체 행동 모드에는 이 필터 문제가 없다.

실제 episode2 FOLLOW 필터에서 tick9→20(실제1.1초)이1배속100ms 간격으로 이어진다.
저장51episode에서 불연속이 있는 episode×mode 그룹40개를 집계했다.
40개 독립 scene이라는 뜻은 아니다. Node로 현재 함수를 직접 호출해 재현했다.
큰 후방 지그재그의 원인은 이 시간 표시 문제로 설명되지 않는다.

화면 좌표도 이전 GIF는 초기 자차 방향으로 회전하고 카메라를 주행에 맞춰 이동하지만,
새 Canvas는 world XY 방향과 episode 전체 범위를 사용한다. 확대/방향/색 차이가
있으며 확인 표본에서 좌표가 뒤집힌 버그는 발견되지 않았다. 모든 프레임의 시각 검토를
수행한 것은 아니다.

## 실제 수행과 산출물

로컬 `outputs/sac_video_comparison_audit_20261123/`:
- `audit.py`, `audit.json`: 실행 구성/장면/4제안 재계산/input SHA 근거.
- `browser_audit.py`, `browser-audit.json`, `browser-geometry-check.json`: 기존 웹 실제
  선택/좌표 대조/스크린샷. `*-first.png`는 각 선택 후 처음 표시된 frame이며 초기학습
  episode라는 뜻이 아니다. `*-early-rear.png`는 episode3/4의 초기 수집이다.
- `timing_check.cjs`, `timing-check.json`, `mode-filter-gaps.json`: 행동 필터 시간 점프.

```bash
PYTHONPATH=. "${CONDA_PREFIX}/bin/python" \
  outputs/sac_video_comparison_audit_20261123/audit.py
/tmp/sac-video-audit-tools/playwright/driver/node \
  outputs/sac_video_comparison_audit_20261123/timing_check.cjs
LD_LIBRARY_PATH=/tmp/sac-video-audit-libs/extracted/usr/lib/x86_64-linux-gnu \
PLAYWRIGHT_BROWSERS_PATH=/tmp/sac-video-audit-browsers \
PYTHONPATH=/tmp/sac-video-audit-tools \
"${CONDA_PREFIX}/bin/python" \
  outputs/sac_video_comparison_audit_20261123/browser_audit.py
```

Playwright1.65.2와 browser/libnspr4/libnss3는 /tmp에만 설치/압축해제했다.
첫 시도는 missing library로 실패, 다음은 브라우저 테스트의 wait_for_function이
CSP에 막혔다. 테스트 컨텍스트 bypass_csp=true로 한정해 완료했으며 서버 CSP를
변경하지 않았다. 앱 보안정책 검증을 통과했다는 뜻이 아니다. 브라우저는 finally로 종료.
프로젝트 소스/Conda 환경은 변경하지 않았다. git diff --check 통과.

## 다음 작업

1. 수집 재생과 고정 checkpoint 평가 재생을 명확히 분리한다. 평가의 ticks/decisions는
   이미 저장돼 있으므로 재주행 없이 평가용 viewer에 연결할 수 있는지 확인한다.
   행동 필터는 전체 시간축을 보존하거나 구간 경계를 명시해 점프를 숨기지 않게 수정한다.
2. 기존 hybrid와 joint의 설정 차이를 실험 설정에 명시한다. 현재 checkpoint를 덮어쓰거나
   즉시 기존 모델을 이식하지 않는다. 기존 안정화 옵션을 유지한5행동 대조안은 제안이며
   정책/관측/체크포인트 호환성과 규약을 확인해 별도 실험으로 검증해야 한다.
3. 같은 native 장면/시작점/행동에서 출력 크기·운동학·수락과 짧은 실제 주행을 비교한다.
   확인한 원인만 보완한 뒤 사용자가 새 학습을 실행한다. 더 긴 학습만으로 해결을 가정하지 않는다.

노션 첫 화면 현재 분석 행 및03/04에 조사 결과/재개 순서를 반영했다.
세 페이지를 다시 읽어 핵심 수치·설정 차이·미수정 상태와 과거 절 보존을 확인했다.
- https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32
