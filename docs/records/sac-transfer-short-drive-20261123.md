# Actor 이전 보완·짧은 실제 주행 검증: 학습 보류

2026-11-23 03:36 KST. branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`·**미커밋**.
사용자 요청: 보완 후 짧은 실제 주행까지 수행하고 다음 학습 가능 여부를 보고. 학습은 사용자 직접 실행.

**판정: DO_NOT_START_TRAINING.** 고정 시작점의 후보 통과만으로 실제 주행 가능성을 판단할 수 없다.
실제 Waymax 제어를 연결한 짧은 주행에서 충돌/재거절/정체가 남았다. 새 학습·replay 삽입·
optimizer update0, 원본/실행 learner 상태 SHA 불변을 확인했다. commit/push/웹 서버 재시작0.

## 무엇을 보완했나

### 공유 지도 경계의 틈 수정: 구현·검증 완료

`src/environment/five_behavior/{geometry,environment}.py`:
MERGE/AVOID scene `21f584ad2dd5d7b8` start56, source336/252와 target268이 같은 road_line50을
공유하지만 서로 다른 lane-center 샘플에 투영한 점을 직선 연결하면서 union 내부113개 미세 틈이
발생했다. 두 쪽에 동일한 원본 경계선 꼭짓점과 양쪽 샘플 점을 사용하니 **113→0**으로 해소됐다.
초기 복구 후보의 차량 모서리가 이 미세 틈을 건드려 나던 첫 거절도 해소됐다.

동일한 원본 경계 ID의 선 위에 있는 양 끝점만 복원하고, 양쪽 표본 grid를 공통화한다.
원본 선과의 일치 허용오차1e-7m는 부동소수 좌표 일치용이며 도로 안전 마진 변경이 아니다.
polygon buffer/convex hull/임의 hole fill/미관측 구간 연결은 하지 않는다.
다른 경계나 실제 중앙 분리 간격은 그대로 거절하는 회귀 검사를 추가했다.

처음 원본 꼭짓점만 복원했을 때113→76개가 남았고, 양쪽 projected sample grid도 같은 vertex chain으로
통일해0개가 됐다. 원래 Actor의 바깥쪽 도로 경계 이탈과 내부 수치 틈은 별개다.
마진0.1m·충돌0.3m·TTC/운동학 검사·PD는 유지했다.
근거: 로컬 `outputs/sac_transfer_short_drive_20261123/corridor_probe.py`, `corridor-audit.json`,
`corridor-diagnostic.png`.

### 명령별 복구 경로: 별도 시험 구현, 미채택

`src/planning/sac_command_reference.py`: 기존 KEEP/FOLLOW 복구는 보존하고 MERGE/AVOID/STOP에서
목표 차로/정지 목표를 참조하는 제한된 bicycle 경로에 원래 SAC 잔차를 더하는 옵션을 시험했다.
매우 작은 실측 정지 drift를 안정시키는 후보도 기존 anchor를 유지해 검사한다.
7후보와 전체 안전검사는 동일하며, 통과하지 않은 후보를 실행하지 않는다.

**규칙이 보조하는 hybrid 옵션이며 SAC가 스스로 잘 학습했다는 결과가 아니다.** Actor/분포/decoder/
보상은 그대로다. raw Gaussian 행동을 기록하고, 보조 경로/실제 제출 경로를 별도 기록한다.
기본 `sac_five_behavior_actor_transfer_v1.json`의 selector는 기존값을 유지했다.

trial config: `configs/experiments/sac_five_behavior_command_trial_v1.json`, selector
`configs/experiments/sac_fan_command_trial_v1.json`.
최초 reference의 jerk3m/s³는 공통 보간 후26.91로 한계20을 넘어 generator만1.5로 낮췄다.
검사 한계를 완화하지 않았다. 지도 틈 수정 후 시작 상태에서는5/5 평균 후보가 통과했지만
실제 주행은 아래처럼 실패했다. **trial은 training_permitted=false**, 학습/smoke 진입을 차단한다.

## 실험 조건과 실제 결과

- 원본 Actor: `outputs/sac_refresh_matched10000_20261121/control10000`, 10000update·BC0.
  learner SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
  mean_gain0.0001·integrated B(float64)·LayerNorm 등 이전 구조를 유지.
- manifest: `outputs/sac_merge_stop_verified_20261122/manifest.json`; 각 TRAIN 행동 첫 시작점,
  **5개 scene/mode 조건·고유3scene**, seed0·CPU·결정적 평균.
- 행동당 최대100tick=10초, 실제 terminal 시 조기 종료. KEEP/FOLLOW 시작은 동일 scene의 서로 다른
  명령이고 MERGE/AVOID도 동일 scene의 서로 다른 명령이다. 3개 arm 반복을15개 독립 장면으로 세지 않는다.
- command supplier는 기존 native STOP 우선→행동/KEEP/FOLLOW 전환 로직. PPO 학습 모델 아님.
- 물리 주행3arm 각각366tick, 합계1098tick=109.8초의 시뮬레이터 시간. 각 arm5회(3.3s×2+10s×3).
  보고서 wall time은 before76.1s / recovery100.9s / recovery+map121.8s. 컴파일/초기화 및 재설정 범위는
  script의 타이머 위치를 따르며 본 학습 속도 추정치가 아니다.
- 모든 arm의 learner 상태 전후 SHA 일치. 실제 학습 업데이트·replay 삽입0. validation/독립 test 미실행.

| 시작 행동 | 보완 전 | 최종 보완 후 | 판단 |
| --- | --- | --- | --- |
| KEEP | 3.3초 충돌, NEW5/EMERGENCY28 | 동일 | STOP 전환 실패 미해결 |
| FOLLOW | 3.3초 충돌, NEW5/EMERGENCY28 | 동일 | STOP 전환 실패 미해결 |
| MERGE | 7후보 실패61/100, 비상제동46, 정지82tick, 변위10.59m | 실패90/100, 비상제동20, 정지70tick, 변위24.25m | 처음10tick 통과 후 재거절, 행동 완료0 |
| AVOID | 위와 같은 수치(별도 명령) | 위와 같은 수치(별도 명령) | 행동 완료0 |
| STOP | 7후보 실패100/100, 비상제동100, 정지100tick | 실패84/100, 비상제동0, 정지100tick | 출발/목표 접근 미달 |

MERGE/AVOID 이동·비상제동 수치는 일부 개선됐지만 7후보 거절은61→90으로 늘었다.
STOP 비상제동 감소도 BRAKE82tick으로 바뀐 것이며 출발 성공이 아니다.
10초 상한 도달은 성공/완주/안전한 정책의 증거가 아니다. 모든 arm의 `training_ready=false`.

### 다음 수정 지점을 특정한 근거

- KEEP/FOLLOW 시작: scene `1040032268476ad1` start102에서 **tick5에 STOP 전환**.
  즉시 COMMAND_VIOLATION 후 급제동, tick32 실행 뒤 후방 actor306과 충돌했다.
  실측 충돌 시 상대 중심 종방향 약-5.009m, 접근 상대속도 약10.35m/s.
  일반 KEEP/FOLLOW만의 성능이나 TTC 오검출로 설명하지 않는다. STOP 전환 당시 약14m/s와
  남은 정지거리 약29m에 맞는 감속·종료 목표 및 가상 PD 검사부터 재검토해야 한다.
- MERGE/AVOID 최종: 처음10tick 통과 후 **tick10**, 미래1.3366초 위치에서 PREDICTED_OFFROAD 재발.
  중심 후보 첫 실패 XY 약(8199.369,4743.623). 공유 경계 틈 해소 후의 재거절이므로 같은 문제로
  묶어 숨기지 않는다. 현재 자세/예측 차량 OBB·목표 차로 안착 곡선을 확인해야 한다.
- STOP: scene `13aa35ab0bfd6381` start2. 처음16tick 안정화 후보는 통과했으나 **tick16**의
  미래0.0988초 곡률39.2206/m 대 한계0.3/m으로 재거절. 정지 목표까지 약54m인 출발 전 상태에서
  실측 미세 drift와 초기 가속 경로의 연결이 남아 있다. HOLD 후 재출발 성공 사례가 아니다.

## 실행/재현

```bash
# 위 명령은 실제 수행했다. 각 출력은 새 폴더만 허용한다.
python scripts/validate_sac_transfer_drive.py \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --output outputs/sac_transfer_short_drive_20261123/before

python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_command_trial_v1.json \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --output outputs/sac_transfer_short_drive_20261123/after-map-fix
```

중간 지도 수정 전 trial은 `after/`에 보존. 당시 runtime/source/config SHA는 각 `report.json`의
versions 기준이고 현재 source와 다르다. `before` 재현은 당시 소스가 필요하며 현재 코드로 동일한
경로에 실행하는 것을 재현으로 부르지 않는다. 새 출력 폴더에서 현재 코드를 검증한다.
`validate_sac_transfer_drive.py`는 학습·checkpoint 갱신 없이 실제 step별 보상/명령/검사/종료를 기록한다.
HOLD도 실제 한 tick씩 처리하며 상한에 닿은 상태를 terminal로 조작하지 않는다.

고정 입력 후보 진단: 같은 manifest/seed0, `inspect_sac_actor_transfer.py --samples 0`으로
`trial-fixed`, `trial-fixed-jerk-headroom`, `trial-fixed-shared-boundary`를 보존했다.
마지막은5조건/3scene·평균5제안 모두 통과. 그 결과가 위 짧은 주행 성능을 대체하지 않는다.

## 웹·GIF

현재 사용자 웹의 기존 joint train 화면에 **다음 학습 전 짧은 주행 검증**을 추가했다.
3arm 결과/분모/학습 보류와 같은 시간축·화면 범위의 보완 전후5행동 GIF를 제공한다.
기존1000회 모델의 평가가 아니라 기존10000회 Actor의 별도 검증임을 명시한다.
기존 Rule/SAC GIF·고정 평가/수집 영상과 분리하며 지우지 않는다.

```bash
python scripts/render_sac_short_drive.py \
  --before outputs/sac_transfer_short_drive_20261123/before \
  --after outputs/sac_transfer_short_drive_20261123/after-map-fix \
  --output outputs/sac_transfer_short_drive_20261123/comparison-boxes
```

저장 로그만 렌더링했다. 비교 GIF는 각 KEEP/FOLLOW33frame, 나머지100frame·100ms/frame.
자차/주변차량 위치는 pre-step, 상태·속도는 post-step 결과. 초기/목표 도로·7후보·채택 경로와
원래 SAC 제안을 구분한다. 충돌 결과는 표/보고서로 함께 확인한다. Rule 대조/학습 전후 GIF가 아니다.
모든 산출물은 **로컬 E 마운트 outputs** 아래. readiness 링크는 기존 run의 visualization에 별도 추가.

웹 새로고침으로 반영 확인, 서버 재시작0. 실제 웹3개 보류 카드·5GIF 로딩·모바일overflow0·pageerror0.
임시 headless Chromium 한글 폰트 누락으로 스크린샷 일부 네모 표시는 남지만 DOM 문구와 데이터는 확인.
근거 `web_qa.py`, `web-qa.json`, `web-readiness.png`, `comparison-summary.json`.

## 검증/실패/상태

- `pytest tests/five_behavior tests/visualization/test_five_behavior_trace.py tests/training/test_sac_five_behavior_dashboard.py`:
  97 PASS·np.cross deprecation11경고. 이후 짧은 주행 scope 분류 테스트 추가/trace 수정 후 trace25 PASS.
  현재 고유 검사98개. 의미 있는 공유 경계 복원/실제 gap 유지/잔차·anchor 유지/학습 차단을 검사했다.
- Node 관련4파일(`test_sac_short_drive`, `test_five_behavior_trace`, `test_sac_five_behavior_dashboard`,
  `test_sac_dashboard`)36 PASS.
- 처음 synthetic 경계 테스트는 원래 union을 connected라고 가정해 실패했다. 실제로 disconnected인
  원래 polygon 합집합과 복원 후를 비교하도록 fixture 검증을 수정했다. 제품 실패를 숨긴 것이 아니다.
- 존재하지 않는 test_environment 파일을 지정한 pytest1회는 실행0/exit4, 이후 실제 suite로 통과.
- 첫 GIF export는 nested run의 manifest 범위 검사에서 거절됐다. 명시적인 SHORT_DRIVE_DIAGNOSTIC에만
  저장소 outputs 내부 manifest 참조를 허용하고 그 밖 경로 제한은 유지했다. 다른 폴더로 재출력 PASS.
- `git diff --check` PASS. 보상/PD/검사 한계 변경0. 새 학습/optimizer/replay0·commit/push0.

## 후속 작업과 노션

당장 학습 명령을 돌리지 않는다. STOP 전환 감속과 저속 출발, MERGE/AVOID 첫 재거절을 보완한 뒤
같은 조건의 짧은 주행을 다시 검사한다. 의미 있는 주행이 확보되면 확률 표본·별도 validation·
동일 조건 Rule 비교까지 진행하고 사용자가 학습을 실행한다. 미채택 trial은 학습 비활성으로 남긴다.

노션 기존 첫 화면/02/03/04에 이번 보완·실패·학습 보류를 반영하고 재조회했다.
핵심 수치/상태/명령과 이전 절 보존·새 절 중복 없음 확인 완료.
- https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32
