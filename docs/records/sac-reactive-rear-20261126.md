# 반응형 뒤차 원인 분리 — 2026-11-26

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. Conda 실행 경로는 `conda activate its-merge` 후의 `${CONDA_PREFIX}/bin/python`으로 표기한다.

상태: 사용자 허용한 **제한 비교 / 기본 미채택 / 학습 비활성**.
코드 기준: `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋.
이 작업은 commit/push, 학습, 서버 시작/재시작을 하지 않는다.

## 변경과 이유

- 기존 환경의 기록 재생은 그대로 유지한다. `src/environment/five_behavior/reactive_rear.py`와
  환경 `experimental_traffic` 옵션으로 관측 뒤차 한 대만 Waymax IDM 제어에 연결한다.
- 초기 AVOID 목표 차로에서 현재 관측상 차량 전체가 들어온 가까운 뒤차를 최초 선택한다.
  738의 뒤차는 시작 시점에 관측되지 않으므로 미래 로그 ID로 미리 선택하지 않는다.
  선행 진단에서 관측 선택은 738의 370/tick47, e311의 732/tick53이었다.
- 뒤차 desired speed는 선택 시 관측 속도, headway2초/min_spacing2m,
  comfort deceleration4m/s², hard acceleration[-6,2], jerk20m/s³이다.
  설치 Waymax의 max_decel은 hard limit가 아니므로 별도 bound를 둔다.
- 로그 경로 형상은 배경차 제어에 사용한다. 미래 속도·위치는 SAC 입력에 공급하지 않는다.
- 자차 visible/hidden 대조군은 **IDM의 자차 인식만** 바꾼다. 실제 자차·검사·보상은 유지한다.
- runtime은 로그 재생 cache와 분리한다. 늦은 활성화 때 reset하지 않고 이전 실행 궤적/시각을
  보존한 채 sim agent state만 연결한다. Waymax initialized-overlap 제외 차량은 거절한다.
- `load_configuration`에서 반응형 교통을 사용하면서 학습을 허용하는 설정을 거절한다.
- `validate_sac_transfer_drive.py`: 선택 ID/시점/설정, 실제 뒤차 위치·속도·가속도·jerk,
  다른 차량 접촉, 로그 차량 불변, 지도/신호 제한 진단을 `traffic.jsonl`과 episode에 저장한다.
- `five_behavior_trace.py`, `render_sac_short_drive.py`: 실제 반응형 차량 pose로 원본 로그 pose를
  대체하고 분홍색으로 표시한다. 실제 pose가 없으면 GIF를 거절한다. 두 환경을 BEFORE/AFTER
  학습 성능처럼 표시하지 않는다. 기존 GIF/실험 기록은 보존한다.

## 검증과 재현

- Python: `"${CONDA_PREFIX}/bin/python"`, CPU, seed0, 개발 validation.
- 고정 checkpoint: `outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000`.
  learner SHA `68ca8e29cbc9b363126434eabbdb1c996c9b6dc82badc167ed4e8091c078e368`.
- manifest: `outputs/sac_stop_approach_20261126/rebound-final/manifest.json`.
  조건: `738b41cf13a785f8:2:AVOID`, `e31188404edadaf1:22:AVOID`.
- 환경: boundary projection 비교 설정 기반, 기존 v3 뒤차 예측/7후보/마진/보상/공통PD 유지.
  `configs/experiments/sac_five_behavior_reactive_{visible,hidden}_{joint_}trial.json`.
- Rule reference는 SAC residual=0 + 같은 명령 기준 경로/7후보/checker/PD이다.
  기존 FrenetTeacher 자체와 동일한 baseline이라는 뜻이 아니다.
- `JAX_PLATFORMS=cpu JAX_ENABLE_X64=true .../python -m pytest tests/five_behavior/test_reactive_rear.py tests/visualization/test_reactive_actor_trace.py tests/five_behavior/test_joint_runner.py tests/five_behavior/test_prediction_context.py tests/five_behavior/test_avoid_evasion_completion.py -q`: **41 passed**, 기존 numpy 경고1.
  합성 장면의 반응·가속한계·실제 Waymax 연결·다른 차량과 과거 불변·미래속도 미사용·학습차단·시각화 오류 방지 검사다. WOMD 성능 분모에 포함하지 않는다.
- 최초 reset probe는 초기 관측 뒤차가 없어 실패. 과거/현재 관측에 따라 늦게 활성화하도록 수정했다.
- `visible-sac` 초기 rollout은 tick47의 Waymax float32 검사에서 실패. 추가 headway distance를
  np.float32로 지정해 프로젝트 x64 설정과 설치 Waymax의 dtype 충돌을 해결했다. 실패 report 보존.
- `visible-sac-v2`: 선행 2회/2원본/308tick. 738 TASK_LOST132/거절0, e311 RECORD_END176/거절6.
  양쪽 AVOID 완료1/자차 충돌0. 후방 차량 다른차 접촉0/관측 소실0. 738 목표 차로 containment
  위반3tick은 별도 조사해야 한다. 완료·일반화로 인정하지 않는다.
- `log-sac`: 선행 2회/2원본/163tick. 738 COLLISION91/거절27, e311 COLLISION72/거절22.
- 최종 비교: 같은 코드에서 로그/visible/hidden × SAC/Rule =12회, 2원본을 반복 사용.
  200tick 상한, optimizer/replay0. 추가 교통 pose·부작용 기록을 포함한 재실행이며 선행 결과와
  분모를 합쳐 독립 장면/성공률로 보고하지 않는다.
- 정확한 실행 명령: **로컬** `outputs/sac_reactive_rear_20261126/commands.json`.
  제한 비교 실행기: `.../python outputs/sac_reactive_rear_20261126/run_comparison.py`.
  기존 output이 있으면 덮어쓰지 않는다. 재실행에는 새 폴더/명령 설정이 필요하다.

## 진행 상태와 한계

최종 비교 종료(아래 최종 결과 참고). 실행 상태/결과는 로컬 `outputs/sac_reactive_rear_20261126/*-final/report.json`,
`execution.json`, 각 arm 로그에서 확인한다. 기존 dashboard readiness에 새 실험을 별도 등록한다.
신호 인식/정지표시 대응을 IDM 제어에 구현한 것은 아니다. 초기 목표 lane ID에 대한 신호
노출/횡단과 지도를 진단할 뿐, 일반 도로규칙 준수 보증은 아니다. 한 뒤차만 제어하므로 그 뒤의
로그차와 접촉할 가능성도 검사한다. 개선이 있어도 기존 benchmark 실패는 미해결이다.

최종 수치·영상 확인은 아래에 기록했다. 노션 반영 확인은 마지막 절에 기록한다.

## 최종 결과 — 2026-11-26 21시대 KST

최종 실행 **12회 / 고유2원본 / 1246 physical ticks**, CPU seed0, 개발 validation.
6개 arm의 runtime source 목록과 고정 learner SHA 일치, 각 모델 state 전후 SHA 동일.
새 optimizer/replay0. 5행동 일반화, 독립test, 다른seed, 이번 수정의 KEEP/FOLLOW 실제 재실행은 미실행.

| 교통 조건 / 정책 | 738 종료·tick | e311 종료·tick | 경로 전체 거절 738/e311 | 비상제동 738/e311 |
|---|---|---|---|---|
| 로그 / SAC | COLLISION91 | COLLISION72 | 27/22 | 25/20 |
| 자차 인식 / SAC | TASK_LOST132 | RECORD_END176 | 0/6 | 0/4 |
| 자차 미인식 / SAC | COLLISION79 | COLLISION73 | 25/23 | 23/21 |
| 로그 / Rule reference | COLLISION91 | COLLISION72 | 27/23 | 25/21 |
| 자차 인식 / Rule reference | TASK_LOST132 | RECORD_END176 | 0/7 | 0/5 |
| 자차 미인식 / Rule reference | COLLISION79 | COLLISION73 | 25/24 | 23/22 |

모든 episode에서 AVOID 완료1. 이후 STOP 실패/대기/종료는 숨기지 않는다.
반응형 자차 인식 조건에서 자차 충돌이 사라졌지만 성공률 향상이나 학습된 SAC 우월성은 입증되지 않았다.
visible/hidden에서 같은 뒤차370/732를 tick47/53에 선택했고 속도는 tick48/54부터 달라졌다.
첫 속도 차이는738 21.0397 vs21.2428m/s, e311 9.4407 vs9.7005m/s이다.
즉 단순 IDM 도입이나 전방차 반응만이 아니라 **자차를 인식하는 반응**이 두 장면 결과에 기여했다.
일반 교통의 안전성 또는 모든 실패의 유일 원인이라는 결론은 아니다.

### 뒤차 부작용과 제한

- 8개 반응형 episode에서 선택 뒤차와 다른 비자차 차량의 접촉0, 선택 뒤차 소실0.
  hidden의 자차 충돌4건은 그대로 실패다. 나머지 로그 차량 위치 오차는 매 tick0m.
- 실제 종방향 가속/jerk는 [-6,2]m/s²·20m/s³ 범위(수치 오차 허용1e-3)에 들어왔다.
  벡터 가속도는 별도 기록하며 hidden738에서 약6.027m/s²이므로 종방향 bound를 전체 운동학
  적합성 보증으로 해석하지 않는다. 초기 관측 속도의 제한 초과 가능성도 기본 모델 채택 근거가 아니다.
- Waymax offroad0. 그러나 visible738 목표 corridor containment는 tick74/75/76에 실패한다.
  차체를 각 방향으로 약0.0037~0.0089m 축소해야 통과한다는 **진단 계산**만 했고 차체/마진은 바꾸지 않았다.
  가까운 원본 위치에서도 일부 containment 실패가 있다. 실제 도로 밖 이탈/지도경계/경로보간 차이를
  더 검증해야 하며 지도 검사 통과로 재분류하지 않는다.
- 관련 control lane까지 offline audit:738 [349,410], e311 [325,555], 각각410/325 신호 노출.
  최종 8episode의 신호선 횡단0, 연결된 stop sign 없음. **신호 제어기는 IDM에 구현되지 않았다**.
  이 좁은 실행 범위에서 횡단이 없었음을 확인한 것이며 일반 신호/정지표시 준수 증명이 아니다.
- `analysis.json`, `corridor-audit.json`, `signal-audit.json`에 위 조건별 수치/범위를 보존했다.

### 드러난 STOP 원인과 다음 작업

- 738: pre-tick131 route station96.4365m, 임무 목표96.4527m. 다음 step에 목표를 지나
  `INCOMPLETE_MANEUVER_AT_GOAL`로 TASK_LOST. STOP 목표는 여전히12.2727m 앞이고 속도3.2688m/s.
  `_after_physics`는 활성 STOP이 ROUTE_GOAL을 만나면 TASK_LOST로 바꾼다.
  **임무 목적지 뒤에 잡힌 STOP 목표와 종료 우선순위의 충돌**을 정리해야 한다.
- e311: 기록 끝 속도0.0917m/s, STOP 목표9.1584m 전. `signal:325`가 남아 있고 선행차744가 정지했다.
  현재 선행차와 STOP 목표 위치의 자차 footprint가 겹친다. 목표에 도달하도록 가속시키는 것은
  해결책이 아니다. **신호 정지 목표와 줄 서서 기다리는 위치/완료 조건**을 구분해야 한다.
  기록 종료 시 안전하게 대기한 상태를 주행 전체 성공이나 영구적 실행 불가능으로 재분류하지 않는다.
- 정확한 관측/보고서 SHA와 pre/post 시간은 `remaining-stop-analysis.json`.
- 다음 단계는 위 STOP 목표·정체 대기·임무 종료 계약을 대조하고 필요한 변경을 설명하는 것이다.
  현재 반응형 환경은 비교 전용, 기존 로그 benchmark 유지. 새1000 학습은 비활성.

### 시각화 및 확인

- `gif-policy-{738,e311}`: 동일 반응형 교통의 Rule reference vs SAC1000.
- `gif-traffic-{738,e311}`: 동일 SAC의 기록 재생 vs 자차 인식 뒤차.
- `gif-causal-{738,e311}`: 동일 SAC의 자차 미인식 vs 인식 뒤차.
- 분홍색은 실제 저장된 반응형 뒤차 pose. 마지막 프레임에도 실제 종료 사유를 표시한다.
  기존18GIF/16비교세트를 보존하고 새6GIF를 추가했다.
- `tests/visualization/test_five_behavior_trace.py`, `test_trace_and_manifest.py`, `test_reactive_actor_trace.py`: **35 passed**.
  앞의41개 테스트와 일부 중복하므로 독립 테스트 수로 합산하지 않는다.
- Node 웹 테스트 **11 passed**. 실제 브라우저 GIF/링크/모바일 검사는 `web-qa.json`에 별도 기록.
- 웹: `http://localhost:8765/?run=sac_five_behavior_pilot1000_20261123#joint-readiness`.
  기존 사용자 서버에서 정적 JSON/JS/영상만 갱신한다. 서버 시작/재시작 없음.

### 저장·화면 최종 확인

브라우저 `web-qa.json`: **24 GIF / 22 비교세트 PASS**, 모든 근거링크 HTTP200, JS오류0, 모바일 overflow0. 738 실제 반응형/로그 GIF 프레임과 웹 기본 Rule/SAC 화면도 시각 확인했다. `git diff --check` PASS. 제한 진단/렌더 프로세스 모두 종료, 기존 사용자 dashboard PID352998만 유지. 코드/설정 hash는 로컬 `implementation-sha256.json`.

노션 5개 기존 페이지에 승인 상태·구현·실험 결과·다음 작업·첫 화면 요약을 갱신한 뒤 **모두 다시 읽어 반영을 확인**했다. 새 실험 기록 중복 없음, 이전14회/1254tick 결과와 기존 하위 페이지·과거 기록 보존. 현재 요약/다음 작업의 승인대기·실행중 상태는 완료로 갱신했다.
- 첫 화면: https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- 결정: https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525
- 구현: https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- 결과: https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- 다음 작업: https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32
