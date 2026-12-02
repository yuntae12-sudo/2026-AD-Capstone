# STOP 목표 선정 원인 수정 — 2026-11-28

코드 기준 `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋.
11/26 기록의14개 파일 SHA와 현재 파일 일치 확인. 기존 dashboard PID352998 이외 학습/검증 실행 없음.
노션 첫 화면/02/03/04를 읽고 직전12회/2원본/1246tick 결과와 코드·설정을 대조했다.
사용자 요청: 확인한 STOP 원인 해결. 새학습·commit/push·서버 시작/재시작 없음.

## 원인과 변경

- `_stop_candidate_pose`는 임무 목적지 뒤의 map STOP도 선택했다. 738 STOP goal은 임무 목표보다
  약12m 앞이어서 정지점 도달 전에 ROUTE_GOAL→INCOMPLETE_MANEUVER_AT_GOAL 실패가 발생했다.
- `candidates`는 map STOP이 이미 있으면 정체 STOP 후보를 계산하지 않았다. 두 장면 모두
  STOP 수락 시 앞차가 이미 정지해 있었는데 더 먼 신호 정지점을 선택했다. e311 현재 선행차744가
  STOP 목표의 자차 footprint를 막는 근거는11/26 `remaining-stop-analysis.json`에 보존되어 있다.
- `stop_goal_binding=nearest_relevant_v2` 선택 옵션: 수락 전 자동 map STOP은 임무 범위 안에서
  선택하고, 기존 회피 불가·정체 조건의 더 가까운 traffic 목표가 있으면 우선한다.
  신호 경계 검사는 유지하며, 수락한 목표는 이동하지 않는다. 위치/속도10tick→HOLD→원인해소 후
  재출발, 미완료 명령의 종료 실패, 보상/안전/7후보/PD는 변경하지 않는다. 기존 map_first_v1 보존.
  새로운 STOP 완료 상태나 임계값을 만들지 않는 후보 생성 오류 수정이다.
- 활성 STOP/외부 지정 목표에 정체 후보를 덮어쓰지 않는다. traffic 완료로 먼 신호/표지를 서비스했다고
  기록하지 않는다. 미래 신호/차량 상태는 후보 계산에 사용하지 않는다.
- `sac_drive_context.py`에 episode_uid를 기록. `five_behavior_trace.py`는 명시적으로 같은 episode에
  묶인 현재 상태 기록이 있을 때 HOLD 중에도 실제 자차를 표시한다. 기록 없는 pose나 경로를 만들지 않는다.

## 검증 및 실행

- 관련 STOP/통합/예측context **30 pytest PASS**. 최초 테스트 작성 시 frozen Route에 대입한
  fixture 오류1건을 dataclasses.replace로 수정 후 재검증. 구현 실패와 구분한다.
- 시각화/반응형 trace **30 pytest PASS**. HOLD 실제 pose 표시, 다른 episode 혼합 거절,
  시간/명령 불일치 거절 포함.
- 실제 명령: 로컬 `outputs/sac_stop_binding_20261128/commands.json`, `run_trials.py`.
  checkpoint `outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000`,
  SHA `68ca8e29cbc9b363126434eabbdb1c996c9b6dc82badc167ed4e8091c078e368`.
  manifest `outputs/sac_stop_approach_20261126/rebound-final/manifest.json` 유지.
  738b41cf13a785f8:2:AVOID / e31188404edadaf1:22:AVOID, seed0 CPU 개발 validation, 최대200tick.
  기존 기록 재생/기허용 반응형 뒤차를 별도 arm으로 비교. optimizer/replay0, 독립test 아님.
- 환경/공동 설정 `configs/experiments/sac_five_behavior_stop_binding_{log,reactive}_{joint_}trial.json`,
  training_permitted=false. 초기 AVOID command/manifest 일치 검증 후 실행한다.

최종 비교·웹·노션 확인은 아래 절을 따른다.

## 완료된 SAC 제한 검증 (11/28 KST)

동일 고정 SAC1000, seed0 CPU 개발 validation. 학습/update/replay 삽입0.
과거11/26 비교 수치는 과거 보고서 인용이며 이번에 과거 설정을 다시 실행한 결과가 아니다.

| 조건 | 738 | e311 |
| --- | --- | --- |
| 새 STOP 선정 + 기록 재생 | COLLISION88tick, 전체후보거절26/비상24 | COLLISION70tick, 거절22/비상20 |
| 새 STOP 선정 + 반응형 뒤차 | RECORD_END196tick, AVOID1/STOP1, 거절4/비상2 | RECORD_END176tick, AVOID1/STOP1, 거절11/비상9/HOLD7 |
| 과거 반응형 SAC (11/26) | TASK_LOST132, STOP0, 거절0/비상0 | RECORD_END176, STOP0, 거절6/비상4 |
| 과거 기록 재생 SAC (11/26) | COLLISION91 | COLLISION72 |

- 738: tick30에서 임무 범위 안의 traffic 목표를 수락. tick140(14.0s) 위치/속도 정지 조건 충족,
  tick149 STOP 해제, tick156 속도0.2m/s 초과로 재출발. 기록 끝까지 충돌0이나 임무 목적지
  도달 전에 기록 종료하므로 성공으로 계산하지 않는다. 기존 TASK_LOST 원인은 제거됐지만
  저속 비상제동2tick이 새로 드러났다.
- e311: tick30 더 가까운 앞차 뒤 traffic 목표를 수락. tick160 정지 조건 충족,
  tick169 HOLD 진입, 마지막까지 앞차 정체 원인이 남아 대기한다. STOP 완료1은 임무 전체
  성공과 다르다. 접근 중 비상제동은 과거4→9tick으로 악화됐다.
- 두 장면 모두 수락된 STOP 목표가 끝까지 바뀌지 않았음을 실제 context로 확인했다.
  근거 `stop-binding-evidence.json`. 원래 신호 목표에 도달한 것으로 표시하지 않는다.
- 반응형 뒤차의 비자차 접촉/소실/Waymax offroad0, 다른 로그차 위치오차0m.
  738의 초기 목표차로 containment 실패는75~78tick(4tick)이며 e311은0.
  교통 모델 일반 신호 제어·경계 문제까지 해결된 것으로 보지 않는다.

### 회귀4조건

`regression/report.json`: 4episode/3고유원본/405tick.
2424KEEP48tick, 2dKEEP83/FOLLOW83tick 모두 ROUTE_GOAL·전체후보거절0·비상0.
82STOP191tick ROUTE_GOAL·거절10/비상2; tick69 정지/tick78 해제/tick81 재출발.
주요 지표가 과거 결과와 동일하며 STOP82의 기존 실패틱을 지우지 않는다.

### reset 적격성과 목표 재바인딩

`rebound/report.json`: 기존45원본/48시작/112조건을 새 설정으로 reset48회,
111조건 유지·목표변경1·적격제외1, policy step0. 유지 범위는45원본/48시작이다.
13aa35ab0bfd6381:2:STOP은 더 가까운 정체 목표로 변경됐다.
ff7e5c7a37aa670a:2:STOP은 현재 traffic 후보가 OTHER_OBSTRUCTION으로 분류돼
기존 데이터 적격 조건을 만족하지 않는다(target2037, 속도0.833920m/s).
단순히 '목적지 뒤 STOP 제외'라고 단정하지 않는다. 새 manifest만 별도로 저장하며
원래 manifest와 실패 기록은 그대로 보존한다. reset 통과는 주행 성능이 아니다.

### 남은 실패 원인과 다음 수정 시작점

`remaining-kinematic-audit.json`은 저장된 tick/decision을 분석한 결과이며 추가 rollout이 아니다.
738 tick141/142: `PD_REFERENCE_INFEASIBLE` 이후 원본 SAC 경로로 돌아가 운동 한계를 위반한다.
tick141 속도0.04046m/s, 실제 가속도[-0.00377,1.22067]m/s², 목표 허용 진전량 약0.00214m.
첫 curvature_rate461.876>0.5, 다음 tick curvature18.897>0.3.
목표 근처 감속 앵커·잔여거리와 참조 생성기의 실현 가능성을 먼저 분석해야 한다.
이 기록만으로 물리적으로 안전 경로가 없다고 단정하지 않는다.

e311 비상49/51~55tick은 PREDICTED_COLLISION,56/57은 참조 생성 실패 후 운동 한계,
58은 low_speed_vector_jerk215>20이다. 앞차 뒤의 더 가까운 목표 때문에 제동 시점이
달라졌고, 반응형 뒤차는53tick부터 연결된다. 관측 예측·뒤차 실제 감속·참조 경로를
같은 시간축으로 분리해야 한다. 목표 선정 해결을 모든 급제동 해결로 해석하지 않는다.

현재 평균 경로가 미달이므로 추가 확률 rollout/다seed/전체 validation/독립test/새학습은
미실행. MERGE 추가 validation, 다음 초기Actor 검증도 미완료.
다음1000 학습은 비활성 유지, 학습은 사용자 직접 실행 원칙 유지.

## 최종 동일조건 Rule/SAC 비교

`reactive-rule-retry/report.json` COMPLETE. Rule 738/e311은196/176tick RECORD_END,
둘 다 AVOID1/STOP1. 738 거절6/재사용3/일반BRAKE3/비상0, e311 거절11/재사용2/비상9/HOLD7.
Rule도738은140정지/149해제/156재출발, e311은160정지/169HOLD다.
따라서 e311의9tick 비상제동은 두 정책에 공통이며 공통 참조/예측부터 분석해야 한다.
738의 SAC 비상2와 Rule 일반BRAKE3 차이는 SAC 후보/대체 경로까지 분리해서 본다.

최종 비교 **10episode/5고유원본/1307tick**. 4개 arm의 runtime source SHA 동일,
반응형 Rule/SAC의 환경/selector SHA 동일, 모든 완료 실행의 모델 state 전후 SHA 동일.
`analysis.json`, `execution-final.json`에 분모/해시/실행 시간을 보존했다.

최초 Rule 실행 `reactive-rule/report.json`은 SIGTERM15로 중단됐다(발신 원인 미확인).
완료738 196tick + e311부분44tick, 총240tick을 보존하고 새 output으로 재실행했다.
중단 기록은 최종10회/1307tick 분모에 합치지 않는다. 완주240tick 또는 별도 원본으로
계산하지 않는다. 첫 실행/재실행 명령 모두 `commands.json`에 보존했다.

추가 Node 웹 테스트22 PASS. 새 코드/설정 SHA는 `implementation-sha256.json`.

## 웹 및 노션 실제 반영 확인

새 GIF4개: `gif-policy-{738,e311}/AVOID.gif`(동일조건 Rule/SAC),
`gif-binding-{738,e311}/AVOID.gif`(같은 SAC 모델의 목표 선정 보완 전후).
기존24개 유지, readiness 총28GIF/26세트. 실제 브라우저 전부decode·근거링크HTTP200,
JS오류0·모바일overflow0·모델 식별 확인 PASS. `web-qa.json`, `web-readiness.png`.
HOLD7tick의 실제 pose/명령/시간 연결을 확인하고 e311 17.2초 프레임을 시각 검사했다.
서버 PID352998 유지, 새 서버/학습/평가 백그라운드 프로세스 없음. 제한 검증/렌더 모두 종료.
웹: http://localhost:8765/?run=sac_five_behavior_pilot1000_20261123#joint-readiness

11/28 KST 노션 첫 화면/02/03/04 갱신 후 **4페이지 모두 다시 읽어 실제 반영 확인**.
각 새 절 중복0, 분모1307/중단240·비상2/9·미학습·다음 작업 일치 확인.
첫 화면 최신 요약만 갱신, 상세11/26 실험/실패 기록과 기존 하위 링크 보존.
01은 새 규약 채택이 아니므로 수정하지 않았다. `notion-verification.json`에 확인 항목 저장.
- 첫 화면: https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- 구현02: https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- 결과03: https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- 다음04: https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32

다음은 위 저속 참조 실패와 e311 접근 제동의 원인 보완이며, 현재 학습 진입 허용은 아니다.
