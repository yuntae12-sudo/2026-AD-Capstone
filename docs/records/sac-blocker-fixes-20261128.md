# 학습 전 실패 원인 보완 — 2026-11-28 후속

코드 feature/yuntae-sac-training / HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447 + 미커밋.
사용자는 실패를 포함한 제한 학습 준비가 아니라 원인 수정 후 학습 진입을 요구했다.
이전19:29 준비 판정을 철회, stopfix1000 설정의 training_permitted=false로 복원했다.
학습/commit/push/서버 시작·재시작 없음. 기존결과/영상/manifest 보존.

## 실제 확인된 원인과 수정

13aa 초기Actor10000 seed0 확률 KEEP tick5를 저장행동으로 실제Waymax재생,
각tick anchor 위치가원본과일치함을확인. STOP중심경로의도로경계위반을동일하게재현.
기존STOP횡방향LP에는곡률제약/중심선목적은있으나도로차체·가상PD경계제약은누락.
AVOID에서사용하는기존mapped footprint/PD제약으로STOP경로를생성하면같은검사통과.
검사·마진·목표·속도/가속/jerk·보상·7후보·PD는유지.

src/planning/sac_stop_corridor.py opt-in wrapper 및sac_command_reference.py 옵션.
첫수정 mapped_footprint_pd_v1 실제TRAIN13aa KEEP/FOLLOW 각195tick:
NEW114/REUSED2/HOLD79, 비상190→0, STOP완료·115tick해제·120tick재출발,
RECORD_END로끝나므로임무성공은아님. 기존190비상반복을추가학습없이해소.

남은tick26은속도0.010386m/s에서yaw가2.23298→2.46048rad로변하면서도로이탈.
검사기는>=0.01m/s 이동방향을사용하지만생성기의도로제약은0.05미만에서생략됐다.
같은원본상태에서생성기의적용범위를0.01로맞추면검사통과.
mapped_moving_heading_v2는STOP생성만이옵션을사용하며기존AVOID기본은유지.
검사heading threshold를변경하지않았다. 최종5행동확률/반응형/Rule회귀는진행중.
기하실패두상태fixture와실제checker회귀테스트추가. 관련39pytest통과(기존NumPy경고1).

## 후방 충돌: 확인된 범위와 미해결

기존log SAC1000의실제제출경로를재생하여738tick71/e311tick55상태를복원.
이시점후원본기록을사후진단에만사용했다. 같은차로종방향투영/차체길이/마진으로
738은tick108부터고정STOP목표+1m보다뒤차회피하한이앞선다.
e311은tick94목표상충,99부터전후방차량사이자차여유상충;174tick에는2.7789m상충.
이는종방향진단이며모든2D회피불가능성의증명은아니다. 원본미래를정책/생성기에사용하지않음.
후방로그가자차합류에반응하지않는환경한계를정책실패와구분한다.
기록저장첫실행은numpy.bool JSON직렬화실패,타입변환후같은진단재실행/저장완료.

기존STOP접근0.45 보정대신설정comfort2를쓰는비교도실행:
log두장면은96/75tick충돌,비상24/20으로미해결. KEEP48/83·FOLLOW83 목표/거절0,
STOP82 목표160tick·거절10/비상2. 이비교를기본채택하지않음.
반응형뒤차를학습환경으로확장할지사용자확인질문대기:이전허용은비교전용,
AGENTS§8에따라임의로학습환경채택하지않는다. 독립적으로코드보완/장면조사계속.

## MERGE 조사 진행

기존20초WOMD topology validation 캐시2500시점전부최신환경설정으로재검사:
적격0,지도/초기조건통과72. 유망한원본들의모든초기시점과별도공식validation34원본
(프로젝트hash도validation인것만)을추가조사중. TRAIN/test이동·기존manifest수정없음.
추가원인:합법점선이여러boundary feature로나뉠때현재feature끝에서가용길이를잘라
3개시점에서실제연속점선64~73m를2.65~11.41m로평가했다.
연속점선구간합산을계약변경없이검토중이며,실선/미확인/공백은통과시키지않는다.

## 재현/남은 작업

로컬 outputs/sac_blocker_fixes_20261128/의probe_stop.py,probe26_v2.py,
stop-probe.json,stop-probe26-v2.json,rear-log-feasibility.json,merge-rescreen/report.json,
merge-boundary-probe.json 및각실행plan/report/context/decisions.
초기잘못입력한regression scene ID는argparse에서거절돼주행0;정확한manifest조건으로재실행.
학습이실행가능하다는판정은아직하지않음. 전체결과/웹/노션최종확인은완료시추가기록.

## 21:09 KST 중간 갱신 — 반응형 별도 학습 승인과 실제 연결

위 승인 대기 상태는 해소됐다. 사용자가 `반응형 뒤차를 별도 학습·평가 환경으로 확장`을
확정했다. 기존 log-replay와 comparison-only v1은 보존한다. 새 모델
`bounded_command_rear_idm_v2`는 실제 수락 명령의 차로에서 관측 뒤차 한 대만 선택하고
나머지 차량은 기록 재생한다. 반응형 환경의 효과를 SAC 학습 효과로 부르지 않는다.
`reactive_rear.py`, `five_behavior_data.py`, `five_behavior_runner.py` 및 dashboard에
교통 의미·실제 궤적·replay/checkpoint 호환 검사를 연결했다. 새 설정도
`training_permitted=false`이며 사용자의 직접 학습 실행 원칙을 유지한다.

- `reactive-rebound`: 48 시작점 / 111 조건 reset 통과, 제외·목표 변경0. 원본45 유지.
- `approved-collection`: 초기Actor10000, seed0, TRAIN5조건/4원본/855tick, 697전이.
  HOLD를 가로지르는 전이2, checkpoint/replay RNG 복원 통과. teacher0/optimizer0.
- `approved-stochastic`: 같은 초기Actor 확률5조건855tick. KEEP/FOLLOW195tick씩
  NEW115/REUSED1/HOLD79, 비상0. MERGE98tick 비상3, AVOID176tick 비상0,
  STOP191tick 비상3/BRAKE1. 5행동 주행 합격은 아님.
- `approved-sac` / `approved-rule`: 같은 개발 validation738/e311, 각372tick,
  충돌0/비상0. 고정 nativeSAC1000과 잔차0 Rule reference 비교. 두 장면 모두
  RECORD_END이므로 임무 성공으로 세지 않는다. `log-v3`는92/74tick 후방 충돌.
- pytest `tests/five_behavior`: **218 PASS**, NumPy2 cross deprecation11개.
  기존 별도 웹 Node7/Python15 PASS. `web-qa.py`:38GIF/35세트 decode, 근거 링크200,
  JS오류0, 모바일overflow0. 첫 QA는 옛 영상의 고정 문구 assertion 실패,
  실제 최신 Rule/SAC 문구로 QA를 갱신해 재실행 통과. 서버재시작0.

`static_pd_two_step_v1` 다음 상태 LP 추가는 실행 후보가 아닌 종방향 가능성 증거다.
실제13aa tick28의 다음 속도/가속도 .007375/-1.0232에서 다음 경로 LP가 불가능했고,
수정 후 .021321/-.883768에서 가능해졌다. 두 정체 조건 거절3→1, 비상0 유지.
다음 상태의 2D/재귀 안전을 증명한 것은 아니다. 정확한 terminal-rest 추가 LP는
같은 상태들에서 불가능해 채택하지 않았다(`joint-rest-viability-probe.json`).

## 지도 끝·재출발 원인 분리 (진행 중, 정식 채택 아님)

생성기의 1.05m 지도 끝 여유가 실제 정지 목표보다 먼저 공간을 소진한다.
동일 상태 MERGE60/STOP145는 생성 여유 대신 검사 여유로 LP 범위를 넓히면
전체 검사 통과하나, 전체 주행에서는 다음과 같은 차이가 있었다.

|격리 프로토타입|MERGE|정지표지 STOP|판단|
|---|---|---|---|
|mapmargin-prototype: 목표/제약 모두 .1m|141tick RECORD_END/비상4·BRAKE49|196tick RECORD_END/비상37|악화·미채택|
|maproom-prototype: 원래 목표 유지/.1m 물리범위|141tick RECORD_END/비상3·BRAKE49|196tick RECORD_END/비상36|악화·미채택|
|maproom15-prototype: 원래 목표/기존 .15m 생성범위|70tick ROUTE_GOAL/비상0|192tick ROUTE_GOAL/비상3|STOP 미해결|
|maproom-curved-prototype: 재출발에도 mapped/PD/곡률 제약|70tick ROUTE_GOAL/비상0|196tick RECORD_END/비상2·BRAKE15|전체 개선 아님·미채택|

STOP은151tick 목표정지,160tick해제 후 재출발하지만168tick 예측 끝의 곡률 변화율
4.58755(한계.5)에서 최초 연속 실패가 시작한다. 저장된 현재 ego/memory/지도/명령을
복원한 `probe_restart_snapshot.py`에서 동일 실패를 재현했다(실제 step 없이 후보 검사).
원인 중 하나: 고정 suffix를 가정한 affine solver가 raw waypoint에 대해 실제
stationary suffix 선택 조건을 보장하지 않았다. 모델15/실제17 또는 model17/actual15
순환으로 raw fallback된다. `suffix_gate.py` 격리실험은 기존 stationary 판정의 위치/
속도/가속도 조건을 생성 LP에 추가한다. 같은 상태 model15/actual15/최종검사OK를
확인했다. 전체 `suffix-prototype` rollout 진행 중이며 성공으로 선결론 내리지 않는다.

## MERGE 추가 조사와 미완료 항목

연속 합법 점선 union 구현 및 경계10/route포함16 테스트 통과. 수정 후에도 기존2500
후보 적격0. 공식 validation150shard의 hash-validation4424원본에서 중간시점106176개
필요조건 조사(실제 native prepare 수는 report에 별도), 적격0. 원본 전체5틱 간격 조사와
20초 TRAIN 원본의 hash-validation 보완 조사는 계속 중이다. 시간/분할 중복을 독립
장면 증가로 합산하지 않는다. independent test 정책평가0, 기존 manifest 변경0.

21:09 현재 아직 해결되지 않은 STOP 재출발/지도끝·MERGE validation 때문에 학습보류.
현재 실행과 재개점은 로컬 `outputs/sac_blocker_fixes_20261128/`의 script/plan/report에
남긴다. 노션01/02/03/04/첫화면 갱신 및 재읽기 확인, 과거실패 보존. 향후 실행 결과는
후속 단락에서 구분한다.

## 21:20 후속 — suffix 수치 오차와 지도 끝 다음 상태

`suffix-prototype`은 SIGTERM15로 MERGE완료/STOP40tick 뒤 중단(원인미확인,
학습0/부분결과보존). `suffix-prototype-retry`는 정상완료했으나 STOP196tick
RECORD_END/비상2/BRAKE15로 개선되지 않았다. 근본 원인 추가 확인:
생성 LP가 raw 가속도 .01에 붙은 해를 반환하면 World좌표변환 뒤
.0100000001396이 되어, 실제 suffix가15→17로 바뀐다. 같은 상태에서
`stable_suffix_gate.py`는 solver primal허용오차1e-7 및 좌표/미분 행렬에 따른
부동소수점 오차예산을 생성 제약에서만 뺀다. 검사기 임계값은 그대로다.
그 결과 같은 snapshot에서model15/actual15/검사OK 확인.

`stable-suffix-prototype`: 초기Actor10000 seed0 확률 TRAIN STOP58740,
182tick ROUTE_GOAL, NEW177/REUSED4/EMERGENCY1. 151tick 목표정지,
160tick해제,166tick재출발. 남은179~181tick 실패는PD_REFERENCE_INFEASIBLE.
5행동 합격이나 규약 기본 채택을 의미하지 않는다.

별도 `map-next-probe.json`: 지도끝176tick 기존 profile은 다음PD상태의LP불가능,
두단계제약 profile은 다음상태에서도LP가능;177tick에이르면두방법모두불가능.
현재 next-anchor 옵션은 velocity_ceiling이명시된trafficSTOP에만적용되고,
near-end KEEP의암묵적동일상한에는적용되지않았다. 상한값은그대로명시해
정적경계일때동일검증을적용하는 `static-next-prototype` 5행동회귀진행중.
새 `sac_stationary_suffix.py`, `sac_finite_map_reference.py`는아직실행기에연결하지
않은준비코드다. 보완의전체주행효과확인후연결/검증한다.

MERGE 공식validation 조사완료: 기존첫10shard287원본2009시점 + 나머지140shard
4137원본28959시점, 합계4424원본30968시점(동일raw가중간시점조사에도사용됨).
보완시점106176개는같은4424원본의추가시점이며독립장면으로합산하지않음.
두조사적격0. 중간시점에서native prepare후원인추적118회/9원본:
인접구간불일치139건,알려진점선아님113건,실제현재차로의연결합류없음69건,
차간거리미달4건(한reset의여러neighbor를중복집계한것). 전체시나리오생성불가를
뜻하지않으며현재엄격한native구성과선택범위의결과다. 20s원본추가조사계속.

## 21:54 후속 — 곡선 재출발 생성 제한 원인 확인, 실행기 v4 회귀 중

기준 HEAD/브랜치 그대로이며 아래는 미커밋 변경이다. 위21:20의 준비코드는 이제
`configs/experiments/sac_five_behavior_reactive_validation_v4.json` 선택 옵션에
연결했다. 기본 학습 설정의 `training_permitted=false`는 유지한다.

추가 원인: near-end KEEP의 종방향 jerk 생성 예산4는 과거 곡선 XY 보완용
heuristic이다. mapped/PD/물리 횡방향 제약이 추가된 상태에서도 남아 있어,
실제 STOP 재출발180tick의 고정 앵커에서 LP가 불가능했다. 같은 상태·같은
안전검사에서 일반 생성 예산16은 경로를 만들고 최종검사를 통과했다.
실제 검사기 jerk20·마진·보상·PD·7후보·목표·완료 조건은 바꾸지 않았다.
근거 `curve-budget-180.json`, 실제 상태 fixture와
`tests/five_behavior/test_finite_map_launch.py`(1 PASS).

- implicit next-anchor를 모든 경우에 적용한 `static-next-prototype`: KEEP/FOLLOW
  각195tick/비상0, MERGE71tick/비상0, AVOID194tick/비상1(회귀), STOP180tick/비상1.
  이 결과를 전체 개선으로 채택하지 않았다.
- `roundoff-prototype`: 기존 보수 범위에서 LP가 가능하면 유지하고, 실패할 때만
  기존0.15m 지도끝 생성 여유까지 사용. 다음 상태 LP 허용오차1e-9와 float32
  월드 위치 한ULP 오차여유를 생성에 반영. AVOID170tick/비상0, STOP183tick/비상1.
- `physical-launch-prototype`: 위와 동일하며 물리 횡방향 제약을 유지한 상태에서
  기존near-end jerk4 heuristic만 일반 생성 예산으로 복구. 초기Actor10000/seed0
  확률 TRAIN AVOID170tick NEW167/REUSED3, STOP182tick NEW177/REUSED5;
  둘 다 ROUTE_GOAL, 충돌/비상/BRAKE0. STOP 완료1/해제1/재출발1.
  새 후보 전체 거절은3/5회 남아 strict training_ready=false이다.
  모델state 전후 SHA 동일, optimizer/replay0. 이 격리실험은 production v4
  검증으로 대신하지 않는다.
- 속도목적 jerk-aware 변경 `braking-objective-prototype`은 STOP183tick/비상1로
  효과가 없어 production에 넣지 않았다. 실패 결과는 보존한다.

실제 실행기 v4의 `production-v4-five-stochastic`, `production-v4-rear-sac`,
`production-v4-rear-rule` 실행 중. 해당 폴더 plan/report에 정확한 설정·manifest·
source/model SHA·분할·조건을 기록하며 새 학습이 아닌 고정정책 진단이다.
전체 `python -m pytest -q tests/five_behavior`:223 PASS, 기존 NumPy 경고11,
62.39초. `git diff --check` PASS.

MERGE SDC 조사 완료: 20초TRAIN의 개발validation 분할7028원본레코드,
210378시점(native prepare1642회) 적격0. 공식validation hash-validation4424원본,
30968+106176시점 적격0. 시점/반복 조사 수를 독립 장면수로 합산하지 않는다.
원본의 다른 차량을 자차로 삼는 `other-ego-*` 진단은 아직 진행 중이며 기존
원본/manifest/분할을 변경하지 않았다. 자차 선택 변형을 학습에 채택한 것이 아니다.

웹 readiness에 v4 진행보고서와 곡선 재출발 격리결과를 연결하고 기존38GIF를
보존했다. 실제 서버 시작/재시작, 학습, commit/push는 수행하지 않았다.

## 22:07 후속 — v4 회귀를 원인 분리한 v5

실제 v4 production5조건: KEEP195 NEW114/REUSED4/HOLD77, FOLLOW195
NEW99/REUSED3/HOLD93, MERGE71 NEW69/REUSED2, AVOID170 NEW167/REUSED3,
STOP182 NEW177/REUSED5. 모두 충돌/비상0이나 개발validation738의 SAC에서는
초기AVOID tick3 비상1, e311은비상0이었다. v4 Rule은두장면비상0. v4를
최종 채택하지 않고 결과를 보존한다.

`v4-initial-probe.json`: 같은738 초기상태에서 v3는91.97047m 정적거리의
암묵속도상한에 추가다음상태 LP를 적용하지 않았고 v4는적용했다. 초기XY차이는
9.1e-13이지만 다음tick의 LP 최적해가 달라져 경로 최대11.466m 차이와
PREDICTED_OFFROAD를 만들었다. 저속지도끝보완을 고속회피에도 적용한 범위오류다.

`physical_room_scoped_next_v2`는 추가 암묵상한 LP·정밀허용오차·float32위치여유를
기존 `near_end_restart`(KEEP,속도1m/s미만,남은목적지0~4m)의 경우에 적용한다.
기존 명시상한 trafficSTOP의 v3 next-anchor는 유지한다. 실제 안전검사는 같으며,
기존 v1 옵션도 남겨실패비교를 보존한다. `scoped-v4-stop`:180tick 목적지,
NEW179/REUSED1, STOP완료·해제·재출발1, 비상0. `scoped-v4-rear`:738/e311
각196/176tick 기록끝, NEW194/REUSED2 및 NEW141/REUSED1/HOLD34, 충돌/비상0.
가중치고정·학습0.

새 production 설정 `sac_fan_stop_corridor_v5.json`,
`sac_five_behavior_reactive_validation_v5.json`은 검증 전용/학습false다.
5행동 확률, 결정적 수집·저장복원, 동일모델 Rule/SAC 두 후방장면,
기존 KEEP/FOLLOW/STOP4조건 회귀를 실제 코드에서 재실행 중이다.
재수정 후 `pytest -q tests/five_behavior tests/visualization/test_reactive_actor_trace.py
 tests/training/test_sac_five_behavior_dashboard.py`:240 PASS, NumPy경고11,72.98초.

MERGE 다른자차 진단:첫100부모완료,후속665부모완료뒤 자체 read-only scan을
SIGINT로중단하고완료범위를보존했다. `other-ego-optimized`에서남은775부모를
같은native최종검사로완료,모두적격0. 최적화는불가능한track유효구간의조기제외와
물리merge검사전필요위상조건으로서적격조건을완화하지않는다. 총1540부모,
다른원본/분할과중복되는부모를독립표본으로더하지않음. 기존proto/manifest수정0.
공식validation중프로젝트hash-train부분10shard는별도후보진단중이다. 기존분할을
바꾸거나학습/평가에채택하지않았으며,적격후보발견시출처·중복·분할규약을별도검토한다.

## 22:16 후속 — 고정 속도 구간 대신 실제 다음상태 실행 가능성으로 보완

v5 실제 확률 MERGE는75tick 목표/NEW70/REUSED2/비상3(69~71tick, 이미KEEP로
전환된 지도끝구간). 같은 결정적 수집은MERGE70tick/비상0이므로 평균만으로
학습가능을 선언하지 않았다. v5 다른조건: KEEP/FOLLOW 각195tick/NEW115/REUSED1/
HOLD79, AVOID172 NEW169/REUSED3, STOP180 NEW179/REUSED1, 모두비상0.
v5 수집 TRAIN5조건/4원본814tick/656전이 저장복원통과, optimizer0.
v5 개발후방738/e311 SAC196/176tick NEW194/REUSED2 및 NEW141/REUSED1/HOLD34,
Rule NEW195/REUSED1 및 NEW141/REUSED1/HOLD34, 모두충돌/비상0.
v5 기존개발 KEEP48/83·FOLLOW83 경로거절0/비상0 목적지;
STOP82는188tick목적지 NEW183/REUSED5/비상0(기존비상2).

`conditional-next-merge` 격리원인검증: 기존정적 종방향 해를 먼저 만들고,
한PD step 뒤 LP가 불가능할때만 결합해를 사용.41회기존유지/4회보완,
71tick목적지NEW69/REUSED2/비상0. 별도738 고정SAC1000은196tick기록끝,
NEW194/REUSED2/비상0;97회기존유지/1회보완/움직이는경계28회기존유지.

`sac_conditional_next.py` 및 `physical_room_conditional_next_v3`(fan설정v6):
정적 암묵상한 LP의 원래해가 다음상태에서도 가능하면 바이트동일하게 반환.
불가능할때만 기존coupled next-anchor를 적용한다. 명시상한trafficSTOP의 기존
v3 해와움직이는장애물경계는유지한다. 재귀확장없음,정적종방향모델에한정,
2D안전보장아님. 검사/보상/PD/7후보/데이터/완료조건 변경없음.
실제고속738과지도끝58740 상태를 이용한회귀포함 관련12pytest통과.
production-v6의확률5행동/수집/Rule-SAC후방/기존4조건회귀진행중이며
기본학습설정은아직비활성이다. v4/v5실패원본보고서를덮어쓰지않는다.

MERGE 별도공식validation의 hash-train10shard진단도2396원본/16772시점/
native78회에서적격0. 기존split_v2변경/신규평가셋채택0이며후속20shard
조사중이다. 결과가없다는것을WOMD전체의불가능성으로확대하지않는다.

## 22:38 후속 — 기존 조건 v6 완료, 새 MERGE에서 추가 원인 발견

코드 feature/yuntae-sac-training / HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447 + 미커밋.
새 학습/optimizer/teacher/commit/push/서버 재시작0. 기존111조건 manifest 유지.

v6 최종 고정주행: 초기Actor10000 seed0 확률 TRAIN5조건/4원본810tick.
KEEP/FOLLOW 각195tick RECORD_END, NEW115/REUSED1/HOLD79, STOP완료·재출발각1.
MERGE71 NEW69/REUSED2, AVOID170 NEW167/REUSED3, STOP179 NEW178/REUSED1:
세 조건 ROUTE_GOAL, 각 초기행동 완료, AVOID/STOP에서 STOP완료·재출발 확인.
모두 충돌/비상0. 기존 안전경로 재사용8회 때문에 엄격한 training_ready는false.
종료까지 실행된 것과 일반화된 주행 정책 확보를 구분한다.

고정nativeSAC1000 및 Rule의 개발후방738/e311 각196/176tick RECORD_END,
SAC NEW194/REUSED2 및NEW141/REUSED1/HOLD34,
Rule NEW193/REUSED3 및NEW141/REUSED1/HOLD34, 모두충돌/비상0.
기존개발회귀 KEEP48/83·FOLLOW83 모두NEW/목적지, STOP82는187tick목적지
NEW185/REUSED2/비상0. 고정주행13회/9원본/1955tick이며 다른정책·분할을합산
성공률로표현하지않는다. 각report의 modelstate SHA 전후동일. 독립test/다seed미실행.
`production-v6-collection`은 별도 결정적 초기Actor TRAIN5조건/810tick/652전이,
HOLD전이2, checkpoint/replay RNG복원true, optimizer0/teacher0.
진단 replay는 학습초기화로사용하지않는다. 이 저장감사는 v6 코드 기준이다.

MERGE 새 후보: 공식validation shard00021/record186, a7ca30004525fc17,
원래SDC/frame10, 원본SHA959439e8b50ebc4876a1d564dbf3b220457456e4155203f8603dd54962fc36fd.
공식validation hash-train 별도조사5255원본/36779시점에서1개.
`new-merge-reset` 실제reset/MERGE수락통과. 기존hash bucket26=train이므로
**새평가셋 채택 아님**. 로컬178개 manifest/split/scenes JSON에서scene ID미발견,
Actor10000/native1000의 원래학습manifest도해시로확인. segment중첩/팀원데이터는
미확인. 기존frozen세트변경0, hash-test정책평가0. 평가전용별도등록은승인대기.

실제후속주행 `new-merge-{rule,sac}`: 둘다tick12 MERGE완료→15 FOLLOW→20
CORRIDOR_VIOLATION, NEW15/비상5. `ContinuedPhysicalReference.continuing`은
KEEP에서만목표차로물리제약을유지하고 FOLLOW에서는버려동일차로에서이탈했다.
FOLLOW까지유지한진단 `new-merge-follow-*`는80tick RECORD_END/도로이탈0,
그러나후속STOP비상7유지. mapped knot옵션추가비교도같아불필요한변경은채택하지않음.

v7 `post_lateral_follow=retain_physical_route_v1`: 같은episode/target-route의
KEEP/FOLLOW에물리표현유지. FOLLOW명령·목표차간보상/제약을KEEP로위장하지않는다.
기존v6설정동작보존. `sac_fan_stop_corridor_v7.json`/
`sac_five_behavior_reactive_validation_v7.json` 검증전용·학습false.

추가연결오류: Waymax IDM은로그경로끝에서valid=false와좌표-1을반환하지만,
PlanningAgentEnvironment/StateDynamics는제어객체의기존valid=true를유지했다.
`ReactiveRearEnvironment`는선택된한뒤차의IDMvalid를step결과에전파하여
기존invalidate_on_end의의미를구현한다. 다른차량/과거상태/기록경로수정0.
`traffic_semantics`에propagate_idm_route_end_v1을추가해이전replay/checkpoint와구분.
실제v7새후보 Rule/SAC에서tick69~80은valid=false,유효한(-1,-1)유령객체0.
기존v6 13주행traffic_trace에서는이유령좌표발생0임을별도확인했다.

`new-merge-v7-{rule,sac}`: 각각NEW72/REUSED1/비상7 및NEW71/REUSED2/비상7,
둘다80tick RECORD_END/합류완료1/도로이탈0. STOP완료는없음.
뒤차11의최종로그좌표[-2797.5751953125,2219.076171875]는tick60자차보다
18.16m뒤. IDM추가lookahead10m범위에자차가없어계속접근하고,예측최소전진6.80m와
STOP허용최대6.41m가충돌한다. 먼저종방향생성불가능→원본SAC/fallback운동위반→비상.
후반곡률거절만수정해서해결될문제가아니다. `new-merge-rear-route-coverage.json`근거.
배경차량지도경로연장·현재차로선행차인식은**설계제안/비교승인대기**,구현·채택아님.
기존로그방식·안전마진·보상을바꾸지않았다.

검증명령: `python -m pytest -q tests/five_behavior tests/visualization/test_reactive_actor_trace.py tests/training/test_sac_five_behavior_dashboard.py`:
249 PASS/기존NumPy경고11/69.82초. `git diff --check`통과.
실제 `python outputs/sac_blocker_fixes_20261128/drive_new_merge_v7.py rule` 및`sac`완료.
`validate_sac_transfer_drive.py --configuration configs/experiments/sac_five_behavior_reactive_validation_v7.json --manifest outputs/sac_blocker_fixes_20261128/reactive-rebound/manifest.json --ticks 200 --context-trace`에
기존각condition/모델을지정한 production-v7 4실행 회귀중.
첫--ticks220요청은CLI범위1..200으로실행전거절,200으로정정; 실패를숨기지않음.

웹v6동일반응형Rule/SAC2GIF추가(기존40보존→42GIF/39세트),최신결과/새후보실패와
근거연결. 새 arm의checkpoint SHA누락으로화면검증이한차례실패해실제reportSHA로
연결보완후재검증중. 노션 최신후속내용은아직동기화전이며최종저장후재확인한다.

## 22:42 후속 실행 상태

production-v7 기존KEEP/FOLLOW/STOP4조건 및 Rule/SAC후방4주행은완료,주행수치가v6와동일. 초기확률5행동묶음은3조건완료뒤AVOID약140tick에서외부SIGTERM15를받아INTERRUPTED(468.57초). 원인/발신프로세스는미확인,사용자학습중단을수행한것아님. 완료3조건과부분trace를보존하고미완료AVOID/STOP만같은원본/seed0/초기Actor/설정으로별도재검증시작. 보고서를COMPLETE로고치거나부분주행을완주로세지않는다.

뒤차인식현재상태재구성진단의첫구현은 update_state_by_log가num_steps만큼시간을전진한다는점을잘못적용해frame+1에서평가했다. 해당첫출력은판단근거로사용하지않고frame일치assert추가후재실행. 원본보고서/실제주행에는변경없음.

현재상태 ego-visible/hidden 재구성대조(재계산·시점assert일치):44tick IDM가속도는−1.71748 vs0, 45tick−1.57432 vs0.14421. 50/55/60/65/68tick은 각각 0.30038/0.19991/0.13105/0.08504/0.06538에서visible/hidden완전동일. 짧은배경기록경로에따른자차인식누락을뒷받침한다. 추가실주행/optimizer0 진단.

## 22:46 최종 인계 — 승인 범위 완료, 추가 교통/분할 변경 대기

v7 완료episode13회/9원본/1955tick,모두충돌/비상0이고각조건수치는v6와동일. 완료3조건이있는중단묶음원본과미완료AVOID/STOP별도완료보고서의관계를 latest-regression-summary.json에report SHA/UID로기록했다. 실제실패7비상인새MERGE2주행은이13회와별도로유지한다. source SHA는 latest-implementation-sha256.json. 현재reactive1000설정은v7을참조하지만 training_permitted=false / BLOCKED_NEW_MERGE_TRAFFIC_ROUTE_COVERAGE.

웹: v7동일환경Rule/SAC2GIF와동일Actor생성기v3→v7 AVOID/STOP2GIF추가. 과거42GIF보존→최종46GIF/43세트. 실제브라우저전체decode/근거HTTP200/JS0/모바일overflow0, web-qa.json PASS. 실행중사용자서버PID352998유지. 새서버/학습/commit/push0. 이번진단·렌더프로세스는모두종료했다.

노션 첫화면/02/03/04의현재상태·구현·검증·다음작업을갱신후각페이지다시읽어반영확인. v7완료13회·652전이감사는v6기준·249pytest·새MERGE STOP비상7·학습보류·과거실패보존·승인대기상태를구분했다. 최신웹최종PASS는이로컬기록과web-qa.json을근거로한다.
- https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32

남은필수결정: (1) a7ca30004525fc17의별도개발평가전용등록(공식validation/기존hash-train불일치,훈련제외,기존분할보존), (2) 뒤차의지도차로경로·현재선행차인식비교허용. 둘다질문도구로요청했고아직답변없음. 반응형학습환경확장자체는이미사용자승인/구현완료이며재승인을요청한것아님. 범위변경의근거/검증계획은 pending-traffic-and-split-proposal.json. 허용후새교통프로토콜분리구현→동일조건Rule/SAC와기존회귀→최신수집·저장복원검증→사용자직접실행학습명령준비로이어간다. 기본채택이나학습완료로표시하지않는다.
