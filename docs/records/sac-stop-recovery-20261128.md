# STOP 참조 생성/제동 실패 후속 보완 — 2026-11-28

코드 기준 feature/yuntae-sac-training / HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447 + 미커밋.
시작 시 이전 STOP binding의 implementation-sha256.json 모든 파일 일치 확인.
노션 첫 화면/03/04를 읽고 이전10회/5원본/1307tick·비상2/9·학습 비활성 상태와 대조.
사용자는 원인 보완 후 실제 학습 준비를 요청. 학습 자체/commit/push/서버 시작·재시작은 하지 않는다.

## 원인과 가설

- 738: 기록 tick136부터 목표속도0이나 첫 참조 속도는 현재속도의 약92%.
  매번 재계획하며 정지를 뒤로 미뤄 목표의 마지막 여유를 소모한다. tick139부터
  참조가 실패하고 재사용/급제동 후 더 불리한 감속 앵커로 들어간다.
- e311: traffic STOP이 수락됐지만 더 먼 signal325가 보인다는 이유로
  StableRearStopReference의 `not e._map_stops()` 분기가 현재 뒤차 제약을 제외한다.
  tick49부터 미래뒤차 접촉을 최종 검사에서 거절, 급제동 뒤56/57에서 참조 생성도 실패한다.
- 저장 상태의 LP 제약군 제거 진단은 `solver-audit.json`. e31156/57의 강한 감속은
  단순 종방향 모델에서 속도보다 가속도 해소에 필요한 최소 속도감소 a²/(2J)가 커진다.
  따라서 이미 급제동한 상태만 고치지 말고 최초 예측 거절 이전을 고쳐야 한다.
  LP 실패를 모든 가능한2D경로의 물리적 불가능성으로 단정하지 않는다.

## 구현/검증 중

`src/planning/sac_stop_feasibility.py`: 선택 옵션 progress/rest를 분리한다.
traffic STOP은 먼 map STOP 유무와 무관하게 현재 route의 시간별 전후방 제약을 사용한다.
기존 traffic 목표 허용범위와 지도 길이를 유지하고 최종 경로 검사를 그대로 수행한다.
목표속도0이면 첫 참조 목표도0으로 하되 LP의 가속·jerk·PD 제약이 실행 가능 값을 정한다.
STOP 외 행동은 그대로 위임한다. accepted target/안전/예측/PD/보상/7후보/종료 기준 변경 없음.
단위/기존후방/목적 검증21 pytest PASS. 설정은 모두 training_permitted=false.

실제 제한 실행: `outputs/sac_stop_recovery_20261128/progress-rest/`.
원래 manifest·고정 SAC1000, CPU seed0, 738:2/e311:22 AVOID 최대200tick, context 저장.
실행 명령은 기존validate_sac_transfer_drive.py에
`--configuration configs/experiments/sac_five_behavior_stop_feasibility_reactive_trial.json`
과 기존 checkpoint/manifest/conditions를 사용한다. 새학습0, 독립test 아님.
첫 후보의 실제 결과/회귀/후속 자기 검토와 노션 확인은 아래에 기록한다.

## 첫 수정 검증 완료

`progress-rest/report.json`: CPU seed0, 고정SAC1000, 개발validation2회/2원본/372tick.
738 RECORD_END196, NEW195/REUSED1/비상0, AVOID1/STOP1;
정지137/해제146/재출발153. e311 RECORD_END176, NEW141/REUSED1/HOLD34/비상0,
AVOID1/STOP1, 정지133/HOLD142. 직전 비상2/9→0/0, 전체후보거절4/11→1/1.
남은1회씩은 기존경로를재사용했다. 기록종료이므로임무성공은아니며,
전체후보거절0을요구하는엄격readiness_pass는여전히false다.
기존로그충돌해결/반응형기본채택/학습성능향상으로기록하지않는다.

반응형e311의tick49: 이전생성기rear_constraint활성false,7후보모두충돌/도로거절.
새실행은map_stop_present=true·rear_count1·3초최소진전11.87884m를반영하고
첫참조목표4.985→5.02056m/s로정해경로수락. 이전과이전tick부터상태가달라진
실제rollout비교이며정확히같은상태에대한counterfactual이라고표현하지않는다.

관련회귀4조건과기존5행동TRAIN수집/저장감사(optimizer0)를추가실행중이다.

## 자기 검토: v1의 map STOP 악화 확인 후 v2로 범위 수정

v1 회귀: KEEP48/KEEP83/FOLLOW83은목표도달·거절0 유지.
82STOP은192tick목적지·거절11/비상3으로직전191tick·거절10/비상2보다악화.
새비상70tick은sign149 STOP에서발생;기존말미187/188비상도남음.
따라서v1을학습구성으로채택하지않았다. 남은v1 Rule/수집진단만SIGINT로중단,
모든로그/부분전이는보존했다(`v1-interruption-reason.json`). 사용자학습/서버중단아님.
13aa KEEP수집은기존과같은NEW5/비상190,이번신규악화가아니다.

v2 `traffic_progress_rest_v2`: 원인이확인된traffic 단독STOP에만보완을적용한다.
signal/sign/복합원인STOP은기존reference를그대로호출해목적과경로생성을유지한다.
v1옵션/설정/실패결과도보존,코드스냅샷`v1-code/`.
추가map/복합원인불변검사를포함관련24pytest PASS.
v2 반응형SAC/Rule각2조건,log회귀4조건실행중.
설정`configs/experiments/sac_fan_traffic_stop_feasibility_v2.json`,
`configs/experiments/sac_five_behavior_traffic_stop_{log,reactive}_v2.json`.

## v2 고정 정책 결과

반응형 SAC/Rule각2회:738/e311 모두196/176tick RECORD_END,
전체후보거절1/1·비상0/0·AVOID1/STOP1. 각1회는REUSED로통과했다.
SAC738 정지137/해제146/재출발153; e311 정지133/HOLD142(34HOLDtick).
Rule도같은시점. 비교코드/설정/seed/manifest식별자동일, 모델state전후동일.
뒤차 비자차접촉0·다른로그차변경0;738corridor4tick실패는유지.

v2 회귀4조건은이전지표로복구: KEEP48/83,FOLLOW83목적지·거절/비상0,
STOP82 191tick목적지·거절10/비상2. 추가sign STOP악화는없앴으나기존2비상틱은미해결.

log SAC대조2회는738 COLLISION92(거절21/비상20),e311 COLLISION74(거절19/비상19).
직전88/70충돌·비상24/20보다일부지표는감소했지만후방충돌해결이아니다.
반응형비교를기록재생학습환경의안정성으로대체하지않는다.

준비할학습은같은Actor10000에서새critic/replay로시작하는1000update제한실험이며,
반응형교통은학습에사용하지않는다. 엄격한무거절주행기준은불합격상태를유지한다.
수집/저장과확률실행검증후수동실험가능여부를별도로판정한다.

## 19:29 KST 최종 검증 및 수동 제한 실험 준비

최종5개 주행 arm 모두 COMPLETE,15회/9원본/2170tick. 독립test 아님.
초기Actor10000의 확률5조건/4원본/855tick: KEEP/FOLLOW13aa 각각195tick 중비상190,
MERGE98/AVOID177/STOP190tick 목적지이나비상3/1/3. strict verdict DO_NOT_START_TRAINING,
training_ready=false를 그대로 보존한다. 이는 무거절/무비상을 요구하는 주행 판정이다.

별도결정론수집5조건/4원본/861전이: integration_passed=true, checkpoint_roundtrip=true,
replay_rng_roundtrip=true. KEEP128/FOLLOW5/MERGE42/AVOID41/STOP645, teacher0, optimizer0,
invalid_ticks0. 실제HOLD전이0이라이번수집으로HOLD집계실행검증을주장하지않는다.
이 진단 경험은 학습 초기화로 사용하지 않는다. 모든최종진단은모델state전후SHA일치.

사용자의원인보완후수동학습준비요청에따라,기술연결검증과주행자격을구분한
1,000update 제한log-replay실험설정만실행가능하게했다.
configs/experiments/sac_five_behavior_stopfix1000_20261128.json:
training_permitted=true; default_adoption/driving_qualified/strict_driving_gate_passed=false.
반응형교통은기본채택하지않는다. 새critic/optimizer/alpha/replay, 같은Actor10000초기화,
warmup5000·행동별최소64후1000update. 이전pilot1000의resume아님.
안전/보상/PD/7후보/종료규약변경없음. 현재알려진실패와MERGE validation0을설정/웹에명시.
학습은미실행,사용자가직접실행. 최종CLIcheck도통과했으나이는입력확인만이다.

실제명령(its-merge Python):
- python scripts/validate_sac_five_behavior_collection.py --configuration configs/experiments/sac_five_behavior_traffic_stop_log_v2.json --manifest outputs/sac_stop_binding_20261128/rebound/manifest.json --conditions 13aa35ab0bfd6381:2:KEEP 13aa35ab0bfd6381:2:FOLLOW 21f584ad2dd5d7b8:56:MERGE c6a3b61571635ed5:2:AVOID 58740fbcb0e50a46:2:STOP --output outputs/sac_stop_recovery_20261128/collection-v2
- python scripts/train_sac_five_behavior.py check --configuration configs/experiments/sac_five_behavior_stopfix1000_20261128.json --manifest outputs/sac_stop_binding_20261128/rebound/manifest.json --platform cpu --output outputs/sac_stop_recovery_20261128/input-check-final
- 관련24 pytest(StopFeasibility/현재차로/뒤차/PD첫참조)+joint_runner18 PASS.
- Node --test tests/web/test_sac_short_drive.cjs tests/web/test_sac_five_behavior_dashboard.cjs tests/web/test_five_behavior_trace.cjs:22 PASS.
- git diff --check PASS.
- 나머지실제주행명령 commands.json, 렌더 render-commands.json. 실행별원본/소스/config/manifest/모델SHA는report.json.

새4GIF+기존28=32GIF/30세트; web-qa.py실제브라우저전GIFdecode/근거HTTP200,
JS오류0·모바일overflow0 PASS, web-readiness.png시각확인. 기존서버PID352998유지.
대시보드readiness.json갱신,보완효과와학습효과구분. 새학습대상폴더는생성하지않음.
최신수동train/evaluate명령은docs/architecture/five-behavior-training.md상단및manual-training-plan.json.
다음은사용자1000회실행후동일조건비교:로그후방충돌·13aa반복제동·STOP비상·정지편중
및행동별성공을확인. 실패미해결인상태로예산자동확대하지않는다.

노션 첫화면/02/03/04에 현재결과와수동명령반영,과거실패/비활성당시기록보존.
실제재읽기확인은notion-verification.json에별도로저장한다. 01의기본설계결정은변경하지않는다.
