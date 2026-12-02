# STOP 재계획·공통 PD·후방 충돌 원인 분리 — 2026-11-23

## 기준과 권한

branch `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` 위 미커밋.
사용자가 STOP 접근 거절과 재출발 후 후방 충돌의 실제 해결을 요청했다.
2026-11-23 이번 대화에서 **공통 PD 보완 비교 허용 — 결과 보고 채택 결정**을 확정했다.
이는 기본값 채택이나 안전검사·보상·CV 예측 변경 승인이 아니다.
기본 계약 `configs/contracts/planning_v3.json`의 PD gain6은 유지한다.
Rule-Based/SAC 공통 실행부의 별도 환경 설정에서만 gain10 비교를 허용한다.
사용자 직접 본 학습·웹 실행, 커밋/푸시 금지 유지. 짧은 foreground 진단만 수행한다.

원본 Actor10000: `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`,
SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
manifest: `outputs/sac_obstruction_rebound_v3_20261123/manifest.json`,
SHA `0d536ac94b00db7b62ce8a86eb16049f77ccd5e6e0c7e860221d2eeda7d0f2fe`.
고정 Actor의 미채택 규칙 보조 후보 진단이며 새 SAC 학습 성능이 아니다.
로컬 근거 루트 `outputs/sac_stop_control_20261123/`.

## 확인된 원인

- v15 표지판82b9의 초기 속도7.903m/s·남은 후보거리26.484m, TRAIN5874는9.216m/s·42.583m.
  후보가 요청하는 감속−2m/s²와 달리 실제 재계획 PD는 약−0.94m/s²에 머물렀다.
  v15의 첫 LP불능/경로 거절은 각각34/64tick이다. 이미 제동 거리가 부족해진 뒤
  횡후보나 jerk 생성 여유만 조정하는 방식은 근본 해결이 아니었다.
- `replanning_probe.py/json`: 기록 초기 종방향 anchor를 쓴 직선 모델8회 대조.
  매1tick 재계획은82b9의34tick·5874의65tick에 LP불능을 재현했다.
  매2tick도70/98tick에 불능, 매5/10tick은두조건모두속도0.1m/s미만까지진행했다.
  **실제 Waymax 주행·다른차량/도로 검증이 아니며, 재사용 규약 변경 채택도 아니다.**
  재계획과 고정PD의 결합을 분리하는 모델 진단으로만 기록한다.
- `map-audit.json`, `lane-audit.json`:3164는유효차로670→657 뒤320에서양쪽경계동시지원구간이없어
  유한지도가끝난다. 단순연결누락이아니며임의폭이나기록궤적으로교차로를채우지않았다.
- `rear-audit.json`:e186초기뒤차19의현재속도6.733m/s를3초CV로예측하면,
  현재ego기준뒤차중심7.422m, 같은방향종방향비중첩에필요한ego중심은약12.590m다.
  STOP허용상한은약9.738m라서종방향조건이충돌한다. 실제향후로그의뒤차는감속하여3초뒤
  상대중심약0.006m·속도2.412m/s였다. **향후로그는오류진단전용이며정책입력에넣지않았다.**
  이1D수치는OBB yaw·횡회피까지포함한전역불가능증명이아니다.
  3164의166tick은CV후방안전하한약20.561m와지도상한약20.721m사이의매우좁은여유다.
  이는현재경로·PD추종과함께검증해야하며단순히TTC를낮추어해결했다고할수없다.

진단초기`map_audit.py`의project import누락은수정후재실행했다.
`lane_audit.py`의양쪽지원없음에대한NaN출력/경고는진단한계이며정상폭으로해석하지않는다.

## 구현과 실제 실행

1. `sac_pd_reference_v16.py` 및별도trial설정:FOLLOW 목표차간거리3m+1.5초는유지하고
   간격오차응답계수만0.5→1.0으로대조. 기존PD·STOPv15·보상·검사동일.
   TRAIN3164 실제181tick·비상13·후방충돌은동일했다. 재출발49→47tick은빨라졌지만
   충돌은해결되지않아미채택실패이력으로보존한다.
2. 공통`pd_control`/`check_trajectory`에기본6의keyword-onlygain을추가했다.
   기본환경도6이며별도환경의`experimental_pd.status=COMPARISON_ONLY_NOT_ADOPTED`에서만
   opt-in한다. 실제PD·일반가상PD·정지경계가상PD에같은값을전달한다.
3. 후보생성의`pd_reference_speed`역산과`pd_response_matrices`/`pd_bounded_profile`도
   동일gain을사용한다. 기본값6에서기존수식을그대로유지한다.
4. `sac_five_behavior_stop_pd10_trial.json`은v15후보+gain10의별도설정이다.
   v16 FOLLOW응답변경과섞지않으며training_permitted=false유지.
   Rule-Based도이공통환경을사용할수있지만이번에Rule-Based주행비교를실행한것으로보고하지않는다.

검증중: `pd10-train`(5874/3164/13aa), `pd10-validation`(82b9/738b).
CPU·seed0·결정적평균·최대200tick/episode·학습/replay0. 실제결과는각report를따른다.
소스변경중실행한기존학습/평가프로세스는없었고사용자8765서버는계속유지했다.

## 검증과 미완료

새PD역산/affine-실제추종일치·기본값유지/명시opt-in, STOP회귀와통합검사28 PASS.
초기pytest대상`test_control.py`가없어수집실패했고실행0이었다. 실제파일명으로다시검증한다.
공통실행부회귀와실제주행은진행중이며최종결과·웹·노션재조회는완료후아래에갱신한다.

## 최종 후속 기록 — 2026-11-23 14:36 KST

위 ‘검증중’은 작업 도중 상태다. 아래 결과로 갱신한다. **비교 검증은 완료했지만 전체 문제 해결과 본 학습 준비는 미완료다.** 사용자 허용은 PD 및 관측된 뒤차 감속의 비교 실험이며 기본 채택이 아니다. 기본 PD6·등속 예측·보상·7후보·충돌 마진0.3m·도로 마진0.1m·운동 한계는 유지했다.

### 실제 실행 범위

`execution-summary.json` / `executed-commands.txt` 기준 17개 실행 COMPLETE, 24episode / 3176physical tick. 고유6scene·6시작행동조건을 반복한 개발 진단이며 독립 성공률 분모가 아니다. CPU·seed0·결정적 평균·episode 최대200tick, 독립 test 미사용. 전 실행 학습/replay0, learner 시작/종료 SHA 동일. 소스·설정·모델·manifest SHA는 실행별 report에 보존한다. 후속 소스 변경 뒤 과거 실행을 현재 버전 검증으로 혼동하지 않는다.

| 조건과 이번 실행 | 실제 결과 | 해석 |
| --- | --- | --- |
| 개발 validation 표지판82b9 / `reserve-validation` | 194tick ROUTE_GOAL, NEW194, 후보 전체 실패0·비상0, 정지77/해제86/재출발88 | 이 조건에서 통과. 과거 v15는 비상9/195·기록끝이었다. |
| 개발 validation 신호738b / `reserve-validation` | 156tick RECORD_END, NEW155·REUSED1, 전체 실패1·비상0, 정지146/해제155, 재출발 이벤트0 | 과거 v15 비상11보다 감소했으나 재출발 확인 전 기록 종료. 성공으로 세지 않는다. |
| TRAIN 표지판5874 / `gentle-launch-train` | 196tick RECORD_END, NEW177·REUSED12·비상7, 전체 실패19, 정지157/해제166·재출발0 | 과거 v15는 비상7이 있어도156tick ROUTE_GOAL이었다. 종합 회귀가 남아 미채택. |
| TRAIN 정체13aa / `pd10-train` | 135tick RECORD_END, NEW117·HOLD18, 실패/비상0, 정지·해제·재출발1 | 기록 범위 무충돌. route 완주가 아니다. |
| TRAIN 정체3164 / `pd10-train` | 183tick COLLISION, 비상15, 정지·재출발 뒤 실패 | 과거 PD6 v15 181tick COLLISION·비상13에서 해결되지 않았다. |
| 개발 validation 초기정체e186 / `traffic-clearance` | 66tick COLLISION, NEW49·REUSED3·비상14, 전체 실패17, 정지26/해제35·재출발 이벤트0 | 최초 전구간 정지/CV21tick 충돌에서 일부 진행했으나 후방충돌 미해결. 충돌 지연을 성공으로 해석하지 않는다. |

e186 단계별 실패도 보존한다: `rear-cv-control`21tick 전부 비상; 0.5초 추세+STOP 범위 `traffic-stop-band`43tick 충돌; 1초 추세 `rear-window`50tick 충돌·HOLD16; 해제 조건만 보완한 `traffic-release`50tick 충돌; 새 목표 접근 보완 `traffic-relaunch`63tick 충돌; 범위 여유 추가 `traffic-clearance`66tick 충돌. 이는 서로 다른 설정의 반복 진단이며 성능 추세/학습 곡선이 아니다.

### 보완과 확인된 한계

- `prediction.py`, `prediction_trend.py`, `prediction_window.py`: 현재보다 뒤에 있고 방향이 정렬된 차량의 유효한 과거 속도만 사용한다. 각각3/6/11개 관측이다. 1초 모델은 최근 평균 속도가 다시 증가하면 감속 예측을 버린다. 추세에서 표준오차 여유를 빼고 최대3m/s², 예측 속도0 이후 역행하지 않는다. 결측·비정렬·전방 차량은 기존 CV다. **과거 감속의 미래 지속은 보장할 수 없다.** 실제 충돌이 남았으므로 채택하지 않는다.
- `SceneObjects.positions_at`과 환경 `_prediction_objects` hook은 경로/가상PD 검사에만 예측을 전달한다. 실제 주변 차량의 로그 재생은 변경하지 않는다. 정책에 기록 미래를 제공하지 않는다.
- `sac_pd_reference_v17/v18`: 초기 속도만 보고 미래 출발까지 직선화하는 부분을 분리하고, STOP 허용 위치에 도달한 뒤 생성기 자체0.3m 여유를 소진하던 구간에서는0.05m로 줄였다. 실제 정지 목표와1m·0.2m/s·10tick 완료 기준은 동일하다. validation 표지판의 무거절 완료는 이 PD10/v18 조합의 결과다.
- `sac_lateral_profile.py`, v19/v21: 선형화 곡률·곡률변화율 제한으로 느린 곡선 후보를 만들고 전체 비선형 검사로 다시 확인한다. 지도 끝 .5→.3m/s, 생성 jerk4→1 비교도 수행했지만 TRAIN 표지판 재출발을 해결하지 못했다. LP 통과가 실제 경로 안전을 보장하지 않는다.
- v20/v22/v23: 감속이 관측되는 뒤차와 정체 STOP에서만 기존 허용 범위 안의 목표 진행(+0.5/+0.85m)을 비교했다. 신호/표지 STOP은 제외하고 원래 명령 목표·hard 검사 경계는 유지한다. v20의 `v²/(2d)`만 적용하면 저속의 새 STOP 목표를 향해 가속하지 못하는 결함을 v22에서 기존 접근 속도·정지 유지 목적과 함께 처리했다. 최종 v23도 충돌하므로 미채택이다.
- `experimental_stop_release`: 현재 앞 공간 기준을 만족하는 먼 정지 차량이 새 선행차가 된 경우, 속도0이라는 이유만으로 완료된 traffic STOP을 계속 잠그던 조건을 별도 비교했다. 문서의 ‘선행 차량 이동/간격 등 현재 관측으로 해제’와 대조한 수정이며, 기본값은 보존한다. 다른 STOP 원인/신호/대기10tick/앞 공간 기준은 그대로다. 실제 e186은 해제35tick 직후 새 STOP으로 재진입해 여전히 실패했다.
- `finite-pd10-probe.json`: 3164의 일부 최초 실패 직전 상태에서 PD10 결합 LP 후보가 통과해도, 다음 상태에서는 rear collision 또는 map offroad가 남았다. lane320은 양쪽 경계가 동시에 지원되는 구간이 없어 현재 지도 범위를 임의 확장하지 않았다. 제한된 LP·1D 경계/표본 검사를 전역 불가능 증명으로 쓰지 않는다.

### 진단 정확성·실패 이력

스냅샷 검사는 기록 anchor/명령/현재 주변차를 재구성했으며 PD memory 일부를 근사한 경우가 있다. 실제 연속 Waymax rollout과 구분한다. STOP 표지 서비스 상태를 복원하지 않은 초기 스냅샷은 가짜 `reference_stop_boundary`를 보고했다. 서비스 상태 복원 후 `slow-smooth-served-probe.json`으로 구분했다. 일부 복사한 진단 스크립트의 출력 경로가 같아 JSON이 덮어써졌지만 stdout 로그에서 별도 파일로 복구했다. 주행 report/ticks는 덮어쓰지 않았다. 해당 scratch 스크립트 재실행 전 출력 경로를 확인해야 한다.

`failure-bounds.json`: e186의 0.5초 추세는 tick15→16에서 추정 감속1.205→0.567m/s²로 흔들렸고, tick16의 종방향 필요 진행4.777m가 STOP 상한3.370m를 넘었다. 1초 관측은 초기 진행을 늘렸지만 실제 후방충돌은 남았다. `hold-probe.json`: 새 선행차38은 정지 상태지만 앞 간격 약14.913m였고 기존 해제 속도 조건이 HOLD를 유지했다. `traffic-band-probe.json`: +0.85m 후보는 tick21 한 상태를 통과했지만 다른 상태는 여전히 미래충돌로 거절됐다. 이 표본 통과를 장면 해결로 취급하지 않았다.

### 검증·웹·다음 단계

- 공통 PD·예측·환경·five_behavior 통합/바인딩 회귀83 PASS (`pytest-regression.log`). v23 추가 전 검사이며 이후 후보/설정은 실제 주행66tick과 compileall로 확인했다. 앞선 통합29 PASS, 공통57 PASS는 중복되므로 합산하지 않는다. Node20 PASS (`node-tests.log`). `git diff --check`, compileall 통과.
- 웹에는 모든 새 주행 보고서와 개선/실패 비교를 추가한다. 기존 실험·GIF는 보존하고 단일 성공 장면만 전면에 남기지 않는다. 실제 브라우저 확인 결과는 `web-stop-control-qa.json`과 아래 동기화 기록을 따른다. 서버를 새로 시작/재시작하지 않았다.
- **본 학습은 보류.** 다음은 e186 새 STOP의 대상/목표·명령 공급 재진입과 최초 재거절(22tick)을 대조하고, 급제동 전 안전한 접근 및 목표 정지 후 출발이 실제로 이어지는지를 확인한다. 5874는 정지 자세와 지도 끝 곡선에서의 전체 horizon/PD 검사 실패를 분리한다. 3164의 지도 지원 한계는 별도 기록한다.
- 그 뒤 같은 설정으로6조건 모두 회귀 → 전체 개발validation·확률 표본/다른seed → 동일 조건 Rule-based 비교를 통과해야 사용자에게 학습 명령을 안내한다. Rule-based 전체 주행 비교·독립test·PPO통합·새 SAC 학습은 이번 미실행이다. AVOID시간초과·MERGE validation0도 미해결이다.
- 기본 채택·커밋·푸시·사용자 학습/웹 실행은 수행하지 않았다. 결과는 로컬 산출물이며 공개 링크가 아니다.

### 웹 반영 확인

기존 `sac_five_behavior_joint_train_20261122`의 ‘다음 학습 전 짧은 주행 검증’에 이번17개 주행 보고서를 연결했다. 보고서 링크 총74개(주행71+적합성3), 비교 이력24개/37GIF로 과거 내용을 보존했다. 이번 GIF5개는 validation 표지판 성공, 신호 부분 개선, TRAIN 표지판 회귀, 정체 v22/v23 후방충돌 비교다. 모두 고정 Actor의 환경/규칙 보조 비교로 표시하며 SAC 학습 전후 개선으로 표기하지 않는다.

`web-stop-control-qa.json` / `web-qa-final.log`: 37GIF 실제 로딩, 74보고서 링크, STOP 단계·이전 실패·MERGE 미평가 보존, pageerror0·390px overflow0. validation 표지판 비교88frame PNG를 직접 확인했다. headless 한글 폰트 미설치 한계는 이전과 같고 DOM 내용 검증과 구분한다. 기존8765 서버 PID23564만 유지, 서버 시작/재시작0. 웹 새로고침으로 적용된다.

노션 기존5페이지에 사용자 비교 허용·미채택 구현·조건별 성공/회귀·미해결·재현/다음 작업을 갱신했다. 저장 후 재조회하여 최신 기록과 이전 실패 보존을 확인했다. 최종 홈/04의 웹 수치 재조회 결과는 `notion-verification.json`에 기록한다. 공개 산출물 업로드나 커밋/푸시는 하지 않았다.
