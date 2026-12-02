# SAC 실행 보완 — 2026-11-24

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. Conda 실행 경로는 `conda activate its-merge` 후의 `${CONDA_PREFIX}/bin/python`으로 표기한다.

상태: **이번 비교·실행 연결 검증 종료 / 안정 주행 미달 / 새 학습 미실행**. 최종 갱신 2026-11-24 18:20 KST.
아래17:46 중간 기록은 뒤의 최종 결과로 갱신한다.
브랜치 `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + **미커밋**.
기존 변경·실패·GIF 보존. 이번 optimizer 학습·서버 시작/재시작·커밋·푸시 0.

## 범위와 실행 기준

사용자 요청: 후방충돌 2건 원인 분리, AVOID/STOP 보완, KEEP/FOLLOW 회귀검증,
MERGE 평가 장면 확보, 확률 경로 점검, 다음 1000update 수동 명령 준비.
산출물은 모두 로컬 `outputs/sac_execution_fix_20261124/`.
실험은 seed0 개발 validation이며 독립 test 미사용. 동일 장면/프레임 반복을 독립 장면으로 세지 않는다.

고정 평가 모델: `outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000`.
`learner.msgpack` SHA256 `68ca8e29cbc9b363126434eabbdb1c996c9b6dc82badc167ed4e8091c078e368`.
초기 Actor10000을 새로 평가한 것과 구분한다. 모든 short-drive의 `updates=0`은 **이번 실행의 optimizer 업데이트 수**;
`model_updates=1000`, `inference_checkpoint`에 실제 고정 모델·원본/새 실행 버전을 기록했다.
가중치 평가 전후 SHA 일치 확인. 새 코드에서 과거 replay를 resume하지 않았다.

환경: `configs/experiments/sac_five_behavior_interpolation_trial.json` (기존 PD10/관측 뒤차 감속/5점 보간 비교).
도로0.1m·충돌0.3m·운동 한계·보상·7후보 유지. 기본 채택이 아닌 명시적 비교 옵션이다.
Python: `"${CONDA_PREFIX}/bin/python"`.

## 확인한 원인

1. KEEP/FOLLOW 속도: 기본 reference가 도로 속도한계를 채운 상태에서 SAC residual을 더해 초과.
   `src/planning/sac_residual_speed.py`와 selector 옵션으로 실행기 연결.
   residual 속도의 601시점 표본 최댓값만큼 reference 속도 여유를 확보하고 전체 checker로 재검사한다.
   표본 상계는 연속 시간 안전 증명이 아니다. 기본 옵션은 변경하지 않았다.
2. AVOID: 회전한 ego 좌표에서 임의의 lateral knot ±4m가 유효한 도로 내 경로를 배제.
   738 tick9의 해는 −5.16m까지 필요했고, box 제거 후 동일 전체 검사 통과.
   e311 tick10은 box 제거만으로 중심 경로까지 통과하지는 않았으나 7후보 전체 rollout에서 조기 이탈은 제거.
   `pd_map_bounded_avoid_v1`은 실제 지도/물리/PD 제약을 유지하며 이 box만 제거한다.
   **완주 검증에서는 이후 후방 충돌로 바뀌었으므로 해결/채택 판정하지 않았다.**
3. 후방충돌 11e6: command desired10에 맞춰 현재 구간 감속을 반복하며 미래 가속을 뒤로 미루는 패턴.
   현재 차선의 앞/뒤 진행 경계와 현재 가속 목표를 반영한 별도 비교도 충돌을 35→47tick으로 지연했을 뿐.
   뒤차488은 실제 가속한다. 기존 3초 예측 위치가 기록보다 약2.2~2.6m 뒤인 구간 확인.
4. 후방충돌 2424: 유한 지도 끝에 접근하며 감속, 이후 횡단 객체3038에 대한 STOP 생성.
   해당 상태에서 rear 전진 하한 약12.18m와 STOP 상한 약5.18m가 충돌.
   이는 현재 예측/명령의 종방향 충돌이지, 모든 2D 경로가 불가능하다는 증명이 아니다.
   횡단 객체 무시 또는 충돌 기준 완화는 하지 않았다.
5. STOP42bc: 멈춘 선행차49가 신호 정지 목표를 가로막는다. 안전한 대기와 목표 도달 실패를 구분한다.
   STOP 미완료를 성공으로 재분류하지 않는다.
6. STOP82b 확률 경로: tick36 곡률 변화율 0.522783 > 0.5 (미래2.987초).
   같은 상태/앵커에서 residual 없는 reference는 전체 검사 통과.
   안전한 reference에 residual을 사후 합성하는 문제를 분리한 증거이며, 모든 STOP 실패 원인이라는 뜻은 아니다.

근거: `probe.json`, `lateral-probe.json`, `prediction-audit.json`, `stop-residual-probe.json`, 각 `context.jsonl`/`decisions.jsonl`.
`probe.json`의 `logged3=null`은 시뮬레이션 궤적에 미실행 미래가 없기 때문이며,
`prediction-audit.json`은 원본 protobuf의 동일 frame을 별도로 사용한 사후 진단이다.
미래 원본은 정책/예측 입력에 넣지 않았다.

## MERGE와 데이터

`src/environment/five_behavior/routes.py` / `environment.py`:
인접 차선의 임시 목적지부터 검사하던 순서를 실제 계승할 mission goal 검사로 수정.
cc7 target197: 임시 s65.2695는 footprint 실패, 실제 s65.0311은 통과.
그 후에도 차간거리 조건 때문에 MERGE 불가. 기준을 완화하지 않았다.
원본 후보16프레임 재확인 및 저장된 validation 원본3개/74시작 추가 스캔 모두 MERGE0.
**평가 장면 확보 미완료**이며 전체 WOMD에 MERGE가 없다는 결론은 아니다.
`merge-verified/report.json`, `merge-gap-probe.json`, `merge-cached-scan/report.json`.

기존 manifest는 보존하고 `rebound/manifest.json`을 새로 생성했다.
45개 원본의 48개 장면·시작 조합 reset,112행 유지, binding 변경0, 제외0. reset 검증은 주행 성능 검증이 아니다.
원본은 `outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json`.

## 완료한 주행 결과

| 비교 | 조건 수 | 결과 |
|---|---:|---|
| 속도 여유 + 확률 경로 | 3 | 2d KEEP/FOLLOW 각각83tick goal·전체거절0. 82STOP192tick goal·거절13·비상2 |
| 지도 기준 AVOID | 3 | 738 충돌104tick/거절30, e311 충돌78/22, 67 TASK_LOST120/13 |
| 현재 구간 rear 가속 목적 | 2 | 11e6 충돌47/거절11, 2424 충돌64/거절19. 미채택 |
| AVOID 원래 box 재실행 | 2 | 기존과 같은 CORRIDOR_VIOLATION17/18tick, 각각거절8 |
| KEEP/FOLLOW/STOP 평균 경로 회귀 | 7 | 완료. 2d KEEP/FOLLOW 회복 유지, 나머지5조건의 종료·거절 수치 기존과 동일 |

## 사용자 확정과 추가 비교

2026-11-24 사용자: **“가속 반영 예측도 별도 비교 허용 — 결과 보고 채택 결정”**.
새 `prediction_acceleration.py`: 과거1초(11관측), 종방향 선형 추세가2표준오차보다 크고 최근 평균도 증가할 때,
slope+2SE를 최대3m/s²로 제한해 예측. 같은 방향의 움직이는 뒤차에만 적용.
기존 감속 예측은 유지. 이 통계 여유는 미래 가속의 보장/물리 한계가 아니다.
`acceleration-forecast-audit.json`에서 일부 오차는 줄고 일부는 늘었다. 실제 주행 효과는 미검증.
현재 회귀검증 종료 후 연결할 예정이며 기본 설정 채택 아님.

STOP 보완 설계: 검사 통과 reference와 기존 residual 방향 사이에서 운동 한계를 통과하는 크기를 찾는
`StopResidualKinematics` 별도 옵션. 새 actor 표본/최종 7후보 수 증가 없음.
이는 규칙 보조 action adapter이며 SAC의 학습된 성능 개선으로 보고하지 않는다.
합성 경로의 물리 한계를 검사한 뒤 전체 도로·충돌·PD 검사를 그대로 적용한다.
현재 구현·합성 회귀1건 통과, 실제 주행 연결/평가는 미실행.

## 검증과 웹

- 단위/기록 회귀: `final-tests.log` 45pass, 기존 np.cross 경고5. 추가 가속 추정1pass·STOP projection1pass.
- 초기 test 명령의 존재하지 않는 `test_environment.py` 때문에 0실행 후 실제 `test_logic.py`로 수정,10pass.
- 웹 Node5pass. 가중치 출처가 초기 Actor인지 native checkpoint인지 검사하도록 보완.
- AVOID paired GIF2개, 현재 checkpoint 보고서 및 진행 중 회귀검증을 pilot 웹 `#joint-readiness`에 연결.
- 실제 브라우저 GIF2개/보고서 링크/체크포인트 표시 확인, JS오류0,390px 가로넘침0.
  `web-qa.json`, `web-readiness.png`. 초기 브라우저 환경변수 누락 실패2건은 로그 보존, 정상환경으로 재검증 PASS.
- 기존 policy comparison GIF26개는 그대로 보존.
- 서버 재시작 없음. 브라우저 새로고침으로 정적 JS와 새 JSON을 읽는다.

## 재현 및 다음 단계

실제 실행 예:

```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_residual_speed_trial.json \
  --manifest outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json \
  --checkpoint outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000 \
  --split validation --stochastic --ticks 200 \
  --conditions 2d4149e85c157525:102:KEEP 2d4149e85c157525:102:FOLLOW 82b9452d05eb833a:2:STOP \
  --output outputs/sac_execution_fix_20261124/speed-stochastic
```

출력은 이미 존재하므로 재실행 시 새 경로를 사용한다. 소스가 계속 수정 중이므로 과거 실행은 각 report의 해시가 기준이다.
`train_sac_five_behavior.py check`도 실행해 구성/manifest 확인 완료 (`preflight/report.json`); 학습/주행 성능 통과를 뜻하지 않는다.
다음1000회 학습 설정은 아직 진단 단계 `training_permitted=false`. 회귀/가속/STOP 보완 결과 후 실행 여부를 정리한다.
학습은 사용자가 직접 실행하며, 변경 환경에서 과거 checkpoint/replay의 strict resume를 우회하지 않는다.

노션: 01 사용자 비교 허용 기록은 저장·재읽기 확인. 최종02/03/04/첫화면 갱신 및 재읽기 결과는 완료 보고와 함께 기록한다.

## 최종 후속 결과 — 18:16 KST

**완료된 short-drive32회 / 고유 개발 장면10개 /3293tick**. 각 비교는 다른 설정/표본 조건이므로
하나의 성공률로 합치지 않는다. 실패한 `rear-cruise` 실행은 통계에서 제외하고 보존했다.
위 중간 표의 주행 효과 미검증은 당시 상태이며 이후 결과는 아래와 같다.

| 추가 비교 | 11e6 KEEP | 2424 KEEP | 판단 |
|---|---|---|---|
| 가속 예측만 | 충돌33tick/거절20 | 충돌63/20 | 예측 보완만으로 개선 안 됨, 미채택 |
| 가속 예측+진행 목표 | 충돌47/14 | 충돌63/20 | 미채택 |
| 현재 속도 유지 목적 | 충돌56/20 | 충돌66/21 | 미채택 |
| 현재 속도 유지+끝점 투영 수정 | 충돌57/20 | 충돌66/21 | 좌표 오류 수정은 유효하나 충돌 미해결 |

- 가속 예측을 보수적으로 크게 잡는 것이 곧 주행 개선은 아니다. 일부 사후 예측 오차도 커졌다.
- 끝점 투영 오류: 앞차가 지도 밖으로 전진해도 생성기 좌표가 끝점에 고정되어 가짜 정지 장애물이 됨.
  `src/planning/traffic_projection.py`를 progress envelope에 연결했다. 실제 세계 예측 위치·자차 도로 범위·마진은 유지.
- 수정 후11e6 tick37에서 rear 최소35.1569m > 지도 잔여 상한34.3965m.
  2424 tick45에서는 rear 최소11.1531m > 전방 제약 상한6.2080m.
  이는 그 상태의 현재 예측·종방향 제약 충돌이다. 전체2D 불가능 증명이나 시작부터 불가라는 단정은 하지 않는다.
  근거 `remaining-conflicts.json`.
- AVOID738/e311은 여전히 충돌104/78tick, 거절30/22.
  **67은 거절13→0, 비상3→0, 120tick 모두NEW 경로로 진행했으나 TASK_LOST**.
  사후 optimistic bound(즉시15m/s 가능 가정, 유한 target route)는 대상이 유효한121프레임 중 추월 가능0.
  `avoid-completion-audit.json`은 미래 로그를 이용한 진단일 뿐 정책/마스크 입력이나 전체2D 안전 증명이 아니다.
  기존 실패를 삭제하거나 성공으로 바꾸지 않았다.
- STOP82b 확률 projection: 전체거절13→10, goal192→191tick. 실제 STOP구간 거절5→4, 비상0→0;
  나머지 거절/비상은 재출발 후KEEP에서 발생(KEEP거절8→6, 비상2유지).
  정지69tick/해제78/재출발81 확인. residual은74개 검사 중1회만0.69921875배,0배 대체0.
  단일seed 단일장면 결과이며 학습 성과나 일반화 통과가 아니다.
- STOP 평균3조건 추가 회귀: 42bc136tick/거절2,82b191/10,30f176/2로 기존과 동일.
- 수집 통합: `collection/report.json` COMPLETE,5TRAIN조건/4원본/923tick·923transition,
  checkpoint/RNG roundtrip PASS, 가중치 동일, optimizer0/teacher0. replay KEEP267/FOLLOW5/MERGE42/AVOID71/STOP538.
  이전 통합 점검과 각 episode 종료·거절 수치는 동일하다(KEEP/FOLLOW190회 거절 포함).
  **저장 검사 통과이며 주행 성능 통과가 아니다.** 이 replay는 새 학습 초기 채움에 사용하지 않는다.
  이 수집 검사는 끝점 투영 수정 직전의 코드로 실행되었다. 이후 수정은7개 투영/진행 테스트와5개 주행 재검증으로 확인했다.

### 마지막 검증

- `release-tests.log`: 제어·예측·속도/운동학 residual·route·runner·trace·진행거리 **103pass**, 기존 np.cross 경고6.
- Node 웹 **11pass** (`web-final-tests.log`).
- `git diff --check` 대상 파일 PASS.
- 진단 실패도 보존: 초기 probe의 Ego.object_id 참조 오류→실제 object map으로 수정;
  시스템Python의 numpy부재→Conda Python 사용; rear-cruise의 NumPy bool JSON 오류→명시적bool 변환 후 새폴더 재실행;
  사후 AVOID audit NumPy int64 JSON 오류→scalar 변환 후 재실행. 실패한 결과를 성능 완료로 세지 않았다.
- paired GIF는 새5개(AVOID2,STOP1,KEEP2). 기존26개 비교 영상은 보존한다.
  웹 최종 링크/GIF QA는 `web-qa.json` 기준. 중간 누락 JSON 링크 검사 실패도 보존하고 생성 후 재확인한다.

### 준비한 다음1000회 구성과 현재 제한

`configs/experiments/sac_five_behavior_pilot1000_execution_fix_v1.json`:
기존 환경 비교(PD10/뒤차 감속/5점 보간) + 속도 여유 + 지도 기준 AVOID + STOP residual 물리 투영.
실패한 rear-motion/current-lane 목적함수 실험은 포함하지 않는다.
초기Actor10000부터 fresh critic/replay,seed0,warmup5000,batch256,update1000.
**이전1000회 모델의 이어 학습이 아닌 조건을 바꾼 통제 반복 실험**이다.
입력 확인(`next-preflight/report.json`) PASS이나 `training_permitted=false`이며 아직 실행을 권하지 않는다.
기존 pilot1회 승인 범위를 새 규약 채택/주행 통과로 확대하지 않았다.

재현 가능한 입력 확인 명령(새 출력 이름 사용):

```bash
conda activate its-merge
python scripts/train_sac_five_behavior.py check \
  --configuration configs/experiments/sac_five_behavior_pilot1000_execution_fix_v1.json \
  --manifest outputs/sac_execution_fix_20261124/rebound/manifest.json \
  --platform cpu --output outputs/sac_execution_fix_preflight_repeat
```

검증/채택 판단 후 사용할1000회 **명령 초안**(현재 설정에서는 실행기가 학습을 차단):

```bash
python scripts/train_sac_five_behavior.py train \
  --configuration configs/experiments/sac_five_behavior_pilot1000_execution_fix_v1.json \
  --manifest outputs/sac_execution_fix_20261124/rebound/manifest.json \
  --platform cpu --output outputs/sac_five_behavior_execution_fix_pilot1000
```

### 남은 근본 작업

1. 11e6/2424의 첫 제약 충돌 이전 상태에서, full3초 검사·유한 지도·후방/횡단 대상·목적지 조건의
   동시 실행 가능성을 검증한다. 후보 개선과 장면/명령 자체의 불가능을 구분한다. 안전 마진을 임의로 낮추지 않는다.
2. AVOID67의 움직이는 대상/지도 길이/120tick 추월 완료 조건처럼 현재 목적을 수행하기 어려운 장면을
   별도 적합성 진단으로 분리한다. 기존 frozen validation 실패는 보존하고 새 학습용 장면 선정과 혼동하지 않는다.
   행동 완료/취소 규약을 바꾸려면 변경 내용을 설명하고 사용자에게 확인받는다.
3. MERGE는 원본3개 추가 시작 조사도0. 현재 기준을 통과하는 추가 원본을 확보해야 한다.
4. 위 정리 후 같은 조건의 Rule-based 대조와 실제 사용할 초기 Actor의 확률 경로까지 확인해
   제한 학습 진입을 결정한다. 이번 변경이 안정 정책을 확보했다는 결론은 내리지 않는다.

## 저장·최종 확인

18:20 KST 노션 첫화면/01/02/03/04 저장 후 모두 다시 읽어 반영을 확인했다.
03의 이번 작업 절은1개이며 과거16:17 결과와01의11/23 승인 기록은 보존됐다.

- [첫화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4)
- [01 결정](https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525)
- [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802)
- [03 실험](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1)
- [04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)

최종 브라우저 QA:5GIF/보고서링크/학습된checkpoint표시 PASS,JS오류0,390px넘침0.
정적JS/저장GIF/보고서는 새로고침으로 반영됨을 확인했고 서버는 재시작하지 않았다.
새 trace Python 메타데이터의 실시간 API 반영은 사용자가 필요할 때 서버터미널에서
Ctrl+C 후 `python scripts/serve_sac_dashboard.py`로 재시작해야 한다.
학습 명령은 실행하지 않았다.
