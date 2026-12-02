# mapped1000 학습 중단과 부분 결과 분석

기록: 2026-11-30 16:49 KST. 사용자 직접 실행의 결과를 분석한 기록이다.
코드 기준: `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋.
이번에는 실행 코드·보상·검사·교통 가정을 수정하지 않았다. 학습·서버 시작/재시작·commit/push 없음.

## 실행 상태

- 실행: `outputs/sac_five_behavior_mapped1000_20261130` (로컬).
- 설정: `configs/experiments/sac_five_behavior_mapped1000_20261130.json`.
- manifest: `outputs/sac_mapped_rear_20261130/registered/manifest.json`.
- CPU, seed 0, 기존 Actor10000만 이전, critic/optimizer/replay는 새로 초기화. BC/teacher 경험 0.
- 상태 **FAILED**, SAC **505/1000 update**, 남은 495. 수집 **5504전이/5592물리tick/51episode/15고유원본**.
- warmup 5000을 통과한 episode47부터 업데이트가 시작됐다. 51회 전체가 학습 후 고정 모델 주행은 아니다.
- 전체 소요 5480.915초(1시간31분21초): 수집·학습·부분 평가를 포함하며 잔여 학습 시간으로 선형 환산하지 않는다.
- 보고서 수정 시각 16:35:58 KST에 실패 상태 저장. 확인 시 원래 학습 PID는 종료 상태.

## 중단 원인: 실제 재현

중간 개발평가 6번째 조건 `3146fdf68712e359`, frame2, FOLLOW에서 발생했다.
505 checkpoint를 읽어 최대3회 결정만 진단했다(optimizer/replay 삽입0).
처음2tick은 기존 로그와 동일하게 `COMMAND_VIOLATION`/`EMERGENCY`, 속도9.9252385→9.3252384m/s.
3번째 tick 직전 뒤차 actor493을 처음 연결할 때 `MAPPED_REAR_LOG_GEOMETRY_TOO_SHORT`가 발생한다.

`src/environment/five_behavior/mapped_rear.py::continued_path`는 유효한 기록 XY의 연속 중복을
제거한 뒤 2점 미만이면 예외를 발생시킨다. 해당 차량은 **유효81프레임의 XY가 모두 같고 현재속도0**이라
필터 후1점만 남는다. `reactive_rear.maybe_attach`가 이 정지 차량을 선택하고 예외가 평가→학습까지 전파된다.
SAC 수치 발산으로 인한 종료가 아니라 **정지 차량의 경로 초기화 입력을 처리하지 못한 실행 오류**다.
처음2회의 명령 위반/비상제동 원인까지 해결했다는 뜻은 아니다. 런타임 수정은 미실행이다.

## 저장 검증

`checkpoints/episode-000051-update-0000505`와 pointer SHA를 검증했다.

| 파일 | SHA256 |
| --- | --- |
| manifest.json | 14137fa06e93c93a9512c73ce5de9b4f2d92fc4503a282c7479601e084a7b771 |
| learner.msgpack | ea94ad693ec16124298191305556c4003e34ae2e8bf7cb40d58d5341a6eb3c59 |
| replay.npz | efc20759605319af76be8c152f9ab0ae59f69c600cd8f468bf82c2cf1fa9c914 |

learner 역직렬화 후 update505/BC0 및 모든 수치 leaf 유한 확인.
replay metadata의 size5504/cursor5504, 버전 및 RNG 보존 확인. learner 템플릿 복원으로 위 재현 수행.
전체 replay를 로드한 학습 재개는 미실행. checkpoint에 기록된 소스 해시와 현재 소스는 모두 일치했다.
`load_checkpoint`는 소스 버전을 엄격히 대조하므로 버그 수정 후 무조건 기존 resume 명령을 사용하면 안 된다.
재개 호환성 확인/명시적 이관이 먼저이며 저장된 버전을 몰래 고치지 않는다.

## 505 모델의 부분 개발평가

13회 예정 중 **5회 완료/4고유원본/501tick**, 다음 FOLLOW에서2tick 추가 후 오류.

| 초기 행동 | 완료/예정 | 결과 | 비상제동 |
| --- | --- | --- | --- |
| KEEP | 3/3 | ROUTE_GOAL3, 충돌0 | 7/242tick |
| FOLLOW | 2/3 | ROUTE_GOAL1, RECORD_END1, 충돌0 | 1/259tick |
| MERGE | 0/1 | 미평가 | 미평가 |
| AVOID | 0/3 | 미평가 | 미평가 |
| STOP | 0/3 | 미평가 | 미평가 |

FOLLOW의 RECORD_END 장면 `30f29436a0c0a507`에서는 후속 STOP 완료1/재출발0/HOLD15tick.
기록끝을 목적지 성공으로 세지 않으며 STOP 전용 평가 완료로도 세지 않는다.
완료된5회 중 목표4회·충돌0을 전체5행동 성능으로 확대하지 않는다.
새505 모델의 동일조건 학습전/Rule reference 비교, 전체validation, 다른seed, 독립test, 새GIF는 미실행이다.

## 학습 중 수집된 경험의 문제점

**51회 종료**: ROUTE_GOAL28, RECORD_END16, TASK_LOST6, COLLISION1.
이 값은 변경되는 정책·명령 공급기의 수집 결과이며 505 고정정책 평가와 별도다.
제안 거절797/5504(14.48%), 제동·비상717/5592tick(12.82%). 실제 step 후 속도<0.1m/s는920/5592(16.45%).

| 실제 실행 중인 명령 | tick | 속도<0.1m/s | BRAKE+EMERGENCY |
| --- | --- | --- | --- |
| KEEP | 1578 | 54 | 49 |
| FOLLOW | 963 | 55 | 26 |
| MERGE | 924 | 0 | 0 |
| AVOID | 972 | 648 (66.67%) | 636 (65.43%) |
| STOP | 1155 | 163 | 6 |

AVOID 상태에서 TASK_LOST6회(고유2장면): `27c55983f82252bb` 5회, `243a5afb864425fd` 1회.
초기MERGE 22회 목적지 도달은 **같은 train원본1개 반복**이며 일반화 근거가 아니다.

충돌은 `329a5791c3d64a27` frame2, 초기FOLLOW→실제KEEP, tick133(134번째 step), EMERGENCY.
충돌차1595의 상대종방향 위치−5.358m/상대접근속도+12.343m/s로 후방 접촉.
반응형 제어 대상은 **1592**여서 충돌차1595는 여전히 기록재생 차량이다.
한 대만 반응형인 환경 범위가 드러난 것이며, 모든 후방 충돌 해결 또는 IDM 자체 충돌로 단정하지 않는다.

505 update 모두 state_finite=true. critic loss 첫50/마지막50 평균은 Q1 0.06289→0.000198,
Q2 0.06291→0.000290. 수치 학습은 진행됐지만 loss 감소가 실제 주행 향상을 입증하지 않는다.

## 재현 및 웹

```bash
conda activate its-merge
python outputs/sac_mapped1000_review_20261130/analyze.py
python outputs/sac_mapped1000_review_20261130/reproduce_geometry.py
python scripts/train_sac_five_behavior.py status --output outputs/sac_five_behavior_mapped1000_20261130
```

앞의2개는 이번 읽기 전용 감사 및 최대3결정 오류 재현으로 실행했다. 학습 명령이 아니다.
결과는 별도 로컬 `outputs/sac_mapped1000_review_20261130/`의 `summary.json`,
`checkpoint-audit.json`, `collection-analysis.json`, `geometry-reproduction.json`에 저장했다.
원래 실행의 보고서·체크포인트·실패로그는 보존했다.

웹: http://localhost:8765/?run=sac_five_behavior_mapped1000_20261130
기존 API의 FAILED/505/1000/평가5/13/미평가 행동은 원본 보고서와 일치.
새505모델 GIF 생성은 하지 않았으며 기존 영상은 과거 실험이다. 웹·학습 서버를 시작하거나 재시작하지 않았다.

## 다음 작업

1. 정지 뒤차의 초기 경로 처리 보완: 실패 장면을 제외하거나 안전 한계를 완화하지 않고 정지 상태·지도 연결 의미를 명확히 한다.
2. 해당 FOLLOW 짧은 재현과 기존 움직이는 뒤차 회귀를 확인하고, 소스 변경을 기록한 checkpoint/replay 재개 절차를 검증한다.
3. 검증 후 사용자에게 **남은495회** 수동 재개 명령 전달. 기존 train 명령 재실행/새warmup5000은 불필요한 중복을 만들 수 있어 현재 권하지 않는다.
4. 5행동 개발평가·동일환경 Rule reference 비교/GIF. AVOID 반복 제동과 비반응형 차의 후방충돌은 별도 추적.
5. 실제 팀PPO 인코더·행동번호 연결은 병행. 이미 있는 테스트용 공급기 연결과 실제PPO 통합을 구분한다.

웹 실제브라우저에서도 오류 문구·505/1000·미평가 표시와 JS 오류0을 확인했다(`web-qa.json`).
처음 networkidle 대기는 자동갱신으로 timeout, 다음 JS 조건대기는 CSP 제한으로 실패하여
실제 문구 locator 대기로 다시 확인했다. 화면 캡처의 한글은 진단 브라우저 글꼴 부재로 네모가
보여 글꼴 시각품질 검증은 제외했다. DOM의 한글 상태/수치는 확인했다. 영상 재생 검사는 이번 범위가 아니다.

노션의 기존 [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
[03 실험 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1),
[04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)을 갱신 후 재조회했다.
505/1000·남은495·실패 원인 반영을 확인했고, 상세 페이지에 새 절1개씩 및 이전15:00기록을 보존했다.
