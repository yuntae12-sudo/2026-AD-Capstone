# 지도 기반 뒤차와 추가 MERGE 평가 — 2026-11-30

코드: feature/yuntae-sac-training, HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447 + 미커밋.
사용자 승인: 지도 차로 기반 뒤차 경로·현재 선행차 인식의 별도 비교 및 새 MERGE 평가 전용 등록.
이전 승인 대기 상태를 해소한다. 기본 환경 채택·자동 학습·commit/push 승인이 아니다.
기존 관련7파일 SHA가 11/28 인계와 같음을 확인했다. 사용자 서버 PID352998는 그대로 유지한다.

## 원인과 구현

기존 a7ca 장면에서 뒤차 로그경로 끝은 자차보다18m뒤, 추가 IDM시야는10m였다.
현재 상태 ego-visible/hidden 가속도가50tick부터 같아 인식 소실을 확인한 과거 근거는
outputs/sac_blocker_fixes_20261128/new-merge-rear-perception-audit.json이다.

`src/environment/five_behavior/mapped_rear.py`: 선택된 뒤차의 기록 경로를 보존하고
마지막 접선에서 기존 명령의 연결된 지도 중심선으로 Hermite 연결한다. 확장 차체를
도로 margin0.1m로 검사하고 알려지지 않은 지도로 연장하지 않는다. 현재 차량의 차체
점유를 지도 진행방향으로 투영해 선행차 간격·속도로 IDM을 계산한다. 자차에는 미래
교통 관측을 주지 않는다. 원래 종방향 가속/jerk 한계 유지, 다른 차량은 로그재생이다.
실제 후방차의 도로·접촉·가속·jerk·유효성은 별도 평가하며 IDM만으로 안전을 보장하지 않는다.

`src/training/sac/supplemental_evaluation.py`와 등록부
`configs/datasets/sac_supplemental_evaluation_v1.json`: 새 MERGE를 평가 전용으로
검사하며 원래 train hash/bucket·공식validation 출처를 보존한다. 등록 원본/group을
학습에 넣거나 다른 source/hash/frame/행동으로 바꾸면 거절한다. 기존 데이터 파일은 수정하지 않는다.

## 진행 기록

- 첫 고정SAC1000 진단: outputs/sac_mapped_rear_20261130/new-merge-sac,
  80tick RECORD_END, NEW80/비상0, 충돌/도로이탈0, MERGE완료1. 기존 v7은 비상7.
  STOP30tick부터 접근했지만80tick 기록끝까지 완료0: 성공/완전한정지 입증으로 세지 않는다.
  뒤차44tick 활성화, 기록끝까지 유효·접촉0·Waymax offroad0, 관측 감속 약−1.74~−0.91m/s².
  가중치 고정, optimizer0, 독립test아님. 이 최초 진단은 후속 정식 manifest 평가와 구분한다.
- 첫 관련31pytest 통과. 전체 회귀 테스트와 실제49시작점 reset 등록 진행 중.
- 비교 설정: configs/experiments/sac_five_behavior_mapped_rear_{environment,validation}_v1.json.
  training_permitted=false. 초기 정책·Rule/SAC·기존조건 주행과 저장 감사는 다음 단계다.

노션: 승인과 결과 갱신 예정. 새 결과는 로컬 outputs/sac_mapped_rear_20261130/에 보존한다.

## 후속 확인

- 등록 완료: 기존111조건 변경0 + 평가전용MERGE1 = 112조건/49시작. 전체49시작 실제reset.
  새 manifest SHA `1b892993cc530b0d0259189f9f7df28bf02a5a2bb3b0c038a4e10bca97869db1`.
  경로 `outputs/sac_mapped_rear_20261130/registered/manifest.json`.
- 첫 전체 주행 시 기존 로그가 지도 끝보다 긴13aa에서 불필요한 연장을 요구해 실패.
  `initial-log-covers-map-audit.json`: 원래 기록 경로120.463m, 지도끝보다4.754m 더 감.
  유효한 원래 경로를 유지하고 연장 불가 사유를 보고하도록 수정. 최초 실패 보고서 보존.
- 최종 관련263pytest PASS(기존경고11,71.89초), 웹 Node7 PASS.
  PATH에 node가 없어 최초 명령실패 후 `/tmp/sac-video-audit-tools/playwright/driver/node` 사용.
- 새 MERGE final-merge-{rule,sac}: 각각80tick/NEW80, MERGE완료1, STOP완료0,
  비상/충돌/도로이탈0, 뒤차44~80tick 유효·접촉/Waymax offroad0.
  `gif-rule-sac-merge/MERGE.gif` 추가. 웹47GIF/44세트 전체decode/근거HTTP200/JS0/모바일overflow0.
- `perception-audit.json`: 현재/직전 관측 재구성, 자차 visible/hidden 대조.
  tick60 뒤차 가속도 −0.9233/+0.2591m/s², tick79 −1.1210/+0.9013m/s².
  실제 다음 속도와 재구성의 오차 최대4.4e-7m/s, 지속적인 자차 인식 확인.
  진단 스크립트의 첫 route조회/상태시점 assert 실패를 수정한 뒤 계산했고 잘못된 수치는 사용하지 않았다.
- 뒤차 제어 첫tick jerk:13aa에서 약−52.75m/s³, 기존v7에도 동일한 초기 인계 한계.
  이후 jerk와 차체/유효성은 별도집계. 현재 결과를 전체 교통 물리검증 완료로 해석하지 않는다.
- 노션02 구현 페이지 저장 후 재조회 확인. 03/04/첫화면은 최종결과에 맞춰 갱신할 예정.

- 초기 인계 제약 감사 `initial-handoff-audit.json`: 직전 관측 가속도5.275316m/s²,
  dt0.1·jerk20이면 다음 가속도>=3.275316이 필요하지만 hard상한2와 충돌한다.
  기존 clip 처리 때문에 첫 jerk가−52.75이며 새로운 지도 경로가 원인이 아니다.
  임계값 완화/과거 상태 수정/조용한 장면 제외 없이 미해결로 남긴다.
  학습용 교통의 초기 적격성·인계 규약 검토가 필요하며, 이번 승인은 비교 범위다.

## 최종 고정 가중치 주행 결과

`summary.json`: 15주행/10원본/2115tick, 자차충돌/도로이탈/비상0. 기존13조건은v7과같음.
초기Actor 확률 TRAIN5조건810tick, nativeSAC1000 기존개발6조건, Rule후방2조건,
추가MERGE Rule/SAC2조건. 서로다른 모델/분할의 합산 성공률은 계산하지 않는다.
초기Actor SHA95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993,
native1000 SHA68ca8e29cbc9b363126434eabbdb1c996c9b6dc82badc167ed4e8091c078e368.
후방차 소실/접촉/Waymax도로이탈0, 다른로그차량 위치오차0. 단 초기 인계 jerk 한계는 위에 보존.

- retry-initial-long COMPLETE: KEEP195/FOLLOW195/MERGE71.
- final-initial-turn COMPLETE: AVOID170/STOP179.
- retry-rear-rule, final-rear-sac COMPLETE: 738196/e311176.
- retry-regression INTERRUPTED(signal15): 완료 KEEP48/KEEP83/FOLLOW83만 집계.
  부분 STOP160은 분모에서 제외, final-regression-stop COMPLETE187로 보완.
- final-merge-rule/final-merge-sac COMPLETE: 각80.
- 초기 두 retry가14초 전후 SIGTERM15로 중단되고 회귀묶음이301.94초에 중단됐다.
  발신 원인은 확인하지 못했으며 임의로 성공/실패 원인으로 재분류하지 않는다.
  first initial-turn은 우리 obsolete 진단에 보낸SIGTERM으로중단; 구분해서보존한다.
- report와 plan/context/traffic/ticks/decisions 원본 보존. 이번 실행 optimizer0,
  BC/teacher경험0. 확률검증seed0, 전체validation/다seed/독립test미실행.

재현 명령의 공통 형식(진단만, 학습 아님):
```bash
conda activate its-merge
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_mapped_rear_validation_v1.json \
  --manifest outputs/sac_mapped_rear_20261130/registered/manifest.json \
  --checkpoint outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000 \
  --split validation --ticks 200 --context-trace \
  --conditions a7ca30004525fc17:10:MERGE \
  --output outputs/sac_mapped_rear_manual_check
```
출력은 새폴더를사용. Rule은 `--policy-kind rule-reference`를추가하고다른출력폴더사용.
기존 로그환경과 mapped환경 평가를 섞지 않는다. 현재 학습설정은 계속비활성.

## 14:43 KST 최종 저장 감사·웹·다음 단계

새 환경 collection COMPLETE: TRAIN5조건/4원본/810tick·652전이·HOLD전이2,
KEEP144/FOLLOW85/MERGE42/AVOID41/STOP340. checkpoint/replay RNG저장복원통과,
모델state전후SHA동일, teacher0/optimizer0. 552.42초. 과거v6감사를재사용한것이아님.
진단 replay는 학습 초기화에 쓰지 않는다. 새학습 자동시작 없음.

웹 새MERGE1+후방2의Rule/SAC GIF3개 추가, 기존46보존으로49GIF/46세트.
최종전체decode/HTTP200/JS0/mobileoverflow0, 실제 체크포인트식별 표시 확인.
현재소스SHA는실행당시versions와전부동일, git diff --check통과.
기존서버PID352998 유지, restart/commit/push0.

남은 작업: 초기뒤차 가속/jerk 인계 적격성을명시하고 불가능초기상태의처리비교안을검토한다.
지도뒤차는 비교전용허용으로기본/학습채택을임의확정하지않는다.
판단후환경·replay·manifest버전을고정해1,000update수동명령을준비한다.
새MERGE8초기록의STOP미완료는censoring으로유지. 전체validation/다seed/독립test미실행.
현재 training_permitted=false·training_ready=false.

노션 최종 동기화: 첫화면·01결정·02구현·03결과·04다음작업 모두수정후재조회완료.
- home: https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4 (저장·재조회 확인)
- decision: https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525 (저장·재조회 확인)
- implementation: https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802 (저장·재조회 확인)
- results: https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1 (저장·재조회 확인)
- next: https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32 (저장·재조회 확인)
기존 상세11/28기록보존, 첫화면은현재요약갱신후과거연구기록·상세링크보존확인. 첫화면에11/28날짜를요구한검증assert는부적절해실패했으며실제보존대상으로정정해재확인했다.
로컬 `notion-verification.json` 및 최종 `web-qa.json`에확인근거보존. 수행한진단은모두종료, 기존사용자서버만유지.
