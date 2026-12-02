# 저속7후보 검증과 별도 hybrid SAC 파일럿 준비

2026-11-21 KST. 기준 브랜치 `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`. 아래 구현·설정·문서는 **미커밋**.
커밋·푸시0. 기존 변경과 사용자 `AGENTS.md`는 보존했다.

## 같은 상태에서 확인한 거절 원인

기존 v4의 기록된 입력을 실제 Waymax에서 KEEP53tick/FOLLOW71tick 재생해 매 tick
위치·속도·제어 source가 원본과 정확히 같음을 확인했다. 새 정책 호출이나 학습 없이
최초 거절 상태를 고정해 production checker와 같은 객체/지도/anchor로 검사했다.

| GIF 시각 / 제안 기준 | 실제 최초 거절 | 화면에서 놓치기 쉬운 점 |
| --- | --- | --- |
| KEEP5.1초 / pre5.0초 | 미래+3.0초 도로 여유 모서리가 corridor를1.4585mm 벗어남 | 현재 차체 및 미래 실제 차체는 안에 있음. 여유0.1m 포함 모서리1개가 밖 |
| FOLLOW6.9초 / pre6.8초 | 미래+2.77858초 차량614와 충돌 예방 여유가 겹침 | 앞차/바인딩된 FOLLOW target이 아니라 현재7.347m 뒤·오른쪽4.463m의 차량 |

차량614 예측은 현재 속도·heading을 유지하는 모델이다. 첫 예측 접촉은 실제 차체끼리
겹친 것이 아니라0.3m 예방 여유와의 접촉이다. 사후 분석에서 같은 ego 제안과 차량614의
기록된 미래를0.1초 간격31점에서 비교하면 겹침0이었다. 이는 등속 예측의 오경보 가능성을
보는 **사후 진단**이며 연속 안전 보증·전체 장면 안전 판정이 아니다. 미래 로그를 정책/
checker 입력에 넣거나 기준을 바꾸지 않았다. 최종 다른 차량과의 실제 충돌도 그대로 센다.

KEEP의 다른6후보는 ±0.2m부터의 횡폭으로 곡률 변화율 위반이었다. 첫−0.2m 후보의
곡률은0.0488로0.3 한계 안이지만, **곡률 변화율0.6572가0.5 한계를 초과**했다.
XY가 매끈해 보여도 시간에 따른 조향 곡률의 변화는 위반할 수 있다.

기존 경로가 짧아지는 것은 horizon을 임의로 줄인 결과가 아니다. 새 제안은 계속3초30점.
KEEP5.1/5.2초에는2tick 기한 내 과거 계획의 남은29/28점을 사용했고5.3초에는
과거 계획 만료·제동 후보 운동 한계 실패 후 EMERGENCY가 되어 실행 reference가0점이었다.
FOLLOW6.9초에는 새/과거 경로가 모두 충돌 예측, 제동 후보도 운동 한계 실패였다.

## 폭·곡선 검증과 v5 구현

고정 상태에서 quintic/septic × 간격0.2/0.1/0.05/0.02m를 모두 검사했다. 이는 설계용
오프라인 탐색이며 실제 tick에서 후보 수를 늘린 것이 아니다. KEEP는0.2m 간격0/7통과,
0.05m 간격3/7통과. Septic만으로 뚜렷한 우위는 없어 quintic을 유지했다.
FOLLOW는 폭 축소만으로0/7이 유지됐다. 제안에 전진 가속도0.1m/s²를 더한 곡선은
0.05m 간격에서6/7통과했으며 기존 충돌/도로/운동/가상PD 검사를 모두 유지했다.

`src/planning/sac_fan.py::FanGeometry`와
`configs/experiments/sac_fan_adaptive_v5.json`:

- 총7개, 중앙 원래 제안1개+좌우3개씩, 가까운 첫 유효 선택을 유지한다. Q 최적 선택은 아니다.
- 횡폭 배율 `min(1,max(0.1,(speed/4)^2))`. 약2.1m/s에서 첫 횡폭은0.055m,
  4m/s 이상에서는 기존0.2/0.4/0.6m를 유지한다.
- 4m/s 미만의6개 대체 곡선에 전진 가속도 bias0.1m/s²를 더한다. 중앙은 그대로다.
  실제 적용 가속도는 공통PD가 정한다. 4m/s 이상에는 bias0이다.
- KEEP/FOLLOW 최초 상태에서 선택된 새 후보의 곡률 변화율은 각각0.1870/0.1765로,
  같은0.5 한계 안이었다. 실제 검사하지 않은 후보를 통과로 표시하지 않는다.
- 기존 v4의 저속 reference/후방 복구는 유지했다. TTC3초·road0.1m·collision0.3m,
  보상 코드·안전검사·공통PD·actor/critic 가중치·Gaussian은 수정하지 않았다.

이 기하 후보/복구는 **별도 hybrid 환경**이다. 학습된 순수SAC와 동일한 정책으로
분류하거나 주실험으로 자동 채택하지 않는다.

## 실제 고정 가중치 결과

control10,000 SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`,
seed0·같은 manifest. 개발2고유 정지장면×KEEP/FOLLOW4회, 별도test 아님.

| 장면/명령 | v4 종료tick | v5 종료tick | v4→v5 거절/제동/정지tick |
| --- | --- | --- | --- |
| 8dd593… KEEP | 90충돌 | 96충돌 | 25/23/25 → 14/14/14 |
| 8dd593… FOLLOW | 95충돌 | 96충돌 | 17/17/18 → 16/15/15 |
| a62f5a… KEEP | 112충돌 | 115충돌 | 64/59/64 → 58/55/59 |
| a62f5a… FOLLOW | 117충돌 | 123충돌 | 27/20/24 → 14/14/14 |

합계 거절133/414=32.13%→102/430=23.72%, 제동28.74%→22.79%, 정지31.64%→23.72%.
평균 reward−20.57153→−20.47912. **성공0/4·충돌4/4는 그대로이며 안정 정책 미확보다.**
첫 장면 KEEP의5.1초·FOLLOW의6.9초 최초 거절은 새 후보로 복구했다. 이후 둘다7.0초에
다시 충돌 예측으로 제동했다. 고속FOLLOW1회는72tick목표·정지0으로 기존v4의
frame/map/summary가 label 제외 정확히 같다. 새 평가 가중치는 학습하지 않았다.

산출물은 로컬 `outputs/sac_fan_width_20261121/`. `review.json`은 초기상태·geometry·
실제 선택·최초 거절 복구·고속 동일성·핵심소스와 원본가중치 불변·입력SHA를 검산했다.
`rejection-reasons.png`에 미래 차체/여유·614 예측·곡률변화율·짧아지는 reference를 표시했다.
새 `adaptive-fan-keep-v5.gif`, `adaptive-fan-follow-v5.gif`는 v4/v5 고정가중치 비교다.

## 1,000회 파일럿 구성과 연결 검증

`src/planning/sac_fan_selector.py`, `src/training/sac/hybrid_collection.py`,
`scripts/train_sac_hybrid_pilot.py`, `configs/experiments/sac_hybrid_pilot_v1.json`을 추가했다.

```
Gaussian 정책 raw u → 7개 후보/복구 adapter → 제출 경로 → 기존 검사·PD·실제 전이
         └────────────── replay의 행동·Q·entropy는 이 원래 u ──────────────┘
```

선택된 경로의 raw u를 원래Gaussian의 sample로 취급하면 확률/critic/replay가 어긋난다.
새 collector는 실제 결과·보상·다음관측을 그대로 쓰되 replay에는 **정책의 원래 u**를 넣고
선택 경로와 각 u를 별도로 기록한다. 최종 선택 경로의 Gaussian 밀도를 주장하지 않는다.
보상 수식은 유지하지만 `raw_reject` 등의 검사 대상은 adapter 제출 경로인 새 환경이다.
기존 pure-SAC 환경의 경험을 섞으면 안 된다. Actor는 adapter 이후 반환을 개선하도록
학습하므로 unadapted actor의 성능과 adapter 개입률도 별도로 평가해야 한다.

규약상 CoreObservation 모양은 유지했다. 복구 hysteresis 모드는 별도 기록하지만
정책 관측에 추가하지 않았다. 그 내부기억의 부분관측 효과는 한계이며 완전한 Markov
관측을 입증한 것으로 쓰지 않는다. 이 실험을 기존 Rule-based vs pure-SAC 주실험으로
대체하거나 모방학습/BC로 표현하지 않는다.

계획: 기존10,000 actor만 이전, **critic·target·optimizer·alpha는 새로 초기화**.
새 환경의 자기 경험5,000개 후 SAC1,000업데이트, batch256, 새 replay10,000용량.
이전 critic/replay를 재사용하지 않으며 BC0/teacher0. 총 새 유효 전이는6,000개다.
10,000→11,000의 정확한 전체 learner 재개가 아니다. 6개 고정 개발 주행의 before/after,
adapter 유무를 비교하는14개 평가 job을 plan에 만들었으며 자동 실행하지 않는다.
과거Rule 참조도 그대로 보존한다.

실제 GPU 통합검증은 train 새 전이32개와 **수학/연결 테스트용1update**만 실행했다.
`update_checked`의 명시적 통합테스트 진입점을 사용했으며5,000 warmup을 충족한 본학습으로
세지 않는다. 본 run은 기존 `update`를 써5,000미만을 거절한다. 실제 replay32행과 원래
Gaussian u의 정확한 일치·개입2행·BC/teacher0·유한한 SAC 업데이트를 확인했다.
critic/학습/원본 모델을 수정하거나5,000경험을 복제해 채우지 않았다.

**1,000회 본 실험은 아직 시작하지 않았다.** 사용자가 직접 터미널 실행을 원한 선호를
유지했다. 계획은 `pilot-plan.json`, 통합결과는 `pilot-smoke/`와
`pilot-compatibility-review.json`. 원래학습 소스는 그대로이며 새모듈로 전체 runtime
hash는 달라져 과거 replay의 동일runtime 재개로 처리하지 않는다.

명령은 [실험 가이드](../sac-experiments.md)7절. 새 출력 폴더만 허용한다. status는
대기/현재warmup·업데이트와 PID/start_ticks를 확인한다. 종료 시 learner/replay/RNG를
저장하지만 환경이 저장되지 않으므로 중간 episode의 exact resume는 미지원이다.
새 pilot은 기존 대시보드 주실험 카드에 자동 등록되지 않으며 CLI status로 확인한다.

검증: 기하/환경/시각화/dashboard/새collector와 기존수집 **103pytest**, 파일럿계획3pytest,
Node11통과. compile/diff check 통과. 본 파일럿1,000회·독립test·다른seed는 미실행.
첫 GIF 준비에서 paired evidence를 단일episode 입력으로 넣은 KeyError는 개별episode를
추출해 정상 생성했다. 원본·실패 로그와 기존 결과는 덮어쓰지 않았다.

다음 판단은 파일럿1,000회 후 동일 조건의 actor/adapter 비교로 한다. success/collision,
거절/제동/정지/보상과 원래SAC 경로 통과율·adapter 개입률을 함께 본다. 단순 코드실행,
후보 수락 또는loss 감소로 안정 주행이나 기본채택을 결정하지 않는다.

노션 홈·02·03(133절)·04를 갱신하고 모두 다시 읽어 실제 반영과 이전 기록 보존을 확인했다.
링크와 확인 결과는 새 outputs의 notion-verification.json. 실제 browser8개 진단 영상·새2GIF,
분석/선택 PNG·polling재생·모바일 overflow없음·pageerror0을 확인했다. QA 서버8766만
종료했고 사용자8765는 유지했다. 본1,000회 미실행, 커밋·푸시0.
