# 정지 후 뒤쪽 경로와 재출발 진단

**추가 확인(2026-11-21):** 아래20:44의 "뒤쪽 점0"은 저속 복구303tick만의 결과다.
전체 hybrid 주행에는 SAC 복귀 후 감속 중22~26m 뒤로 향하는 후보가 남아 있었다.
마지막의 재확인 기록과 `outputs/sac_reverse_recheck_20261121/review.json`을 함께 본다.

기록: 2026-11-21 20:44 KST. 브랜치 `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`. 아래 코드는 **미커밋**이며 커밋·푸시0.
이전 부채꼴 시각화 변경을 보존했다. 사용자의 루트 `AGENTS.md`는 수정하지 않았다.

## 원인과 적용 범위

실제 정지 장면 `8dd5939855c15b3f`의 최초 제안은 차체 기준 미래3초 끝이
**−0.037328m**였다. decoder의 `v*t + 0.5*a*t²`가 −0.020448m,
학습된 SAC 보정이 −0.016881m를 더했다. 좌표 회전 부호가 뒤집힌 사례가 아니라,
측정 감속도를 3초까지 연장한 결과와 음의 정책 출력이 합쳐진 사례다.
횡방향만 바꾸는7개 후보는 이 종방향 문제를 공통으로 물려받는다.

`src/planning/sac_fan_restart.py`와
`configs/experiments/sac_fan_restart_v3.json`에 **선택 실행하는 hybrid 진단**을 추가했다.
KEEP/FOLLOW가0.1m/s 미만이면 계산식 기반 전진 기준 경로를 사용하고2m/s에서
원래 SAC 평균으로 돌아간다. 실제 속도·가속도·heading anchor는 보존한다.
정지 시 작은 측정 횡방향 drift는 먼저 안정시킨다. FOLLOW는 기존 앞차와 목표 속도·간격
해석을 유지하며, 앞차가 가까이 정지해 있으면 출발을 강요하지 않는다.

전진30점을 구할 때 공통 quintic 보간과 같은 선형식을 구성한다. 각 구간의 Bernstein
계수에 속도·가속도·jerk 경계를 두어 단순 가속도 점프가 보간에서 jerk 위반으로 증폭되는
문제를 피한다. 목표는 첫 reference 속도와 작은 전진량 항이며 Q 최적화가 아니다.
2차원 운동·도로·충돌·가상 PD 검사는 원래 checker가 최종 결정한다. 계산이 불가능하면
정지 후보를 검사하며, 실패 시 원래 fallback을 따른다. 유효 판정을 강제로 만들지 않는다.

이것은 **SAC가 재출발을 학습했다는 결과가 아니다.** 기존 Gaussian density/decoder,
actor·critic 가중치, 보상, TTC3초, road margin0.1m, collision margin0.3m, 공통 PD를
바꾸지 않았다. 순수 SAC 학습 실행이나 기본 배포에는 연결하지 않았다. 새 학습·BC·replay
삽입은0이다. 기존 pure-SAC와 같은 실험군으로 합쳐 비교하면 안 된다.

## 실제 실행 결과

같은 seed0, control10,000 가중치 SHA
`95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`,
같은 개발 validation manifest·초기 상태·지도·주변 로그를 사용했다.
개발2고유 정지 장면×KEEP/FOLLOW4회이며 독립 test가 아니다.

| 장면/명령 | 기존 종료 | 보완 종료 | 거절/전체tick | 최고속도 | 저속 reference 뒤쪽 점 발생tick |
| --- | --- | --- | --- | --- | --- |
| 8dd593… KEEP | 6.7초 충돌 | 9.0초 충돌 | 25/90 | 2.096m/s | 0/64 |
| 8dd593… FOLLOW | 6.7초 충돌 | 9.5초 충돌 | 17/95 | 2.096m/s | 0/53 |
| a62f5a… KEEP | 9.7초 충돌 | 11.2초 충돌 | 64/112 | 2.090m/s | 0/93 |
| a62f5a… FOLLOW | 9.7초 충돌 | 11.7초 충돌 | 27/117 | 2.159m/s | 0/93 |

뒤쪽 점은 pre-step 차체 기준 x<−1e−6m로 집계했다. 복구 모드 총303tick에서
원래 SAC 제안은77tick에 뒤쪽 점이 있었고, 보완 reference는0tick이었다.
이 집계는 원래 SAC 제안의 전체 안전검사 통과율을 뜻하지 않는다.

첫 장면 KEEP/FOLLOW는0.4초에0.1m/s,1.7초에1m/s,3.0초에2m/s를 넘었다.
KEEP는 SAC 복귀 후5.1초부터 도로 이탈 예측 거절, FOLLOW는6.9초부터 충돌 예측
거절이 나타났다. 두 번째 장면은 초기 운동/충돌 검사 거절도 남아 있어 출발이 지연됐다.
최종 접촉 객체의 중심은4회 모두 ego 뒤쪽이었다. 뒤차가 로그대로 움직이는 환경에서
재출발 개선만으로 충돌을 해결하지는 못했다. **안정 정책으로 채택하지 않는다.**

고속 FOLLOW `8b4c1e7e09f5f4c3`1회를 추가 재실행했다. 복구 모드0tick,
72tick 목표 도달·정지0·거절9·제동7로, 이전7개 fan 진단의 전체 frame/map/summary가
label을 제외하고 정확히 같다. 이는 해당 회귀1회의 결과이며 전체 고속 성능 보장이 아니다.

실패 시안도 로컬에 보존했다. v1 고정 가속도 변화는 출발이 약해 KEEP/FOLLOW 모두
82tick 충돌. v2 연속 jerk 식은 공통 보간 후 jerk 한계에 걸려 KEEP67tick 충돌.
v3만 현재 선택 가능한 진단 코드로 남겼다. 과거 실행의 source/metadata와 정리된 root
source를 구분하고, 숫자 profile은4개 anchor에서 정확히 같음을 검산했다.

## 검증과 재현

- `JAX_PLATFORMS=cpu PYTHONPATH=. python3 -m pytest -q tests/environment/test_sac_fan_restart.py tests/environment/test_womd_control.py`: **40통과**.
- `JAX_PLATFORMS=cpu PYTHONPATH=. python3 -m pytest -q tests/visualization/test_sac_fan.py tests/visualization/test_sac_gif.py tests/training/test_sac_dashboard.py`: **35통과**.
- Node dashboard tests: **11통과**. Python compile, JS syntax, `git diff --check` 통과.
- `PYTHONPATH=. python3 outputs/sac_forward_restart_20261121/review.py`: 5회 trace/7후보/실제 선택/원본 초기상태·지도/고속 회귀/핵심 소스 불변 검산 통과.
- 두 GIF의 모든 frame decode,1440×1150, 실제 시간9.0/9.5초+마지막1.5초 hold 확인.
- 실제 Chromium 데스크톱/모바일:4개 진단 영상 연결, 새2GIF decode, hybrid·충돌 잔여 안내, PNG 열기, polling 재생 유지·가로 overflow 없음, page error0.

출력은 로컬 `outputs/sac_forward_restart_20261121/`. `review.json`에 실제 지표와 입력
SHA가 있으며 각 실행 폴더에 `report.json`, `episode.json`, `candidate-checks.json`을
보존했다. root에서 실행한 것은 `second-stopped-follow-v3`, 나머지 v3 실행은 별도
worktree에서 먼저 검증했다. 당시 prototype은 같은 출력 폴더에 별도 보존했다.
핵심 SAC/decoder/보상/환경/checker 소스는 HEAD와 byte 단위 일치했다.

실행 명령은 [실험 가이드](../sac-experiments.md)의6절에 있다. 원본 episode를 덮어쓰지
않으며 source 모델과 설정 hash를 남긴다. `center_rejected`는 reference 중앙 경로의
거절 수다. 초기 prototype report의 `primary_rejected`도 같은 중앙 reference 집계이며,
원래 SAC mean의 검사 결과로 해석하지 않는다.

새 GIF는 `stopped-keep-restart-v3.gif`, `stopped-follow-restart-v3.gif`.
기존 SAC와 hybrid 복구를 나란히 표시하고 모든7후보·미검사·채택, 저속 기준 경로의 출처,
원래 SAC XY를 구분한다. `fan-media.json`은 기존10,000 실험의 별도 진단 영상에만
연결하며 주요 성능 지표를 바꾸지 않는다. 웹 서버 재시작 후 주행 영상→7개 부채꼴 진단의
`재출발 KEEP/FOLLOW · 전진 기준 경로 보완 (hybrid)`에서 본다.

## 남은 문제와 다음 작업

후방 기준 경로와 출발 불능을 보완한 범위, 이후의 도로 이탈 예측·앞뒤 충돌·재제동,
학습된 SAC 자체의 개선은 서로 다르다. 후자를 해결 완료로 쓰지 않는다.
다음은 SAC 복귀 직전/첫 거절 상태의 원래 평균·7개 후보와 실제 경계를 대조하고,
경로가 도로 방향을 따라가지 못하는 원인을 분리하는 것이다. pure-SAC 분포·replay/entropy와
맞지 않는 이 복구 출력을 기존 Gaussian 학습에 그대로 넣지 않는다. 보완을 주실험에
채택하거나 추가 학습을 자동 시작하지 않았으며, 커밋·푸시는 사용자 명시 지시를 기다린다.

노션 홈·02구현·03실험131절·04다음작업을 갱신하고 모두 다시 읽어 실제 반영과 과거
기록 보존을 확인했다. URL과 확인 결과는 로컬 `notion-verification.json`에 있다.
이 작업의 실제 rollout5회와 GIF 생성은 종료했다. 임시 QA 웹 서버8766은 종료했고
사용자가 실행한8765 서버는 유지했다. 기존 웹에서는 서버 재시작 후 새 진단을 본다.

## 추가 재확인: 감속 중 복구 공백과 최초 정지 원인

사용자 피드백으로 hybrid GIF 전체 구간을 다시 확인했다. 앞선303tick 집계는
SAC로 복귀한 뒤의111tick을 제외해, 전체 경로가 정상이라는 판단에는 부족했다.
기존4회 모두 감속 중3tick씩, 총12tick에22~26m 뒤로 향하는 후보가 있었다.
이들은 모두 거절됐고 실제 제어에 채택되지 않았다.

첫 장면 KEEP는5.1초 중앙 경로 도로 이탈 예측 거절→5.3초 비상제동→5.4~5.6초
후방 후보 생성 순서다. 그때의 나머지6개 후보는 모두 curvature_rate로 거절됐다.
FOLLOW는6.9초 충돌 예측·비상제동→7.0~7.2초 후방 후보 생성이었다.
**최초 제동이 뒤쪽 후보보다 먼저였다.** 제동 후 실제−6m/s²를3초 외삽해
−22~−26m가 되는 후속 문제와 최초 안전 경로 부재를 구분한다.

`recover_reverse_paths=True` 옵션과 `sac_fan_restart_v4.json`을 추가했다.
속도0.1m/s 미만뿐 아니라 원래 SAC 경로가 route 진행 방향으로 역행하면 복구를
시도한다. 도로 tangent를 써서 정상적인 굽은 도로를 차체 초기 heading의 후진으로
혼동하지 않는다. v3 옵션은 그대로 재현 가능하며 기본 학습에는 연결하지 않았다.

중간 v4는4회 재실행했지만, 최적화 infeasible일 때 이동 중 미래30점을 모두 현재
위치로 놓아 보간이 한 tick 안에서 되돌아오는 문제도 있었다. 이를 발견해 최신 v4는
그 경우 전진 coasting 후보를 제출하고, **물리적으로 유효하다는 판정은 강요하지 않는다.**
실제 가속도 anchor는 그대로라 급제동 뒤 jerk 위반은 남을 수 있고 그대로 거절된다.

최신 v4를 첫 장면 KEEP/FOLLOW2회 재실행했다. 큰 뒤쪽 XY 후보는 각3tick→0이지만
실제 ego 위치·속도·heading·적용 가속/곡률·보상·접촉·종료가 v3와 정확히 같았다.
각90/95tick 충돌, 거절25/17·제동23/17·정지25/18도 그대로다. 따라서 이 후속
후방 후보를 제거한 것만으로 정지 원인이 해결되지는 않았다.

이번에는30점뿐 아니라 실제 quintic C2 보간의 미분도1ms 간격으로 조사했다.
KEEP3tick·FOLLOW1tick에는 급제동 직후 보간의 미세 역방향 속도가 여전히 남았다
(약−0.02~−0.028m/s). 모두 검사에서 거절됐고, 수락된 경로에서 이 역행은0이었다.
정지 시 속도가0인데 측정 가속도가 음수이면 C2 anchor를 보존하면서 순간의 역방향을
완전히 없애기는 불가능하다. 이를 숨기려고 anchor나 안전검사를 바꾸지 않았다.
**"뒤쪽 점0"을 "모든 연속 경로의 후진과 정지 문제 해결"로 쓰지 않는다.**

고속 FOLLOW1회도 최신 v4로 재실행해 복구 모드0tick, 기존72tick 목표 도달의
전체 frame/map/summary가 label 제외 정확히 같은 것을 확인했다. 이번 신규 실행은
중간4회+최신2회+이동 회귀1회이며,2개 정지 장면을 반복 사용한 개발 진단이다.
별도test/새학습/추가replay/BC/보상·검사·PD·SAC가중치 변경은0이다.

시각화는 제출하지 않은 SAC 원본을 별도 작은 축으로 옮기고 `not submitted`로
명시했다. 실제 fan·채택/미채택·제동을 원본의 큰 후방 선과 구분한다. 새 영상은
**이전 hybrid v3와 수정한 v4**의 비교이며 주행 결과는 동일하다. 개별 주석과
우선순위로 웹에서 새 재검증 영상이 먼저 보이게 했다. 과거 GIF는 보존했다.

로컬 산출물 `outputs/sac_reverse_recheck_20261121/`의 `review.json`은 전체tick,
표본점/C2 역행, 수락 여부, 제동 선후관계, 실제 제어·상태 동일성, 모델·핵심 소스 불변과
입력SHA를 검산한 결과다. `reference-v4-stationary-prototype.py`와 최신
`reference-v4-coast.py`를 별도 보존했다. 두 최종 GIF는 `reverse-guard-keep-v4.gif`,
`reverse-guard-follow-v4.gif`, 제동 시점 비교 PNG도 있다.

다음은 최초 안전 경로 부재를 다뤄야 한다. 특히 저속에서0.2m부터의 횡후보6개가
모두 곡률 변화율에 걸리는 상태의 후보 폭/곡선 형상을 같은 검사로 검증한다.
이번에는 후보 폭·보상·검사 기준을 바꾸거나 추가 학습을 시작하지 않았다.
학습 전에 모든 장면 성공을 요구하는 것은 아니지만, 이 hybrid 선택/복구 출력을
어떤 정책 행동·확률·replay로 학습할지 일치시키는 작업은 별도로 필요하다.

최신 검증: 환경·재출발·시각화·dashboard 합계84pytest(42.00초), Node11통과.
compile/diff check 통과. 실제 Chromium에서6개 진단 영상 보존·새 재검증 우선 표시,
두GIF decode·PNG·잔여 실패 안내·polling재생유지·모바일 overflow없음·pageerror0을
확인했다. 테스트 로그와 browser-review.json은 새 outputs 폴더에 보존했다.

이 재확인도 노션 홈·02·03(132절)·04에 반영하고4페이지를 다시 읽어 저장·과거기록
보존을 확인했다. 링크·확인 결과는 새 outputs의 notion-verification.json. 신규실험7회는
모두종료했고 QA 서버8766만 종료했다. 사용자8765는 유지했다. 커밋·푸시·새학습0.

이후의 실제 후보 폭·곡선 검증, v5 주행 결과와 별도1,000회 학습 준비는
[저속7후보·파일럿 기록](sac-adaptive-fan-pilot-20261121.md)에 이어 기록했다.
