# 5행동 통합 환경 — 사용자 실행 검증과 재검증

> **2026-12-05 상태 구분:** 아래 내용은 해당 작성 시점의 설계·실험·구현 기록이다.
> 현재 팀 PPO best021은 5행동 PPO→SAC→PD 경로에 통합돼 있으며 성능 합격은 별도다.
> 종료한 ITS·KEEP/FOLLOW 전용 명령과 제거된 설정은 현재 실행 안내로 사용하지 않는다.
> 현재 수정 위치는 [Framework](framework.md), 실행·모델 전달은
> [PPO 인계 안내](../onboarding/ppo-best021-handoff.md), 과거 소스는
> [복원 안내](current-and-historical.md)를 따른다. 아래 당시 결과·제약은 보존한다.

## 당시 기록

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. `WOMD20_ROOT`는 WOMD 20초 Scenario TRAIN 원본 폴더의 실제 로컬 경로로 지정한다.

## 후속: 7후보 공동 학습 실행기 구현

2026-11-22 후속 요청으로 명령·목표 관측 → 기존7후보 → 실제 보상/균형 경험 → SAC update →
저장·재개·행동별 개발 평가를 연결했다. 사용자가 실행할 `smoke/train/resume/evaluate` 명령은
[5행동 공동 학습 가이드](five-behavior-training.md)에 있다. 실측 주행·공동 학습은 아직 미실행이다.
아래78/78은 실행기 추가 전의 환경 통합검사 이력이며, 이번 collector 수정의 재검증으로 간주하지 않는다.
MERGE train1/validation0 한계와 증강 생성기 후순위 방침을 유지한다.

2026-11-22 사용자 요청에 따라 **5행동 통합 구현 후 검증은 사용자가 직접 실행**했다.
에이전트는 저장 보고서를 읽어 결과를 확인했다. 학습/평가/웹 프로세스를 새로 시작하지 않았다.

## 최신 사용자 검증 PASS — MERGE/STOP 수정판 78/78

2026-11-22 23:19:49~23:20:22 KST, 사용자가 수정판 통합 검사를 직접 실행했다.
**78통과·실패/오류/skip0**, pytest32.626초·실행기33.471초다. 저장된 report와 XML,
기록된 소스40개의 현재 SHA 일치를 확인했다. 기존68개에 경로5개·선별5개 검사가 추가됐다.
NumPy2의2차원 `np.cross` 지원 중단 예고 경고10개는 테스트 실패와 구분한다.

로컬 결과는 `outputs/sac_five_behavior_verify_merge_stop_20261122/report.json`이다.
합성 장면의 명령·검사용 경로·PD/Waymax·STOP 전환·보상/경험 저장 연결이 검사를 통과했다.
이 통합 검증은 완료됐으며 같은 코드를 다시 검사할 필요는 없다. 5행동 SAC 학습과 실제 주행
성능 평가는 미실행이다. MERGE 실측 train1/validation0의 한계는 여전히 남아 있다.
다음 구현은 기존7후보와5행동 공동 학습 실행기 연결이며, 실측 기반 MERGE 증강 생성기는
아직 구현하지 않았다. 이 결과 보고만으로 증강 방식이 채택된 것은 아니다.

## 이전 사용자 재검증 PASS — 합성 통합 검사 68/68

2026-11-22 21:42:44~21:43:17 KST, 사용자의 CPU 재검증 `_02`가 **68통과·실패/오류/skip0**으로
끝났다. 보고서와 JUnit XML을 읽었고 당시 기록된 소스37개의 SHA가 일치했다.
이후 MERGE/STOP 지도 해석을 수정했으므로 이 과거 PASS를 현재 코드의 재검증으로 쓰지 않는다.
새 integration14개, logic4개, 기존 계약22개와 환경 회귀28개가 통과했다.
이 결과는 합성 장면의 명령·경로 실행·STOP 재출발·경험 저장 검사 범위다. 실제 WOMD의
MERGE/AVOID 완주 성능, 학습된 SAC/PPO 정책 성능과 공동 학습 실행기는 아직 검증하지 않았다.

이번 짧은 통합 검증은 완료됐다. 다음은 실제 장면의 행동별 적합성/분모 확인과 부족 장면 확보,
확정된 7후보를 포함한 공동 학습 수집·학습·checkpoint·행동별/전환별 평가 실행기 연결이다.
현재 학습은 시작하지 않았다.

## 이전 첫 검증 실패와 수정

사용자가 2026-11-22 21:32 KST 실행한 첫 검증은 **68개 중 63통과·5실패**, 오류/skip 0이다.
기존 계약 22개와 KEEP/FOLLOW 환경 회귀 28개는 통과했지만 새 5행동 통합 검증은 미통과다.
KEEP/FOLLOW 기준 경로는 tangential jerk, MERGE/AVOID 기준 경로는 curvature rate로 거절됐고,
신호 HOLD 후 FOLLOW 전환/경험 저장까지 진행된 검사에서도 실제 출발 경로가 거절됐다.
출발 실패의 상세 CheckResult는 첫 XML에 없으므로 같은 원인이라고 확정하지 않는다.

검증용 기준 경로의 속도/차로 전환을 더 완만한 8초 다항식으로 변경했다. 실행부에 전달하는
경로 출력은 계속 3초·30점이다. 검사 한계/PD/학습 보상은 바꾸지 않았다. 이후 `_02` 재검증에서
기존 실패5개를 포함한68개가 통과했다. 첫 실패 보고서는 별도 폴더에 보존한다.

종료 후 보고서를 간단히 읽는 명령은 다음과 같다. 테스트나 학습을 시작하지 않는다.

```bash
python scripts/sac_five_behavior.py status \
  --output outputs/sac_five_behavior_verify_20261122_02
```

상태, 통과/실패/오류/skip 수, 실패 테스트와 기록된 거절 사유를 출력한다. 실행 이후 관련
코드가 달라졌으면 기존 보고서가 수정판 검증 결과가 아니라는 점도 표시한다. 파일 경로와
"학습은 자동 시작하지 않습니다"라는 안내만으로 검증 통과 여부를 판단하지 않는다.

## 실행 입구 — 추후 코드 변경 시 재검증 예시

현재 수정판은 위78/78 검증을 완료했다. 아래는 이후 관련 코드를 바꿨을 때의 재검증 예시다.
새 지도 단위검사와 실제 WOMD reset 확인은 이 통합 검사 및 주행 성능과 구분한다.

저장소 루트에서 기존 `its-merge` 환경을 사용한다. 새 의존성은 지도 polygon의 정확한
합집합을 계산하는 Shapely다. 기존 `requirements.txt` 환경이 먼저 갖춰져 있어야 한다.

```bash
conda activate its-merge
python -m pip install -r requirements-five-behavior.txt
python scripts/sac_five_behavior.py verify \
  --platform cpu \
  --output outputs/sac_five_behavior_verify_20261122_03
```

CPU를 기본으로 해서 기존 GPU 작업과 자원 경합을 줄였다. 이 명령은 전경에서 실행하고,
끝나도 학습을 시작하지 않는다. 재실행할 때는 `--output`을 새 이름으로 지정한다.
기존 폴더를 덮어쓰지 않는다. 출력은 로컬 `report.json`과 `pytest.xml`이다.

검증 명령이 실행하는 대상:

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true PYTHONPATH=. python -m pytest -v \
  tests/five_behavior \
  tests/contracts/test_planning.py \
  tests/environment/test_womd_control.py
```

검증용 경로는 현재 상태로 만든 개발용 reference다. 학습된 SAC나 teacher replay를
실행하는 명령이 아니다. 합성 Scenario protobuf를 실제 Waymax에 넣어 명령·검사·PD·실제
step·보상·replay를 연결한다. 각 행동의 초기 NEW 경로 실행, STOP의 신호 대기 후 재출발,
HOLD의 실제 시간 누적, 다음 명령 관측, 좌우 후보 제약, 기존 KEEP/FOLLOW 회귀를 검사한다.
완전한 회피/합류 주행 성공률과 학습 업데이트·checkpoint 재개는 이 검증의 대상이 아니다.

`PASS`는 해당 검증에 실패와 skip이 없다는 뜻이다. `qualified`와
`performance_evaluation`은 계속 false다. `FAILED`, `INCOMPLETE_SKIPS`,
`INVALIDATED_SOURCE_CHANGED`, `MISSING_TEST_REPORT`, `INTERRUPTED`는 통과가 아니다.
보고서에는 설정과 소스 SHA를 남긴다. 기존 브랜치에 다른 미커밋 작업도 있으므로 실행 도중
관련 파일을 수정하면 그 실행을 현재 구현의 검증으로 인정하지 않는다.

## 행동과 전환

| PPO index | 행동 | 후보와 수행 기준 | 완료·해제 / 실패 |
| --- | --- | --- | --- |
| 0 | KEEP | 현재 차로, 제한속도 내 진행. 필요하면 감속·정지·재출발 | route goal / 기존 충돌·도로·corridor 실패 |
| 1 | FOLLOW | 현재 차로의 선행 차량을 명령에 고정. 3m + 1.5s × 속도는 보상 목표, 추월은 금지 | 유효한 새 명령으로 전환 / 대상 상실·기존 실패 |
| 2 | MERGE | 지도 연결에 합류 근거가 있는 인접 목표 차로, 앞뒤 객체와 예측 간격, 횡단 가능한 경계 | 목표 차로 내 차체·방향·전진 조건을 10tick 유지 후 KEEP / 대상 영역 이탈·충돌·12초 미완료 |
| 3 | AVOID | 8영역 전체 객체를 고려해 전방 진행을 방해하는 대상을 고정. 인접 차로 안전성 → 진행성 → 동등하면 왼쪽 | 목표 차로 안에서 대상 통과 및 완료 조건 유지 후 KEEP. 원차로 복귀 불필수 / 대상 상실·충돌·12초 미완료 |
| 4 | STOP | 정지 목표 pose와 원인. 접근 중 거리·속도·승차감 보상, 정지선 제약 | 위치/속도 허용범위 10tick → HOLD → 원인 해소와 앞 공간 확인 → FOLLOW 또는 KEEP / overshoot·충돌·명령 위반 |

실행 환경은 `src/environment/five_behavior/environment.py::FiveBehaviorEnvironment`다.
PPO 신경망 대신 같은 5개 index를 사용하는 명령 공급자로 먼저 검증한다. 일반 명령 결정은
5tick 간격이며, 수락 직후 MERGE/AVOID는 COMMITTED로 잠그고 완료 후 새 KEEP 명령을
발급한다. STOP 접근/HOLD 중에는 외부 명령 교체를 잠그고 해제 조건을 환경에서 처리한다.
후보에 없는 행동은 mask하며 다른 행동으로 조용히 바꿔 수락하지 않는다.

- AVOID는 각 영역의 최근접 객체 하나만 남기지 않는다. 현재/등속 예측으로 대상 및 목표
  차로 간격을 판단하고, 제안 경로는 공통 전체 객체 충돌 검사도 통과해야 한다. 양쪽 이동이
  불가하면 AVOID를 mask하고 가능한 정지 목표를 STOP 후보로 제공한다. 정책의 경로 자체가
  유효하지 않으면 기존 fallback/비상제동을 사용한다.
- 차로 변경 corridor는 원차로와 목표 차로 polygon의 정확한 합집합이다. 지도 밖 공간을
  convex hull로 연결하지 않으며 끊긴 corridor는 거절한다. 차로를 바꿔도 최초 route 목적지를
  목표 차로에 투영해 유지한다. 미완료 명령으로 route 끝에 도착한 것을 성공 처리하지 않는다.
- STOP 정지 목표는 `set_stop_goal(pose, reasons=..., resume=...)` 또는 현재 지도 신호/정지
  표지에서 얻는다. `traffic`은 선행 차량 이동/간격 등 현재 관측으로 해제한다. 사용자 정의
  원인은 외부 공급자가 `clear_stop_reason`으로 해제한다. 신호/표지 원인은 이 API로 임의
  해제할 수 없다. 신호가 진행을 허용해도 앞이 막혀 있거나 다른 원인이 남으면 HOLD를 유지한다.
- 신호는 현재 frame만 읽으며 이후 frame은 정책과 후보 계산에 사용하지 않는다. 알려진 신호가
  관측에서 사라지면 UNKNOWN으로 대기한다. red/unknown/caution 등은 모든 행동의 정지 경계다.
  경로와 가상 PD rollout, 실제 실행의 정지선 위반을 별도로 확인한다. STOP은 완만한 경로를
  학습하는 명령이며, 충돌 임박 시까지 비상제동을 막는 명령은 아니다.

## 경험과 보상

`src/training/sac/five_behavior.py`는 다음 연결부를 제공한다.

- `reward_for_tick`: 실제 실행된 명령 snapshot으로 보상을 계산한다. 기존 KEEP/FOLLOW
  항목을 유지하고 STOP 거리/속도 비용, 횡방향 목표 거리와 중복 방지 완료 사건을 추가한다.
  충돌·도로·명령 실패 및 실제 fallback 비용을 유지한다. 차로 전환 순간의 보상 진행량은
  실행 전 route 기준으로 계산한다.
- `collect_decision`: 한 실제 SAC action에서 시작해 HOLD의 실제 tick을 누적한다. HOLD에서
  가짜 action/replay 행을 만들지 않는다. 다음 명령 공급자를 호출한 뒤 그 명령을 담은 관측으로
  전이를 닫는다. 할인은 `0.99 ** delta_ticks`, 종료/truncation의 bootstrap은 0이다.
- `BehaviorCollectionCounts`: 유효 전이 수와 실제 tick을 행동별로 세고 현재 mask 중 수집량이
  적은 명령을 고르는 공급자다. 존재하지 않는 MERGE/AVOID 장면을 만들지는 않는다.
- `BalancedBehaviorReplay`: 저장은 기존 raw action 형식을 사용하고 batch는 5행동별 수를
  균등 배분한다. 하나라도 없으면 학습 batch sampling을 거절한다. 행동별 실제 수집량은
  별도로 확인해야 하며, 적은 자료를 반복 추출한 횟수가 고유 경험 수는 아니다.

5행동 **공동 학습 실행기와 행동별/전환별 성능 평가 실행은 다음 단계**다. 이번에 제공하는 것은
그 실행기가 사용할 환경·보상·collector·replay와 수동 검증 입구다. 새 PPO 모델 학습이나 기존
4행동 PPO 연결은 하지 않았다. 사용자가 확정한 기존 SAC 7후보 구성과 기존 실험 파일은 유지했다.
그 selector를 5행동 수집기에 연결할 때도 실제 채택 raw action과 다음 관측을 일치시켜야 하며,
STOP/횡방향 명령에서의 7후보 동작은 후속 통합 검증 대상이다.

## 규약 차이와 호환성

기존 `src/environment/womd_control/`의 기본 reset은 계속 fixed KEEP/FOLLOW다. opt-in 파생
환경을 위해 route 생성/물리 후 lifecycle hook과 명시적 확장 route 옵션만 추가했다. 기존
학습·평가 runner를 자동으로 5행동으로 바꾸지 않는다.

`configs/contracts/planning_v3.json`과 기존 설계의 최초 실행 범위는 KEEP/FOLLOW다. 새 환경의
세부 설계/설정은 `configs/experiments/sac_five_behavior_v1.json`으로 구분했다. 새로운 수치
점수·동등 오차·timeout은 초기 구현 설정이며 주행 안전성이나 성능이 검증된 기준은 아니다.
사용자가 확정한 운전 의도와 이 구현 설정의 검증 상태를 구분한다.

feature shape는 schema3의 5,975개를 유지하지만 기존 invalid 신호 슬롯을 활성화하고,
execution[22:25]에 dwell 시간, 명령 시작 후 진행량, 정지 원인 존재 여부를 담는다.
**관측 의미 버전은 `schema3_five_behavior_signals_execution_v1`로 다르다.** 따라서 기존 replay를
이어 붙이지 않는다. 5행동 replay는 이 버전을 강제하며 새 수집이 필요하다. 기존 actor 가중치
전이는 별도 비교 설계로 검토할 수 있으나 이번 작업에서는 가중치/optimizer/replay를 이관하지 않았다.

공통 계약의 PREPARE/CANCEL 전 상태 머신은 이번 명령 공급자의 범위에 포함하지 않았다.
명시적 EXECUTE와 COMMITTED/HOLD/완료/실패를 구현하며 PREPARE/CANCEL은 거절한다.
MERGE 후보는 인접 차로와 80m 안의 실제 연결점에 대한 보수적 검사를 사용하므로 일반적인 모든
합류 유형을 지원하지 않는다. 합성 MERGE fixture는 차로가 수렴하는 연결 지도를 사용하지만
초기 명령/경로 실행 검증이며 실제 WOMD 합류 성공의 증거가 아니다.
WOMD `interpolating`은 두 차로 사이 연결 구간 표시이며 교차로와 동의어가 아니다.
새 5행동 route 구성은 양쪽 경계가 확인되는 단일 진입/진출 연결 구간만 제한적으로 허용한다.
불명확/불연속 지도와 경계가 없는 합류/교차로 표면은 계속 제외한다.
따라서 **신호 접근로 정지 지원을 교차로 전체 주행 지원으로 확대 해석하지 않는다.**

## 검증 다음 단계: 실제 장면의 행동별 수 확인

아래는 짧은 통합 검증 이후 필요할 때 사용자가 별도로 실행하는 진단이다. 기존 개발 manifest를
다시 reset하며 현재 후보 존재 여부를 센다. 정책 step과 학습 update는 하지 않는다.

```bash
python scripts/sac_five_behavior.py inventory \
  --manifest outputs/sac_readiness_20261116/inventory/eligible_manifest_reset_v2.json \
  --limit 20 --platform cpu \
  --output outputs/sac_five_behavior_inventory_20261122
```

기존 manifest는 KEEP/FOLLOW 기준으로 필터링한 자료이므로 신호/합류 장면이 부족할 수 있다.
STOP 진단 목표는 현재 위치/속도로 만든 인공 목표임을 구분하고, 실제 정체/신호 장면의 분모로
세지 않는다. train/validation을 분리하고 중복 scene을 제거하며 독립 test는 사용하지 않는다.
`COVERAGE_READY`는 각 split/행동에 현재 후보가 1개 이상 있다는 뜻일 뿐 충분한 장면 수나
주행 성능 합격이 아니다. 부족한 행동은 새 원본 장면 확보/manifest 준비가 필요하다.

실행 보고서를 확인한 뒤 문제를 수정하고, 실제 장면 범위와 수집 quota·명령 전환 장면을 확정해
공동 학습 실행기에 연결한다. 학습/평가 실행은 계속 사용자의 직접 명령으로 진행한다.

### 원본 장면 재선별: 자연 발생 명령과 시작 프레임

`scripts/reselect_sac_five_behavior.py`는 기존 목록 밖의 개발 장면과 이후 시작 프레임을
확인하는 별도 입구다. 위 `inventory`의 인공 STOP 목표를 사용하지 않는다.

1. `screen`은 원본 로그의 현재 상태와 실제 지도에 production route/candidate 함수를 적용한다.
   이 단계의 후보는 초기 충돌·도로/관측 검사를 모두 통과한 것이 아니다.
2. `verify`는 후보를 실제 `FiveBehaviorEnvironment.reset`에 넣고 action mask를 확인한다.
   정책 경로 실행·성공률 평가·SAC 업데이트는 하지 않는다. 이 문맥의 verify는 위 합성
   pytest verify와 다른 **실제 장면 초기화 검사**다.

```bash
python scripts/reselect_sac_five_behavior.py screen \
  --root "${WOMD20_ROOT:?set_womd20_root}" \
  --prior-inventory outputs/sac_readiness_20261116/inventory \
  --start-shard 0 --shards 20 \
  --output outputs/five_behavior_reselect_screen

python scripts/reselect_sac_five_behavior.py verify \
  --reports outputs/five_behavior_reselect_screen/report.json \
  --limit-per-mode-split 10 \
  --output outputs/five_behavior_reselect_reset
```

출력 폴더는 새 경로여야 한다. 기본 검색은 과거 merge/intersection 제외 레코드와 route
후보이며 `--all-development`는 지정 shard의 모든 개발 split 레코드를 검사한다.
2초 간격(`--frame-stride 20`), 남은 원본 tick60 초과가 기본이다. 이는 검색 간격/최소 자료
길이이며 모든 이벤트 포착이나 maneuver 완주 보장을 뜻하지 않는다.
`at_frame`은 원본의 복사본에서 reset 시작 인덱스만 명시한다. 원본 ID·timestamp·차량·지도·
모든 history/future frame은 보존하고, 선택 프레임 이전의 시뮬레이터 주행을 만들어 넣지 않는다.

STOP은 원본 신호(적색/주의·점멸/unknown 구분), 정지표지, 현재 자차 차로 앞의 정지 차량으로
분류한다. 정체 검색의 앞차 속도 기준은0.5m/s 이하로 기록하며 운전 보상/안전 규약을 바꾸지
않는다. 일반 이동 장애물과 unknown 신호는 후보에 남기되 실제 정체/유효 신호 정지의 적격
분모에서는 제외한다. 현재 정지 목표까지 설정 감속2m/s²에 필요한 거리(허용 오차1m)가
있어야 부드러운 STOP 검색 후보로 센다. 이는 실제 제동 경로가 실행 가능하다는 증명이 아니다.
STOP 재출발이나 MERGE/AVOID 완주·명령 전환은 별도 실행 검증 대상이다.

`report.json`에는 검색 범위·시작/종료 KST·소스 SHA·이전 screening SHA·원본 raw SHA·
시작 프레임·자연 발생 명령·거절 사유·고유 scene coverage를 남긴다. `attempts.jsonl`은
탈락한 시작점도 보존한다. 실제 reset 단계는 prefilter와의 불일치/초기화 탈락을 따로 저장하고
`manifest.json`의 `five_behavior_scene_manifest_v1` 행에는 mode와 start_frame을 명시한다.
기존 fixed KEEP/FOLLOW manifest로 위장하지 않으며 새 공동 수집기는 이 명시적 시작 프레임을
반영해야 한다. 같은 scene의 여러 프레임/행동 행은 같은 split이고 독립 장면으로 중복 집계하지
않는다. split_v2의 test는 사용하지 않지만 scene ID 기반 그룹의 중첩 미확인 한계는 유지한다.

`RESET_COVERAGE_PRESENT`도 양 split에서 각 행동 후보가 존재한다는 뜻뿐이다. 충분한 데이터
수나 안정적 정책, 독립 test 성능, 공동 학습 실행기 완성을 인증하지 않는다.

## 2026-11-22 MERGE/STOP 지도 해석 보완

5행동 전용 `routes.py::mapped_route`는 기존 긴 경로가 유효하면 그대로 사용한다. 기존
구성이 실패하면 실제 양쪽 경계가 확인되는 연속 구간을 사용하고, 그 안의 명시적인 목적지를
정한다(시작점 이후 최소30m, 목적지 차체와 여유0.1m 포함). 상충하는 경계 표본·정보 누락은
연속 구간을 끊으며 지도 밖 공간이나 임의 차로 폭을 생성하지 않는다. 이 짧은 경로의 성공을
기존80m 목적지나 교차로 통과 성능과 같은 분모로 비교하지 않는다. 차로 변경 후 목적지를
투영한 위치가 목표 corridor 밖이면 해당 후보를 거절한다.

`merge_join`은 단일 진출 연결을 따라 최대16구간에서 실제 공통 후속 차로를 찾는다.
현재 차로/목표 차로 양쪽의 거리80m, 서로 다른 진입 차로와 연결점 거리≤1m를 요구한다.
인접 관계·점선 경계·현재 속도에 필요한 횡단 구간·예측 간격·정확한 polygon 합집합 조건은
유지한다. 2초 간격의 시작점 검색이 잠깐 열리는 명령을 놓칠 수 있어 실제 합류 단서 주변을
0.1초 간격으로 재탐색한다. 사전 후보와 실제 초기화, 명령 수락, 물리적 합류 완주를 구분한다.

신호/정지표지가 바로 다음 연결 차로를 제어하는 WOMD 표현을 접근 차로와 연결한다.
신호는 단일 후속 연결이며 실제 stop_point가 지도 접근 구간에서1m 이내인 경우만 확장한다.
여러 진출 차로 모두에 적용되는 공통 정지표지는 분기를 고르기 전에도 적용한다.
특정 방향에만 해당하는 표지/신호를 다른 분기에 전파하지 않는다. 신호는 현재 frame만 사용한다.
정지표지의 position을 차로에 투영한 목표는 **정지 위치 proxy**이며 실제 노면 정지선 데이터가
아니다. 정확한 신호 stop_point와 이 proxy의 평가 한계를 분리한다.

`reselect_sac_five_behavior.py rescreen --reports ... --output ...`는 완료한 탐색의 저장 raw
bytes와 SHA·scene·split을 검증해 현재 코드로 다시 선별한다. 소스 변경으로 무효화된 과거
후보 label을 그대로 사용하지 않는다. 대상은 저장된 scene/frame뿐이며 원본 전체 전수
재탐색을 뜻하지 않는다. `verify`는 STOP의 정체/신호/정지표지 하위유형도 따로 선정한다.
자세한 재현/검색 분모/최종 실제 reset 결과는 `docs/records/sac-five-behavior-20261122.md`에
기록한다. 학습 실행기·7후보 연결 및 주행 성능 평가는 후속 단계다.
