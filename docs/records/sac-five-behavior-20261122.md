# SAC 5행동 통합 구현 — 실행 검증은 사용자 직접 수행

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. Conda 실행 경로는 `conda activate its-merge` 후의 `${CONDA_PREFIX}/bin/python`으로 표기한다. `WOMD20_ROOT`는 WOMD 20초 Scenario TRAIN 원본 폴더의 실제 로컬 경로로 지정한다.

2026-11-22 21:24 KST 기록. branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`. 이번 변경은 **미커밋**이며 commit/push는 하지 않았다.
기존 dashboard/GIF/7후보 관련 미커밋 작업과 산출물을 보존했다.

## 사용자 확정과 이번 범위

사용자는 순차 행동 추가 대신 **5행동 통합 구현 → 짧은 실행 검증 → 5행동 공동 SAC 학습**을
요청했다. 이번에는 짧은 통합 검증 전까지만 진행하고, 검증 명령을 직접 터미널에서 실행하도록
요청했다. 따라서 기존 협업 문서의 pytest 규칙보다 이번 명시적 실행 범위를 우선했다.
새 pytest/Waymax/학습/평가/웹 프로세스 시작·기존 프로세스 종료는 0회다.

확정된 운전 의도는 KEEP/FOLLOW 유지, MERGE 목표 차로와 앞뒤 간격, AVOID 8영역·안전성→
진행성→왼쪽 동등 처리·복귀 불필수, STOP의 완만한 정지/HOLD/원인 해소 후 자동 재출발이다.
점수식·동등 오차·timeout 등 새로운 수치 설정은 초기 구현 설정이며 성능 채택으로 기록하지 않는다.

## 변경과 이유

- `src/environment/five_behavior/`: 기존 검사/PD/Waymax를 쓰는 별도 실행 환경. 5개 후보/mask/token,
  명령 고정, 현재 신호와 정지선, STOP HOLD/재출발, 지도 polygon 합집합 차로 변경 corridor,
  합류 연결점/8영역 예측 간격, 완료·위반·timeout을 연결했다.
- `src/environment/womd_control/environment.py`, `geometry.py`: 명시적 opt-in route 확장과
  파생 lifecycle hook. 기본 fixed KEEP/FOLLOW 호출의 조건은 유지했다. 회귀 실행 확인은 아직 없다.
- `src/training/sac/five_behavior.py`: 실행 snapshot 기준 보상, 실제 HOLD 시간 누적,
  다음 명령 관측 확정 후 replay 종료, 행동별 수집 카운터와 균등 batch replay.
- `configs/experiments/sac_five_behavior_v1.json`, `requirements-five-behavior.txt`:
  별도 의미 버전/구현 설정과 Shapely 의존성. 기존 replay/모델을 자동 이관하지 않는다.
- `tests/five_behavior/`, `scripts/sac_five_behavior.py`: 사용자 실행용 통합 검증, 보고서/JUnit,
  선택적 실제 장면 후보 inventory. 검증 후 학습 자동 시작은 없다.
- [구현/명령/호환성 설명](../architecture/five-behavior.md)에 행동 대응표, 미지원 범위,
  신호 접근로와 교차로 전체 주행의 차이, 실행 검사와 성능 평가의 차이를 기록했다.

## 실제 수행한 정적 확인

아래 명령으로 이번 Python 13개 파일 AST와 JSON 1개를 파싱했다. 모두 구문 파싱에 성공했다.
애플리케이션 import나 테스트 실행은 아니다.

```bash
python - <<'PY'
import ast, json
from pathlib import Path
paths = list(Path('src/environment/five_behavior').glob('*.py'))
paths += list(Path('tests/five_behavior').glob('*.py'))
paths += [Path(p) for p in [
    'src/training/sac/five_behavior.py', 'scripts/sac_five_behavior.py',
    'src/environment/womd_control/environment.py',
    'src/environment/womd_control/geometry.py']]
for path in paths:
    ast.parse(path.read_text(), filename=str(path))
json.loads(Path('configs/experiments/sac_five_behavior_v1.json').read_text())
print(len(paths))
PY
git diff --check
```

`git diff --check` 통과. pytest·Waymax 실제 실행·주행 성능·학습 업데이트·실제 장면 inventory는
**미실행**이다. 이전 실험의 테스트 수/성공률을 이번 변경의 검증 결과로 사용하지 않는다.
이 작업의 학습 seed/데이터 분모/모델/실행 manifest는 해당 없음이다. 검증 fixture는 reset seed0의
합성 자료이며 실제 WOMD 분모나 독립 test가 아니다.

기존 실행 상태는 로컬 `outputs/sac_hybrid_pilot1000_20261122/gif-progress.json`을 읽어
COMPLETE·18/18 jobs를 확인했다. 기존 21:07 GIF/평가 기록의 결과는 보존했고 재실행하지 않았다.

## 다음 사용자 명령

```bash
conda activate its-merge
python -m pip install -r requirements-five-behavior.txt
python scripts/sac_five_behavior.py verify --platform cpu \
  --output outputs/sac_five_behavior_verify_20261122
```

결과는 위 로컬 폴더의 `report.json`, `pytest.xml`에 저장된다. 폴더가 이미 있으면 새 이름을 쓴다.
PASS 후에도 실제 5행동 적합 장면 확보, 전환별/행동별 성능 검증, 기존 확정 7후보와 수집기의
5행동 연결, 공동 학습 runner 및 checkpoint 재개 연결은 후속 단계다. 검증 명령은 학습을 시작하지 않는다.

## 기록 동기화

Notion 기존 01/02/04와 첫 화면에 사용자 확정 범위·미검증 구현·다음 수동 명령을 반영할 대상:

- https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525
- https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32

동기화 상태: 2026-11-22 21:28 KST, 위 4개 기존 페이지에 반영하고 다시 읽어 확인했다.
사용자 확정 범위, 실행 미검증 표시, 수동 명령, 기존 결과 보존과 새 항목 중복 없음이 확인됐다.
첫 화면/04 일부 문구가 동시 진행된 기존 웹 기록 갱신으로 바뀌어 최초 targeted replace는
일치 실패했다. 최신 내용을 다시 읽고 기존 웹 비교 기록을 보존한 상태에서 필요한 새 행만
반영했다. 실패한 replace를 저장 완료로 취급하지 않았다.

## 21:37 KST 후속: 사용자 첫 검증 실패 확인과 검증용 경로 수정

사용자 실행의 JUnit 시작 시각은 `2026-11-22T21:32:10.907912+09:00`이다.
`verify --platform cpu --output outputs/sac_five_behavior_verify_20261122`로 안내한 실행의
보고서/XML을 읽었다. pytest exit code1, 전체68개 중63통과·5실패·오류0·skip0,
테스트34.798초/실행기35.984초다. 첫 보고서에는 platform 항목이 없으며 CPU는 안내 명령/default
설정이다. 이후 보고서에는 platform과 KST 시작/종료 시각을 명시하도록 보완했다.
이 68개는 테스트 분모이며 WOMD 고유 장면/주행 성공률이 아니다.

| 대상 | 통과 / 전체 | 실패 내용 |
| --- | --- | --- |
| 새 5행동 integration | 9 / 14 | KEEP/FOLLOW tangential_jerk, MERGE/AVOID curvature_rate, 신호 HOLD 후 실제 출발의 NEW 경로 거절 |
| 새 5행동 logic | 4 / 4 | 없음 |
| 기존 planning 계약 | 22 / 22 | 없음 |
| 기존 WOMD control | 28 / 28 | 없음 |

신호 검사는 STOP/HOLD, 원인 해소 후 FOLLOW 명령 전환, 실제 대기 tick/discount와 replay 저장
단언까지 통과한 후 `Source.NEW` 단언에서 실패했다. 첫 XML에는 그 출발 실패의 CheckResult가
없으므로 상세 거절 원인을 추정으로 확정하지 않는다. 전체 5행동 통합은 **미통과**다.
새 fixture는 reset seed0의 합성 지도이며 학습 모델/실제 데이터 manifest/독립 test 사용은 없다.

보존한 로컬 증거:

- `outputs/sac_five_behavior_verify_20261122/report.json`, SHA256
  `11952636de82b8b64807e636de48e2dbbcdda7188fe2b3b31efefa0d3d59b648`
- 같은 폴더 `pytest.xml`, SHA256
  `7e75dfdb093f7451351f79433c985d4eed3bb7c69e593106fdecda21a58c3de8`
- 실행 설정 SHA256 `7de14799439fbc3dfe9e4600e9c64461f7a2fc7de47e4154633be4af424c91ca`.
  실행 당시 소스 SHA는 원본 `report.json/source_sha256`에 있다. 기준 HEAD만으로 당시
  미커밋 코드와 현재 수정 코드를 동일시하지 않는다.

수정한 Python은 다음 3개 파일이다. 브랜치/기준 HEAD는 위와 같고 미커밋 상태다.

- `src/environment/five_behavior/reference.py`: 기존 3초 종방향/5초 횡방향 다항식 대신
  8초의 완만한 목표 전환 중 최초3초·30점을 제안한다. 코드 검토에서 위치 차분으로 속도/가속도를
  복원하는 공통 C2 보간 때문에 원 다항식보다 큰 구간 jerk가 생길 수 있음을 확인했다.
  검증 입력 수정이며 SAC/보상/PD/검사 한계 변경이 아니다. 수정 효과는 아직 실행 확인하지 않았다.
- `tests/five_behavior/test_integration.py`: 횡방향 검사가 실제 목표 방향으로 경로를 제안하는지
  단언을 추가했다. 출발 실패 시 CheckResult를 출력하도록 분리했다. NEW/실제 이동 단언은 유지했다.
- `scripts/sac_five_behavior.py`: 읽기 전용 `status`와 종료 시 명확한 상태/테스트 수/실패 항목
  출력을 추가했다. 원본 보고서를 수정하지 않고 현재 소스와 다른 보고서임을 알린다.

이번 에이전트가 실제 실행한 명령:

```bash
python scripts/sac_five_behavior.py status --output outputs/sac_five_behavior_verify_20261122
git diff --check
```

status는 FAILED·63/68통과·5실패·0오류/skip·소스3개 변경을 출력했다. Python3개 AST 파싱과
diff 확인은 통과했다. 추가 pytest·Waymax 주행·학습·평가·웹 실행은 **0회**다.
사용자 첫 검증과 에이전트의 읽기 확인을 구분하며, 원본 실패 보고서를 PASS로 바꾸지 않았다.

다음은 사용자가 수정판을 새 폴더에서 재검증하는 것이다.

```bash
python scripts/sac_five_behavior.py verify --platform cpu \
  --output outputs/sac_five_behavior_verify_20261122_02
```

학습으로 넘어가기 전에 이 결과를 확인한다. 노션 첫 화면/02/03/04에 첫 실패와 수정 후
재검증 대기 상태를 반영하고 다시 읽어 상태·수치·명령·이전 기록 보존·중복 없음을 확인했다.
최초21:28의 구현/미검증 기록은 당시 이력으로 보존한다. 이번 실패 상세 추가 대상은
https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1 이다.

## 21:44 KST 후속: 사용자 재검증 PASS 확인

사용자가 실행한 명령:

```bash
python scripts/sac_five_behavior.py verify --platform cpu \
  --output outputs/sac_five_behavior_verify_20261122_02
```

보고서 실행 시각은 2026-11-22 21:42:44.177358~21:43:17.670583 KST, CPU, exit code0이다.
**68통과·실패0·오류0·skip0**, 실행기33.968초, XML 테스트33.049초다. 터미널 요약33.08초와
JUnit suite33.049초는 별도 출력값이며 여기에는 저장 XML의 값을 기록한다.
새 integration14개·logic4개, 기존 계약22개·환경 회귀28개가 모두 통과했다. 첫 실행의 실패5개를
포함해 재검증했으며 첫 실패 기록을 덮어쓰지 않았다.

- 로컬 `outputs/sac_five_behavior_verify_20261122_02/report.json` SHA256:
  `8a8704cafc7c54288439a2967cfe9be9dda2af0c81144cf23a599a27aa4995bb`
- 같은 폴더 `pytest.xml` SHA256:
  `82603b0f873a64d8a89d6cf693c242411ae4d20c6b21be0695459efec9e767ff`
- 설정 SHA256: `7de14799439fbc3dfe9e4600e9c64461f7a2fc7de47e4154633be4af424c91ca`.
- 기록된 소스37개 SHA를 현재 파일과 대조해 모두 일치함을 확인했다. branch
  `feature/yuntae-sac-training`, 기준 HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`·미커밋.
  실행 당시 파일의 근거는 HEAD만이 아니라 report의 소스 SHA다.

이번 에이전트 작업은 stdlib JSON/XML 읽기·SHA 대조와 문서 상태 갱신이다. 새 pytest·Waymax
주행·학습·평가·웹 실행은0회다. 이번에는 구현 소스/설정/테스트를 바꾸지 않았다.

상태는 **짧은 합성 통합 검증 완료**다. 새 fixture는 reset seed0의 합성 장면이며 68은 테스트
분모다. 실제 WOMD 고유 장면, 완전한 MERGE/AVOID 완주 성능, SAC/PPO 정책 학습이나 독립 test
합격으로 확대하지 않는다. report의 `qualified=false`, `performance_evaluation=false`,
`training_started=false`도 이를 구분한다. 설정 파일의 최초 구현 상태 문자열은 보존하고
현재 검증 결과는 이 실행 보고서로 판단한다.

다음은 실제 장면의5행동 적합성/분모 확인·부족 장면 확보와, 기존 확정7후보를 포함한 공동 학습
수집/학습/checkpoint/행동별·전환별 평가 실행기 연결이다. 학습은 사용자가 직접 실행할 단계다.
노션 첫 화면/02/03/04의 현재 상태를 PASS로 갱신하고 다시 읽어 상태·수치·소스37개 일치·
최초 실패/수정 이력 보존·새 기록 중복 없음을 확인했다. 이번 문서 변경의 `git diff --check`도 통과했다.

## 후속: 실제 WOMD 장면 부족 확인으로 공동 학습 연결 중단

2026-11-22 KST. inventory 보고서 최종 저장 시각은 21:51:53이며, 다음 내용은 그 실행을
확인한 후 남긴 인계 기록이다. 사용자 요청은 실제 WOMD 행동별 장면 확인과 기존 7후보의
공동 학습 실행기 연결이며, 중간에 중단 사유가 생기면 작업을 멈추고 알리라는 조건이다.
이번에는 요청 범위의 CPU reset/candidate inventory까지 실행하고, **현재 목록의 행동별
coverage 미달을 확인해 연결 구현을 중단**했다. 학습·정책 주행·성능 평가·웹 실행은 하지 않았다.

### 실제 실행과 결과

```bash
"${CONDA_PREFIX}/bin/python" scripts/sac_five_behavior.py inventory \
  --manifest outputs/sac_readiness_20261116/inventory/eligible_manifest_reset_v2.json \
  --limit 1000 --platform cpu \
  --output outputs/sac_five_behavior_inventory_20261122_joint \
  > outputs/sac_five_behavior_inventory_20261122_joint.log 2>&1
```

프로세스는 exit1로 정상 종료했고 상태는 `INSUFFICIENT_MODE_COVERAGE`다. 실행 실패 예외가
아니라 행동별 후보가 부족하다는 판정이다. reset seed0, CPU, `--limit 1000`은 split별 상한이며
실제 확인 분모는 기존 manifest의 train59/개발 validation8 고유 scene 전부다. 각 장면의 reset
시점만 검사했고 reset 제외0, 정책 실행 tick0, learning update0, 독립 test 사용0이다.

| 행동 | train: 59 고유 장면 | 개발 validation: 8 고유 장면 |
| --- | ---: | ---: |
| KEEP | 59 | 8 |
| FOLLOW | 51 | 8 |
| MERGE | 0 | 0 |
| AVOID | 0 | 0 |
| STOP: 인공 정지 목표를 주입한 진단 | 59 | 8 |

STOP 집계는 실제 정체·신호·정지선 장면 수가 아니다. 현재 `scripts/sac_five_behavior.py::inventory`
가 reset 후 자차 속도로 계산한 전방 목표점에 `set_stop_goal(..., reasons=('traffic',))`를 넣은 뒤
후보를 센다. 따라서 이 보고서만으로 **자연 발생 STOP coverage는 미확인**이다. 원본 보고서를
실제 STOP 장면 인증으로 재분류하거나 수정하지 않는다. MERGE/AVOID의0도 **현재67개 장면의
시작 시점에서 유효 명령 없음**을 뜻하며, 장면 후반이나 WOMD 전체에서의 부재를 뜻하지 않는다.
성공률·완주율·정책 성능을 측정한 실행이 아니다.

로컬 증거:

- `outputs/sac_five_behavior_inventory_20261122_joint/report.json`, SHA256
  `01da77725e0cf74f7a7283a5b06477d20d3264f4d4ee2fa2b6c46643b33742f2`.
- `outputs/sac_five_behavior_inventory_20261122_joint.log`.
- 입력 manifest SHA256 `1f254359864bff2bc610497f5c78430b91433bb88302c1931daec9056c48257f`.
- 설정 `configs/experiments/sac_five_behavior_v1.json`, SHA256
  `7de14799439fbc3dfe9e4600e9c64461f7a2fc7de47e4154633be4af424c91ca`.
- 보고서 소스37개 SHA가 현재 파일과 모두 일치함을 확인했다. branch
  `feature/yuntae-sac-training`, 기준 HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`·미커밋.
  새 구현/설정/테스트 변경·commit/push0, 모델/checkpoint/replay 생성0이다.

### 원인과 연결 미완료 범위

기존 `outputs/sac_readiness_20261116/inventory/screen-*.json` 200개를 읽어 보니 당시
`MERGE_OR_INTERSECTION_OUTSIDE_INITIAL_ODD`로 제외된 레코드는1,816개
(train1,621/validation195)다. 이는 **과거 screening 제외 사유의 집계**이며, 이번에 그 원본들을
재실행한 결과나 새 합류 적격 장면 수가 아니다. `src/environment/womd_control/geometry.py`의
기존 route 조건은 다중 진입/교차로를 제한한다. 새 opt-in 확장은 일부 다중 진입을 허용하지만
interpolating 교차로 내부와 불명확한 지도는 계속 제외하므로, 과거 제외1,816개를 그대로
MERGE 학습 목록으로 바꾸면 안 된다. AVOID0의 세부 원인은 이 검사만으로 확정하지 않았다.

기존 `src/training/sac/hybrid_collection.py::collect_hybrid_step`은 KEEP/FOLLOW용
`collector.collect_step`을 호출하며 강제 HOLD lifecycle을 지원하지 않는다. 새
`src/training/sac/five_behavior.py::collect_decision`은 HOLD tick 누적/명령 전환/행동별 보상을
처리한다. 이후 연결은 새 수집기를 바탕으로 `src/planning/sac_fan_selector.py`의 확정7후보를
적용하고, 원래 Gaussian action과 실제 제출 후보를 분리 기록해야 한다. 이번에는 연결 코드를
작성하지 않았다. 균등 replay는 행동 데이터가 빠지면 샘플링을 거절하므로, 단순히 실행기를
호출할 수 있다는 이유로5행동 학습 준비 완료라고 표시하지 않는다.

### 다음 재개 지점

1. inventory에서 **자연 발생 STOP 후보와 인공 정지 목표 진단을 분리**하고, 시작 프레임과
   실제 명령 근거를 남긴다. 실제 정체/신호/정지선 종류 및 필요 시 이후 유효 시작 프레임을
   확인하되 같은 장면의 여러 시작점을 독립 장면 수로 늘리지 않는다.
2. 기존 개발 split의 과거 제외 레코드부터 확장된 지도 조건으로 재선별한다. 원본은 로컬
   `${WOMD20_ROOT}/`, 검색 입구는 위 `screen-*.json`의
   source_shard/record_index다. raw SHA/scene ID/split을 검증하고 독립 test는 사용하지 않는다.
   MERGE/AVOID 유효성 부족 원인도 분리한다. 원래 지도/교통 조건을 바꾸어 적격 장면을 만들지 않는다.
3. 새 행동별 manifest와 coverage가 확인되면 7후보→5행동 수집→공동 SAC/저장·재개·행동별/전환별
   평가를 연결하고 사용자가 실행할 명령을 준비한다. 현재는 해당 실행기 구현·검증·학습 모두 미완료다.

위 재선별/수집기 수정은 **다음 작업이며 이번 중단 뒤 자동 실행하지 않았다**. 이전 합성68/68
PASS는 그대로 유효한 별도 근거이며, 이번 실제 장면 부족을 해소했다고 확대하지 않는다.
노션 첫 화면/02/03/04에 중단 이유·분모·한계·재개 지점을 반영하고 다시 읽어 확인했다.
이 과정에서 다른 작업의21:47 기록과 `outputs/sac_five_behavior_inventory_all_20261122/`
결과가 추가돼 있음을 확인했다. 이번 joint 실행은 같은 manifest의 같은67개 scene을 재확인한
것으로 두 실행을 합쳐134개 독립 장면으로 세지 않는다. 두 로컬 보고서는 각각 보존했다.
04의21:47 기록은 당시 기록으로 표시하고21:56의 연결 중단 상태를 참조하도록 갱신했다.
다른 작업의 Rule/SAC 실패 분석과 PPO handoff 내용, 기존 하위 페이지/링크를 유지했다.
추가 검색 입구로 다른 작업 기록 `docs/records/sac-restart-five-behavior-20261122.md`가
`data/manifests/v2/merge_decision_{train,validation}_candidates_v2.csv`를 제시한다.
해당 후보의 현재5행동 적합성/원본 split 호환성은 이번에 검증하지 않았으며 바로 학습 목록으로
복사하지 않는다. 기존20s 개발 split 재선별과 별도 후보 출처를 혼동하지 않는다.

## 22:22 KST 후속: 실제 장면 재선별 — AVOID/정체 STOP 확보, MERGE 미확보

사용자가 「장면 재선별 해보자」로 재개를 지시했다. 기존 데이터·지도·차량·보상·검사 한계를
바꾸지 않고 원본 장면과 이후 시작 프레임을 조사했다. 이번 재선별 범위는 완료했지만
MERGE와 신호/정지표지 STOP이 남아 **5행동 전체 데이터 준비 및 공동 학습 연결은 미완료**다.
학습·정책 rollout·주행 성능 평가·웹 시작·commit/push는0이다.

### 구현과 기준

- `src/scenarios/five_behavior_selection.py`: 원본 로그를 float32→float64로 읽어 실제 환경과
  같은 현재 상태에서 production route/candidate 함수를 호출하는 사전 필터. `at_frame`은
  원본 전체를 복사한 뒤 reset 시작 인덱스만 지정한다. ID·timestamps·지도·차량·모든 프레임을
  보존하고 미래 로그를 정책 관측에 넣지 않는다. 초기화/관측/충돌 검사를 대신하지 않는다.
- `scripts/reselect_sac_five_behavior.py`: `screen`과 실제 Waymax `verify`를 분리하고
  원본/소스 SHA·이전 screening·시작 프레임·탈락 이유·고유 장면 수·manifest를 저장한다.
  표준 인공 STOP 목표를 주입하지 않는다. 기존 스크립트/manifest를 덮어쓰지 않는다.
- STOP 검색은 신호/정지표지/현재 차로 앞 정지 차량을 구분한다. 정체 검색의 앞차 속도
  ≤0.5m/s는 새 **자료 분류용 초기 기준**이며 사용자 성능 기준 채택이나 운전 규약 변경이 아니다.
  목표까지 설정 감속2m/s²의 필요 거리(기존1m 오차)가 있어야 적격 분모로 센다.
  unknown 신호와 일반 이동 장애물 STOP 후보는 분류 기록에 남기되 정체/유효 신호 정지로 세지 않는다.
- `tests/five_behavior/test_selection.py`: 원본 보존·프레임 범위/유효성·현재 신호 전환·움직이는
  장애물/정지 앞차 분리·probe 주행 금지·기존 split_v2 고정 예시를 검사한다.
  실제 실행 `python -m pytest -q tests/five_behavior/test_selection.py`: **5passed**.
  NumPy2의2차원 `np.cross` deprecation warning5개가 있었고 실패/skip은 없다.
  저장 로그 `outputs/sac_five_behavior_reselect_20261122_analysis/unit-tests.log`.
  최초5개 검사 뒤 split 검사를 기존 index의 고정 예시로 바꾸고 같은5개를 재실행했다.
- `docs/architecture/five-behavior.md`: 새 명령·manifest·시작 프레임/STOP 분류와 한계를 추가했다.
  기존 합성68/68 결과는 과거 실행으로 유지하며 이번에 재실행하지 않았다.

코드 기준은 branch `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`·미커밋이다. 각 실행 당시 새 소스 SHA는
각 report에 있다. 기존 환경/검사/학습 소스는 이번 작업에서 변경하지 않았다.

### 검색 범위와 실제 명령

원본 로컬 `${WOMD20_ROOT}`의 전체1,000 shard 중
기존 index가 있는0~199번200 shard만 사용했다. 2초 간격, 원본 잔여 tick60 초과의 시작점이다.
다음4개 탐색을 합치되 같은 scene/frame은 중복 제거했다.

| 로컬 출력 접두사 `outputs/sac_five_behavior_reselect_20261122_` | 범위 | 개별 검색 scene / frame |
| --- | --- | ---: |
| `screen_000_019` | shard0~19: 과거 합류/교차로 제외 + route 후보 | 166 / 1,162 |
| `screen_020_199` | shard20~199: 같은 기준 | 1,719 / 12,033 |
| `screen_all_000_019` | shard0~19: 모든 개발 레코드 | 1,323 / 9,261 |
| `screen_validation` | shard0~199: 모든 개발 validation 레코드 | 1,429 / 9,998 |

각 실행은 `SCREEN_COMPLETE`, exit0이다. 총합은 위 행을 단순 합산하지 않는다.
**중복 제거한 train2,730 + validation1,429 = 4,159 고유 scene, 29,108 scene/frame**이다.
그중 route 사전 필터 통과662 frame, 탈락28,446 frame이다. 전체 WOMD 전수 조사나 무작위
표본은 아니다. 고유 scene은 split_v2의 scene ID 기준이며 물리/시간 중첩 미확인 한계는 유지한다.
독립 hash-test raw를 행동 후보로 검사하지 않았다. 원본 shard 순차 읽기 중 통과한 비선택
레코드는 protobuf/행동 검사 없이 건너뛰었다.

실제 실행 기본형(실제 Python은 `"${CONDA_PREFIX}/bin/python"`):

```bash
python scripts/reselect_sac_five_behavior.py screen \
  --root "${WOMD20_ROOT:?set_womd20_root}" \
  --prior-inventory outputs/sac_readiness_20261116/inventory \
  --start-shard 0 --shards 20 \
  --output outputs/sac_five_behavior_reselect_20261122_screen_000_019
```

두 번째는 `--start-shard 20 --shards 180`, 출력 `screen_020_199`로 실행했다.
세 번째는 첫 명령에 `--all-development`, 출력 `screen_all_000_019`로 실행했다.
네 번째는 원본 `screen-*.json`에서 validation 행만 그대로 추출한 로컬 파생 index
`outputs/sac_five_behavior_reselect_20261122_analysis/validation_prior`를 `--prior-inventory`에
지정하고 `--start-shard 0 --shards 200 --all-development`, 출력 `screen_validation`으로
실행했다. 파생 index는 parent SHA를 포함하며 원본 raw나 split을 바꾸지 않았다.
각 stdout/stderr는 출력 디렉터리명 뒤 `.log`를 붙인 형제 파일로 저장했다.

### 실제 환경 초기화 확인

```bash
python scripts/reselect_sac_five_behavior.py verify \
  --reports outputs/sac_five_behavior_reselect_20261122_screen_000_019/report.json \
    outputs/sac_five_behavior_reselect_20261122_screen_020_199/report.json \
    outputs/sac_five_behavior_reselect_20261122_screen_all_000_019/report.json \
    outputs/sac_five_behavior_reselect_20261122_screen_validation/report.json \
  --limit-per-mode-split 20 \
  --output outputs/sac_five_behavior_reselect_20261122_reset_final
```

CPU·seed0, 실행22:18:56.260~22:20:16.133 KST. mode/split별 최대20 고유 장면을 우선 선정해
69고유 scene의73개 시작점에서 실제 reset/action mask를 검사했다. **73개 모두 초기화 통과,
탈락0·사전 필터와 불일치0**다. 한 시작점에서 다른 행동도 함께 열리므로 mode별 집계는20을
넘을 수 있다. 상태 `INSUFFICIENT_MODE_COVERAGE`, exit1은 MERGE 부재 판정이며 crash가 아니다.
아래 mode별 분모는 중복되지 않는 scene 수이며 행동끼리는 중첩될 수 있다.

| 행동 | 사전 필터 train / validation | 실제 reset 확인 train / validation |
| --- | ---: | ---: |
| KEEP | 172 / 57 | 42 / 27 |
| FOLLOW | 136 / 39 | 39 / 22 |
| MERGE | 0 / 0 | 0 / 0 |
| AVOID | 6 / 2 | 6 / 2 |
| STOP: 실제 정체 | 15 / 3 | 15 / 3 |

새 AVOID8개·정체 STOP18개는 모두 실제 reset까지 확인했다. 이는 명령 후보 적격성이지
경로 실행/완주/안전 주행을 증명하지 않는다. 기존 KEEP/FOLLOW59/8 목록은 보존했고 이 표는
이번 새 검색/초기화 범위다. 첫20 shard의 pilot reset7회 결과도 별도 `reset_pilot/`에 보존하며
최종73회와 합쳐 독립 장면 수를 늘리지 않는다.

STOP18개는 전부 `TRAFFIC_QUEUE`이고 신호/정지표지 정지는0이다. 시작 속도≤0.5m/s9개,
그보다 빠른9개로 나뉜다. 별도 원본 로그 주석에서16개는 속도≤0.2m/s가10 frame 이어지는
정지를 관찰했고, **14개(train12/validation2)**는 그 뒤 속도>1m/s·정지 위치에서2m 초과
이동을 관찰했다. 나머지는 로그 안에서 해당 정지/재출발 쌍을 확인하지 못했다. 이 주석은
미래 원본 로그를 읽은 자료 분석이며 정책 관측/보상에 넣지 않았고 SAC 재출발 성능으로 세지 않는다.
단순 움직임 시점의 초기 내부 요약은 `summary_motion_only.json`에 보존했고, 최종
`summary.json`은 반드시 정지를 확인한 뒤 재출발을 세도록 구분했다.

로컬 최종 산출물:

- `outputs/sac_five_behavior_reselect_20261122_reset_final/manifest.json`, SHA256
  `f8be542b78cc22bb291de9b7201093aaf4879093d595dc7e22de0f2108cc24a2`.
- 같은 디렉터리 `report.json`, SHA256
  `872ec37f5686bab09b10a5fc2130bd64d4cf1c93c48c22fbe02beb946ed8a8e4`.
- `outputs/sac_five_behavior_reselect_20261122_analysis/summary.json`: 네 검색 중복 제거,
  stage별 분모·최종 coverage·STOP 원본 로그 주석과 입력 report SHA.
- 같은 디렉터리 `merge-full.json`: 실제 production MERGE 분기 추적. 229고유 scene의
  route 통과662시점을 조사해 가까운 물리 연결 없음722회, 이웃 구간 밖1,184회,
  횡이동 가능 길이 부족189회, 유효 점선 경계 없음51회, 이웃/기록된 gate 없음43회를 기록했다.
  이 수치는 **이웃별 분기 횟수**이며 고유 scene이나 성공/실패 episode 수가 아니다.
  `audit_neighbors.py`는 실제 함수의 line event만 관찰했고 조건을 바꾸지 않았다.

### 남은 문제와 재개 지점

MERGE는 현재 지도 연결/경계 조건을 만족하는 명령 후보를 확보하지 못했다. 전체29,108시점의
주요 route 탈락은 경계 연결 모호6,640·짧거나 모호한 route5,966·시작 corridor 부재4,588·
경계 coverage 부족4,484회다. 필터 통과662시점의 MERGE 단계도 위 gate에서 제외됐다.
**WOMD 전체에 합류가 없다는 결론이나 안전 기준을 낮춰야 한다는 결정은 아니다.**
다음은 실제 합류 후보의 원본 지도와 현재 `build_route`/`_neighbors(MERGE)`가 요구하는
연결·잔여 경로·경계 조건을 대조하고, 데이터 추가 탐색과 구현의 지원 범위 보완 중 무엇이
필요한지 구분하는 것이다. 신호/정지표지 STOP도 접근로 route 구성과 함께 별도 확보해야 한다.
설계/ODD 변경은 이번 재선별에 섞지 않았으며, 7후보 공동 학습 runner 연결·학습은 계속 미완료다.

새 manifest는 `five_behavior_scene_manifest_v1`로 mode/start_frame/raw SHA를 갖는다.
기존 fixed-provider loader에 그대로 넘기지 않고, 다음 공동 수집기가 `at_frame`과 원본 SHA/
split/현재 mask를 확인해 읽도록 연결해야 한다. 이전 replay를 이어 붙이거나 합성 장면으로
빈 MERGE 분모를 채우지 않는다. 이번 bounded 재선별/분석 프로세스는 모두 종료했다.
별도 실행 `outputs/sac_five_behavior_reselect_screen_full_20261122`는 이번 에이전트가
시작한 프로세스가 아니며 중단하거나 이 결과에 합산하지 않았다.

노션 첫 화면/02/03/04에 실제 확보 수·MERGE/신호 STOP 미확보·공동 학습 연결 중단·재개 지점을
반영하고 다시 읽어 확인했다. 이전 실패/68PASS/초기67개 inventory 기록과 기존 하위 페이지/
링크를 유지했다. 04의21:56 중단 절은 이전 기록으로 표시하고 새 현재 상태를 맨 앞에 뒀다.
최종 reset 보고서의 소스18개 SHA가 현재와 모두 일치하고, manifest161행의 raw cache SHA,
manifest에 기록된 report SHA가 모두 일치함을 확인했다. test split 행은0이다.
마지막 `git diff --check`도 통과했다. 수정한 노션 URL은 이 기록 상단의 기존 첫 화면/02/03/04다.

## 2026-11-22 MERGE 미선별 원인 수정·지도 STOP 확보 작업

사용자가 MERGE 미선별 원인 해결과 신호/정지표지 STOP 확보, Waymax/V-Max의 사용자 시나리오
구성 가능 여부를 함께 확인하도록 지시했다. 아래는 앞선22:23 재선별과 다른 코드/검색 범위다.
기준 branch `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`, 변경은 미커밋이며 commit/push0이다.
기존 다른 작업 트리 변경은 보존했다. 학습/성능 rollout/웹 시작0이다.

### 문헌과 공식 코드 확인 (22:47 KST 기록, 이후 구현 결과와 구분)

- [Waymax 논문 §3–4](https://arxiv.org/html/2310.08710v1)는 실측 지도·로그 중심의
  data-driven simulation을 설명한다. 그러나 [공식 reset 구현](https://github.com/waymo-research/waymax/blob/main/waymax/env/base_environment.py)은
  `SimulatorState`를 입력받는다. 데이터 형태와 지도·궤적·신호 일관성을 맞춰 사용자 상태를
  구성할 수 있다는 것은 이 API에 근거한 구현 가능성 판단이다. 임의 도로망의 내장 편집기나
  자동 현실성 보장을 의미하지 않는다.
- [V-Max 논문 §3.2–3.3](https://arxiv.org/html/2503.08388v1)은 ScenarioMax의 여러 실측
  데이터셋 변환, 초기 궤적 perturbation, ReGentS를 이용한 주변 차량 adversarial 변형을
  설명한다. [공식 코드](https://github.com/valeoai/V-Max)도 함께 확인했다. 새 도로 생성,
  기존 지도 위 상황 변형, 다른 실측 자료의 변환을 구분해야 한다.
- 따라서 “Waymax에서는 다른 시나리오를 전혀 만들 수 없다”는 결론은 부정확하다.
  기존 `tests/five_behavior/scenes.py`도 직접 구성한 Scenario를 실제 Waymax에 넣는
  합성 fixture이며, 실측 WOMD 장면 확보나 주행 성능의 근거가 아니다.
- [WOMD 지도 proto](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/map.proto)의
  `interpolating`은 두 차로 사이 연결 구간 표시다. 교차로와 동의어가 아니다.
  `StopSign.position`은 표지 위치이므로 이를 차로에 투영한 정지 목표는 노면 정지선의 proxy다.
- 사용자 “전체를 확인해도 없으면 한계로 기록”은 조건부 방침이다. 새 자료에서 원본 신호/표지와
  실행 가능한 후보를 발견했으므로 WOMD 전체 부재나 시뮬레이터 생성 불가능을 한계로 주장하지
  않는다. 미확보 부분은 실제 검색 범위·지도 정보·현재 ODD 및 실행/성능 미검증으로 기록한다.
  합성 증강 도입은 별도 설계 제안이며 이번에는 실측 bytes를 변형하지 않았다.

### 구현과 단위검사 (23:05 KST 기록)

- `src/environment/five_behavior/routes.py`: 기존 긴 route 우선, 실패 시 지도 양쪽 경계가
  확인되는 연속 구간과 명시적인 짧은 목적지(시작 후≥30m·목적지 차체 포함) 사용.
  경계 충돌/누락을 채우지 않고 구간을 분리한다. 단일 진입/진출이며 경계가 확인되는
  interpolating 연결 구간만 제한적으로 지원한다. 데이터 기반 짧은 목표는 기존 긴 목적지와
  다른 지원 범위다. 모든 교차로 통과를 지원하게 된 것이 아니다.
- `merge_join`은 두 인접 차로의 단일 진출 chain을 따라 실제 공통 후속 차로를 확인한다.
  기존80m/연결점1m·점선·횡이동 길이·예측 간격을 유지한다. target에 투영한 목적지의 차체가
  지도 밖이면 후보를 거절한다. 첫 실제 후보는 2초 검색에서 누락됐으나 frame57에서 발견했다.
- `environment.py`: 후속 차로의 신호/표지를 접근 구간에 연결한다. 신호는 단일 후속 연결과
  실제 stop_point 위치를 확인한다. 공통 정지표지는 모든 진출 차로에 적용될 때만 분기 전에도
  상속한다. 개별 방향 신호/표지를 다른 분기에 전파하지 않는다. current frame만 읽는다.
- `scripts/inspect_sac_behavior_contexts.py`: route 필터 이전의 실제 신호/표지/합류 단서와
  native 후보를 구분해 조사한다. `--eligible-only`, `--kinds`, frame 간격을 명시한다.
- `scripts/inspect_sac_merge_topology.py`: ego 인접 수렴 차로를 원본 지도에서 찾고,
  현재 ODD·route·candidate 탈락을 기록한다. 속도 제한을 낮춰 합류 수를 늘리지 않는다.
- `scripts/reselect_sac_five_behavior.py`: `rescreen`은 저장 raw bytes의 SHA·ID·split을
  확인한 뒤 현재 코드로 후보를 새로 계산한다. 이전 소스 변경 무효화 기록의 label은 재사용하지
  않는다. source 자체의 전체 재검색이 아니라 저장된 scene/frame에 한정된다.
  `verify`는 STOP 하위유형별 장면을 포함한다.
- 기본 fixed KEEP/FOLLOW 환경·공통 swept 검사·PD·보상 수치는 이번에 바꾸지 않았다.
  baseline `outputs/sac_merge_stop_20261122_baseline/`, 탐색 중간 소스
  `outputs/sac_merge_stop_analysis_20261122/source_v2/`를 보존했다. 해당 geometry/config
  baseline SHA와 현재 파일이 동일함을 확인했다.

실제 명령:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python -m pytest -q \
  tests/five_behavior/test_routes.py tests/five_behavior/test_selection.py \
  tests/five_behavior/test_logic.py tests/environment/test_womd_geometry_parity.py
```

**22passed, NumPy2 경고10, 실패/skip0**(4.71초).
로그 `outputs/sac_merge_stop_unit_tests_final_20261122.log`.
AST6파일과 `git diff --check` 통과. 초기 단위검사는1failed/8passed였으며 새 fixture의 STOP
목표가 기존60m 범위를 벗어난 문제였다. fixture를 범위 안으로 수정한 뒤9passed, 이후 새
공통 표지/기존 로직 회귀를 합쳐22passed로 확인했다. 최초 실패 로그도 보존한다.
사용자가 직접 실행했던 합성68/68은 수정 전 이력이며 이번에 전체 통합 검사를 재실행하지 않았다.

`outputs/sac_merge_stop_analysis_20261122/spot_reset.json`은 CPU·seed0, 실제 원본
`21f584ad2dd5d7b8` frame57 MERGE와 `d73b960662977609` frame62 신호 STOP의
실제 reset 및 `select` 명령 수락을 확인한다. 각각 COMMITTED/EXECUTING, tick0이다.
합류 완주·정지/재출발·주행 안전 성능은 확인하지 않았다. 원본 해시와 소스 해시를 report에
저장했다. `map_evidence.png`는 실제 현재 지도·차량의 정적 그림이며 rollout/GIF가 아니다.

### 검색 범위·후속 실제 초기화 결과 (23:13 KST 집계)

원본 로컬 `${WOMD20_ROOT}`는 유지했다. 탐색마다
raw SHA, 코드 SHA, split_v2, frame을 기록한다. source가 변경된 과거 탐색은
`INVALIDATED_SOURCE_CHANGED`로 보존하고 현재 `rescreen` 통과 자료만 실제 reset에 넣었다.
독립 hash-test는 scene ID 분류 후 행동/상태 검사에서 제외했다. shard 순차 읽기 중 바이트가
통과한 것과 test 주행/성능 평가를 구분한다. 전체 train의 모든 시점을 전수 검사한 것은 아니다.

| 탐색 | 범위/분모 | 결과와 제한 |
| --- | --- | --- |
| 전체 행동 사전 선별 v2 | shard0~19의 개발1,323레코드·9,261시점, 2초 간격 | route 통과 자료를 보존. 실행 중 후속 STOP/목적지 수정으로 source 무효화; 현재 코드로 다시 검사 |
| 실제 인접 합류 지도 조사 | shard0~19:1,323개발 레코드/485단서시점;20~199:11,426레코드/4,215단서시점 | 점선/간격/ODD 전의 지도 단서이며 실주행 성공 아님. 후자는 source 변경 무효화, 현재 코드 정밀 검사로 분리 |
| 첫20 shard 합류 정밀 조사 | 단서33scene·4,503시점,0.1초 간격 | 원본21f584ad2dd5d7b8의6시점에서 MERGE. source 변경으로 무효화된 label은 직접 사용하지 않고6시점을 현재 코드로 rescreen |
| 추가 합류 정밀 조사 | shard20~199 단서10scene·427시점 | 현재 코드 route 통과231시점, MERGE0. 타깃 경계/영역 실패를 기록 |
| 추가 validation 합류 지도 조사 | shard200~999의 개발validation5,599레코드·1,929단서시점,2초 간격 | COMPLETE. train/test 행동 검사 제외. 이로써 로컬1,000 shard 범위의 개발validation을 탐색했으나 모든0.1초 시점 전수 검사는 아님 |
| validation 정밀 재검사 | 위 자료 중 현재 경로·점선/잔여구간 단서가 있는3scene·410시점 | 현재 코드 route 통과77시점, MERGE0. 목표 경계/영역/목적지·현재 간격 제약 유지 |
| 신호/정지표지 STOP | shard0~149·9,596개발 레코드,1초 간격 | 각 유형 train3/validation3을 찾은 시점에서 종료. 원본 단서 검색 후 native 후보와 감속 거리 조건 확인, 총12scene 현재 코드 rescreen |

초기20-shard 전체 행동 탐색은 cache 보완 전에59.3초/626시점에서 중단했고 기록을 보존했다.
초기 비최적화 원본 단서 탐색과 재시작 v3도 후속 STOP 전용 탐색으로 대체해 중단했다.
v2 inspector는 KeyboardInterrupt 후 RUNNING을 남기는 문제가 있어 실제exit130 확인 후
INTERRUPTED로 정정하고 이전 report를 별도로 보존했다. 현재 CLI는 중단 시 nonzero exit를
반환한다. 완료/실패/중단/소스 무효화 기록을 모두 PASS로 합치지 않는다.

실제 reset은 두 단계에서 **51회 모두 통과**, 탈락0·사전 필터 불일치0이다.
동일 scene/frame 중복을 제거한 **47개 시작점·44고유 scene**으로 모았다. CPU·seed0,
첫 단계23:03:42.344~23:04:21.136 KST(39회), 두 번째23:05:33.385~23:05:44.720(12회).
별도의 앞선 spot reset2회는 이51회 분모에 합산하지 않는다. 원본 raw를 바꾸지 않았고
policy step·learning update0, 모델/checkpoint 사용0이다.

| 최종 검증 목록의 행동/하위유형 | train 고유 scene | 개발validation 고유 scene |
| --- | ---: | ---: |
| KEEP | 26 | 18 |
| FOLLOW | 15 | 13 |
| MERGE | 1 | 0 |
| AVOID | 5 | 3 |
| STOP 전체 | 15 | 11 |
| STOP 정체 | 5 | 5 |
| STOP 신호 RED | 8 | 3 |
| STOP 정지표지 | 3 | 3 |

이는 제한된 검증 목록이며 전체 확보 가능한 학습 풀 수가 아니다. 한 장면이 여러 행동 및
서로 다른 시작 시점의 STOP 하위유형에 중복 포함될 수 있어 표를 단순 합산하지 않는다.
기존KEEP/FOLLOW59/8,22:23의73reset/69scene 목록과 원래 실험 결과는 별도 보존했다.
현재 최종 상태 **INSUFFICIENT_MODE_COVERAGE**는 MERGE validation0 때문이며 실행 오류가 아니다.
MERGE train1은 합류 접근 중 목표 차로 이동 명령이 가능한 실제 장면이지 일반화 성능의 분모가
아니다. 지도 경계가 부족한 합류까지 지원하거나 물리적 연결점을 통과했다고 주장하지 않는다.

최종 로컬 산출물:

- `outputs/sac_merge_stop_verified_20261122/report.json`, SHA256
  `4774cc48ee48b3f518c286a6ed3edf4f74365c242528175ac212f961e97bcccb`.
- 같은 폴더 `manifest.json`(115개 mode/start 행), SHA256
  `49bf22be0e7cfbc20c2a9f2a53a512de3f65ca2b037ac24f9619174bdf3d92f6`.
- manifest→report SHA, 모든 raw cache SHA를 재확인했다. scene ID 기반의 drive/시간 중첩
  미확인 한계는 그대로 유지하며 개발validation을 독립 test로 부르지 않는다.
- `outputs/sac_merge_stop_analysis_20261122/assemble_verified.py`: 두 완료 reset 결과를
  현재 source SHA와 대조해 중복 제거/합산하는 코드. simulator 실행은 하지 않는다.

주요 재현 명령(출력 폴더는 새 이름 사용):

```bash
python scripts/inspect_sac_merge_topology.py \
  --root "${WOMD20_ROOT:?set_womd20_root}" \
  --start-shard 200 --shards 800 --splits validation \
  --output outputs/sac_merge_topology_validation_200_999_20261122

python scripts/inspect_sac_behavior_contexts.py \
  --root "${WOMD20_ROOT:?set_womd20_root}" \
  --start-shard 0 --shards 200 --per-kind-split 3 --eligible-only \
  --frame-stride 10 --kinds SIGNAL_RED STOP_SIGN \
  --output outputs/sac_stop_contexts_20261122

python scripts/reselect_sac_five_behavior.py rescreen \
  --reports outputs/sac_stop_contexts_20261122/report.json \
  --output outputs/sac_stop_native_rescreen_20261122

python scripts/reselect_sac_five_behavior.py verify \
  --reports outputs/sac_merge_stop_rescreen_20261122/report.json \
    outputs/sac_merge_native_rescreen_20261122/report.json \
  --limit-per-mode-split 5 --output outputs/sac_merge_stop_reset_stage1_20261122

python scripts/reselect_sac_five_behavior.py verify \
  --reports outputs/sac_stop_native_rescreen_20261122/report.json \
  --limit-per-mode-split 3 --output outputs/sac_stop_reset_stage2_20261122

python outputs/sac_merge_stop_analysis_20261122/assemble_verified.py \
  --reports outputs/sac_merge_stop_reset_stage1_20261122/report.json \
    outputs/sac_stop_reset_stage2_20261122/report.json \
  --output outputs/sac_merge_stop_verified_20261122
```

정밀 검사 요청 목록의 생성 코드/원본 snapshot은 같은 analysis 폴더의
`build_fine_requests.py`, `build_fine_validation_requests.py`, `fine_requests/`,
`fine_validation_requests/`에 있다. input sha/scope를 포함한 로컬 요청 목록이며 후보 수락이나
전체 데이터 전수 조사로 위장하지 않는다. 첫20-shard source 후보는 `merge_prior_v2/`의
원본 inventory 행과 parent SHA를 보존한 파생 index를 사용했고 최소 횡단 길이는 실제 production
조건으로 재확인했다. 다른 세션의 실행·자료를 독립 장면으로 합산하지 않았다.

### 남은 범위와 다음 작업

1. **MERGE validation 미확보·train1개**를 한계로 유지한다. 현재 지도/ODD 조건과 검색 범위에서
   적격 장면이 부족하다는 뜻이지 WOMD에 합류가 없거나 Waymax에서 합성 시나리오를 만들 수
   없다는 뜻이 아니다. 임의 지도 채움/차로 폭 생성/안전 조건 완화로 숫자를 채우지 않았다.
2. 사용자가 수정판 통합 검사를 직접 실행한다. 원본68/68은 과거 결과이며 새 명령은 아래다.
   학습은 자동 시작하지 않는다.
3. 다음 SAC-side 작업은 새 manifest의 raw SHA/start_frame/명령 mask를 확인하는 loader와
   기존7후보를 `collect_decision`·균형 replay·learner·checkpoint·mode/전환별 평가에 연결하는
   runner다. 부재한 MERGE validation을0성공으로 평균 내거나 임의 synthetic으로 대체하지 않는다.
   실제 명령 주행/정지 후 재출발/물리 합류 완주는 별도 사용자 실행 검증과 성능 평가가 필요하다.
4. PPO는 다른 팀원의 개발 범위라는 별도 handoff 기록을 유지하며 이 작업에서 PPO 모델/runner를
   수정하거나 실행하지 않았다. source 점검·탐색·reset 프로세스는 모두 종료했다.

```bash
conda activate its-merge
python scripts/sac_five_behavior.py verify \
  --platform cpu --output outputs/sac_five_behavior_verify_merge_stop_20261122
```

### 기록 동기화·최종 인계 확인

Notion의 지정 첫 화면과01/02/03/04 기존 페이지를 갱신하고 저장 후 다시 읽었다.
연구 근거, 구현 변경,51reset/47시작점/44scene와 MERGE validation0, 최신 manifest/다음 명령이
반영됐으며 이전 실험 결과·별도 PPO/SAC handoff 기록이 보존됐음을 확인했다. 다른 채팅의
“재선별 확정 대기” 문장은 현재 목록을 참조하도록 해당 항목만 갱신했다.

- 첫 화면: https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- 연구 근거: https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525
- 구현: https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- 결과: https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- 다음 작업: https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32

최종 source/report/raw SHA와 test 미포함을 다시 확인했다. 사용자 검증용 새 출력 경로는
아직 생성되지 않았고 학습/정책 rollout은 실행하지 않았다. STOP 탐색 실행 당시 inspector
코드는 `outputs/sac_merge_stop_analysis_20261122/inspect_contexts_stop_run.py`에 보존했다.
그 뒤 CLI의1000-shard 범위/중단 exit 상태만 정리했으며 최종 raw 재선별·reset 소스 해시는
계속 일치한다. 모든 이번 탐색/reset PID가 종료됐음을 확인했다.

## 2026-11-22 사용자 수정판 통합 검사 결과 — 78/78 PASS

사용자가 직접 실행한 결과를 보고했고, 에이전트는 저장된 report.json·pytest.xml을 읽어
확인했다. 이번 에이전트는 테스트/Waymax/학습/성능 평가를 재실행하지 않았고 실행 코드를
수정하지 않았다. 결과 기록과 다음 단계 상태만 갱신했다.

- 실행23:19:49.290~23:20:22.082 KST, CPU, `its-merge` Python.
- pytest78개 모두 통과, 실패0·오류0·skip0. pytest32.626초, wrapper33.471초.
- 구성: integration14·logic4·routes5·selection5·planning contract22·기존환경28.
  이전68개 대비 추가10개는 경로5·선별5 검사다.
- 사용자 출력의 경고10개는 `src/scenarios/five_behavior_selection.py:79`의2차원
  `np.cross` 사용에 대한 NumPy2 DeprecationWarning이다. 실행 실패가 아니며 추후
  호환성 정리 항목이다. 이번에는 경고 제거를 위해 코드를 바꾸거나 재검증을 요구하지 않았다.
- report에 기록된 소스40개와 configuration SHA가 현재 파일과 일치한다. 원본 소스 목록에는
  `src/scenarios/five_behavior_selection.py`가 포함되지 않으므로 전체 import 의존성의 완전한
  fingerprint라고 주장하지 않는다. 해당 파일의 현재 SHA
  `678740098b4a372e0772545b251e862924a6cd4321d4c898c6b55e02e7d30e2f`는 직전 실제 reset
  보고서의 기록과도 일치한다. 실행기 소스 추적 범위 보완은 후속 정리 항목이다.
- 현재 branch `feature/yuntae-sac-training`, 기준 HEAD
  `34a300b883906bfe30d8e1cd4fd3c62594bf4447`·기존 구현 변경 미커밋.
  report는 HEAD 자체를 저장하지 않으므로 이 SHA는 확인 시점의 코드 기준이며 실행 시점의
  커밋 메타데이터를 새로 만들어 report에 넣지 않았다.

사용자 실행 명령:

```bash
python scripts/sac_five_behavior.py verify --platform cpu \
  --output outputs/sac_five_behavior_verify_merge_stop_20261122
```

로컬 산출물:

- `outputs/sac_five_behavior_verify_merge_stop_20261122/report.json`, SHA256
  `146f32d5a0fdd73f2ebc7becb0f107a7c3abd91c52abb15d49a107e6f4f8efed`.
- 같은 폴더 `pytest.xml`, SHA256
  `db4940500da211d2a7132abdc4bce846735f5dd999acc7503103d28aeb6123a6`.
- configuration SHA256
  `7de14799439fbc3dfe9e4600e9c64461f7a2fc7de47e4154633be4af424c91ca`.

범위는 `FIVE_BEHAVIOR_SYNTHETIC_INTEGRATION`이다. 실제 Waymax에서 검사용 경로로
명령·경로 검사·PD·실제 step·STOP 전환·보상/경험 저장 연결을 확인했다.
`qualified=false`, `performance_evaluation=false`, `training_started=false`다.
합성 통합 검증의 step과 실측 데이터51reset, 학습된 정책의 성능 평가를 섞지 않는다.

**수정판 통합 검증은 완료**다. 같은 코드를 다시 검사할 필요 없이 다음 개발 단계로 넘어갈
근거가 마련됐다. 다음은7후보와5행동 공동 학습 runner·manifest loader·균형 수집·학습·
checkpoint·행동별/전환별 평가 연결이다. MERGE 실측 train1/validation0은 그대로이며,
실측 기반 MERGE 상황 증강 생성기는 아직 구현하지 않았다. 사용자 질문과 기술적 가능성
설명을 증강 방식의 확정/구현 완료로 바꾸지 않는다. 자동 학습·예산 확대는 하지 않았다.

이번78/78 결과는 지정 Notion 첫 화면·03실험 결과·04다음 작업에 반영하고 다시 읽어
완료 상태·MERGE validation 부족·이전 결과 보존을 확인했다. 다음 작업의 수정판 통합 검사
대기는 완료로 갱신했다. 갱신 대상 URL은 위 기록 동기화 절의 동일 기존 페이지다.

## 2026-11-22 23:29 KST 우선순위 확인 — 증강 생성기는 후순위

사용자가 학습용 증강 생성기는 나중으로 미루고 다음이 기존7후보와5행동 공동 학습 실행기
연결인지 확인했다. 현재 상태상 그 순서가 맞다고 안내했다. 증강 생성기 구현을 먼저 진행하지
않는다. 다음 산출물은 manifest/start_frame/raw SHA/mask, 명령·목표와7후보, 실제 경험 수집·
행동별 보상·균형 replay·SAC update·checkpoint/재개·평가를 연결한 사용자 실행 명령이다.
현재 통합78/78은 완료했고 MERGE 실측 train1/validation0은 여전히 한계다.
이번은 우선순위 기록/정적 확인이며 새 구현·테스트·학습·주행·웹·commit/push는 실행하지 않았다.
branch feature/yuntae-sac-training / HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447,
기존 작업 트리 미커밋. Notion 지정 첫 화면·01결정·04다음 작업의 우선순위를 함께 갱신한다.

## 후속 — 7후보·5행동 공동 학습 실행기 연결

사용자의 후속 구현 요청에 따라 공동 학습 loader/collector/runner·checkpoint/resume·행동별
개발 평가와 사용자 실행 명령을 추가했다. 기존7후보 선택·검사/PD는 유지한다.
구현·최종 단위22개/별도 SAC checkpoint 수학 회귀·실측 입력 확인 결과와 실측 실행 미확인 범위는
[새 작업 기록](sac-five-behavior-joint-20261122.md), 명령은
[실행 가이드](../architecture/five-behavior-training.md)를 따른다.
실측 정책 주행/본 학습은 사용자 실행 대기이며 이전78/78을 새 실행기의 실측 성능 근거로 쓰지 않는다.
