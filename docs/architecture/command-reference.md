# 현재 SAC 명령 경로 생성기

현재 `preppo-20261202` 인계 후보는 기존 Framework의 `planning` 역할 안에서
아래 정식 구현을 사용한다. 새 동작을 추가하거나 개선할 때 이 파일을 수정한다.
같은 기능의 새 버전 Python 파일이나 상속 클래스를 추가하지 않는다.

| 수정하려는 기능 | 정식 파일 |
| --- | --- |
| 생성 순서·상태·재시도·정지 경계 보정·최종 기록 | `src/autonav/planning/references/command_reference.py` |
| 목표 속도·주행 거리·앞뒤 차량 제약·PD 응답을 고려한 거리 계산 | `src/autonav/planning/references/longitudinal.py` |
| 거리로부터 XY 경로 생성·저속 정렬·차로 변경/회피·공간 잔차 | `src/autonav/planning/references/lateral.py` |
| 정지 목표까지 거리·뒤차 여유·경로/가상 PD 차량의 STOP 경계 초과량 | `src/autonav/planning/references/stop.py` |
| 설정 선택과 후보 보정 순서 | `src/autonav/planning/fan/configuration.py` |

기존 `sac_lateral_profile.py`, `sac_pd_corridor_lateral.py`, `sac_predictive_progress.py`,
`sac_next_anchor.py` 등 서로 다른 수치 계산·예측·제약 기능은 유지한다.
이 파일들을 하나의 거대한 구현으로 합치지 않는다. PD 자체는 `control/pd.py`,
안전 판정은 `safety/trajectory.py`, Actor는 `planning/sac/`에서 수정한다.
이번 구조 변경에서는 해당 알고리즘·수치 기준을 바꾸지 않았다.

## 선택과 실행

현재 설정의 `command_reference=pd_map_bounded_avoid_v1`와
`keep_progress_bounds=checker_forecast_v1` 조합은 `CommandReference`를 선택한다.
설정 값과 출력의 기존 버전 문자열은 과거 설정/결과 해석을 위해 유지한다.
이 문자열이 버전별 Python 상속을 실행한다는 뜻은 아니다.

이전에는 `KeepForecastReference`에서 38개 클래스의 상속 관계를 따라 구현을 찾았다.
현재 본체는 `CommandReference` 한 클래스이고 기존 버전 경로 생성기 모듈에 의존하지 않는다.
진행 순서는 다음과 같다.

1. 명령/경로 연속 상태와 실제 자차 상태로 목표 속도·주행 거리를 계산한다.
2. 종방향 프로파일과 횡방향/정지 형상을 조합하고 기존 SAC 잔차를 적용한다.
3. traffic STOP의 경로/가상 PD 경계 초과를 기존 횟수·기준으로 보정한다.
4. 정지 구간 정렬과 생성 모델이 일치하는지 검사하고, 기존 반복·순환 시 복귀 규칙을 적용한다.
5. 후보 보정기와 7개 fan 후보의 기존 안전 검사 및 PD 실행으로 이어진다.

외부 보정기는 기존 순서대로 본체의 `make_distances`, `make_points`, `desired_speed`,
`residual_offset` 등을 일시적으로 교체한다. 이 공개 메서드를 제거하거나 내부에서 우회하면
정지·잔차·지도 끝 조건이 달라질 수 있다. 상태 초기화 위치, 보정 순서와 검사 호출을 보존한다.

`configuration.py`가 만드는 바깥쪽→안쪽 구조는 다음과 같다. 실행 시 각 보정기의
위임 전후 처리 순서가 모두 의미를 가진다.

```text
FiniteMapReference
  → NextAnchorReference
  → FOLLOW 잔차 검사 → KEEP 잔차 검사 → AVOID 잔차 검사 → STOP 잔차 검사
  → StopCorridorReference → StopFeasibilityReference → ResidualSpeedBudget
  → CommandReference
```

## 과거 구현과 검증

과거 생성기39파일과 버전 registry는 2026-12-05 현재 개발 경로에서 제거했다.
공통 기능은 위 정식 구현에 남아 있고 과거 코드/설정은 Git과 로컬 보관본으로 복원한다.
`tests/fixtures/command_reference_baseline.json`은 제거 전111개 경계/상태와 지도 끝2조건의
출력이다. 과거 구현을 테스트 의존성으로 유지하는 대신 이 고정 기준과 비교한다.
[복원·검증 기록](../records/framework-final-20261205.md)을 따른다.

상속을 없앨 때 모든 이전 메서드를 연결한 것은 아니다. 현재 호출에서 실제로 선택되는
구현을 유지했다. 주요 구분은 다음과 같다.

- 잔차는 `HorizonResidualReference`의 전체 구간 균일 감쇠가 최종 구현이므로 그보다
  앞선 저속 STOP 점별 감쇠를 추가로 적용하지 않는다.
- 목표 가속도는 `StopReserveReference`가 기본 PD 목표로 되돌린 상태다.
  앞선 `StopTrackingReference`의 별도 목표 제동을 다시 활성화하지 않는다.
- 현재 AVOID는 시간별 앞뒤 차량 envelope로 거리를 계산한다. 이전 정적 거리 한계와
  4m/s³ 보정 예산을 다시 중첩하지 않는다. MERGE의 기존4m/s³ 예산은 유지한다.
- traffic STOP의 최종 거리 계산은 안정된 목표 구간·뒤차 제약을 사용한다.
  이전 버전의 목표 여유를 누적해서 더하지 않는다. 경계 초과 보정과 정지 정렬의
  반복 순서 및 modifier가 임시 교체하는 메서드는 유지한다.

이전 상태에서 동작하지 않던 계산을 활성화하는 것은 구조 리팩토링이 아니므로
별도 동작 변경과 검증 대상으로 다룬다.

기존 모델은 당시 소스에서 복원한다. 새 코드로 모델이 이관됐다고 간주하거나
checkpoint의 소스 해시를 바꾸지 않는다. 현재 후보는 주행 성능 합격 모델이 아니다.

검증 진입점은 `tests/reference_baseline.py`, `tests/reference_edge_cases.py`,
`tests/five_behavior/test_current_reference.py`다. 기본 입력, 경계/전환 입력,
기록된 지도 끝 재출발 입력을 구분해 검사한다. 기준 출력은 덮어쓰지 않는다.
합성/고정 상태의 동등성은 전체 WOMD 성능·실제 팀원 PPO 연결 검증과 별도다.

[1단계 기준 확보](../records/canonical-refactor-baseline-20261204.md)와
[2단계 구현 기록](../records/reference-consolidation-20261204.md)을 함께 확인한다.
