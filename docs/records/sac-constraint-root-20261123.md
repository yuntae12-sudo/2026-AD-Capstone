# AVOID 제약·보간의 근본 원인 분석과 승인된 비교 — 2026-11-23

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. `RESEARCH_BACKUP_ROOT`는 개인 연구 기준서 백업 폴더의 실제 로컬 경로로 지정한다.

## 사용자 결정과 코드 기준

사용자는 실패를 다른 곳으로 넘기는 임시 수정보다 재현·원인 분리를 우선하고, 규약 변경 시
조항·이유·전후 동작·영향을 설명한 후 동의를 받도록 요청했다. `AGENTS.md` §8에 지속 기록했다.
원본 기준서 §6의 보간 계산식을 설명한 후 **“보간 규약 변경 비교 허용 — 결과 보고 채택 결정”**을
받았다. 이는 기본 채택이 아니다. `docs/contracts/planning.md`에 별도 비교 범위를 기록했다.

브랜치 `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` 위 **미커밋**.
기존265개 변경/미추적 상태 위에서 작업했으며 다른 작업을 정리·커밋·푸시하지 않았다.
기본 규약 JSON, 안전 한계, 보상, 최종7후보는 그대로다. 실제 비교는 기존 승인된 PD10과
관측 뒤차 감속 예측을 유지하며 기본 PD6/CV와 구분한다. 본 학습/웹 시작·재시작0.

원본 §6 텍스트는 로컬 `${RESEARCH_BACKUP_ROOT}/PPO_SAC_PD_구현기준선_v1_2.txt`,
SHA `10b2a882e5dfb3f31b4b300793a67a3d10aa19886421a3782e7b9a58394b4a64`다.
Actor10000 SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`,
기존112조건 manifest SHA `b8eb9be59a36eacb5fced6f026d83734534ef3902c6818bbb0b9587dc85641f1`.
새 자료 선정·독립test 사용·학습·replay 삽입0, CPU/seed0/평균경로/최대200tick.

## 재현과 확인된 원인

1. 기존 scalar 진행 상한은 미래 차량 위치를 시간과 현재 전후 관계 없이 최솟값 하나로 줄였다.
   243a tick1은 앞으로7.12m/s로 이동하는 앞차의 현재 gap1.786m를 3초 내내 넘을 수 없는 벽처럼 썼다.
   738b/e311은 현재 뒤차가 미래에 현재 자차 위치보다 앞으로 간다는 이유로 상한0이 됐다.
   `sac_predictive_progress.py`는 시간별 전방 상한/후방 하한과 현재 전후 관계를 유지한다.
   target-lane 1D 근사이며 충분조건/보수성·횡방향 결합 한계가 남는다. 충돌 검사 대체가 아니다.
2. c6a3 tick48·67a4 tick5의 횡방향 LP 불능은 별도 coordinate-y jerk2 제약과 관련됐다.
   이 규약 밖의 제약만 제거한 격리 실험에서 두 상태의 전체 검사가 통과했다.
   접선 jerk20·곡률/변화율·도로·차체·PD 검사는 그대로다. 이를 연속 주행 성공으로 세지 않는다.
3. 시간별 상한을 반영한 재실행의 c6a3 tick48은 속도3.914m/s, 진행 상한5.898m에서
   종방향 LP가 불능이었다. 제약군을 하나씩 제거해도 reference jerk 또는 상한을 빼기 전에는
   해결되지 않았다. 원본 보간·생성 jerk16 조건의 최소 진행8.241m가 상한보다 컸다.
4. 원본 §6은 3점 미분값을 사용한 5차 Hermite다. 해석적인 cubic `p(t)=8t−0.5t³`의 jerk−3이
   내부 구간에서 최대절댓값27로 증폭된다. C2라는 사실이 물리량 재현을 보장하지 않았다.
   사용자 허용 후 5점 국소4차 미분을 쓴 비교는 같은30점·앵커·C2에서 jerk3을 재현했다.
   같은 실제 상태의 직선 LP 최소 진행은2.583m로 줄고 상한 안에 들어왔다.
   **직선 설계 계산은 2D 도로·차량·안전 주행 검증이 아니다.**
5. 새 보간의 자유도가 늘면서 후보 생성기의 횡가속도 누락과 종/횡 jerk 결합 문제가 드러났다.
   `sac_lateral_physics.py`, `sac_lateral_pd.py`에서 기존 물리량에 맞춘 후보 제약을 추가했다.
   접선 jerk 선형화를 최대3회 반복하며 실제 비선형·PD 검사를 통과해야만 사용한다.
6. 행동 구간을 나눠 보니 새 보간의 c6a3 AVOID72tick과21f5 MERGE42tick은 모두 NEW·거절0으로 완료했다.
   전체 주행 거절은 완료 후 KEEP 구간에 몰렸다. 기존 속도·곡선 표현으로 되돌아가는 연결을
   `ContinuedPhysicalReference`에서 별도 비교한다. 행동 완료·목표·timeout은 바꾸지 않는다.

## 공통 구현과 비교 범위

- `src/environment/womd_control/interpolation.py`: 기본/5점 미분을 공유하고 scoped 선택을 복원한다.
- `Trajectory`는 버전을 보존한다. 환경의 실제 실행·제동·확률검사 모두 `_trajectory`를 사용하며
  혼합 버전은 `INTERPOLATION_VERSION_MISMATCH`로 차단한다. 관측 미래로그를 읽지 않는다.
- 후보 Bernstein 제약·직선PD 선형식·횡방향 행렬도 같은 보간을 사용하고 캐시를 버전별 분리한다.
- 모든 비교 `training_permitted=false`. 환경 보간은 Rule-Based와 SAC에 동일 적용할 수 있도록
  공통 구현했으나 **5행동 Rule-Based의 실제 성능 비교는 이번 미실행**이다.
- baseline JSON 유지. `sac_five_behavior_predictive_avoid_trial.json`,
  `sac_five_behavior_predictive_interpolation_trial.json`, `sac_five_behavior_predictive_physics_trial.json`,
  `sac_five_behavior_continued_physics_trial.json`은 설정을 분리한 미채택 진단이다.

## 실제 실행 결과

다음 표는 현재 보고서에서 추출한다. 실제 종료까지 평가했으며 기록끝은 경로 목표 성공과 다르다.
행동 완료도 이후 충돌·비상·거절을 지우지 않는다.

| 실행 | 시작 행동/장면 | 종료·tick | 행동 완료 | 전체후보 실패 | 비상tick |
|---|---|---|---|---:|---:|
| predictive-train | AVOID c6a3 | TASK_LOST /120 | {} | 17 | 15 |
| predictive-train | AVOID 243a | TASK_LOST /120 | {} | 29 | 21 |
| predictive-train | AVOID 27c5 | TASK_LOST /120 | {} | 112 | 0 |
| predictive-validation | AVOID 67a4 | TASK_LOST /120 | {} | 11 | 4 |
| predictive-validation | AVOID 738b | COLLISION /98 | {} | 28 | 25 |
| predictive-validation | AVOID e311 | COLLISION /78 | {} | 22 | 20 |
| interpolation-train | AVOID c6a3 | RECORD_END /196 | {'AVOID': 1} | 29 | 2 |
| interpolation-train | AVOID 243a | TASK_LOST /120 | {} | 111 | 15 |
| interpolation-train | AVOID 27c5 | TASK_LOST /120 | {} | 113 | 0 |
| interpolation-validation | AVOID 67a4 | TASK_LOST /120 | {} | 116 | 28 |
| interpolation-validation | AVOID 738b | COLLISION /63 | {} | 38 | 38 |
| interpolation-validation | AVOID e311 | COLLISION /40 | {} | 25 | 25 |
| physics-train | AVOID c6a3 | RECORD_END /196 | {'AVOID': 1} | 29 | 2 |
| physics-train | AVOID 243a | TASK_LOST /120 | {} | 111 | 15 |
| physics-train | AVOID 27c5 | TASK_LOST /120 | {} | 113 | 0 |
| physics-validation | AVOID 67a4 | TASK_LOST /120 | {} | 18 | 4 |
| physics-validation | AVOID 738b | CORRIDOR_VIOLATION /17 | {} | 8 | 6 |
| physics-validation | AVOID e311 | CORRIDOR_VIOLATION /18 | {} | 8 | 6 |
| interpolation-regression | KEEP 13aa | RECORD_END /195 | {} | 190 | 190 |
| interpolation-regression | FOLLOW 13aa | RECORD_END /195 | {} | 190 | 190 |
| interpolation-regression | MERGE 21f5 | RECORD_END /141 | {'MERGE': 1} | 48 | 3 |
| interpolation-regression | STOP 5874 | RECORD_END /196 | {'STOP': 1} | 45 | 2 |
| baseline-regression | KEEP 13aa | RECORD_END /195 | {} | 190 | 190 |
| baseline-regression | FOLLOW 13aa | RECORD_END /195 | {} | 190 | 190 |
| baseline-regression | MERGE 21f5 | RECORD_END /141 | {'MERGE': 1} | 31 | 25 |
| baseline-regression | STOP 5874 | ROUTE_GOAL /189 | {'STOP': 1} | 0 | 0 |
| continued-physics | AVOID c6a3 | ROUTE_GOAL /181 | {'AVOID': 1} | 8 | 0 |
| continued-physics | MERGE 21f5 | RECORD_END /141 | {'MERGE': 1} | 69 | 3 |

집계: 완료episode 28 /3675physical tick, 고유9scene/10시작행동조건. 모든 실행 완료=True. 반복은 독립 표본이 아니다.

## 악화·한계와 정정

- 새 보간의 noise 민감도: 독립1mm knot 오차에 대한 jerk의 시간평균 RMS 표준편차21.35→17.34지만
  최대 시점 표준편차54.74→92.36으로 악화한다. 실제 SAC 상관잡음 분포의 성능은 별도다.
- 고속 AVOID validation738b/e311은 보간만 바꾸면63/40tick 충돌, 물리 제약까지 추가하면
  17/18tick CORRIDOR_VIOLATION이다. 실패 종류 변경을 충돌 해결로 해석하지 않는다.
- STOP5874는 기존189tick ROUTE_GOAL·거절0에서 새 보간196tick RECORD_END·거절45로 악화했다.
  정지·해제·재출발 자체는 확인했지만 동일한 완주 성능을 유지하지 못했다.
- KEEP/FOLLOW로 시작한13aa는 양쪽 보간 모두5tick STOP 전환 뒤190tick 비상 상태다.
  이 실행은 순수 KEEP/FOLLOW만195tick 수행한 것으로 표시하지 않는다. 초기 STOP으로 시작한
  과거13aa 성공 결과와도 시작 명령이 다르다.
- 최초 `audit-unrestored`는 수동 tick 복원에서 주변차 sim frame을 채우지 않아 무효다.
  `audit-restored.log` 첫 시도는 SimpleNamespace에 generated_tick이 없어 실패했다.
  수정한 `ablation-checked.json`은 현재 주변차 위치를 원본 context와1e-6m 내 대조했다.
  과거 `sac_avoid_replan/probe.json`의 곡률 재현과 전체 장면 안전검사 주장을 구분하도록 정정했다.
  실제 closed-loop 실행들은 이 수동 복원을 쓰지 않으므로 기존 결과를 바꾸지 않는다.
- 첫 longitudinal probe는 runner 설정을 환경 설정으로 전달해 실행 전 실패, 올바른 환경으로
  재실행했다. 완료 전 보고서의 GIF 렌더 시도1건은 거절됐고 완료 보고서로 재실행했다.

## 검증과 재현

최종 관련 Python/계약/hybrid collection97passed(25.18s), Web Node20passed.
앞선95개+별도2개는 최종97개의 중복 범위다.
새 검사는 실제 앵커/30점/C2/번역 불변, 상수 jerk 재현, cache scope/예외 복원,
실제 PD와 선형 모델 일치, 버전 혼합 차단, 접선 jerk의 독립 유한차분을 포함한다.
초기 교통 제약 검사9passed, 비교 전66passed, 보간 연결 후94passed는 중복 범위이며 합산하지 않는다.
`git diff --check` 통과. 최종 브라우저에서37비교세트51GIF·120근거링크 HTTP200, JS오류0·390px넘침0을 확인했다.
`web-constraint-root-qa.json`에 기록했다. 첫 최종웹검사는 PNG근거링크를 JSON전용으로
거르는 화면 규칙 때문에 실패했고, 안전한 PNG 확장자도 허용한 뒤 Node/화면을 재검증했다.
기존 서버PID23564를 유지했고 새로고침으로 반영한다.

모든 산출물은 로컬 `outputs/sac_constraint_root_20261123/`에 있다.
`summary.json`은 실제plan/report의 실행·모델·설정·소스SHA/분모를 보존하며,
`reproduction-commands.txt`는 실제 명령을 복원한다. 재실행은 기존 output을 덮어쓰지 않고 새 경로를 쓴다.
`interpolation-design-probe.json`, `interpolation-noise.json`, `command-phase-audit.json`,
`ablation-checked.json`, `longitudinal-ablation-details.json`을 서로 다른 증거로 구분한다.

## 현재 판단과 다음 작업

공통 보간 비교는 기본 미채택, **새 본 학습 준비 미완료**다. 개선된 하나의 AVOID와 하나의 MERGE를
전체5행동 안정성으로 일반화하지 않는다. 다음은 STOP5874의 새 보간 거절 시점과 이전 통과 경로를
같은 상태에서 비교하고, 고속 AVOID의 후속 LP 불능→비상→구역이탈을 원인별로 분리하는 것이다.
STOP 잔여 e186 재진입/3164후방충돌, MERGE 개발validation0은 이번 결과로 해결됐다고 하지 않는다.
최신 연결 비교 c6a3는181tick ROUTE_GOAL·NEW173/REUSED8·비상/제동0이다.
MERGE21f5는42tick 완료했지만 KEEP구간에서 실패가 늘어141tick 기록끝·전체후보실패69·비상3·제동56이다.
다음 재현 지점은 STOP5874 64tick의 곡률변화율0.695>0.5, MERGE이후KEEP48tick의1.456>0.5다.
생성기의 선형 근사/잔차 적용과 실제 비선형 곡률변화율을 대조하며 기준을 완화하지 않는다.
전체 개발validation·다른seed/확률표본·동일 Rule-Based 비교는 미완료다.
학습은 실행 가능한 초기 상황과 실행/저장/보상 정합 확인 후 사용자 직접 명령으로 진행한다.

노션 기존01/02/03/04와 첫 화면을 갱신한 뒤 재독하여 핵심 문장·수치·기존 기록 보존·중복 여부를 확인했다.
확인 시각/링크는 로컬 `outputs/sac_constraint_root_20261123/notion-sync.json`에 기록했다.

- [home](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4)
- [decisions](https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525)
- [implementation](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802)
- [results](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1)
- [next](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)
