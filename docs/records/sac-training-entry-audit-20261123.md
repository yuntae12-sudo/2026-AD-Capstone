# SAC 학습 진입 원인 점검 — 2026-11-23

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. Conda 실행 경로는 `conda activate its-merge` 후의 `${CONDA_PREFIX}/bin/python`으로 표기한다.

## 상태와 범위

기준 브랜치 `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`
위 미커밋 변경. 기존 변경 유지, 커밋/푸시0. 이전18:15 결과와 이번 새 검증을 구분한다.
**안정 정책 미확보·본 학습 보류·새 비교 미채택**. 학습/replay 추가0, 서버 시작/재시작0.

이번에는 고정 Actor10000·CPU·seed0·평균 경로로 STOP 고유3장면(TRAIN2/개발validation1)을
최대200tick까지 실제 실행했다. 2명령 모두 COMPLETE·3episode/491tick. 각 learner 전후 SHA
동일. 독립 test·새seed/확률표본·Rule-Based 최종 비교·전체5행동 재평가는 미실행이다.
별도 고유4장면의9개 기록 상태를 복원해2종씩18검사했다. 이 재현은 신규 독립 주행 분모가 아니다.

Actor `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`,
SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
Manifest `outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json`,
SHA `b8eb9be59a36eacb5fced6f026d83734534ef3902c6818bbb0b9587dc85641f1`.
각 실행 소스/config SHA와 실제 선택 조건은 report/plan에 보존한다.

## 확인된 원인과 한계

- e186 첫 STOP34tick은 참조 생성기가0.125038m 거리 안에서 해를 찾지 못했다.
  원시SAC의곡률변화율1.12963>0.5는 그 뒤 원시경로 fallback에서 나온 검사다.
  잔차제거 진단은 **참조에 더하는 잔차만** 제거한다. 생성기가 실패하면 원시SAC가 그대로
  반환되므로 두 결과가 같다는 것을 원시SAC 무관의 증명으로 해석하면 안 된다.
- e186 두 번째STOP은50tick 목표약10m 앞에서 정상 경로로 진입하고100tick 중앙후보도 통과했다.
  그러나96tick 최초 전체후보 실패에서 뒤차3초 최소전진3.700707m가 STOP상한3.425620m보다
  0.275087m 컸다. 현재 종방향 후보 제약은 동시에 만족할 수 없다. 모든2D경로의 불가능성,
  실제 미래 충돌 필연성 또는 예측 완화의 정당성을 증명한 것은 아니다.
  당시 원래STOP 원인인 정지 객체38은 계속 앞에 있었고, 새로운목표가 이미 사라졌다고 볼 수 없다.
- 3164는77tick 재출발 후 FOLLOW로 실제 진행했다. 재출발 즉시 실패한 것이 아니라166tick
  최초 전체후보 거절→180tick 뒤차1540 접촉이다. 같은166tick의 잔차제거 경로도 충돌예측이다.
  뒤차3초 하한19.253639m, 생성기 지도끝 상한18.458326m. 차체 반길이를 뺀 단순 도로여유는
  19.508326m라서 도로 자체에서 모든2D경로가 불가능하다고 단정하지 않는다. 1.05m 생성기 여유,
  실제PD 추종, 도로곡선/차체 경계, 그 이후 정지 가능성을 함께 확인해야 한다.
- MERGE 후 KEEP61tick도 생성기불능 이후 원시SAC 경로의곡률변화율0.50846>0.5다.
  잔차만 조절해서는 앞 단계의 종방향 생성기불능을 해결하지 못한다.

## 정지 목적함수 비교

기존 STOP 목표속도가0이어도 첫 제어 목표는 `-0.8*현재속도` 형태의 점진 감속이다.
이를 즉시 최대제동으로 덮지 않고, **기존 제약 안에서 첫 참조속도를0에 가깝게 최적화**하는
`StopRestObjectiveReference`를 별도 구현했다. 기존 목표속도가 양수인 경우는 유지한다.

- 파일 `src/planning/sac_predictive_avoid_reference.py`, factory `src/planning/sac_command_reference.py`.
- 설정 `configs/experiments/sac_fan_stop_rest_objective_trial.json`,
  `configs/experiments/sac_five_behavior_stop_rest_objective_trial.json`.
- 거리/뒤차/가속도/jerk 제약·7후보·잔차·보상·PD·전체 안전검사는 그대로다.
  `training_permitted=false`, 기존 설정을 교체하지 않았다. 공통 PD10/관측 뒤차 감속/5점 보간은
  이전 허용 비교 조건이며 기본 채택이 아니다.
- 동일 e18628tick에서 기존/새 경로 모두 전체검사OK, 실제 첫 PD가속도−1.06118→−2.12057m/s².
  STOP5874140tick은 목표속도가양수라 동일−0.62801m/s². 이는 특정 상태의 대조다.

| 장면 | 이전 pose 비교 | 새 정지 목적 비교 | 판단 |
|---|---|---|---|
| e186 validation |114tick 기록끝·후보실패14·비상8|114tick 기록끝·후보실패16·비상11|충돌 미관측 유지, 비상 증가. 첫정지37→40·해제47→49,50tick 두번째STOP 미완료|
| 5874 TRAIN |196tick 기록끝·후보실패22·비상3·제동10|196tick 기록끝·후보실패16·비상3·제동0|거절 감소, 최종 경로목표 회복 아님. 정지150·해제159·재출발165|
| 3164 TRAIN |181tick 충돌·후보실패21·비상15|181tick 충돌·후보실패24·비상15|후방충돌 해결 안 됨|

**새 설정은 미채택이다.** 같은 상태 한 번의 더 강한 감속이 전체 주행 개선을 뜻하지 않았다.

## 검증·재현·산출물

모든 산출물은 로컬 `outputs/sac_training_entry_audit_20261123/`이다.

- `probe.py`/`probe.json`: 기록5상태 원래/참조잔차0 대조.
- `later_probe.py`/`later-probe.json`: e18696/3164166 최초 후속실패 대조.
- `stop_objective_probe.py`/`stop-objective-probe.json`: 동일2상태 목적함수 대조.
- `failure-boundaries.json`: 실제 최초실패의 전체 현재 객체·검사·참조 생성 진단.
- `rest-validation`, `rest-train`: 실제 주행 report/plan/context/decisions/ticks/episodes.
- `summary.json`, `reproduction-commands.txt`: 정확한 새 실행 분모·이전대조·실제명령.
- `training-entry-plan.json`: 계획/미완료 항목, 학습 허용 아님.

Python환경 `"${CONDA_PREFIX}/bin/python"`.
진단 명령은 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`로 위3개probe 스크립트 실행.
실제 주행은 같은 환경에서 `reproduction-commands.txt`의 두 명령을 실행했다.
재실행시 기존 결과를 덮지 않도록 새 output을 사용한다.

관련pytest39개 통과(기존 NumPy2D cross DeprecationWarning1), `pytest.txt`:
`test_pd_first_reference_objective.py`, `test_pd_one_step_feasibility.py`,
`test_stop_boundary_heading.py`, `test_linear_candidate_model.py`, `test_command_recovery.py`,
`test_joint_runner.py`(모두 `tests/five_behavior/`), `PYTHONPATH=. JAX_PLATFORMS=cpu`.
웹 Node20개 통과. 기본쉘의 `node`는 없어서 최초명령exit127 뒤 설치된 Playwright driver Node로
`--test tests/web/*.cjs` 재실행했다. 존재하지 않는 진단/문서 경로 조회와 빈 문서patch의 경로
불일치 실패는 정정했고 소스수정/실험 실패로 숨기지 않는다. 실제 두 주행 명령은 정상 완료했다.

## 학습까지 남은 작업

1. 지금 확인한 STOP/뒤차 제약 상충과 지도끝 접근, 제동 후 다음 재계획 가능성을 분리해 보완한다.
   안전 한계·TTC를 임의 완화하거나 실패장면을 몰래 제외하지 않는다. 명령·예측·규약 변경은
   변경 전후와 근거를 설명하고 사용자 동의 후 진행한다.
2. 하나의 설정으로5행동의 실행 가능한 사례·실제 경험/보상/종료·정지/재출발·횡방향 후KEEP를
   짧게 검증한다. 정책 학습 대상 실패와 실행 오류를 구분한다. MERGE 개발validation0과
   AVOID 구역이탈은 아직 남았고 이번 STOP3회로5행동을 통과 처리하지 않는다.
3. 비교 옵션 채택 여부·Actor초기화·새replay/체크포인트 호환·짧은예산1000~2000update를
   확정해 **사용자가 직접 실행할 학습 명령**을 제공한다. 아직 준비 완료가 아니다.

학습 전 완벽한 정책을 요구하는 것은 아니다. 단기 학습 진입과 학습 후의 다seed·독립test·최종
Rule-Based 비교·PPO 통합을 분리한다. 현 short-drive `training_ready`는 모든후보실패/비상0 및
행동완료를 요구하는 엄격한 진단이고 trial은 학습차단 상태다. 이번에 그 기준이나 권한을 변경하지
않았으며, 이 계획 문서만으로 trial의학습 차단을 해제하지 않는다.

## 웹·노션 실제 반영 확인

- 기존 웹에 새3GIF·2보고서를 추가해50비교세트/70GIF/130보고서가 됐다.
  실제70GIF와141근거링크 정상로딩, JS오류0·390px 가로넘침0, 화면확인 완료.
  최초QA는 txt근거링크가허용형식 밖이어서 링크분모 불일치로 실패했다.
  명령을JSON 근거로도 저장해연결한 후 전체QA재실행 통과(`web-qa-final.log`).
  `web-training-entry-qa.json`, 화면PNG2개, 기존목록 `readiness-before.json` 보존.
  기존서버PID23564 유지, 새로고침으로 반영되며 서버시작/재시작은 하지 않았다.
- 노션 첫화면과02/03/04의18:56 KST기록을 저장한 뒤 각각 다시읽었다.
  새제목은 상세페이지당1회, 상세3페이지 이전본문전체와 첫화면4하위페이지 보존을 확인했다.
  491tick·3.700707m·141링크·미채택상태를 재확인했다.
  [현재상태](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
  [구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802),
  [결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1),
  [다음작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32).
- `git diff --check` 통과, 원본Actor파일SHA불변 확인. 새학습/평가프로세스없음.
