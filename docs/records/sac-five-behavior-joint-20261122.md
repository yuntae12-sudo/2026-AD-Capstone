# 7후보·5행동 SAC 공동 학습 연결 기록

문서 갱신: 2026-11-22 23:51 KST. 사용자가 명령/목표 → 7후보 → 실제 실행·보상·경험·SAC
update → 저장·재개·행동별 평가 연결과 직접 실행할 명령 제공을 요청했다.
증강 생성기는 명시적으로 후순위다. 현재 실행하던 다른 학습·평가·웹 프로세스는 조작하지 않았다.

## 코드 기준과 변경

- branch: `feature/yuntae-sac-training`
- 기준 HEAD: `34a300b883906bfe30d8e1cd4fd3c62594bf4447`
- 이번 변경은 **미커밋**. 기존 미커밋 변경 보존, commit/push 없음.
- 새 파일: `src/training/sac/five_behavior_data.py`, `five_behavior_collection.py`,
  `five_behavior_runner.py`, `scripts/train_sac_five_behavior.py`,
  `configs/experiments/sac_five_behavior_joint_v1.json`, `tests/five_behavior/test_joint_runner.py`.
- 기존 파일 변경: `src/training/sac/five_behavior.py`에 실제 tick observer·유한 행동/명령 수락
  확인을 추가했다. `src/training/sac/checkpoint.py`의 load에 기본값 `Replay`를 보존하는
  선택적 `replay_type`을 추가해 `BalancedBehaviorReplay`가 복원되도록 했다.
- 문서: `docs/architecture/five-behavior-training.md`에 모든 사용자 명령·설정·평가 범위,
  `docs/architecture/five-behavior.md`에는 후속 구현 상태를 추가했다.

기존 selector의 7후보·첫 유효 후보 선택·KEEP/FOLLOW 저속 보조를 그대로 사용한다.
SAC 관측의 현재 명령/목표로 중심 경로가 조건화된다. Q 순위화나 teacher 경로 생성기를
새로 추가한 것은 아니다. 원래 Gaussian action을 Q/entropy/replay의 행동으로 유지하고
선택된 경로와 forced HOLD까지의 실제 결과를 별도 로그와 reward로 연결한다.

실측 manifest는 start frame을 바꾸지 않고 SHA/split/native 목표/현재 mask를 확인한다.
부족한 행동의 replay 저장량을 먼저 보충하고, 그다음 누적 수집량으로 장면을 배분한다.
선택한 mode 안에서 scene을 먼저 고르고 같은 scene의 frame을 골라 시작점이 많은 장면의
표본 수가 자동으로 커지는 것을 줄였다. PPO는 수집용 scripted supplier이며 학습된 PPO가 아니다.

기본 설정은 fresh actor/Q/optimizer/alpha/replay·seed0·warmup5,000·행동별64전이·batch256·
1,000update다. 주기적 저장/평가는 실제 episode 경계에서 실행한다. 정상 중단은 현재 episode를
마치고 저장하며 강제 중단은 마지막 완료 checkpoint에서 재개한다. 버전이 다른 resume은 거절한다.
이는 초기 실험 설정이며 성능 임계값이나 충분한 학습량의 사용자 확정이 아니다.

## 실제 확인한 범위

1. 최종 단위검사 **22 passed, 실패/오류/skip0**, 1.298초.
   XML 시각: 2026-11-22 23:48:52.612869 KST 시작. NumPy 기존2D cross 경고1개.
   fake physics/learner를 사용한 run→중간 episode checkpoint→resume 동등성 및 smoke orchestration,
   원본 action/forced HOLD/다음 명령 관측, 원본 frame/목표 변경 거절, split·SHA·자료 부족,
   행동별 최소량, checkpoint/replay RNG, 미평가 null, STOP 세부 유형과 HOLD 종료를 확인했다.

   ```bash
   JAX_PLATFORMS=cpu JAX_ENABLE_X64=true PYTHONPATH=. python -m pytest -q \
     tests/five_behavior/test_joint_runner.py tests/five_behavior/test_logic.py \
     --junitxml=outputs/sac_five_behavior_joint_unit_final_20261122/pytest.xml
   ```

2. 변경한 공통 checkpoint의 기존 SAC 회귀
   `tests/training/test_sac_learning.py::test_bc_sac_update_terminal_target_and_checkpoint`도 통과했다.
   앞선 joint/logic 검사와 함께 실행한 **21 passed, 경고1, 20.92초**에 포함된1개다.
   두 표본의 합성 관측으로 실제 Flax SAC/BC 수학 업데이트·optimizer/target/RNG 저장과 다음
   업데이트 동일성을 검사한다. 실측 WOMD 정책 학습이나 새로운 공동 학습 run은 아니다.
   이21개와 최종22개의 중복 검사를 합산해 독립43개라고 기록하지 않는다.

   ```bash
   JAX_PLATFORMS=cpu JAX_ENABLE_X64=true PYTHONPATH=. python -m pytest -q \
     tests/five_behavior/test_joint_runner.py tests/five_behavior/test_logic.py \
     tests/training/test_sac_learning.py::test_bc_sac_update_terminal_target_and_checkpoint
   ```

3. 실제 입력 preflight: **INPUTS_CHECKED_NOT_EXECUTED**. manifest115행의 raw SHA·scene/group
   split·start frame/native metadata를 대조했다. 새로운 Waymax reset/정책 tick/학습 update0이다.
   원본 목록의 기존51reset을 이번에 재실행한 것으로 세지 않는다.

   ```bash
   python scripts/train_sac_five_behavior.py check \
     --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
     --output outputs/sac_five_behavior_joint_input_check_final_20261122 --platform cpu
   ```

4. CLI help, Python AST, 새 파일 trailing whitespace, `git diff --check` 통과.
   최종 preflight가 기록한55개 source/config/요구사항 SHA가 현재 파일과 전부 일치한다.
   기록한 의존성 버전도 보존한다. 이것이 모든 외부 import 파일의 완전한 fingerprint라는 주장은 아니다.

위 명령의 `python`은 기존 `its-merge` 환경이다. 실제 에이전트 호출은 그 환경의 interpreter
절대경로를 사용했으며 코드/공용 설정에는 개인 환경 경로를 추가하지 않았다.

## 로컬 산출물과 분모

- 최종 입력 보고서: `outputs/sac_five_behavior_joint_input_check_final_20261122/report.json`
  - SHA256 `953d023a1e29b62e23ccb5a284de09155f1cf8c37f4da875b93f99857d2ca5c1`
- 최종 단위 XML: `outputs/sac_five_behavior_joint_unit_final_20261122/pytest.xml`
  - SHA256 `44e548900698187e6238232a539ff910fec4f36e3b23da71ad7486b543534056`
- 새 공동 학습 설정 SHA256:
  `351673e8a54009e692a726f222bf0c704dc4c770efac627f385d25d249d25e75`
- 실측 manifest: `outputs/sac_merge_stop_verified_20261122/manifest.json`
  - SHA256 `49bf22be0e7cfbc20c2a9f2a53a512de3f65ca2b037ac24f9619174bdf3d92f6`

| 행동 | train 행 / 고유 scene | validation 행 / 고유 scene |
| --- | --- | --- |
| KEEP | 27 / 26 | 20 / 18 |
| FOLLOW | 16 / 15 | 15 / 13 |
| MERGE | 1 / 1 | 0 / 0 |
| AVOID | 5 / 5 | 3 / 3 |
| STOP | 16 / 15 | 12 / 11 |

65 train행·50 validation행, 전체47시작점/44고유 scene다. mode별 scene 수를 합산해 독립 scene
수로 쓰지 않는다. 원래 공식 training_20s에서 나눈 개발 split이며 drive/시간 독립성은 미확인이다.
validation의 MERGE는 미평가/null이며 0% 성공률로 바꾸지 않는다. 짧은 기본 평가는12episode,
전체 확보 고유 scene/행동 평가는45쌍이다. 신호/표지/정체 STOP의 표본 배분과 각 episode의
짧은 실제 경로 목적지·행동 완료·정지 후 실제 재출발을 별도 기록한다.

## 남은 작업과 미실행 범위

- 사용자가 가이드의 `smoke` 실행: 실측 장면 자기경험 + 모든 행동 경험 확인 + SAC1수학 update
  + 실제 checkpoint 저장/복원 비교. **에이전트는 실행하지 않았다.**
- 이후 `train`: 새 모델/새 경험으로 본 공동 학습 실행. GPU 실행, 실제 정책 완주/충돌/STOP 재출발,
  실측 rollout의 저장 후 resume·행동별 성능은 아직 미확인이다.
- 증강 생성기 미구현 유지. MERGE train1/validation0, 데이터 다양성 부족은 그대로다.
- PPO 모델 연결은 팀원 handoff 범위이며 이번 scripted 공급기와 구분한다.
- Rule 대비5행동 비교 및 독립 test는 미실행이다. 이전78/78은 collector/runner 추가 전 결과다.

실행·재개·평가 명령은 [공동 학습 가이드](../architecture/five-behavior-training.md)를 따른다.
실행 프로세스/학습 run ID는 아직 없고 사용자 실행용 output 이름만 제시했다.

노션 동기화 대상: [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
[02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802),
[03 검사 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1),
[04 다음 실행](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32).

23:54 KST 저장 후 위4개 페이지를 다시 읽어 구현/검사/실측 미실행/다음 명령과 기존 실패·78개
검사·PPO handoff 기록 보존을 확인했다. 02/03/04에 이번 절이 각각1개씩 존재한다.
첫 화면의 일부 교체는 동시 인계 문서 작업으로 내용이 바뀌어 no_match 응답이 있었으나,
재조회한 최신 요약이 최종22단위검사·55소스 확인·실측 사용자 실행 대기를 반영함을 확인했고
관련 없는 PDF 인계 내용을 덮어쓰지 않았다. 이번 내용의 노션 미반영 항목은 없다.
