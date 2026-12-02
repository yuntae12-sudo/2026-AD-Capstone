# 정지 뒤차 오류 보완 및 505→1000 수동 학습 재개

2026-11-30 17:04 KST. `feature/yuntae-sac-training` /
HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋.
사용자 승인 범위: 직전 분석의 정지 뒤차 오류 보완·짧은 검증·505 checkpoint 재개 준비.
학습은 사용자가 직접 실행한다. 이번 optimizer 업데이트·replay 삽입·서버 시작/재시작·commit/push는 0.

## 변경과 근거

원래 실행 `outputs/sac_five_behavior_mapped1000_20261130`은 중간 평가에서
`MAPPED_REAR_LOG_GEOMETRY_TOO_SHORT`로 FAILED(505/1000)다. 보고서·저장점·실패 기록은 그대로 보존했다.
원인은 [직전 분석](sac-mapped1000-review-20261130.md)에서 실제 재현했다.

- `src/environment/five_behavior/mapped_rear.py`: 유효 기록이 2개 이상이고 모든 XY가 정확히 같으며
  기록 속도·현재 속도가 모두0인 경우를 **정지 기록**으로 구분한다. 이동방향을 만들 수 없는 차량에
  경로 확장을 강요하지 않고 `stationary_log_retained_v1` 근거를 반환한다.
- `reactive_rear.py`: 위 경우 `STATIONARY_LOG_RETAINED`로 표시하고 기존 기록재생 runtime과
  차량 위치·유효 기간을 유지한다. 차량을 삭제하거나 출발시키지 않는다. 선택 차량을 바꾸지도 않는다.
  `ACTIVE` IDM 제어라고 표시하지 않으며 `original_log_validity`를 명시한다.
- 움직이는 뒤차의 지도 경로·IDM 식, 도로/충돌 마진, 보상, 7후보, PD, 데이터/학습설정은 그대로다.
  유효 위치가 하나뿐이거나 위치·속도가 모순인 경우까지 성공으로 바꾸는 catch-all은 없다.
  이 정지 기록 판별은 기존 뒤차 배경 경로 구성용 자료에만 쓰이며 자차 미래관측에 추가하지 않는다.

## 실제 주행 및 저장 복원 검증

동일505 모델, CPU/seed0, 기존 설정/manifest. 개발 validation 고유2원본, 총3회/80tick,
모두 horizon 중도 관측으로 **장면 전체 성공 평가가 아니다**.

| 검사 | 실제 범위 | 결과 |
| --- | --- | --- |
| 원래 실패 FOLLOW `3146fdf68712e359` frame2 | 수정 후30tick | 예외0, NEW25/EMERGENCY5, 충돌 flag0. 뒤차493의 기록 위치 오차0 |
| 움직이는 뒤차 FOLLOW `30f29436a0c0a507` frame22 | 이전/수정 각각25tick | 둘 다 NEW25, 뒤차1431 ACTIVE. 자차 위치/속도/경로검사 결과와 전체 뒤차 trace가 정확히 동일 |

이전 움직이는 경로 구현은 SHA가 원본과 같은 소스를 별도 파일로 재구성해 함수만 교체하여 비교했다.
실행 중 소스 파일을 뒤바꾸거나 원래 출력물을 덮어쓰지 않았다.

새 이관 checkpoint를 실제 `restore` 경로로 로드했다. 모델·optimizer 모든 leaf 동일,
update505/BC0, replay5504 및 행동별 개수 유지, counters/정책 RNG/scene RNG 동일.
원본과 이관본을 각각 로드해 다음 균형배치256개와 sampling 후 RNG가 정확히 같은 것도 확인했다.
검증 중 배치는 뽑았지만 업데이트하거나 저장된 RNG를 바꾸지 않았다.

최초 감사 스크립트는 중첩 관측 dict를 ndarray로 비교하여 실패했다. tree leaf 비교로 바로잡아
재실행했고 실제 learner/replay 불일치는 없었다. 이 실패는 검증 도구의 오류다.

## 이관 범위와 출처 보존

`scripts/migrate_sac_stationary_rear_checkpoint.py`는 이번 두 소스 파일의 **이전/수정 SHA 쌍만**
허용한다. 보상·설정·의존성·다른 소스가 다르면 거절한다. 일반적인 버전 검사 우회 옵션은 추가하지 않았다.

- 원본: `outputs/sac_five_behavior_mapped1000_20261130/checkpoints/episode-000051-update-0000505`.
- 이관본: `outputs/sac_mapped_resume_fix_20261130/checkpoint`.
- learner SHA는 원본과 동일: `ea94ad693ec16124298191305556c4003e34ae2e8bf7cb40d58d5341a6eb3c59`.
- replay의 **모든 NPY 데이터 멤버 bytes**를 보존하고 metadata의 소스 버전만 변경했다.
  기존 경험의 생성 출처는 새 manifest의 `migration.source_versions/source_hashes`에 보존했다.
  새 replay 파일 SHA `a2327128e2d831a1a7fdeee2f0bb8fd6d4bd4fabd15f93b298e506c657f727f0`는 metadata 변경 때문에 다르다.
- 학습 counter/episode51/scene·policy·replay RNG/optimizer 변경0. 원본 manifest와 파일 체크섬도 다시 확인했다.
- 원래 정지 branch는 전이 생성 전에 예외가 났으므로 그 branch에서 만든 기존 경험은 없다.
  향후 전이는 보완 코드에서 생성되며 출처가 같다고 숨기지 않는다.

## 사용자가 실행할 명령

아래 명령은 아직 실행하지 않았다. **1000회 추가가 아니라 총1000회를 목표로 남은495회**를 진행한다.
warmup5000은 저장된5504경험으로 이미 충족한다. 출력폴더는 새 폴더여야 하며 원본 실패 기록은 유지된다.

```bash
conda activate its-merge
python -u scripts/train_sac_five_behavior.py resume \
  --configuration configs/experiments/sac_five_behavior_mapped1000_20261130.json \
  --manifest outputs/sac_mapped_rear_20261130/registered/manifest.json \
  --checkpoint outputs/sac_mapped_resume_fix_20261130/checkpoint \
  --platform cpu \
  --output outputs/sac_five_behavior_mapped1000_20261130_resumed
```

실행 후 웹 선택은 `sac_five_behavior_mapped1000_20261130_resumed`다.
원래505회 평가의 실패는 덮어쓰지 않으며, 재개 실행은 저장된 마지막 평가 counter505를 이어받아
학습을 계속하고 최종1000 시점에 평가한다. 짧은 수정 검증은 원래5/13 부분평가의 완료로 세지 않는다.
최종 실행이 COMPLETE가 된 뒤 전체 개발평가:

```bash
python -u scripts/train_sac_five_behavior.py evaluate \
  --configuration configs/experiments/sac_five_behavior_mapped1000_20261130.json \
  --manifest outputs/sac_mapped_rear_20261130/registered/manifest.json \
  --checkpoint outputs/sac_five_behavior_mapped1000_20261130_resumed/latest-checkpoint.json \
  --platform cpu --all-scenes \
  --output outputs/sac_five_behavior_mapped1000_20261130_resumed/evaluation-manual
```

재개 뒤 다시 중단되면 위 최초 이관본이 아닌 **재개 실행의 latest-checkpoint.json**에서 새 출력폴더로
이어가야 한다. 이후 관련 소스가 더 바뀌면 호환성을 다시 확인한다.

## 웹 동기화와 검증 명령

`web/sac_dashboard/five_behavior.js`, `app.js`: 실행별 `resume-plan.json`과 이관 manifest/복원 감사의
실행명·update·원본저장점·learner·설정/manifest를 대조해 검증된 이관 재개 명령을 표시한다.
원래 FAILED/부분평가는 그대로다. 버전이 맞지 않는 원본 checkpoint의 평가 명령은 이 화면에서 숨긴다.
새 재개 실행이 발견되면 중복 실행 버튼을 숨기고 새 실행 선택을 안내한다.
서버 재시작 없이 브라우저 새로고침으로 적용한다. 새505모델 GIF는 이번 범위에 포함하지 않았다.

실제 실행한 명령:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python -m pytest -q \
  tests/five_behavior/test_stationary_checkpoint_migration.py \
  tests/five_behavior/test_joint_runner.py tests/five_behavior/test_mapped_rear.py \
  tests/five_behavior/test_reactive_rear.py tests/five_behavior/test_reactive_training.py \
  tests/visualization/test_reactive_actor_trace.py
node --test tests/web/test_sac_five_behavior_dashboard.cjs \
  tests/web/test_sac_dashboard.cjs tests/web/test_sac_five_behavior_composition.cjs
python scripts/migrate_sac_stationary_rear_checkpoint.py \
  --checkpoint outputs/sac_five_behavior_mapped1000_20261130/latest-checkpoint.json \
  --configuration configs/experiments/sac_five_behavior_mapped1000_20261130.json \
  --manifest outputs/sac_mapped_rear_20261130/registered/manifest.json \
  --output outputs/sac_mapped_resume_fix_20261130/checkpoint
python outputs/sac_mapped_resume_fix_20261130/verify.py
git diff --check
```

its-merge Python, Node는 로컬 Playwright driver 번들 사용. pytest51PASS(기존NumPy경고1),
Node28PASS, diff/compile통과. 별도 이관본 실제 생성·복원/주행 감사 통과.
로컬 산출물 `outputs/sac_mapped_resume_fix_20261130/`의 `verification.json`, `restore-audit.json`,
`fixed-stationary/report.json`, `moving-{before,after}/report.json`, `resume-plan.json`, `web-qa.json` 참고.

## 남은 한계

실패FOLLOW의 비상제동5tick, AVOID 반복제동/정지, 기록재생 다른차량 후방충돌,
MERGE train/validation 각1원본, 최초 뒤차인계 물리 한계는 해결 판정하지 않는다.
이번은 제한 실험 재개 준비이며 전체 주행 합격·독립test·실제팀PPO 통합 완료가 아니다.
최종학습 평가와 동일조건 Rule 비교/GIF, 실제 팀PPO 연결이 다음이다.

## 기록 반영 확인

노션 기존 [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
[02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802),
[03 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1),
[04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)을 갱신하고 재조회했다.
상세페이지 새절1개씩·이전기록 보존, 남은495/수동명령/80tick/실패한계 반영 확인.
웹 실제브라우저에서 새 이관 명령·원본오류보존·원본평가명령숨김·JS오류0 확인(`web-qa.json`).
