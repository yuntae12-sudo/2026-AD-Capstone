# KEEP·FOLLOW 별도 hybrid 학습 실행 준비

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다.

2026-11-22 00:31 KST. branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`. 아래 변경은 **미커밋**이며 커밋·푸시0.
사용자 `AGENTS.md`와 기존 변경·실험 산출물을 보존했다.

## 사용자 요청과 지원 범위

사용자는 11월21일 작성한 KEEP/FOLLOW 기준표대로 진행하되 더 확인하고, 직접 터미널에서
학습 명령을 실행할 수 있을 정도로 준비하라고 확정했다. 주행 의도에 대한 확정이며
보상 가중치·안전 수치·성능 합격률을 새로 정하거나 안정 정책을 채택한 것은 아니다.

공통 PPO 명령은 KEEP/FOLLOW/MERGE/AVOID/STOP **5개**다. 현재 새 제어 환경과 보상·학습은
KEEP/FOLLOW만 지원한다. MERGE/AVOID/STOP 및 새 PPO 통합은 미완료다.
이번 실행 준비 완료를 5행동 전체 지원이나 SAC의 안정 주행 달성으로 해석하지 않는다.

## 변경과 이유

- `scripts/train_sac_hybrid_pilot.py`: `check`를 추가했다. 모델/설정/selector/manifest SHA,
  BC0·배운 횟수·actor 유한값, 캐시 파일 checksum, train/validation 분할과 scene 중복,
  양쪽 행동의 train 자료 및 고정 평가 장면을 시작 전에 확인한다. `check`는 새 실행 폴더를
  만들지 않는다. 실제 `run`과 `smoke`에도 같은 입력 검사를 적용한다.
- `smoke`를 KEEP32+FOLLOW32의 총64개 새 실제 전이와 수학/연결 검증1update로 보완했다.
  기존32전이 검사에서 두 행동 모두를 다뤘다고 보장할 수 없었던 범위를 보충한다.
  본 `run`의5,000 warmup·batch256·1,000 update는 유지한다.
- `status`와 수집 터미널에 진행률·경과 시간·adapter 개입 수를 표시한다.
  SIGTERM에도 중단 상태·model/replay/RNG를 저장한다. 연속100개 invalid sample은
  무한 수집 대신 실패로 멈춘다. **중간 episode의 exact resume는 계속 미지원**이다.
- 원래 Gaussian u와 제출 후보를 별도 저장하며, tick 로그에 command ID와 추종 대상 ID를
  추가했다. 보상·다음 관측·bootstrap은 실제 결과를 유지한다.
- `evaluate`는 완료된 본 파일럿의 `plan.json`에 저장된14개 before/after·adapter 유무
  평가 job을 순서대로 실행한다. job별 로그와 `evaluation-progress.json`을 남기며 실패 시
  나머지를 실행하지 않는다. smoke는 성능 평가 입력으로 거절한다. 기존 결과를 덮어쓰지 않는다.
  이 명령은 GIF 생성·기존 웹 카드 자동 등록·추가 학습을 수행하지 않는다.
- `scripts/evaluate_sac_fan_recovery.py`의 중복 선택 코드를
  `src/planning/sac_fan_selector.py::HybridFanSelector`로 통일했다. 학습 수집과 고정가중치
  평가가 같은7개 후보·복구·검사·선택 로직을 쓰도록 한다.
- [주행 기준표](sac-keep-follow-criteria-20261121.md)의 상태를 11월22일 사용자 확정으로
  갱신하고 [실험 가이드](../sac-experiments.md)7절에 실행·확인·평가 명령을 정리했다.

## 실제 검증

로컬 QA 산출물: `outputs/sac_hybrid_ready_20261122/`.

1. `python scripts/train_sac_hybrid_pilot.py check --output outputs/sac_hybrid_pilot1000_20261122`
   실행 성공. train59개 고유 장면/110쌍(KEEP59·FOLLOW51), 개발 validation8개/16쌍 확인.
   source actor·checksum·split 검사를 통과하고 `cuda:0`를 확인했다.
   독립 test나 주행 성능 평가가 아니다. `check.json`, `check.stderr.log`에 보관.
2. 실제 GPU `smoke`: KEEP32+FOLLOW32=64전이,2개 수집 episode, 수학검증1update 완료.
   `both-mode-smoke/report.json`의 mode는 `INTEGRATION_TEST_ONLY`다.
   BC0/teacher0·유한값·Gaussian 원u/reward/bootstrap/replay64행 일치·learner hash와
   update0→1을 확인했다. adapter 개입6행. 본5,000 warmup 자격이나1,000회 본학습으로 세지 않는다.
3. 별도 `interrupt_probe.py`가 자신이 시작한 smoke 자식만 SIGTERM으로 중단했다.
   유효10전이·update0의 `INTERRUPTED`, learner/replay/RNG 저장과 역직렬화·카운터·hash를
   확인했다. `interrupt-review.json`에 보관. 이10전이는 주 검사의64전이와 별도 실행이다.
4. 공통 선택기를 이용해 같은 개발 장면 `8dd5939855c15b3f`×KEEP/FOLLOW2회 재실행했다.
   control10,000 actor SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`,
   seed0, 기존 manifest, `sac_fan_adaptive_v5.json`, 고정가중치·학습/replay삽입0.
   두 실행 모두96tick 충돌. KEEP 거절/제동/정지14/14/14, FOLLOW16/15/15.
   기존 v5와 모든 frame·실제 제어·지도·보상·종료가 정확히 같다.
   **1개 고유 장면의2명령 반복이며2개 독립 장면이 아니다. 새 주행 개선 증거도 아니다.**
   `shared-fixed_keep/`, `shared-fixed_follow/`에 원본 episode/check/report가 있다.
5. 관련50pytest 통과(아래 두 명령의11+39). 새 단위검증은 손상 캐시, FOLLOW 자료 누락,
   변경된 입력, smoke의 성능평가 진입 금지, 평가 실패 시 후속 job 중단과 모델 보존을 다룬다.
   compile·문서 상대 링크·`git diff --check` 통과. 이전 Node/browser 검증을 이번 실행으로 세지 않는다.

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python -m pytest -q \
  tests/training/test_sac_hybrid_pilot_plan.py \
  tests/training/test_sac_hybrid_pilot_readiness.py \
  tests/training/test_sac_hybrid_collection.py

JAX_PLATFORMS=cpu PYTHONPATH=. python -m pytest -q \
  tests/planning/test_sac_fan.py tests/environment/test_sac_fan_restart.py \
  tests/training/test_sac_collection.py tests/training/test_sac_learning.py
```

`readiness-review.json`에 실제 입력·소스 SHA와 검산 결과를 보관했다.
기존 reward/learner/teacher/환경/계약 파일은 HEAD와 byte 동일이다.
모델 통합검증을 주행 성공이나 수집 정책의 최적성으로 해석하지 않는다.

두 실제 평가의 재현 인자(기존 출력 폴더가 있으면 덮어쓰지 않고 거절):

```bash
python scripts/evaluate_sac_fan_recovery.py \
  --diagnostic outputs/sac_refresh_matched10000_20261121/control10000 \
  --manifest outputs/sac_readiness_20261116/inventory/eligible_manifest_reset_v2.json \
  --configuration configs/experiments/sac_fan_adaptive_v5.json \
  --scene 8dd5939855c15b3f --provider fixed_keep \
  --output outputs/sac_hybrid_ready_20261122/shared-fixed_keep

python scripts/evaluate_sac_fan_recovery.py \
  --diagnostic outputs/sac_refresh_matched10000_20261121/control10000 \
  --manifest outputs/sac_readiness_20261116/inventory/eligible_manifest_reset_v2.json \
  --configuration configs/experiments/sac_fan_adaptive_v5.json \
  --scene 8dd5939855c15b3f --provider fixed_follow \
  --output outputs/sac_hybrid_ready_20261122/shared-fixed_follow
```

## 사용자가 직접 실행할 본학습

```bash
conda activate its-merge
cd "$(git rev-parse --show-toplevel)"
python scripts/train_sac_hybrid_pilot.py run \
  --output outputs/sac_hybrid_pilot1000_20261122
```

00:31 준비 확인 당시에는 **위 본학습 폴더가 없고1,000회는 시작하지 않았다**. 이후 사용자가
직접 실행했으며00:48 관찰 때 PID3471783으로 자기경험 수집이 진행 중이었다.
웹 연결 보완은 [후속 기록](sac-hybrid-web-20261122.md)에 구분한다. 실험 조건은
`configs/experiments/sac_hybrid_pilot_v1.json`: seed0,7후보 v5, 원래 actor만 이전,
critic/target/optimizer/alpha·replay 새 초기화, 자기경험5,000개 후 SAC1,000회(batch256),
총 새 유효전이6,000개. 기존 pure-SAC의 정확한10,000→11,000 재개가 아니다.
BC0/teacher replay0이며 별도 hybrid 환경 RL이다. 기존 Rule-based vs pure-SAC 주실험을
대체하지 않는다. 출력 폴더를 새로 요구하며 기존 결과는 덮어쓰지 않는다.

별도 터미널에서:

```bash
watch -n 5 'python scripts/train_sac_hybrid_pilot.py status --output outputs/sac_hybrid_pilot1000_20261122'
```

본학습 완료 후:

```bash
python scripts/train_sac_hybrid_pilot.py evaluate \
  --output outputs/sac_hybrid_pilot1000_20261122
```

실제14job 성능평가는 본학습 전이므로 **미실행**이다. 평가 wrapper의 실패·자격 검사는
단위검증했고, 공통 평가 경로는 위 실제2회로 확인했다. 학습 후 비교에서는 before/after,
adapter 유무·개입률과 성공/충돌/거절/제동/정지/보상을 함께 본다.
GIF와 웹 연결은 저장된 episode로 후속 수행한다. 새 seed·독립 test·나머지3행동은 미실행.
복구 hysteresis가 정책 관측에 없는 부분관측 한계도 유지된다.

노션 기존01의 사용자 확정 상태,02의 실행기,03의 검증 결과,04의 직접 실행 지점,
첫 화면의 현재 상태를 갱신하고 모두 다시 읽어 실제 반영을 확인했다.
02/03의 과거 본문 전체 보존, 기준표9행과 확정 상태, 홈의4개 하위 페이지,
04의 새 run/status/evaluate 명령과 과거 기록 보존, 신규 기록 중복 없음을 검산했다.
확인 결과는 로컬 `outputs/sac_hybrid_ready_20261122/notion-verification.json`에 보관했다.
