# 7후보 · 5행동 SAC 공동 학습 실행기

> **2026-12-05 상태 구분:** 아래 내용은 해당 작성 시점의 설계·실험·구현 기록이다.
> 현재 팀 PPO best021은 5행동 PPO→SAC→PD 경로에 통합돼 있으며 성능 합격은 별도다.
> 종료한 ITS·KEEP/FOLLOW 전용 명령과 제거된 설정은 현재 실행 안내로 사용하지 않는다.
> 현재 수정 위치는 [Framework](framework.md), 실행·모델 전달은
> [PPO 인계 안내](../onboarding/ppo-best021-handoff.md), 과거 소스는
> [복원 안내](current-and-historical.md)를 따른다. 아래 당시 결과·제약은 보존한다.

## 당시 기록

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다.

## 2026-11-30 17:05 현재 실행: 505회 저장점에서 남은495회 재개

사용자 실행 mapped1000은 정지 뒤차 경로 초기화 오류로505회에서 중단됐다.
오류 보완·짧은80tick 검증·모델/경험5504 및 RNG 복원을 마쳤다. 현재 실행은 새 train이 아닌
별도 이관 checkpoint의 **resume**이며, 정확한 명령은
[정지 뒤차 보완과 수동 재개](../records/sac-stationary-rear-resume-20261130.md)를 따른다.
재개 학습은 아직 미시작, 사용자 직접 실행. 원본FAILED와5/13 부분평가를 보존한다.
아래 처음 학습 명령은 이전 준비 기록이며 동일출력으로 다시 실행하지 않는다.

## 2026-11-30 현재 실행: 알려진 한계를 포함한 지도 뒤차 1,000회 제한 학습

사용자가 일정과 PPO 통합을 우선하도록 지시했다. 아래11/28의 학습 보류는 과거 기록이며,
현재 별도 설정 `configs/experiments/sac_five_behavior_mapped1000_20261130.json`은
수동 실행용으로 허용한다. 물리검사·보상·7후보는 유지하고, 뒤차 초기 인계 한계는
미해결로 보고한다. 전체 성능 합격/기본 채택 아님. 과거 비활성 설정은 그대로 둔다.

정확한 학습·평가 명령 및 PPO 연결은 [통합 실행 안내](ppo-sac-integration-quickstart.md)를 따른다.
학습과 서버는 사용자가 직접 실행한다.

## 2026-11-28 최신 재개 상태 — 반응형 환경 승인 후 원인 수정

현재 수동 학습은 계속 비활성이다. v6 기존13주행은 충돌/비상0을 확인했지만, 새 MERGE 진단에서 FOLLOW 전환 및 뒤차 기록경로 길이 문제가 드러났다. v7 FOLLOW 연속성과 뒤차 무효상태 연결을 보완했으며 새 장면 STOP 비상7은 남아 있다. 기존13주행/9원본/1955tick v7 회귀 완료(묶음 중단 후 미완료2조건 별도재실행), 충돌/비상0. 새 MERGE 평가전용 분할과 지도 기반 뒤차 경로/인식 비교는 승인 대기이며 아직 채택하지 않았다. 실제 학습은 사용자가 실행한다. 재개 근거: `docs/records/sac-blocker-fixes-20261128.md`, `outputs/sac_blocker_fixes_20261128/`. 아래 과거 학습 명령을 현재 준비 완료로 해석하지 않는다.


## 현재 학습 보류: 2026-11-28 반복 제동·후방 충돌·MERGE 검증 보완

사용자 지시에 따라 아래 제한 학습 준비 판정을 철회하고 `training_permitted=false`로 복원했다.
아래 명령은 이전 준비 기록이며 현재 실행하지 않는다. 원인 수정·재검증 후 다시 판정한다.

## 이전 준비 기록: STOP 보완 후 1,000회 제한 실험

사용자의 원인 보완·학습 준비 요청에 따른 **수동 실행 준비 완료, 학습 미실행** 상태다.
안정 주행 합격은 아니다. 엄격한 주행 검사 `training_ready=false`는 그대로이며,
이번 실행은 알려진 실패를 포함해 보완한 공통 실행부에서 SAC 적응을 확인하는 제한 실험이다.
반응형 뒤차는 비교 전용이다. 학습은 기존 기록 재생 환경을 사용한다.

- traffic STOP 생성기의 앞뒤 제약 누락·정지 지연을 보완했다. 안전/목표/보상/PD/7후보 유지.
- 반응형738/e311 비상2/9→0/0, KEEP/FOLLOW 회귀 유지. 로그재생은92/74tick 후방충돌이 남는다.
- 초기Actor10000 5행동 수집861전이의 저장/복원 검사 통과. 별도 확률5주행855tick 실행 완료.
  이는 주행 합격이 아니다:13aa KEEP/FOLLOW 각각비상190, MERGE/AVOID/STOP 비상3/1/3.
- 같은 Actor10000만 이전, critic/optimizer/alpha/replay 새 초기화. BC/teacher 경험 없음.
  warmup5000 및 행동별 최소64 이후1000update. 이전pilot1000의 이어학습이 아니다.
- MERGE TRAIN1장면/validation0, 다seed/독립test 미검증. 확대학습/기본채택을 뜻하지 않는다.

```bash
conda activate its-merge
python -u scripts/train_sac_five_behavior.py train \
  --configuration configs/experiments/sac_five_behavior_stopfix1000_20261128.json \
  --manifest outputs/sac_stop_binding_20261128/rebound/manifest.json \
  --platform cpu \
  --output outputs/sac_five_behavior_stopfix1000_20261128
```

새 output을 사용한다. 실행하면 터미널에서 수집/학습 진행을 확인할 수 있다.
학습 완료 후 전체 개발 validation 평가도 사용자가 직접 실행한다:

```bash
python -u scripts/train_sac_five_behavior.py evaluate \
  --configuration configs/experiments/sac_five_behavior_stopfix1000_20261128.json \
  --manifest outputs/sac_stop_binding_20261128/rebound/manifest.json \
  --checkpoint outputs/sac_five_behavior_stopfix1000_20261128/latest-checkpoint.json \
  --platform cpu --all-scenes \
  --output outputs/sac_five_behavior_stopfix1000_20261128/evaluation-manual
```

현재 영상은 기존pilot의 `#joint-readiness`에서 확인한다. 새 실행은 시작 후 웹에서 해당
run을 선택한다. 기존 GIF는 보완 효과이며 새 학습 효과가 아니다.
[수정·실패·검증 기록](../records/sac-stop-recovery-20261128.md).

## 과거 실행: 2026-11-23 승인된 1,000회 pilot

사용자가 기존 실패를 포함한 제한 학습을 승인했다. 아래는 당시 준비 기록이며, 해당 실행은 이후1000update로 완료됐다. 현재 명령은 위11/28 절을 따른다.
다음 명령은 기존 Actor10000만 이전하고 Critic/optimizer/alpha/replay는 새로 만든다.
PD10·관측 뒤차 감속·5점 보간은 이 비교 실험에만 사용하며 기본 채택이 아니다.
warmup5000과 행동별 최소64를 채운 뒤1000update를 수행한다. 약500update 간격의
episode경계와 최종1000에서 개발평가하며 MERGE validation0은 미평가로 남는다.
기존 실험보다 안정적인지는 학습 후 같은 조건에서 따로 평가한다.

```bash
conda activate its-merge
python -u scripts/train_sac_five_behavior.py train \
  --configuration configs/experiments/sac_five_behavior_pilot1000_v1.json \
  --manifest outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json \
  --platform cpu \
  --output outputs/sac_five_behavior_pilot1000_20261123
```

위 output은 새 실행용이다. 중단 재개에 같은 `train` 명령을 다시 사용하지 않는다.
별도 터미널의 상태 확인은 다음과 같다(보고서 생성 이후 사용).

```bash
watch -n 5 'python scripts/train_sac_five_behavior.py status --output outputs/sac_five_behavior_pilot1000_20261123'
```

웹은 새 실행이 생성되면 `sac_five_behavior_pilot1000_20261123`을 선택한다.
이전 run의 엄격한 주행 판정 미달은 유지하며 이번 제한 학습 승인과 구분한다.
근거·남은 실패·검증은 [pilot 기록](../records/sac-pilot-gate-20261123.md)을 따른다.
아래2026-11-22의 기본설정 설명/명령은 이전 구현 기록이며 이번 pilot 명령을 대신하지 않는다.

2026-11-22 구현. 기존 KEEP/FOLLOW 실행기와 별도의 opt-in 경로다.
구현·단위검사와 실측 정책 주행/학습을 구분한다. **실제 실행은 아래 명령으로 사용자가 시작한다.**
기존 78/78 PASS는 이 실행기 추가 전 환경 통합검사 결과다.

## 실행 중 수집·학습 시간 관찰

학습 프로세스와 설정을 유지한 채 별도 터미널에서 실행한다. Linux inotify로
이미 기록되는 로그의 도착 시간을 관찰한다. SAC 업데이트가 시작된 실행에서 사용하며,
시간 범위는 5~60초다. 기존 결과를 덮어쓰지 않도록 새 output 이름을 사용한다.

```bash
python scripts/observe_sac_five_behavior_timing.py \
  --run outputs/sac_five_behavior_joint_train_20261122 \
  --seconds 45 \
  --output outputs/sac_five_behavior_timing_20261123/next-observation.json \
  --publish-dashboard
```

수집은 직전 update 로그부터 다음 decision 로그까지, 업데이트는 decision부터 update
로그까지의 근사 시간이다. 배치 추출·전송·검증도 업데이트에 포함되므로 순수 GPU 시간이 아니다.
episode 경계·불연속 tick·합쳐진 알림은 제외한다. post-tick 후처리는 수집의 부분집합이다.
원본 report/로그를 수정하지 않으며 새 정책 실행·학습/평가 시작·재시작을 하지 않는다.
`--publish-dashboard`는 해당 실행의 `visualization/five-behavior/timing.json`에
측정 시점·분모·평균/중앙값/95백분위를 저장한다. 웹 새로고침으로 확인하며, 측정값은
그 시간 구간의 snapshot이다. 이후 구간을 보려면 관찰 명령을 다시 실행한다.

개별 정책 추론/후보 생성·검사/환경 step의 시간 분해는 이 로그 관찰만으로 불가능하다.
현재 OS의 ptrace 권한으로 py-spy 연결이 거절되어 함수 sampling은 사용자 터미널 단계가
남았다. 준비한 명령·권한 실패 근거·이번 측정 결과는
[2026-11-23 시간 관찰 기록](../records/sac-five-behavior-timing-20261123.md)을 참고한다.

## 연결된 흐름

1. `five_behavior_scene_manifest_v1`의 원본 SHA, scene/group split, 시작 frame,
   native 후보와 reset 검증 이력을 확인한다. 실제 reset에서는 현재 mask와 명령의 목표까지
   다시 대조한다. 다른 frame/목표로 조용히 대체하지 않는다.
2. 초기에는 해당 장면의 명령을 선택한다. 이후 열린 행동 결정 경계에서 실제 수집량이 적은
   명령을 우선한다. MERGE/AVOID commit과 STOP/HOLD는 환경이 잠그고 완료·재출발을 처리한다.
   이는 **SAC 수집용 scripted supplier**이며 팀원의 PPO 모델을 학습/연결한 결과가 아니다.
3. 하나의 SAC가 명령·목표·현재 상황을 포함한 기존 schema3 확장 관측으로 중심 경로를 만든다.
   기존 `HybridFanSelector`가 7후보를 생성하고 정해진 검사 순서에서 처음 통과한 후보를 고른다.
   Q값으로 7후보를 순위화하는 방식은 아니다. 기존 저속 재출발 보조는 KEEP/FOLLOW에만 작동한다.
   나머지 행동의 중심 경로는 SAC 출력이며 별도 teacher 경로를 주입하지 않는다.
4. 경로 검사·fallback·PD·Waymax 실행 결과로 행동별 보상을 계산한다. STOP의 forced HOLD tick도
   직전 실제 SAC 행동의 보상에 누적한다. 새 가짜 HOLD 행동을 저장하지 않는다.
   다음 명령을 먼저 정한 뒤 다음 관측을 닫으며 할인은 `0.99 ** delta_ticks`다.
5. 경험에는 **후보 선택 전 원래 Gaussian raw action**을 저장하고 실제 제출 경로는 별도로 기록한다.
   학습은 그 raw action의 adapter 적용 결과를 대상으로 한다. 기존 순수 SAC 경험과 혼합하지 않는다.
6. 행동별 replay 표본을 균등 배분한다. 실제 저장량이 부족한 행동의 장면을 먼저 선택하고,
   같은 행동 안에서는 scene을 먼저 균등 선택한 뒤 시작 frame을 선택한다.
   학습 중 에피소드 경계에서 저장과 행동별 개발 validation을 수행한다.

정책·Q·optimizer·alpha·replay는 모두 새로 시작한다. BC와 teacher replay는 0이다.
기존 KEEP/FOLLOW checkpoint를 그대로 이어 학습하는 명령은 아니다.
저속 보조의 hysteresis는 기존 adapter 상태로 기록되며 정책 관측에 별도 추가되지는 않는다.
따라서 순수 SAC와 동일한 환경/정책이라고 해석하지 않는다.

## 지금 실행할 연결 점검

저장소 루트, 기존 `its-merge` 환경에서 실행한다. 이전 Shapely 설치를 마쳤다면 재설치하지 않는다.
이미 존재하는 output 폴더는 재사용하지 않고 새 이름을 사용한다.

```bash
conda activate its-merge
python scripts/train_sac_five_behavior.py smoke \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --platform cpu \
  --output outputs/sac_five_behavior_joint_smoke_20261122
```

이 명령은 입력만 읽는 검사나 빌드가 아니다. **실제 원본 장면에서 7후보로 경험을 수집하고,
5행동 경험이 모두 생기면 SAC 수학 업데이트 1회를 수행한 뒤 저장·복원을 대조**한다.
검사용 최소 경험은 5전이/각 행동 1전이이며, 자연 episode 종료까지 진행하므로 실제 수집량은
더 많을 수 있다. JAX 첫 컴파일과 실제 경로 검사 때문에 기존 pytest보다 오래 걸릴 수 있다.
본 학습의 5,000전이 조건을 통과했다는 뜻은 아니며 smoke checkpoint를 본 학습에 재사용하지 않는다.

`report.json`에서 `status=COMPLETE`, `updates=1`, 다섯 `collected_by_mode > 0`,
`checkpoint_roundtrip_verified=true`를 확인한다. 충돌 없이 완주해야 하는 성능 합격 검사는 아니다.
본 학습은 자동으로 이어 시작하지 않는다.

## 공동 학습 시작

```bash
python scripts/train_sac_five_behavior.py train \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --platform auto \
  --output outputs/sac_five_behavior_joint_train_20261122
```

`auto`는 JAX가 사용 가능한 가속기를 선택하고 없으면 CPU를 쓴다. GPU를 필수로 요구하려면
`--platform cuda`, CPU로 고정하려면 `--platform cpu`다. Waymax 환경은 CPU에서 실행하고
정책 추론과 학습은 선택된 장치에서 실행한다.

기본 설정 `configs/experiments/sac_five_behavior_joint_v1.json`:

| 항목 | 초기 실행 설정 |
| --- | --- |
| seed | 0 |
| 자기경험 warmup | replay 5,000전이 이상 |
| 행동별 저장 경험 최소 | 각 64전이 이상이어야 update 허용 |
| minibatch | 256, 각 행동 51 또는 52전이 |
| replay capacity | 10,000 |
| SAC update 예산 | 1,000 |
| 저장 간격 | 25 episode, 평가 직전, 완료/정상 중단 시 |
| 평가 간격 | 직전 평가보다 500 update 이상 진행한 episode 경계 및 마지막 |
| 평가 장면 | 행동별 최대 3고유 validation scene, 장면당 시작점 1개 |

이는 초기 실행 예산이며 성능 합격선이나 충분한 학습량을 의미하지 않는다.
STOP 표본은 가능하면 실제 신호·정지표지·정체 유형을 포함한다. MERGE validation이 비어 있어
현재 기본 평가의 분모는 4행동 × 3장면 = 12 episode다. 각 episode 안의 후속 행동은 따로 기록한다.
기존 7후보의 검사 한계, 보상 수치와 PD 설정은 이번 연결에서 바꾸지 않았다.

진행 확인은 다음 명령이며 실행을 추가로 시작하지 않는다.

```bash
python scripts/train_sac_five_behavior.py status \
  --output outputs/sac_five_behavior_joint_train_20261122
```

## 중단·재개

`Ctrl+C` 한 번은 현재 episode를 마친 뒤 저장하고 종료한다. 두 번은 즉시 중단한다.
강제 종료/오류 시에는 마지막 완료 checkpoint 이후의 로그와 경험이 재개 상태에 포함되지 않는다.
중간 Waymax 상태를 복원했다고 주장하지 않는다. 다음은 **새 output 폴더**에서 기존 상태를 잇는다.

```bash
python scripts/train_sac_five_behavior.py resume \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --checkpoint outputs/sac_five_behavior_joint_train_20261122/latest-checkpoint.json \
  --platform auto \
  --output outputs/sac_five_behavior_joint_resume_20261122
```

actor/twin Q/target Q, optimizer, alpha, learner RNG, policy RNG, scene RNG,
균형 replay와 replay RNG, 행동별 누적 수집량을 복원한다. adapter 상태는 episode마다 새로 시작한다.
코드·데이터·설정·의존성 버전이 다르면 재개를 거절한다. 여기서 resume은 같은 설정/총 update
예산의 중단 재개이며, 완료한 run의 예산 확장이나 다른 관측 버전의 모델 전이를 뜻하지 않는다.
여러 장치 사이의 비트 단위 동일성이나 UUID 동일성을 보장하지 않는다.

## 모델의 행동별 평가

학습 중 기본 평가와 별도로, 전체 확보 고유 validation scene을 평가하려면 다음을 실행한다.
학습 update나 replay 삽입은 하지 않는다.

```bash
python scripts/train_sac_five_behavior.py evaluate \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --checkpoint outputs/sac_five_behavior_joint_train_20261122/latest-checkpoint.json \
  --all-scenes --platform auto \
  --output outputs/sac_five_behavior_joint_validation_20261122
```

원래 시작 명령별 episode/고유 scene/tick/정책 호출 수, 목적지 도달, 충돌, 종료 이유,
MERGE/AVOID/STOP 완료, STOP 실제 재출발/대기 종료, 후보 거절·adapter 개입을 기록한다.
초기 tick0 명령 할당과 그 이후 명령 전환을 구분한다. 명령 전환 횟수 자체가 전환 성공률은 아니다.
원본 데이터 오류가 있는 episode는 기록에 남기고 성공률·충돌률의 평가 분모에서 제외한다.
제어 범위/짧은 목적지는 각 episode의 `initial_route`에서 확인한다.

현재 전체 평가 대상은 KEEP18/FOLLOW13/MERGE0/AVOID3/STOP11 = 45 scene·명령 쌍이다.
같은 장면의 행동별 반복을 45개의 독립 도로 장면이라고 세지 않는다.
MERGE는 `NOT_EVALUATED`, rate는 `null`이다. `qualified=false`를 유지하며, 전체 5행동 성능
입증/독립 test/Rule 대비 개선으로 해석하지 않는다. 공식 WOMD training_20s에서 나눈 개발 split이며
drive·시간 구간 독립성은 미확인이다. Rule와 동일 조건의 5행동 비교 실행기는 이번 범위에 포함하지 않는다.

## 산출물과 한계

| 파일 | 내용 |
| --- | --- |
| `plan.json`, `preflight.json` | 설정·버전·데이터 coverage·실행 범위 |
| `report.json` | 진행, 행동별 수집량, 최근 완료 checkpoint, 오류 |
| `ticks.jsonl` | forced HOLD를 포함한 모든 실제 tick의 명령·보상·source·결과 |
| `decisions.jsonl` | Gaussian 원본/실제 제출 경로/7후보/검사 결과, replay 위치·시간·할인 |
| `updates.jsonl` | 실제 SAC update의 loss/Q/alpha/유한성 |
| `episodes.jsonl` | 실제 종료, 명령 전환, 목표 범위, 완료·정지·재출발 |
| `checkpoints/`, `latest-checkpoint.json` | 에피소드 경계의 전체 저장 상태와 checksum |
| `validation-update-*/report.json` | 해당 모델의 행동별 개발 평가 |

현재 train 고유 scene은 KEEP26/FOLLOW15/MERGE1/AVOID5/STOP15다. MERGE 한 장면을
반복 수집해 전이 수를 맞춰도 실제 합류 상황의 다양성이 늘어난 것은 아니다.
증강 생성기는 사용자 방침대로 후순위이며 이번에 생성하지 않았다.
주기적 전체 checkpoint는 replay까지 포함하므로 보관 개수에 따라 디스크 사용량이 늘어난다.

입력만 다시 확인하려면 `check --manifest ... --platform cpu --output <새 폴더>`를 사용한다.
`check`는 원본 bytes/메타데이터 검사이며 현재 코드의 Waymax reset/경로 실행을 대신하지 않는다.
source 변경 후 같은 소스의 증거가 필요하면 새 보고서를 만든다.

관련 구현: `src/training/sac/five_behavior_data.py`, `five_behavior_collection.py`,
`five_behavior_runner.py`, `scripts/train_sac_five_behavior.py`.
작업·검증 기록: [공동 학습 연결 기록](../records/sac-five-behavior-joint-20261122.md).

## 웹에서 진행 확인

기존 SAC 웹이 5행동 `smoke/train/resume` 실행을 자동 발견한다. 실행 중인 최신 run이
기본 선택되며, 실험을 직접 선택하거나 `?run=<output 폴더 이름>`을 지정하면 선택을 유지한다.
5초마다 보고서와 완료된 tick/update 로그를 다시 읽는다. 개발 상태는 최대 15초 간격이다.

- 전체 초기 경험량, 행동별 누적 수집/현재 replay/최소 필요량, SAC update 진행률을 구분한다.
  전체 경험이 충분해도 특정 행동이 부족하면 그 행동과 대기 이유를 표시한다.
- 현재 명령·stage·tick·속도·마지막 기록 시각, 실제 프로세스 생존, 최근 checkpoint를 표시한다.
  경험이 늘지 않는 HOLD도 tick 기록으로 관찰한다. 기록이 없다는 이유만으로 중단이라 판정하지 않는다.
- 평가 모델의 update와 평가 분모를 표시한다. 같은 run의 checkpoint에 연결된 개발 평가만 읽으며,
  다른 run/훈련 episode를 평가에 섞지 않는다. MERGE validation 0은 미평가다.
- 기존 KEEP/FOLLOW 결과와 GIF는 실험 선택으로 유지한다. 5행동은 저장된 수집 로그를 읽는
  **주행 재생 화면**으로 연결했다. 행동·완료 episode를 선택하고 재생/일시정지, 속도,
  슬라이더, 첫 거절·정지 시작으로 이동할 수 있다. 지도·주변 차량·7후보·검사 사유·실제 기록 궤적을 표시한다.
  STOP처럼 episode 중간에 전환된 명령도 선택할 수 있다. 학습 수집 주행이며 성능평가 영상이 아니다.
- 모니터/새 학습/재개/전체 개발 평가 명령을 복사할 수 있다. 웹에서 학습을 자동 실행하지 않는다.

서버 코드를 갱신한 경우 **웹 서버가 실행 중인 터미널에서만** Ctrl+C 한 번으로 웹을 끝내고,
다음 명령으로 다시 연다. 학습 터미널은 그대로 둔다.

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate its-merge
python scripts/serve_sac_dashboard.py
```

[5행동 본 학습 진행](http://localhost:8765/?run=sac_five_behavior_joint_train_20261122).
브라우저만 새로 고치면 이미 실행 중인 Python 서버의 코드까지 바뀌지는 않는다.
서버를 새로 실행한 뒤에는 새 학습 output을 자동 발견하므로 run마다 서버를 재시작할 필요는 없다.
사용자가 확정한 의미 있는 실행 변경의 웹 동시 갱신 원칙은 `AGENTS.md` §7을 따른다.

[smoke 실패 주행 재생](http://localhost:8765/?run=sac_five_behavior_joint_smoke_20261122#videos)과
[본 학습 수집 주행 재생](http://localhost:8765/?run=sac_five_behavior_joint_train_20261122#videos).
새 서버는 완료 episode 목록을 5초마다 읽고 최근 100개 중 선택한 기록을 변환한다.
현재 진행 중인 episode는 완료 후 목록에 추가된다. 기존 서버에서도 미리 내보낸 smoke 4개와
train 5개 snapshot은 새로고침하면 볼 수 있다. **새 완료 episode 자동 발견 API는 웹 서버를 한 번 재시작해야 적용된다.**

저장 기록을 별도 JSON snapshot으로 내보내려면 다음 명령을 쓴다. 정책/시뮬레이터를 재실행하지 않는다.
새 서버에서는 이 명령을 반복할 필요가 없다.

```bash
python scripts/prepare_sac_five_behavior_trace.py \
  --run outputs/sac_five_behavior_joint_train_20261122 --max-episodes 5
```

자차는 decision의 실행 전 실제 위치, 주변 차량은 같은 원본 frame의 기록을 표시한다.
미검사 후보를 실패로 세지 않는다. 기존 로그에 없는 HOLD/최종 실행 후 위치나 fallback 경로는
만들어 그리지 않는다. 저장 시점에 추가 계측이 있다면 충돌 상대/실행 후 위치도 별도 표시한다.
실패 분석·검증 범위는 [주행 재생 작업 기록](../records/sac-five-behavior-trace-20261123.md)을 참고한다.

## 행동별 수집 경험 구성

진행 화면의 **행동별 수집 경험 구성**은 실제 명령별 전이 수·고유 장면·방문/반복 횟수·
한 장면 최대 비중, 이동/정지 tick, 제출 거절·7후보 선택 실패·비상제동, 명령 완료와 전환을 표시한다.
장면별 분포를 선택할 수 있고, 완료 episode의 종료 사유는 시작 명령별 별도 표로 표시한다.
집계는 이 output의 기록만 포함하므로 재개 전 누적 경험이나 실제 replay 배치 비율과 구분한다.

정지 기준은 유효 물리 tick의 실행 후 속도 0.1m/s 미만이다. STOP은 HOLD 대기·목표 앞 정지·
목표 근처(HOLD 전)·목표 범위 밖 기타·미확인으로 나눈다. 목표 앞 정지를 실패라고 단정하지 않는다.
기존 로그에 post-step 위치가 없으면 정확히 다음 tick의 pre-step anchor를 사용하고,
그것도 없으면 미확인으로 남긴다. 현재 tick의 pre-step 위치로 대체하지 않는다.
목표 허용 거리는 실행 report SHA와 일치하는 환경 설정에서만 읽는다.

새 서버의 `/api/collection?id=<run>`은 추가된 완성 JSONL 줄만 읽어 5초마다 갱신한다.
새 endpoint를 적용하려면 웹 서버만 한 번 재시작한다. 이전 서버에서도 내보낸 snapshot은 볼 수 있다.

```bash
python scripts/sac_five_behavior_composition.py \
  --run outputs/sac_five_behavior_joint_train_20261122
```

저장 위치는 해당 run의 `visualization/five-behavior/composition.json`이다. 학습/물리 주행을
재실행하지 않는다. 원본 파일의 완성 prefix 길이·SHA와 보고서/로그 간 집계 차이를 함께 저장한다.
코드/설정이 실행 당시와 달라졌다면 추가 평가·재개 전에 정합 확인 안내를 표시한다.
이 비교는 의존성·장치 호환성 전체 검사나 실행 중 프로세스 변경을 의미하지 않는다.

작업 기록: [수집 구성과 자원 사용 확인](../records/sac-five-behavior-composition-20261123.md).

## 고정 평가 재생과 Actor 이전 실험 (2026-11-23)

주행 화면의 첫 선택은 가능한 최신 **고정 모델 개발 평가**다. `학습 중 수집`은 별도 선택이며
최종 정책 성능으로 취급하지 않는다. 행동 선택은 해당 행동을 포함하는 episode를 고른다.
선택한 episode의 모든 행동/시간을 유지하고 실제 `time_s` 간격으로 재생한다.
MERGE validation이 없는 기존 실행은 평가 재생에서도 MERGE 기록 없음으로 표시한다.

기존 최종 평가 12회를 내보냈으므로 현재 웹은 새로고침만 해도 볼 수 있다.
향후 평가 자동 발견과 Actor 이전 이력 표시를 포함한 새 Python backend 적용은
**사용자가 기존 웹 터미널에서 Ctrl+C 후** 다음을 실행한다(새 서버를 중복 실행하지 않는다).

```bash
conda activate its-merge
python scripts/serve_sac_dashboard.py
```

저장 로그만 내보내는 재현 명령:

```bash
python scripts/prepare_sac_five_behavior_trace.py \
  --run outputs/sac_five_behavior_joint_train_20261122 \
  --source validation-update-0001000 --max-episodes 100
```

### 별도 Actor-only 이전

`configs/experiments/sac_five_behavior_actor_transfer_v1.json`은
`outputs/sac_refresh_matched10000_20261121/control10000`의 10,000회 Actor만 읽는다.
원본 SHA와 모델 factory SHA를 검사하고 mean_gain=0.0001, integrated B(float64),
head LayerNorm 및 Critic의 physical_whitened/zero_q 구조를 보존한다.
Critic/target/optimizer/alpha/replay와 이번 update counter는 새로 시작한다.
BC/teacher replay는 0이고 7후보·보상·안전검사는 유지한다. 기본 fresh 설정은 유지했다.
원본 Actor 이력과 이번 업데이트 수를 보고서·웹에서 구분한다.
이는 기존 실행을 resume하는 명령이 아니며 B 평균 옵션의 별도 비교 실험이다.

고정 TRAIN 입력 5조건/3장면의 검사에서 기존 Actor 평균은 큰 후방 출력을 줄였지만
MERGE/AVOID/STOP의 모든 후보 거절이 남았다. 따라서 **본 학습 권장/주행 검증 통과 상태가 아니다**.
관측 tensor shape 호환은 새 행동/신호/목표 의미의 학습을 보장하지 않는다.
우선 MERGE/AVOID의 도로 경계 첫 위반과 STOP의 운동 한계 항목을 확인한다.

실행 연결을 직접 확인하려면 아래 smoke를 사용한다. 실제 수집·SAC 1update·저장 복원을 실행하며
이 작업에서는 실행하지 않았다. 기존 source가 달라진 run의 resume/evaluate 보호 검사는 우회하지 않는다.

```bash
conda activate its-merge
python scripts/train_sac_five_behavior.py smoke \
  --configuration configs/experiments/sac_five_behavior_actor_transfer_v1.json \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --platform cpu \
  --output outputs/sac_five_behavior_actor_transfer_smoke_20261123
```

고정 입력 비교 재현(학습/실제 주행 없음, 출력 폴더는 새 이름 사용):

```bash
python scripts/inspect_sac_actor_transfer.py \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --baseline-checkpoint outputs/sac_five_behavior_joint_train_20261122/checkpoints/episode-000051-update-0001000 \
  --output outputs/sac_five_behavior_transfer_fixed_input_new
```

[검증 수치·한계·다음 작업](../records/sac-five-behavior-transfer-and-playback-20261123.md).

## 2026-11-23 짧은 주행 판정: 학습 보류

기존 Actor 이전과 공유 경계 복원 후에도 실제 주행에서 실패가 남았다.
`validate_sac_transfer_drive.py`는 가중치를 고정하고 한 번에 최대100물리tick만 실행하며
학습·replay 저장 없이 안전·명령 전환·완료를 검사한다. 단순 10초 종료를 성공으로 세지 않는다.
기존 Actor→명령별 규칙 보조→지도 경계 보완의3arm 모두 `training_ready=false`였다.

- 지도 틈: 동일 road_line의 양쪽 샘플 grid를 정합해113개 수치 틈→0. 안전마진 유지.
- MERGE/AVOID: 시작10tick 통과 후 도로 이탈 예측 재발, 행동 완료0.
- KEEP/FOLLOW 시작: tick5 STOP 전환 뒤3.3초에 후방 충돌.
- STOP: 안정화 후보16tick 통과 뒤 곡률 거절, 출발 미달.

따라서 위 Actor smoke/학습 명령을 다음 단계로 실행할 것을 권장하는 상태가 아니다.
`configs/experiments/sac_five_behavior_command_trial_v1.json`은 **미채택 진단 옵션**이고
`training_permitted=false`로 smoke/train/resume을 막았다. 기본 설정의7후보/보상/검사는 유지했다.
짧은 검증 결과표와 같은 Actor의 보완 전후5GIF는 기존 joint run 화면의
`다음 학습 전 짧은 주행 검증`에 표시한다. 웹 새로고침으로 적용된다.

```bash
# 필요하면 새 출력 이름으로 현재 코드를 재검증한다. 학습 명령이 아니다.
python scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_command_trial_v1.json \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --ticks 100 --output outputs/sac_transfer_short_drive_recheck
```

[보완·실제 주행·실패 근거와 후속 작업](../records/sac-transfer-short-drive-20261123.md).

## 2026-11-23 후속 복구 점검: 여전히 학습 보류

`command_trial_v3`는 별도 규칙 보조 진단이며 저속 횡방향 잔차와 목표 속도를 보완한다.
SAC 가중치가 개선된 실험이 아니고 기본 train/evaluate 설정도 바꾸지 않았다. 학습은 계속 차단한다.
최신 전체5조건/3scene에서 M/A NEW21/100·행동 완료0, STOP NEW67/100·변위0.965m·완료0.
이후 STOP 계산 상한 보완의 별도6초1조건은 NEW42/60·거절18/60·비상2·변위0.961m·완료0이다.
서로 다른 길이/소스 결과를 합쳐 전체5행동 검증 완료로 해석하지 않는다.

KEEP/FOLLOW의 자동 traffic STOP을 FOLLOW로 바꾼 상위 명령 원인 분리에서는 충돌이3.3초에서
9.5/8.4초로 늦어졌지만 여전히 실패했다. `--supplier moving-lead-follow --modes KEEP FOLLOW`는
진단 전용이며 실제 PPO를 대신하는 채택 설정이 아니다. `--modes STOP --ticks 60`도 부분 검사다.

웹의 짧은 주행 점검에서 최신/이전 비교 GIF와 중단·실패 기록을 확인한다. 새로고침으로 적용된다.
다음은 매tick 경로 재생성과 PD 가감속 정합, 저속 잔차의 곡률변화율을 보완하고 같은 조건 실제
주행을 재검증하는 것이다. [자세한 근거·명령·미실행 범위](../records/sac-command-recovery-nextfix-20261123.md).

## 2026-11-23 08:43 이후 PD 참조 보완: 일부 개선, 본 학습 보류

별도 `command_trial_v4`는 기존 PD가 보는 첫 참조 속도와 실제 보간 제약을 목적함수에 반영한다.
7후보·안전검사·보상·PD를 유지하며 고정 Actor10000의 규칙 보조 진단이다. 학습 가중치 개선이 아니고
`training_permitted=false`다. `final-native`의 TRAIN5조건/고유3scene·366tick에서
MERGE NEW83/100·완료1·비상15, AVOID NEW82/100·완료0·비상14, STOP NEW100/100·비상0·완료0이다.
KEEP/FOLLOW 시작은 각각3.3초 충돌로 미해결이다. STOP의 수락100회는 정지 목표 완료·재출발 성공이 아니다.

개발 validation4조건/고유4scene에서도 KEEP/FOLLOW 충돌, AVOID/STOP 미완료가 남으며 MERGE 장면0이다.
추가 STOP 잔차 보정은 NEW82→45/100·정지4→38/100으로 악화한 기록까지 보존한다.
AVOID 전체8조건의 완료 기하 점검에서 TRAIN1조건은 필요한 최소 경로 좌표61.453m가
유한 지도 최대56.646m를 넘어 기록 재생 구간에서 추월 완료가 불가능했다. 나머지7조건의 성공을 뜻하지 않는다.
기존 manifest는 고정하고 신규 선정 단계에서 이 조건을 교정해야 한다.

실제 명령·실패 근거·소스 식별자·최신 웹 비교는
[PD 보완 및 AVOID 적합성 기록](../records/sac-pd-recovery-20261123.md)을 기준으로 이어간다.

## 2026-11-23 후속: 명령 재선정과 STOP 목표·재출발

기존 manifest는 보존하고 `sac_obstruction_rebound_v3_20261123/manifest.json`에
동일47시작점/44scene의 실제 reset 결과111조건을 별도 기록했다. 움직이는 FOLLOW 대상으로 만든
고정 traffic STOP4조건을 제외하고, 멀어지는 빠른 앞차를 AVOID 대상으로 고르는 조건을 수정했다.
AVOID target14→2 조건은 완료 불가능 필요조건에 더 이상 걸리지 않지만 실제120tick 시간 초과가
남았다. 필요조건 통과는 주행 가능성/성공 판정이 아니다. MERGE validation은 여전히0이다.

`command_trial_v6b`는 PD 목표 속도·저속 STOP 잔차/측정 횡가속 보존과 후방 차량 traffic STOP
생성 오류를 보완하는 **고정 Actor의 미채택 규칙 보조 진단**이다. 학습 성능 개선이 아니고
training_permitted=false다. PD·보상·7후보·안전 기준을 유지한다. 기존 v1~v6 실험은 보존한다.

STOP 두 TRAIN 조건에서 목표 정지·HOLD·해제·실제 재출발을 확인했지만, 한 조건의 재출발 이후
KEEP 경로 거절·제동·후방 충돌과 신호/표지판 개발 validation 실패가 남았다. 본 학습은 보류한다.
짧은 실행기는 현재 최대200물리tick이며 `--conditions scene:start:MODE`로 명시적으로 선택한다.
같은 명령 선정본의 보완 전후 GIF와 STOP 단계 시각은 웹의 기존 joint run에서 새로고침으로 확인한다.
실행 분모·원인·비교 설정·재현 명령은 [목표·재출발 보완 기록](../records/sac-goal-recovery-20261123.md)에 남긴다.

## 2026-11-23 추가: STOP 보간과 저속 재출발의 PD 이동거리

공통 `Trajectory`에서 아직 움직이는 1mm suffix를 강제로 정지시키던 처리를 제한했다.
수치적 정지만 정렬하며 실제 anchor는 유지한다. 공통 보간 변경이므로 과거 보고서의 실행 소스와 구분한다.
새 Rule-based/SAC 실행은 같은 보간을 쓰지만 이번에 전체 Rule-based 재평가는 하지 않았다.

미채택 trial_v7은 잔차 계수를 경로 전체에 일정하게 적용하고 v8/v9는 STOP 접근 속도·제동 시작을
보완했다. v10의 저속 KEEP 지도 끝 여유 조정은 재출발을 가능하게 했지만 PD overshoot로 비상이
늘었다. v11은 저속 KEEP 후보 최적화에 기존 직선 PD의 이동거리도 제한한다. 전체 가상PD/차체 도로
검사는 그대로 최종 판정하며 조향·수치정지 정렬까지 affine 모델이 완전히 대체하는 것은 아니다.

TRAIN 표지판5874…에서 v9 정지 후 재출발0 → v11 재출발 후157tick ROUTE_GOAL을 확인했다.
재출발 이후29tick은 NEW27/REUSED2·비상0. STOP 접근 중 비상8은 여전히 남는다.
고정 Actor의 규칙 보조 보완이지 SAC 가중치 개선이나 전체5행동 안정성 통과가 아니다.
모든 새 trial은 training_permitted=false이고 기본 설정·7후보·PD·보상·안전 임계값은 유지했다.
후방 충돌·지도 끝 조건과 설정별 악화/실행 오류를 포함한 결과 및 웹/노션 반영 상태는
[이번 후속 기록](../records/sac-remaining-recovery-20261123.md)을 따른다.

## 2026-11-23 추가: STOP 접근 PD 제약·정지 유지

trial_v12는 STOP 접근에도 PD 이동거리 제약을 적용한다. trial_v14는 기존 위치·속도 기준에
들어온 명령의 목표 속도를0으로 유지해, 다시 가속하면서 대기 시간이 초기화되는 것을 막는다.
명령/episode 변경이나 위치 범위 이탈 시 유지 상태를 해제하며 완료 기준은 바꾸지 않는다.
v13/v14의 생성 jerk 여유19.5는 TRAIN 재출발 실패·비상65tick으로 악화해 채택하지 않았다.
trial_v15는 기존16/18.5 여유를 복원하고 PD 거리·정지 유지 수정만 결합한 **미채택 진단**이다.

최신6조건/844tick에서 표지판2조건의 비상은8→7,13→9로 감소했으나 신호는10→11로 증가했다.
4조건은 STOP완료·재출발을 유지했고 기존 후방충돌2조건은 여전히 실패했다.
학습/replay0·Actor고정이며 본 학습 준비 통과가 아니다. 모든 trial의 training_permitted=false 유지.
웹은 기존 joint run에 개선·악화 비교를 함께 보존한다. 상세 분모/재현/실패 원인은
[STOP 접근 후속 기록](../records/sac-stop-approach-20261123.md)을 따른다.

## 2026-11-23 공통 PD·관측 감속 예측 비교

사용자는 공통 PD와 관측 기반 뒤차 감속 예측의 **별도 비교**를 허용했으며 기본 채택은 미확정이다.
기본 PD6/CV를 보존하고 `experimental_pd`/`experimental_prediction`의
`COMPARISON_ONLY_NOT_ADOPTED` 설정에서만 시험한다. 실제 PD·가상 PD·후보의 PD 예측에
같은 이득을 사용한다. 뒤차 예측은 현재/과거3·6·11개 속도 관측을 비교하며 미래 로그를 입력하지 않는다.
감속 지속을 보장하지 않고, 실제 차량은 계속 원본 로그로 진행한다. 충돌·도로·운동 한계와 보상은 유지한다.

17개 고정 Actor10000 진단(24episode/3176tick, 고유6조건 반복)을 완료했다. PD10/v18은
validation 표지판82b9를194tick ROUTE_GOAL·거절/비상0·정지/재출발까지 통과했다.
그러나 TRAIN 표지판 재출발 회귀와 정체2조건 후방충돌은 남았다. 신호738b는 비상0이지만
거절1·기록끝 이전 실제 재출발 미확인이다. **새 SAC 학습 개선이나 전체 안정성 통과가 아니다.**

정체 STOP의 새 원거리 목표에 대한 접근 목적과, 먼 정지 선행차 때문에 HOLD를 지속하는
해제 조건도 별도 trial로 분리했다. 최초 정지·해제는 확인했지만 곧 새 STOP으로 재진입하고
최종66tick 후방충돌하여 채택하지 않았다. 모든 trial은 `training_permitted=false`다.
실행별 설정·SHA·실패·재현 명령과 다음 수정은 [비교 기록](../records/sac-stop-control-20261123.md)에 남긴다.
기존 replay/resume과 혼용하지 않으며 다음 본 학습은 사용자 직접 실행 원칙을 유지한다.

## 2026-11-23 STOP 재진입·곡선 재출발 후속 비교

선행차의 부분 차로 점유를 반영하는 별도 바인딩과 v24~v26 후보 생성 비교를 추가했다.
v25는 저속0.01m/s 경계 시점을 후보 제약에 포함한다. TRAIN5874의 동일 PD10/CV 비교에서
189tick ROUTE_GOAL·NEW189·거절/비상0·정지 판정/해제/재출발을 확인했다.
이것은 고정 Actor의 규칙 보조 개선이며 순수 SAC 학습 개선이나 기본 채택이 아니다.
AVOID 재검증은8조건 완료0이고 MERGE 확대 조사에서도 새 평가 후보를 확보하지 못했다.
본 학습 보류와 실험별 적용 범위·원인·웹 근거는
[STOP 재진입·곡선 재출발 기록](../records/sac-reentry-curve-20261123.md)을 따른다.

## 2026-11-23 STOP 반복 해제와 AVOID 실행 조건 후속 진단

`available_progress_v2` 비교는 정지 앞차 뒤의 새 목표가 이미 STOP 완료 범위 안이면
HOLD를 유지한다. TRAIN13aa의 반복 STOP은 3→1, 3164는 2→1로 줄었지만 후방충돌은
남았다. 뒤차 진행 하한·부호 있는 STOP 목표·가상 PD 보정 v27~v30도 별도 비교이며
기본 채택하지 않았다. e186의 최선 비교는 비상15→9이나 두 번째 STOP 미완료다.

캐시 4,055장면에서 새 TRAIN AVOID 1조건을 실제 reset으로 확보했지만, 후보 보완 후에도
3tick 이후 다시 거절되어 시간초과했다. 실제 주행 가능한 초기 상황군은 미확보다.
학습을 시작하기 전에 정책이 완벽해야 한다는 뜻은 아니며, 현재 후보 생성·명령·자료
오류를 정책 학습 문제와 구분하려는 점검이다. 새 trial은 학습 비활성을 유지한다.
[AVOID 조건표](sac-avoid-training-conditions.md)와
[8실행·12episode 후속 기록](../records/sac-stop-avoid-ready-20261123.md)을 따른다.

## 2026-11-23 AVOID 연속 재계획 후속 비교

기존 최초 실패3상태를 재현해 Actor 잔차를 제거해도 기준 경로의 곡률 변화율 위반이
남는 것을 확인했다. v31~v37은 횡방향 보간 제약, 실제 지도 차체 여유, 선형화한 동일 PD
추종, 목표 차로 진입 중 속도 목적, 기존 예측의 진입 차량과 제동 후보를 나눠 비교한다.
최종 v37은 AVOID에 적용하며 다른 행동의 기준은 기존 v30으로 보존한다. 모두 미채택 trial이다.

TRAIN c6a3 한 조건에서102tick 회피 완료 후 KEEP,196tick 기록끝까지 충돌 미관측을
확인했다. 비상14tick·전체후보실패17이 남아 전체 안정 주행을 뜻하지 않는다.
안전검사·PD·보상·예측·120tick 제한·완료10tick·7후보는 바꾸지 않았다.
같은 고정 Actor10000의 후보 생성 보완이며 학습은0, 새 본 학습은 자동 시작하지 않는다.
실패 비교·추가 회귀·검증 분모는 [AVOID 재계획 기록](../records/sac-avoid-replan-20261123.md)을 따른다.


## 2026-11-23 후속: 근본 원인·보간 비교

추가 목표식 감사: `pd_profile`, `pd_bounded_profile`, `_forward_profile`의 첫 참조속도
목표에 3점 전용 `5*p[2]`가 남아 있었다. 이제 공통 보간 모듈의
`first_knot_velocity_weights()`를 사용한다. 기본3점의 계수는 정확히 같고,
5점 비교에서는 실제 PD가 읽는 첫 미래 knot 미분과 일치한다. 이전5점 실험은
당시 소스 SHA와 함께 보존하며 같은 config를 새 코드로 실행하면 이 수정이 적용된다.

`sac_five_behavior_pd_objective_trial.json`은 이 수정의 비교 입구다.
`sac_five_behavior_predictive_stop_geometry_trial.json`은 현재 속도와 관계없이 STOP의
미래3초 횡방향 제약을 적용하는 별도 비교다. 단일 상태 통과와 전체 주행 성공을 구분한다.
`sac_five_behavior_one_step_feasibility_trial.json`은 목표식 수정+기존 정렬 일치 옵션에서
고정 종방향 거리 상한에 한해 다음0.1초 상태의1D LP 가능성을 확인한다. 현재 후보가 다음
문제를 불가능하게 만들면 동일 제약 내에서 첫 참조 속도0을 목표로 한 제동 후보를 재검사한다. 두 후보 모두 실패하면
원래 후보를 일반 안전검사에 맡긴다. 이동 차량의 시간별 제약은 임의로 연장하지 않고 이
추가 검사를 건너뛴다. 실제2D 안전성이나 무한 시간 재계획 가능성을 보장하는 방법은 아니다.
세 설정 모두 비교 전용·학습 비활성이고, 최종7후보·PD·보상·안전 한계는 그대로다.
근거 및 회귀는 `docs/records/sac-replan-viability-20261123.md`에 기록한다.

공통 STOP 경계 검사의 미래 차체 방향도 `trajectory.yaws(times)`로 일치시켰다.
이전 구현은 미래 정지 구간의 차체를 현재 자차 yaw로 되돌려, 공통 도로/충돌 검사·PD와
다른 footprint를 검사했다. 이는 §6의 정지 구간 이전 유효 yaw 유지와 다른 구현이었다.
목표선·마진·허용오차는 바꾸지 않았다. 동일 XY의 e186 경계 초과11.56mm는 올바른
정지 방향에서7.89mm 안쪽으로 바뀌었다. 실제 경계 초과는 계속 거절하는 회귀를 포함한다.
`sac_five_behavior_stop_pose_consistency_trial.json`은 이 수정과 전체 STOP 기하 보완의
실제 비교 입구이며, 공통 계산 수정은 향후 Rule-Based/SAC 양쪽에 적용된다.

후속 계산 정합성 비교는 `sac_five_behavior_linear_consistency_trial.json`과
`sac_five_behavior_aligned_consistency_trial.json`으로 분리한다. 선형 후보 모델에
좌표별 정지 suffix 자동 정렬을 적용하면 base+basis와 최종 XY의 미분값이 달라진다.
첫 옵션은 후보 계산에서 자동 정렬을 제외하고, 둘째는 최종 XY에서 관찰한 정렬
구간을 고정한 선형 모델로 다시 계산한다. 정렬 구간이 순환하면 최초 후보로 돌아가
기존 검사에 맡긴다. 정책 표본이나 최종 7후보 수를 늘리지 않는다.

`Trajectory(..., align_stationary_suffix=False, model_stationary_suffix=...)`는
실행할 수 없는 내부 계산 모델이며 환경 검사는 이를 거부한다. 실제 XY의 정렬,
안전검사·보상·PD는 그대로다. 두 옵션 모두 비교 전용·학습 비활성이고, 새로운 SAC
학습 성과나 §6 기본 채택을 의미하지 않는다. 결과와 실패는
`docs/records/sac-curvature-consistency-20261123.md`에 기록한다.

사용자는 임시 조건 추가보다 실패 재현·원인 분리를 우선하고 규약 변경 전에 설명/동의를
요구했다(AGENTS §8). §6의 3점 knot 미분을 주변5점 국소4차 미분으로 바꾸는 **별도 비교**를
허용했으며 기본 채택은 미정이다. 원래30점·실제 앵커·Hermite C2·물리 한계는 유지한다.
정확한 계약 차이는 [공통 계약](../contracts/planning.md), 실제 실패/개선과 재현은
[근본 원인 기록](../records/sac-constraint-root-20261123.md)을 따른다.

`configs/experiments/sac_five_behavior_predictive_interpolation_trial.json`은 공통 보간 비교,
`...predictive_physics_trial.json`은 후보 횡가속도·접선 jerk 누락 보완,
`...continued_physics_trial.json`은 회피/합류 완료 후KEEP에도 같은 생성 제약을 유지하는 비교다.
모두 학습 비활성·고정 Actor10000이며 기존 replay/resume과 혼용하지 않는다.
주행 명령 완료와 전체 route 목표, 비상/제동/거절, 시작 명령과 이후 STOP 전환을 분리해서 읽는다.
새 보간의 고속 AVOID 실패와 STOP 회귀가 남아 기본 설정 및 전체5행동 본 학습은 미채택이다.

## 2026-11-23 후속: STOP 정지 목적과 학습 진입 분리

`StopRestObjectiveReference`와 `sac_five_behavior_stop_rest_objective_trial.json`은
기존 STOP 목표 속도가 정확히0인 경우에만 첫 참조 속도의 최적화 목표를0으로 둔다.
기존 속도 오차에 비례한 감속이 고정 목표의 남은 거리를 소진하는지 확인하는 별도 비교다.
기존 거리·뒤차 하한·가속도/jerk 제약, 7후보, SAC 잔차, 보상·PD·전체 안전검사는 유지한다.
새 기본 규약이나 학습 설정으로 채택하지 않았으며 `training_permitted=false`다.
결과·같은 상태의 원인 분리·재현은
[학습 진입 원인 점검](../records/sac-training-entry-audit-20261123.md)을 따른다.

학습 진입 검토와 최종 정책 성능 검증은 구분한다. 현 짧은 주행 실행기의
`training_ready`는 모든 후보 실패/비상0·행동 완료를 요구하는 엄격한 진단 판정이고,
미채택 trial을 학습으로 승격할 권한은 아니다. 제한된 pilot에 필요한 실행 정합성,
학습 가능한5행동 사례, 유효한 경험·보상·종료 연결을 먼저 확인하고, 다른seed·독립test와
최종Rule-Based 비교는 학습 후 성능 검증으로 별도 계획한다. 완벽한 정책을 학습 전
요구하거나 현재 안전 기준을 낮추자는 뜻이 아니다. 기존 판정/학습 차단은 이번에 변경하지 않았다.

## 2026-11-24 — 주행 보완 비교 옵션과 native checkpoint 진단

상세 결과: `docs/records/sac-execution-fix-20261124.md`.

- `validate_sac_transfer_drive.py --checkpoint <native joint checkpoint>`는 구성/코드 변경 후의
  **고정 모델 추론 비교**다. initialization/관측/action schema·learner SHA·BC0를 검사한다.
  원본/평가 versions를 모두 기록하고 가중치 전후 SHA를 확인한다. replay/optimizer resume가 아니다.
  `updates=0`(이번 업데이트)과 `model_updates=1000`(모델의 기존 업데이트)을 구분한다.
- 선택적인 `residual_speed_budget=sampled_derivative_v1`은 KEEP/FOLLOW residual이 추가하는
  속도 여유를 reference에 확보한다. 최종 안전검사와7후보는 유지한다.
- `command_reference=pd_map_bounded_avoid_v1`은 회전한 ego 축에서 고정 ±4m knot box 대신
  지도/PD/물리 제약으로 AVOID 횡방향 해를 구한다. 주행 안정성 채택은 별도다.
- `stop_residual_kinematics=ray_search_v1`은 STOP의 합성 residual 방향에서 최대8회 이분 탐색으로
  실제 검사한 운동학 통과 크기만 선택한다. 0과1을 포함해 최대10회 내부 운동학 검사하며
  새 actor 표본·최종7후보 수를 늘리지 않는다. feasible set 단조성/전역 최대 크기를 주장하지 않는다.
  원래 reference도 불가능하면 원본을 최종 검사에 돌려보내며 안전검사를 우회하지 않는다.
  규칙 보조 action adapter의 개선이며 새로운 SAC 학습 성과가 아니다.
- `current_lane_progress=acceleration_floor_v1 / protect_current_speed_v2` 비교는 후방 충돌 해결에
  실패했다. 기본/다음 구성에 채택하지 않았다.
- `observed_rear_motion_window_v4`: 사용자11/24 별도 비교 허용. 과거1초 가속 추세를 기존 감속
  추세와 분리해 반영하고 미래 속도 상계에 맞춰 swept-check 간격도 계산한다.
  기본은 기존 설정 그대로. 실제 두 장면 비교에서 충돌이 남아 **미채택**이다.
- `traffic_station`은 주변 차량의 진행 좌표를 지도 끝으로 자르지 않는다. 자차의 corridor/지도 끝은
  확장하지 않고 기존 full collision checker를 유지한다. 임시 goal 검사보다 실제 mission goal을
  먼저 적용하도록 인접 route 생성도 수정했다. 기존112행의 binding 변경0, 새 manifest로 reset 기록.
- 다음1000회 구성 `sac_five_behavior_pilot1000_execution_fix_v1.json`은 준비/입력 확인 상태이며
  `training_permitted=false`. 같은 초기Actor10000에서 fresh critics/replay로 다시 비교하는 구성이다.
  이전 pilot1000을 이어 총2000회로 resume하는 명령이 아니다. 기존1회 pilot 승인을 복사하지 않았다.

기존 안정성 미달·고정 validation·실패 영상은 보존한다. subset 회귀 통과 또는 수집923transition의
저장/재로딩 통과가 안정 정책,5행동 검증,추가 학습 시작 판정을 대신하지 않는다.

## 2026-11-24 AVOID safe evasion v2와 동일 조건 대조

사용자 확정에 따라 `avoid_completion=safe_evasion_v2`를 새 환경/공동 구성에 구현했다.
기존 `passed_target_v1`은 키가 생략된 과거 구성에 남긴다.
`src/environment/five_behavior/avoid_completion.py`가 대상의 현재/과거 기반 예측 점유 분리와
검사된 실행 상태를 확인하고, 기존 환경의 차로·방향·진행·1초 dwell 조건과 결합한다.
상세 계약은 `docs/contracts/planning.md`, 결과는 `docs/records/sac-safe-evasion-20261124.md`.

`validate_sac_transfer_drive.py --policy-kind rule-reference`는 SAC 출력을 사용하지 않고
잔차 0을 동일 7후보 reference/안전검사/PD에 넣는다. 기존 FrenetTeacher 대조군과 구분한다.
실제 모델·policy_kind·AVOID task_semantics를 보고서/trace/웹에 표시한다.
Rule/SAC GIF는 환경·selector·소스 hash와 완료 의미가 같은 보고서만 함께 렌더링한다.
새 task 구성에서도 optimizer 학습은 비활성이다. 모델 1000회 고정 추론과 새 학습을 구분한다.
