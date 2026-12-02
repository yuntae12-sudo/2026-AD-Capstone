# 정지·재출발 실패 원인, 5행동 장면 inventory, PPO 연결 기준

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. Conda 실행 경로는 `conda activate its-merge` 후의 `${CONDA_PREFIX}/bin/python`으로 표기한다. `WOMD20_ROOT`는 WOMD 20초 Scenario TRAIN 원본 폴더의 실제 로컬 경로로 지정한다.

2026-11-22 21:47 KST 기록. branch `feature/yuntae-sac-training`, 기준 HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`. 작업 시작 당시 다수의 미커밋 변경과 사용자 `AGENTS.md`가 있었으며 보존했다. 이번 작업에서 runtime source·설정·실험 규약 수정, 커밋, 푸시는 하지 않았다. 분석 요약과 보고서는 로컬 `outputs/`에 생성했다.

## 1. Rule-Based와 학습 후 SAC 정지·재출발 trace 대조

저장된 같은 개발 validation scene `8dd5939855c15b3f`, seed 0에서 Rule-Based FrenetTeacher 기록과 학습 후 SAC 7후보 기록의 KEEP/FOLLOW 네 episode를 읽었다. 재주행·학습 update는 0이다. 절대 시각이 아닌 10 Hz simulator tick으로 기록한다.

| 설정 | 최초 비정상/거절 | 제동·정지 | 후방 접촉 |
| --- | --- | --- | --- |
| Rule KEEP | 관측 tick 6 (결정 tick 5, 0.5초): 재사용 경로 `KINEMATIC_LIMIT` (`curvature`, `curvature_rate`). 직전 NEW 경로는 accepted였지만 차속은 약 0.001m/s에 머물고 raw 경로도 사실상 정지 상태였다. | tick 8부터 BRAKE; 이후 주행 속도를 회복하지 못함 | tick 67 (6.7초), actor 619. 후방 투영 여유 −0.063m, 상대 closing 2.25m/s |
| Rule FOLLOW | KEEP와 같은 초기 trace·첫 거절 원인 | 같은 정지 상태 | tick 67, actor 619, 같은 접촉 형상 |
| SAC KEEP | 관측 tick 70 (제안 tick 69, 6.9초): 최초 `PREDICTED_COLLISION` 비상제동. 7개 fan 후보 중 3개는 collision, 2개는 off-road, 바깥 2개는 `curvature_rate` 운동 한계로 거절 | 완전 정지 tick 73 (7.3초); 잠깐 재출발을 시도했지만 재거절 | tick 96 (9.6초), actor 619. 후방 투영 여유 −0.481m, 상대 closing 6.18m/s |
| SAC FOLLOW | 관측 tick 73 (제안 tick 72, 7.2초): 최초 `PREDICTED_COLLISION` 비상제동. 5개 후보 collision, 바깥 2개 `curvature_rate` 위반 | 완전 정지 tick 76 (7.6초); tick 79에 약하게 재출발했으나 tick 85부터 다시 비상제동 | tick 97 (9.7초), actor 619. 후방 투영 여유 −0.538m, 상대 closing 6.39m/s |

**거절을 부른 것은 화면에서 보이는 도로 경계나 바로 앞 차량 간격으로 설명되지 않는다.** 최초 SAC 거절 시 checker는 `PREDICTED_COLLISION`만 기록하고 상대 actor ID는 남기지 않는다. 별도의 사후 분석에서 저장된 7개 XY 후보와 현재 actor 속도를 일정하다고 가정해 20ms 간격으로 겹침을 계산했다. 모든 후보가 actor 614와 0.3m 추가 여유 기준에서 미래 2.1–2.8초 사이 겹쳤고, actor 614는 당시 ego 기준 종방향 약 −7.3m, 횡방향 약 −4.5m의 뒤·옆 위치에 있었다. 이는 생산 checker의 actor별 원인을 직접 출력한 것이 아니라 **현재 trace의 후보를 일정속도 가정으로 재계산한 진단**이다. actor 619는 별도 후방 추돌 차량이다.

### 냉정한 해석과 한계

- 관찰된 인과 순서는 두 방식에서 다르다. Rule-Based는 시작부터 거의 움직이지 못하고 초기 경로가 곡률/곡률변화율 검사에 막힌 뒤 후방 충돌했다. 그 teacher가 첫 제안에서 왜 거의 정지 경로를 냈는지는 이번 분석만으로 확정되지 않았다.
- SAC는 약 2.2m/s로 전진하다가 뒤·옆 actor 614와의 미래 경로 겹침을 피할 유효 후보를 못 찾아 E-stop했다. 그 후 재시작이 반복적으로 거절되어 정지 중인 ego를 뒤따르던 actor 619가 들이받았다. 즉 최초 E-stop trigger와 최종 추돌 원인은 서로 다른 actor/단계다.
- 이번 한 scene의 trace만으로 TTC 완화가 해결책이라고 결론내릴 수 없다. 후방 risk를 이유로 충돌 검사나 도로/운동 기준을 낮추면 actor 614와 실제 충돌 위험을 늘릴 수 있다. 다음 수정 전에는 더 이른 감속, 실제 안전 대안 경로, 후방 접근 위험, 각 후보의 첫 검사 실패를 분리해서 확인해야 한다.
- Rule KEEP/FOLLOW trace가 이 장면에서 동일하며, SAC도 같은 1개 장면의 2명령만 본 것이다. 이는 8 validation scene 전체나 실제 자율차 일반 성능으로 일반화할 근거가 아니다. 다른 차량은 로그를 재생하므로 ego 행동에 반응하지 않는다.

원본 분석 산출물(로컬): `outputs/sac_restart_analysis_20261122/analysis.json`, `timeline.csv`, `restart-timeline.png`. 입력 episode, checker 후보, evaluation report/media 해시를 `analysis.json`에 기록했다. 사후 겹침 검사는 3초 constant-velocity actor 가정과 20ms 샘플을 사용하며 생산 checker/PD 재실행이나 인과 counterfactual은 아니다.

## 2. 실제 장면 reset inventory 결과

기존 `outputs/sac_readiness_20261116/inventory/eligible_manifest_reset_v2.json`을 사용했다. 이 manifest는 `split_v2`, `scenario_fallback_overlap_unverified`이고, 독립 test나 전체 WOMD scan이 아니다. 126개 행에서 중복 scene을 제거한 고유 train 59개·validation 8개를 seed 0, CPU reset으로 검사했다. 5행동 정책 step, trajectory step, 학습 update는 모두 0이다.

| Split | KEEP | FOLLOW | MERGE | AVOID | STOP |
| --- | ---: | ---: | ---: | ---: | ---: |
| train (59 고유 scene) | 59 | 51 | 0 | 0 | 59* |
| validation (8 고유 scene) | 8 | 8 | 0 | 0 | 8* |

`*STOP`는 inventory 스크립트가 경로 전방 5m 이상에 인공 stop pose를 넣은 후보 수다. 실제 red light/stop sign/traffic queue 장면 수나 STOP 주행 평가 수가 아니다. 또한 이는 선택된 scene의 **reset 시점 후보 mask**만 검사하며 이후 tick에서 행동이 열리는지, 완료/실패하는지 검사하지 않는다. 따라서 MERGE/AVOID 후보가 실제 모든 시점에 0이라고 결론내릴 수 없다.

전체 59+8개 결과: `outputs/sac_five_behavior_inventory_all_20261122/report.json`, 상태 `INSUFFICIENT_MODE_COVERAGE`, `policy_steps=0`, `learning_updates=0`. 처음 20 train + 8 validation만 본 제한 결과도 `outputs/sac_five_behavior_inventory_20261122/report.json`에 보존했다.

별도 데이터 후보 출처로 기존 `data/manifests/v2/merge_decision_train_candidates_v2.csv`에는 자동 accept 989행·고유 training scenario 934개, `merge_decision_validation_candidates_v2.csv`에는 352행·고유 validation scenario 325개가 있다. validation accept 행은 scenario-proto locator/local shard 파일에 대응한다. 이는 다른 MERGE candidate pipeline의 검색 후보이며, 현재 5행동 환경에서 시작 시점·action mask·주행 완료까지 검증된 장면이 아니다. 현재 로컬 `data/womd/scenario_proto/`에는 validation shard가 있지만 training scenario-proto split은 없다. 이 표를 새 SAC manifest로 직접 복사하거나 성능으로 집계하지 않았다.

### 장면 확보 결론

- KEEP/FOLLOW용 기존 개발 장면은 후보가 있으나 validation은 고유 8개뿐이다.
- 일반 inventory의 STOP 59/8은 임의 stop pose를 주입한 수이며, 자연 발생 STOP 후보와 구분해야 한다. 별도 목표점을 넣지 않은 후속 reset scan에서는 train 53/59, validation 8/8에서 `traffic` 이유의 STOP 후보가 열렸다. validation 8개 모두 `lead_vehicle=true`였지만 route에 걸리는 signal lane·stop sign은 0이었다. 이는 자연 traffic STOP 후보의 증거이지 정지 경로 실행·완료·재출발 성공 증거는 아니다.
- 현재 manifest reset inventory로 MERGE/AVOID 주행 장면을 확보했다고 할 수 없다. 별도 MERGE candidate 목록은 출발점으로 쓸 수 있지만 FiveBehavior 전용 재매핑과 action/time-context 검증이 필요하다.
- validation MERGE source의 자동 accept 후보를 네 추가 Scenario-proto shard에서 frame≤30인 19개 scene/time context로 probe했다. 18개 record를 찾았고 1개는 요청 locator row에서 찾지 못했다. 찾은 18개 중 4개는 남은 50 tick 부족, 13개는 ODD/route corridor 조건으로 reset 거절, 1개만 reset됐으나 MERGE action mask는 닫혀 있었다. 이 편의 표본은 전체 325개 validation scene을 부정하지 않지만, 기존 PPO 후보 ID를 새 SAC 적격 장면으로 그대로 재사용할 수 없음을 보인다.
- 최종 manifest는 train/validation의 scene/group 누수 확인, action 가능 시점, 명령 전환, 종료·실패 원인을 기록해야 한다. 개발 validation과 독립 test는 분리한다.

실제 stop reset scan(인공 목표 없음): `outputs/sac_five_behavior_real_stop_inventory_all_20261122/report.json`. 별도 MERGE frame-probe: `outputs/sac_five_behavior_merge_validation_probe_20261122/report.json` 및 `outputs/sac_five_behavior_merge_validation_early_probe_20261122/report.json`. 모두 reset/mask 점검이며 policy step·rollout·learning update는 0이다.

## 3. PPO 팀 handoff 기준

현재 `Maneuver` enum index: `0 KEEP, 1 FOLLOW, 2 MERGE, 3 AVOID, 4 STOP`. 현 환경은 매 5 tick 경계에서 `action_mask`가 참인 후보와 token을 제공하고, PPO가 index만 선택하면 환경이 실제 actor/lane ID와 목표 pose를 `CommandDraft`로 묶는다. 배열 slot은 실제 ID와 다르다. 상세 계약 표와 미결 팀 질문은 `docs/architecture/ppo-sac-five-behavior-interface.md`에 기록했다.

접수 `Receipt.accepted`는 행동 접수만 뜻한다. 이후 `ExecutionFeedback`의 `stage/progress/completed/reason`과 `Boundary.terminal_reason`을 통해 행동 완료·실패를 전달한다. STOP 원인과 `resume_mode`는 현재 `CommandDraft` 필드가 아니며 환경/외부 `set_stop_goal`에서 관리한다. PPO transition을 접수 즉시 닫을지 maneuver `COMPLETED`/`FAILED`까지 묶을지, PPO가 index 외 target 선택을 해야 하는지는 팀과 합의 전이다. 이 문서는 실제 메시지를 보내거나 합의를 확정하지 않는다.

## 4. 기존 개발 후보의 확장 scan/reset — 2026-11-22 22:24 KST

기존 reset inventory의 첫 200개 source shard(전체 `training_20s` 1,000개 중 20%)에서 MERGE/route 관련 사전 필터 행을 다시 열고, 각 장면을 20 tick(2초) 간격으로 재선별했다. 전체 WOMD scan이나 독립test가 아니다. scene ID를 `split_v2` hash로 train/validation/test에 배정했고 test는 제외했다.

`screen`은 1,885개 고유 scene의 13,195개 sampled context를 검사했고, prefilter 통과 context 530개를 기록했다. prefilter 유니크 scene coverage는 reset 인증 전 기준이다.

| split | KEEP | FOLLOW | MERGE | AVOID | STOP |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 142 | 114 | 0 | 6 | 15 |
| validation | 20 | 17 | 0 | 0 | 3 |

이 중 mode/split별 최대 10개 고유 장면을 골라 실제 `FiveBehaviorEnvironment.reset`으로 확인한 41 context는 `INSUFFICIENT_MODE_COVERAGE`였다. reset 제외 0, prefilter 불일치 0이며 policy step·learning update는 0이다. 확인된 유니크 scene 수:

| split | KEEP | FOLLOW | MERGE | AVOID | STOP |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 26 | 24 | 0 | 6 | 10 |
| validation | 14 | 12 | 0 | 0 | 3 |

행동별 수는 같은 scene이 여러 행동을 지원할 수 있어 합산하면 안 된다. 실제 reset 통과 STOP은 전부 `TRAFFIC_QUEUE`(train10, validation3)였고, signal/stop sign 기반 STOP은 없다. 기존 별도 STOP scan의 train53/59·validation8/8과는 분모가 다르므로 두 결과를 합산하지 않는다.

530개 prefilter context의 sampled mask sequence에서는 train 23개·validation 3개 scene에 서로 다른 시점의 후보 행동 조합 변화가 있었다. 예: train의 KEEP/FOLLOW↔AVOID, KEEP/FOLLOW↔STOP 및 validation의 STOP→KEEP/FOLLOW. frame stride가 20 tick이므로 이는 **logged-state action availability sequence**일 뿐 실제 PPO 명령 제출, maneuver 완료/실패, STOP 재출발을 뜻하지 않는다. 실제 전이·주행 성능 평가는 미실행이다.

로컬 산출물(저장소 `outputs/` 아래):

- `sac_five_behavior_reselect_screen_full_20261122/report.json`, `attempts.jsonl`, `candidates/`
- `sac_five_behavior_reselect_verify_full_20261122/report.json`, `manifest.json`, `candidates/`

실행 명령:

```bash
"${CONDA_PREFIX}/bin/python" scripts/reselect_sac_five_behavior.py screen \
  --root "${WOMD20_ROOT:?set_womd20_root}" \
  --prior-inventory outputs/sac_readiness_20261116/inventory \
  --start-shard 0 --shards 200 --frame-stride 20 --minimum-remaining-ticks 60 \
  --output outputs/sac_five_behavior_reselect_screen_full_20261122

"${CONDA_PREFIX}/bin/python" scripts/reselect_sac_five_behavior.py verify \
  --reports outputs/sac_five_behavior_reselect_screen_full_20261122/report.json \
  --limit-per-mode-split 10 \
  --output outputs/sac_five_behavior_reselect_verify_full_20261122
```

### 현재 해석과 남은 coverage

- 확장 scan으로 기존 후보 manifest에서 놓친 AVOID·traffic STOP 시작 후보가 확인되고, 선택한 41 reset context는 모두 통과했다. 이는 명령 시작점 자격이지 행동의 안전한 완료/재출발을 입증하지 않는다.
- 확인 범위에서 MERGE는 prefilter부터 0, validation AVOID도 prefilter 0이다. 다만 source shard 0–199만 다뤘으므로 전체 WOMD에 그런 장면이 없다고 결론내릴 수 없다. 별도 MERGE decision 후보를 FiveBehavior 기준으로 재매핑하고 다른 source shard도 이어서 선별해야 한다.
- validation STOP 3개는 traffic queue 시작점이다. signal/stop sign STOP 및 실제 STOP 완료·재출발 전이는 아직 확보·검증되지 않았다.
- 따라서 현 report/manifest는 5행동 학습·평가용 최종 장면표가 아니다. validation MERGE/AVOID가 없어 행동 간 비교 설계와 실제 명령 전이 검증을 완료했다고 할 수 없다.

## 5. 저장된 넓은 재선별 보고서와 결과 분모 정합

이번 실행 뒤 같은 worktree에 있던 더 넓은 재선별 report를 다시 확인했다. 이 보고서는 0–199번 source shard의 route 후보/제외 기록뿐 아니라 첫 20 shard의 개발 레코드 전체와 validation 후보 scan도 합친 분석이다. 따라서 앞 절의 `reselect_screen_full` 결과(첫 200 shard에서 기존 후보만 scan, 고유1,885 scene·13,195 context)와 별도 run이며, 두 결과를 더해 독립 scene 수를 만들지 않는다. 앞 절의 reset 41 context는 mode/split별 최대10 선택인 하위 점검이고, 아래 73 context 최종 reset이 더 넓은 manifest 근거다.

현재 통합 근거 `outputs/sac_five_behavior_reselect_20261122_analysis/summary.json`은 <code>INSUFFICIENT_MODE_COVERAGE</code>다. split 기준은 기존 <code>split_v2</code> hash이며 scene/group 독립성은 <code>scenario_fallback_overlap_unverified</code>다.

| 측정 | train | validation |
| --- | ---: | ---: |
| 조사한 고유 scene | 2,730 | 1,429 |
| 사전 필터에서 mode별 고유 scene: KEEP / FOLLOW / MERGE / AVOID / STOP | 172 / 136 / 0 / 6 / 15 | 57 / 39 / 0 / 2 / 3 |
| 실제 Waymax reset에서 mode별 고유 scene: KEEP / FOLLOW / MERGE / AVOID / STOP | 42 / 39 / 0 / 6 / 15 | 27 / 22 / 0 / 2 / 3 |

별도 고유 scene 합계는 4,159, sampled scene-frame context는 29,108, 거절/비후보 context는 28,446이다. CPU seed0의 reset은 73개 시작 context·69개 고유 scene에서 전부 통과했고 prefilter 불일치/제외는 0이었다. policy step·learning update는 0이다. 모든 reset-confirmed STOP은 정체 후보(총18 scene); signal/stop sign은 0이다. 원본 주행 로그에서 정지 후 이동 관찰이 된 일부 사례도 정책 STOP의 성공으로 세지 않는다. detailed inputs 및 `reset_final` report는 `outputs/sac_five_behavior_reselect_20261122_analysis/summary.json`, `outputs/sac_five_behavior_reselect_20261122_reset_final/report.json`에 있다.

그래서 지금 확인된 실질 gap은 **MERGE가 train/validation 모두 0**이라는 점이다. validation AVOID 2개와 실제 정체 STOP train15·validation3개는 reset 후보가 있지만, 이들이 명령 실행·완료/실패·재출발까지 통과했다는 뜻은 아니다. 200/1,000 source shard, 2초 grid, SDC 장면에 한정되어 전체 WOMD 또는 독립 test로 일반화할 수 없다.

## 다음 작업

1. 사용자가 별도 실행한 synthetic `verify`가 68/68 PASS이며 report의 37 source SHA도 현재 일치한다. 이 확인은 합성 command/observation/feedback 연결이며 real-scene 성능 평가는 아니다. 같은 검증을 반복하는 일은 다음 단계가 아니다.
2. Rule teacher의 거의 정지 경로 원인을 속도 목표·경로 점·PD 명령으로 분리한다. SAC는 actor 614와의 최초 교차를 후보별 검사 시간·위치까지 확인하고, actor 619 후방 접근에 대한 대안을 safety checker를 유지한 채 검토한다.
3. MERGE map/route 후보의 실제 거절 분기를 분석하고, 기존 MERGE decision CSV 및 아직 보지 않은 source shard에서 적법한 시작점을 더 찾는다. 검사/ODD 기준을 바꿔 장면 수를 인위적으로 늘리지 않는다.
4. reset-confirmed KEEP/FOLLOW/AVOID/STOP 후보에서 정책 명령을 실제 제출해 명령 lifecycle, STOP 정지·해제·재출발 및 성공/실패를 기록한다. logged mask sequence와 원본 로그의 미래 움직임은 실제 정책 전이 성능으로 세지 않는다.
5. PPO action index/target binding/STOP reason-resume/lifecycle transition 경계를 팀에서 확정한 다음 PPO runner/replay 연결로 넘어간다.
6. MERGE coverage와 실제 명령 전이 수락 기준이 충족된 뒤에만 사용자가 직접 실행하는 short SAC pilot을 준비한다.

이 작업에서 직접 실행한 명령:

```bash
python scripts/analyze_sac_restart.py --output outputs/sac_restart_analysis_20261122
python scripts/sac_five_behavior.py inventory --manifest outputs/sac_readiness_20261116/inventory/eligible_manifest_reset_v2.json --limit 20 --platform cpu --output outputs/sac_five_behavior_inventory_20261122
python scripts/sac_five_behavior.py inventory --manifest outputs/sac_readiness_20261116/inventory/eligible_manifest_reset_v2.json --limit 100 --platform cpu --output outputs/sac_five_behavior_inventory_all_20261122
```

추가로 인공 stop pose 없이 후보를 확인하고 validation MERGE context를 대조한 one-off inline Python reset probes를 실행했다(코드 파일로 저장하지 않음). 결과 report는 `outputs/sac_five_behavior_real_stop_inventory_all_20261122/`, `outputs/sac_five_behavior_real_stop_validation_probe_20261122/`, `outputs/sac_five_behavior_merge_validation_probe_20261122/`, `outputs/sac_five_behavior_merge_validation_early_probe_20261122/`에 있다.

trace 분석과 scene reset/filter scan을 실행했다. 확장 screen/reset report는 `INSUFFICIENT_MODE_COVERAGE`다. 이번 작업에서 pytest, synthetic integration `verify`, policy rollout, SAC 학습, 별도 주행 평가, 웹 서버, 커밋, 푸시는 실행하지 않았다. 실장면 검증은 명령 후보 reset까지이며 실제 주행 성능을 측정하지 않았다.

<date start="2026-11-22" start-time="21:42" time-zone="Asia/Seoul" /> 사용자가 별도로 CPU synthetic integration `verify --platform cpu --output outputs/sac_five_behavior_verify_20261122_02`를 실행했다. 현재 로컬 report를 재확인한 결과 `PASS`, 68/68, 실패/오류/skip 0, exit 0이며 기록된 소스37개 SHA가 현재 파일과 일치한다. 이는 짧은 합성 통합 검증 완료의 근거지만 실제 WOMD scene eligibility·5행동 주행 성능은 아니다. 이번 agent가 pytest를 돌린 결과와 혼동하지 않는다.

다음 단계의 출발 조건은 synthetic verify 재반복이 아니라 실제 MERGE/AVOID/STOP 장면과 split을 확보·환경별로 검증하는 것이다. `outputs/sac_five_behavior_verify_20261122_02/report.json`에 verification 근거가 있고, scene 부족 결과는 `outputs/sac_five_behavior_inventory_all_20261122/report.json`에 별도로 있다.
