# 5행동 고정 평가 재생 수정·기존 Actor 이전 준비

기록: 2026-11-23 03:15 KST. branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`, 이번 구현과 기록은 **미커밋**.
기존 실험 실행 SHA와 현재 코드 SHA는 다르며 resume/evaluate 버전 검사를 우회하지 않았다.
사용자 승인: 기존 10,000회 Actor 재사용 가능성을 별도로 확인하면서 영상/정책 진단 순서 진행.
학습·서버는 사용자 직접 실행, commit/push 미실행. 기존 사용자 웹 PID1457을 재시작하지 않았다.

## 구현과 웹 적용

- `src/visualization/five_behavior_trace.py`: collection 및 검증된 `validation-update-NNNNNNN`
  출처를 분리한다. 보고서 scope/COMPLETE/deterministic/versions/checkpoint 경로/update/분할을 확인한다.
  저장된 ticks/decisions를 읽으며 정책/물리 주행을 재실행하지 않는다.
- `scripts/serve_sac_dashboard.py`, `scripts/prepare_sac_five_behavior_trace.py`: source 선택 API와
  평가 JSON export 지원. 기존 서버에는 정적 sources/index/episode export를 제공한다.
- `web/sac_dashboard/five_behavior.js`: 기본 최신 고정 평가, 수집 별도 선택, 실제 시간 간격 재생.
  행동은 episode를 고르며 중간 행동의 frame을 삭제하지 않는다. 이전 서버를 인식하면 평가
  API 대신 export를 바로 읽는다. run/source/episode 검증 및 늦은 응답 방어를 유지한다.
- `scripts/sac_five_behavior_dashboard.py`: 새 실행의 Actor 이전 이력과 이번 update를 구분한다.
- 기존 joint train의 최종 update1000 평가 **12episode/10scene** JSON을 내보냈다.
  기존 결과/수집 기록은 보존했다. 현재 웹 새로고침으로 평가 영상/시간축 수정 적용을 확인했다.
  향후 평가 자동 발견·새 초기화 이력 등 Python backend 적용은 사용자가 웹만 재시작해야 한다.

## Actor-only 이전

`src/training/sac/five_behavior_initialization.py`, `five_behavior_data.py`,
`five_behavior_runner.py`, `configs/experiments/sac_five_behavior_actor_transfer_v1.json`.
기본 fresh config는 유지하고 별도 이전 옵션을 연결했다.

원본: 로컬 `outputs/sac_refresh_matched10000_20261121/control10000/online-learner.msgpack`,
SHA256 `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
원본 Actor 10000update·BC0; mean_gain0.0001, integrated B(float64), head LayerNorm을 복원한다.
Critic 구조는 원본 physical_whitened/zero_q를 쓰되 가중치는 새로 초기화한다.
Actor params만 복사하며 Critic/target/Adam/alpha/replay와 이번 update counter는 새로 시작한다.
원본/모델 factory SHA 및 params 구조·dtype·finite값을 검사한다. 체크포인트 복원 template도 같은
모델 구조를 쓴다. B 평균은 기존 허용된 별도 비교 옵션이며 기본 규약 채택 선언이 아니다.
7후보/보상/안전검사/BC·teacher replay0 유지. 새 수집 warmup5000 및 본 예산1000은 아직 미실행.

관측 tensor 구조 호환은 확인했으나, native 5행동의 명령·신호/목표 입력 의미와 실제 주행 성능은
검증이 필요하다. 원본은 KEEP/FOLLOW 경험 중심이며 새 MERGE/AVOID/STOP 정책 확보를 뜻하지 않는다.
가중치뿐 아니라 모델 구조/출력 배율도 함께 다르므로 차이를 가중치 이전 하나의 효과로 귀속하지 않는다.

## 실제 고정 입력 진단

명령(its-merge, CPU, JAX x64, seed0):

```bash
python scripts/inspect_sac_actor_transfer.py \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --baseline-checkpoint outputs/sac_five_behavior_joint_train_20261122/checkpoints/episode-000051-update-0001000 \
  --output outputs/sac_five_behavior_transfer_ready_20261123/fixed-input
```

행동별 첫 TRAIN 시작점 5조건·고유3scene, 모델2개 각각 평균1개+확률표본2개 =30제안.
환경 reset 및 가상 PD 안전검사만 수행. 실제 environment step0·학습 update0·replay 삽입0.
Actor 정확한 params 복사·fresh 상태·serialization 구조/dtype/값 roundtrip PASS.
비교 Actor는 기존 joint checkpoint의 learner SHA와 추론 관련 소스 SHA를 검증해 params만 읽었다.
이는 old checkpoint를 현재 환경에서 resume/evaluate하는 보호 장치 우회가 아니다.

| 행동 | joint1000 평균 후방 최대(m) | 이전 Actor 평균 후방 최대(m) | 이전 Actor 평균 검사 |
| --- | ---: | ---: | --- |
| KEEP | 24.2074 | 0 | 수락 |
| FOLLOW | 26.0293 | 0 | 수락(세 번째 후보) |
| MERGE | 38.6130 | 0 | 7후보 도로 이탈 예측 |
| AVOID | 39.7693 | 0 | 7후보 도로 이탈 예측 |
| STOP | 67.2859 | 0.03465 | 7후보 운동 한계 |

joint1000 KEEP/FOLLOW의 후보 수락은 기존 `LOW_SPEED_FORWARD_REFERENCE` 복구가 활성화된
결과다. 원래 SAC 출력의 수락/개선을 뜻하지 않는다. 이전 Actor KEEP/FOLLOW는 복구 비활성.
각 행동 확률표본2개도 평균과 같은 수락 여부였다. 이 작은 train 검사는 성공률 추정이나
독립 validation이 아니다. 최종 `qualified=false` 유지.

최초 위반 위치/항목 보존을 위해 같은 입력의 평균만 추가 확인했다(새 독립 장면 아님):

```bash
python scripts/inspect_sac_actor_transfer.py \
  --manifest outputs/sac_merge_stop_verified_20261122/manifest.json \
  --baseline-checkpoint outputs/sac_five_behavior_joint_train_20261122/checkpoints/episode-000051-update-0001000 \
  --samples 0 --output outputs/sac_five_behavior_transfer_ready_20261123/failure-detail
```

- MERGE/AVOID: 같은 scene `21f584ad2dd5d7b8`, start56. 이전 Actor 중심 후보가 미래
  **1.3123초**에 PREDICTED_OFFROAD. 7후보 첫 실패 시간 범위1.0805~1.6910초.
  joint1000의 UNRESOLVED_SWEEP은 해소됐지만 도로 검사 통과는 못 했다.
- STOP: scene `13aa35ab0bfd6381`, start2. 중심 후보 미래1.2878초의 curvature39.9918/m,
  한계0.3/m. curvature와 curvature_rate 위반; 횡방향 후보는 약0.106~0.110초부터 곡률 위반.
  큰 후방 제안 감소와 별개로 약3.5cm 후방 점이 남는다. TTC 완화로 해결된다고 볼 근거 없음.

**결론:** 이전 구조/Actor는 비정상적으로 큰 출력 완화의 후보이지만 5행동 해결책으로 확정할 수 없다.
새 본 학습·짧은 실제 주행·Rule-based 동조건 비교·독립 test는 미실행이다.

## 검증 및 실패 기록

- Python: `tests/five_behavior/test_joint_runner.py`, `tests/visualization/test_five_behavior_trace.py`,
  `tests/training/test_sac_dashboard_startup.py` 45 PASS (NumPy np.cross deprecation 경고1).
- `tests/five_behavior/test_actor_transfer.py` 8 PASS. provenance 손상, BC/횟수/shape/nonfinite,
  actor-only 복사 및 restore template 확인.
- `tests/training/test_sac_five_behavior_dashboard.py` 14 PASS. 합계67개.
- Node: `tests/web/test_five_behavior_trace.cjs`, `tests/web/test_sac_five_behavior_dashboard.cjs` 17 PASS.
- 실제 사용자8765 웹: 최종 평가1000/12 기본 선택, MERGE 미평가,
  수집 episode2 FOLLOW 선택 후 KEEP 포함169tick 보존, 재생tick9→10(이전9→20),
  평가/수집 재선택, 모바일390px overflow0·pageerror0. 마지막 JS 변경 후 재검증 PASS.
- 로컬 근거: `outputs/sac_five_behavior_transfer_ready_20261123/`의 `browser_qa.py`,
  `browser-qa.json`, `fixed-evaluation.png`, `collection-continuous.png`, `mobile.png`,
  `fixed-input/report.json`, `failure-detail/report.json`. GIF 신규 생성은 하지 않았으며
  기존 저장 로그의 Canvas 재생이다. 임시 headless Chromium의 한글 폰트는 없어 screenshot 일부가
  네모로 표시됐으나 DOM 한국어 문자열/식별자/배치/좌표는 확인했다. 서버 CSP는 변경하지 않았다.
- 최초 diagnostic은 serialized bytes 동일성 assertion에서 실패했다. Flax 복원 후 dict 삽입순서로
  인코딩 바이트가 달라질 수 있어 tree/dtype/정확한 값 비교로 수정했고 실제 roundtrip 통과했다.
  별도 임시 browser debug에서 builtin print callback 바인딩 오류1회; QA 제품 오류 아님.
- `git diff --check` PASS. 전체 회귀/실제 gradient update/실제 smoke는 미실행이며 사용자 실행 대상으로 남겼다.

## 다음 작업/명령

1. MERGE/AVOID: 위 미래 시점의 도로 허용 영역·목표 차로와 실제 후보를 대조해 지도 오류와
   경로 생성의 목표 곡선 불일치를 분리한다. 현재 근거는 checker의 위반 항목까지다.
2. STOP: 저속 미세 경로의 곡률/보간/목표 정지 정합을 보완한다. 안전 기준을 완화하지 않는다.
3. 고정 입력 및 짧은 실제 주행 통과 후 별도 Actor 이전 smoke→단기 학습→동일 조건 평가를 진행한다.
   smoke 자체는 실행 연결 점검이지 주행 합격이 아니다. 이전 실패 실험은 보존한다.
4. MERGE validation0·train1 부족, 독립 test/다른 seed/Rule 비교/PPO 통합은 여전히 미완료다.

사용자 smoke 및 웹 재시작 명령은 `docs/architecture/five-behavior-training.md`의 마지막 절에 있다.

노션 2026-11-23 03:17 KST 반영 및 재조회 확인 완료. 새 결과/수치/명령과 이전 절 보존·중복 없음 확인.
- 첫 화면: https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- 02 구현: https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- 03 결과: https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- 04 재개: https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32
