# PPO best 021 모델 카드

2026-12-04 통합 작업: 아래 성능·GPU·17조건 재현 수치는 **팀원 전달 당시 이력**이다.
현재 정식 추론은 `src/autonav/decision/ppo/{networks,policy}.py`, 모델 선택/해시는
`configs/ppo/five_behavior_inference.json`에 있다. 현재 CPU9관측 입력297텐서 및
logits/value/선택 출력이 전달 원본과 정확히 일치했다. SAC30관측 mean/seed0 sample도
원본과 일치했다. 실제 WOMD 결합 주행과 현재 GPU 검증은 미실행이다.

best 021은 KEEP/FOLLOW/MERGE/AVOID/STOP을 반환하는 개발용 PPO 판단 후보다. 고정 개발 패널에서 도달·충돌·이탈 기준을 지키면서 과제 지표나 명시적 행동 완료가 개선된 후보를 승격했다. 이후 15시간 실험은 22개 학습·평가 블록에서 신규 결정 6,912개와 PPO 업데이트 108회를 기록했고, 이 기준을 충족한 새 후보가 없어 021의 `update_0002`를 유지했다. 보류 패널은 승격에 사용하지 않았다.

| 항목 | 내용 |
|---|---|
| 선택한 상태 | 블록 021의 `update_0002` |
| 체크포인트 | `womd20-ppo-five-behavior-frenet-v1` |
| 관측 계약 | schema 3 · `schema3_five_behavior_v1` |
| 행동 | KEEP 0 · FOLLOW 1 · MERGE 2 · AVOID 3 · STOP 4 |
| 정책 | 유효한 후보의 logits에서 결정적 argmax · 환경 리셋 seed 0 |
| 학습 실행부 | `frenet-five-behavior-v2`, 공통 경로 검사와 PD |
| 학습 보상 | `five_behavior_tick_reward_v1` |
| 완전한 중간 상태 재개 | 미지원 · 원본 Flax 상태에는 가중치, optimizer, PRNG 포함 |
| 가중치 | 6,098,811 bytes · 약 5.82 MiB |
| SHA-256 | `6e223e378171e42893ba53291174005ca1e7c744fbf3fddbdfaad02a1ea7a114` |

입력은 schema 3의 core feature, field/item mask, 행동별 명령과 command field mask, agent/lane slot, action mask를 함께 사용한다. 기준 구현은 ego 좌표계와 원본 정규화를 유지한다. 예를 들어 위치 성분은 원본 스케일 100 m, 후보 속도는 30 m/s, 시간 간격은 20 s, 최소 거리는 100 m를 사용한다. 네트워크는 slot 인덱스로 임베딩을 조회하며 원본 객체 ID나 token을 특징으로 입력하지 않는다. bridge는 현재 관측과 candidate token을 검사하고 수락 후 갱신된 token을 SAC로 넘긴다. PPO 선택은 `needs_ppo_action`에서만 기록한다. COMMITTED는 진행 중인 명령을 유지하며 필요한 경우 SAC가 경로를 계속 공급한다. STOP/HOLD는 환경의 강제 틱으로 진행한다.

## 보존한 평가

| 패널 | 도달 | 충돌 | 이탈 | 과제 상실 | 기록 종료 |
|---|---:|---:|---:|---:|---:|
| 기존 개발 17조건 | 9 | 5 | 0 | 2 | 1 |
| 추가 개발 10조건 | 1 | 3 | 0 | 0 | 6 |
| 보류 12조건 | 0 | 9 | 0 | 0 | 3 |

원본 동결 Frenet으로 개발 17조건을 다시 실행해 장면별 결과, 선택, 검사, 진행량을 재현했다. 기존 개발 17조건의 전체 주행에서 MERGE 선택은 0회, AVOID 2회, STOP 3회로 세 행동의 학습 성공을 판단할 표본이 부족하다. 녹화 그룹 독립성은 미확인이다. 표의 수치는 PPO와 Frenet을 함께 사용한 개발·보류 기록이며, SAC 실행부를 붙인 뒤의 성능은 팀 환경의 통합 평가에서 별도로 확인해야 한다.

## 소스와 전달 자료

기준 main은 `7bdb0cbb7926d5868f246b4369dcecbc25acf589`다. 전달 어댑터는 main의 `PPOObservation`과 SAC 공용 Encoder를 재사용한다. 아래 공용 파일 5개는 기준 main과 바이트가 같다. 이 파일의 학습 당시 PPO 변경은 모델 ZIP의 동결 소스에 보존했다.

| 공용 파일 | 동결 PPO와 전달 코드의 적용 범위 |
|---|---|
| `src/environment/womd_control/environment.py` | 후보 요청 검증 hook, 경로 생성 실패 fallback, PPO STOP·AVOID 보간은 동결 Frenet 런타임에 들어 있다. 전달 코드는 main 환경을 사용한다. |
| `src/environment/womd_control/observation.py` | 동결 코드는 agent 우선순위와 agent/lane ID를 슬롯 추적에 기록한다. main의 5행동 관측과 원본의 feature·field/item mask·후보 슬롯·행동 mask를 실제 시작 조건 17개에서 대조했다. |
| `src/planning/candidate_generator.py` | PPO의 정지 자세 Frenet 생성기는 동결 소스에 보존했다. |
| `src/planning/sac_pd_corridor_lateral.py` | PPO의 회피 보정에 쓰인 운동 한계·지도 경계·목표 보간 옵션은 동결 소스에 보존했다. |
| `src/training/sac/teacher.py` | PPO의 Frenet 기준 경로 설정·좌표 변환·예외 처리는 동결 소스에 보존했다. |

**PPO 추론 PASS, 실제 PPO+SAC 통합 주행 NOT_RUN.** 로컬에서 CPU/GPU 실제 가중치 추론과 bridge의 새 token 인계까지 확인했다. 실제 SAC 가중치가 없어 두 모델의 결합 주행은 팀 통합 검증 범위다.

전달 당시 `refactor/yuntae_261203`과의 위치 충돌은 현재 `decision/ppo/` 배치로 해결했다.
위 `src/...` 공용 경로는 원본 소스 기준이다. 현재 기능 위치는
[Framework 안내](../architecture/framework.md)와 [실행 안내](../onboarding/ppo-best021-handoff.md)를 따른다.

- [provenance](ppo-best021-provenance.json)에 원본 기록 경로와 동결 소스 경로의 SHA-256 대응표, 전달 구현의 커밋, 의존성 및 설정 해시를 기록했다. [평가 요약](ppo-best021-evaluation.json)에는 조건별 장면과 시작 프레임이 있다.
- [실행 안내](../onboarding/ppo-best021-handoff.md)에 ZIP 배치, 실제 추론 명령, 팀 bridge 연결 예제, 통합 후 확인할 지표와 로그가 있다.
