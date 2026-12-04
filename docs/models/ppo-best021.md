# PPO best 021 모델 카드

best 021은 KEEP/FOLLOW/MERGE/AVOID/STOP을 반환하는 개발용 PPO 판단 후보다. 15시간 추가 학습에서 이 체크포인트를 대체한 후보는 없었다.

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

입력은 schema 3의 core feature, field/item mask, 행동별 명령과 command field mask, agent/lane slot, action mask를 함께 사용한다. 기준 구현은 ego 좌표계와 원본 정규화를 유지한다. 예를 들어 위치 성분은 원본 스케일 100 m, 후보 속도는 30 m/s, 시간 간격은 20 s, 최소 거리는 100 m를 사용한다. 네트워크는 slot 인덱스로 임베딩을 조회하며 원본 객체 ID나 token을 특징으로 입력하지 않는다. bridge는 최신 token으로 실행 요청을 검사한다.

## 보존한 평가

| 패널 | 도달 | 충돌 | 이탈 | 과제 상실 | 기록 종료 |
|---|---:|---:|---:|---:|---:|
| 기존 개발 17조건 | 9 | 5 | 0 | 2 | 1 |
| 추가 개발 10조건 | 1 | 3 | 0 | 0 | 6 |
| 보류 12조건 | 0 | 9 | 0 | 0 | 3 |

원본 동결 Frenet으로 개발 17조건을 다시 실행해 장면별 결과, 선택, 검사, 진행량을 재현했다. 기존 개발 17조건의 전체 주행에서 MERGE 선택은 0회, AVOID 2회, STOP 3회로 세 행동의 학습 성공을 판단할 표본이 부족하다. 녹화 그룹 독립성은 미확인이다. 표의 수치는 PPO와 Frenet을 함께 사용한 개발·보류 기록이며, SAC 실행부를 붙인 뒤의 성능은 팀 환경의 통합 평가에서 별도로 확인해야 한다.

## 소스와 전달 자료

- 최신 main의 5행동 환경과 기존 SAC 공용 파일을 유지했다. 원래 PPO 전용 Frenet 변경은 모델 ZIP의 동결 소스에 들어 있다.
- [provenance](ppo-best021-provenance.json)에 원본 기록 경로와 동결 소스 경로의 SHA-256 대응표, 전달 구현의 커밋, 의존성 및 설정 해시를 기록했다. [평가 요약](ppo-best021-evaluation.json)에는 조건별 장면과 시작 프레임이 있다.
- [실행 안내](../onboarding/ppo-best021-handoff.md)와 별도 모델 ZIP을 함께 사용한다.
