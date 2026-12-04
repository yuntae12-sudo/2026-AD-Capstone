# PPO best021 전달 검토와 통합 계획 — 승인됨

2026-12-04, Asia/Seoul. 사용자는 팀원 전달 브랜치와 D 드라이브 ZIP을 확인하고,
전체 통합·리팩토링은 계획 설명과 승인 후 수행하도록 요청했다. 아래 조사는 승인 전 기록이다. 이후 사용자가 순서와 범위를 승인하고, 중간 커밋·푸시 없이 전체 완료 후 한 번에 반영하도록 Git 방식을 변경했다.
사전 조사 단계에서는 코드 병합·이동·모델 추론·주행 평가·학습·환경 설치·커밋·푸시를 수행하지 않았다.
원격 fetch와 병합 예상 검사, ZIP 메모리 내 읽기/해시 검사, 로컬·전달 코드 정적 대조만 했다.
사전 조사에서 제품 소스는 바꾸지 않았다. 승인 후 실제 구현·검증은
[통합 실행 기록](ppo-sac-integration-20261204.md)에 구분해 남긴다.

## 확인한 기준

- 현재 브랜치: `refactor/yuntae_261203`
- 현재 HEAD: `5a6e0291a6187257ddfe268561b7fb8524c52096`
- 전달 브랜치: `origin/delivery/seojun-ppo-best021`
- 전달 HEAD: `a21d463ecdbee8e373cf8a54bf30334074aabfe2`
- 공통 조상: `7bdb0cbb7926d5868f246b4369dcecbc25acf589`
- 전달 변경:3커밋/11파일. 정책 로더·PPO 네트워크·단일 추론 CLI·검사·모델 카드·전달 안내.
- 기존 미커밋5항목(config3개 삭제, inventory 차이, paper README)은 그대로다.
  이번 문서가 별도 미커밋 계획 기록으로 추가된다.

`git merge-tree --write-tree HEAD origin/delivery/seojun-ppo-best021`의 예상 결과는
`src/integration/ppo_best021.py` → `src/autonav/integration/ppo_best021.py` 위치 충돌이다.
이 명령은 실제 checkout/index/HEAD를 병합하지 않는다. 텍스트 충돌이 표시되지 않는
`src/training/ppo_womd/`와 루트 CLI도 현재 Framework에 맞춰 배치해야 한다.

## ZIP 확인과 보관 제안

현재 `/mnt/d/PPO_best021_five_behavior_20261204.zip`을 직접 읽을 수 있다.
사용자가 Ubuntu로 다시 옮길 필요는 없다. 승인 후 D 원본을 보존하고 다음 경로로 복사한다.

`/home/autonav/2026-AD-Capstone/outputs/deliveries/ppo_best021_20261204/PPO_best021_five_behavior_20261204.zip`

위 경로는 Git 제외 대상임을 확인했다. 이 단계에서는 폴더 생성·복사·압축 해제를 하지 않았다.
원본 ZIP과 checkpoint 두 파일은 보존하고, 추출본과 새 평가 출력은 별도 하위 경로로 둔다.

| 항목 | 실제 확인 |
| --- | --- |
| ZIP 크기 | 5,173,418 bytes |
| ZIP SHA-256 | `f7044b3fe13c11ee6f357a9569dce39a7a703d177d9e7257fd675551bfca2190` |
| ZIP 내용 | 18파일, SHA256SUMS17항목 모두 일치, CRC 오류 없음 |
| 가중치 SHA-256 | `6e223e378171e42893ba53291174005ca1e7c744fbf3fddbdfaad02a1ea7a114` |
| metadata SHA-256 | `86fd4cc9965f952986d341f9ffb657081e7b7de03a8c6797e637614862cc75a8` |
| 전달 문서/의존 파일 | ZIP의5파일과 전달 브랜치 바이트 일치 |
| 학습 당시 소스 | 제공된 recorded_path→archive_path 대응표로120항목 모두 원본 해시 일치 |

학습 metadata의 절대경로1개는 파일 누락이 아니라 제공된 대응표의 상대경로로 연결된다.
원본 metadata나 해시를 수정하지 않았다. 동결 ZIP449엔트리에는 당시 PPO 학습·Frenet
실행부도 있다. 이 과거 전체 소스를 현재 src 위에 풀어 덮어쓰지 않는다.

## 코드·환경·성능의 현재 판단

- PPO 행동은 KEEP/FOLLOW/MERGE/AVOID/STOP, 순서는0~4이며 schema3 관측을 소비한다.
  기존 ITS4행동 PPO와 다른 구현으로 유지해야 한다.
- 전달 네트워크와 동결 네트워크는 파일 전체 바이트가 다르지만, 전달된4개 정의
  `network_input`, `stack_observations`, `gather_slots`, `ActorCritic`의 AST는 동일하다.
  동결 소스의 확률 선택/학습 보조 함수3개가 추론 전달본에서는 빠져 있다.
- 전달 기반의 SAC 공용 네트워크, observation 계약, PPOSACBridge는 현재 대응 파일과
  import를 제외한 AST가 동일하다. 이것은 실제 모델 출력 동등성 검증이 아니다.
- 설치 메타데이터에서 JAX/JAXlib0.6.2, Flax0.10.7, Optax0.2.8, NumPy2.2.6,
  SciPy1.15.3, TensorFlow2.21.0, Shapely2.1.2와 Waymax commit
  `a64dfec9be8576b60d9cecc94f406d9812d4a7d0`가 전달 요구와 일치한다.
  재설치·업그레이드하지 않았다. CPU/GPU 실제 추론은 이번 미실행이다.
- 전달 기록에는 실제 관측17조건/561텐서 동등성, 추론 CPU/GPU, 관련164검사 통과가 있다.
  **팀원이 제공한 과거 결과**이며 이번 재실행 결과로 표시하지 않는다.
- 전달 기록상 실제 PPO+SAC 주행은 `NOT_RUN_NO_LOCAL_SAC_CHECKPOINT`다.
  PPO+Frenet 개발17조건은 도달9/충돌5, 추가10조건은 도달1/충돌3,
  보류12조건은 도달0/충돌9다. 독립 녹화 그룹 여부 미확인, 독립 test 합격이 아니다.
  best라는 이름만으로 안전·최종 성능이 검증됐다고 판단하지 않는다.
- SAC 인계 checkpoint는 학습 당시 소스 지문에 묶여 있다. 원본 복원과 새 구조에서의
  모델 추론 이관을 구분해야 한다. 기존 strict loader 검사를 끄거나 해시를 덮어쓰지 않는다.

## 승인받을 작업 순서

### 1. 양쪽 원본과 비교 기준 확보

현재 브랜치·미커밋 변경을 보존하고 전달 커밋/ZIP/원본 소스/설정/가중치를 연결한다.
각 모델의 원래 추론 경로에서 고정 관측·seed의 출력 기준을 확보한다. PPO는 logits/value/
마스크/선택, SAC는 원래 관측에 대한 Actor 출력·경로 입력을 기록한다. 기존30틱 기준도 유지한다.
실험 이력은 experiments에, 대용량 원본/모델은 outputs에 둔다. 새 학습은 하지 않는다.

### 2. 전달 이력을 보존하며 현재 Framework에 코드 반영

별도 검토 작업 폴더에서 병합/위치 충돌을 해결한 뒤 기존 refactor 브랜치로 반영한다.
main에는 직접 반영하지 않는다. 전달 커밋 이력을 보존하고, 병합 commit을 확정하기 전에
현재 구조로 배치하고 검사한다. 새 best022/v2 복사본을 만드는 방식으로 진행하지 않는다.

| 책임 | 제안하는 정식 위치 |
| --- | --- |
| 새5행동 PPO 신경망·관측 입력 | `src/autonav/decision/ppo/networks.py` |
| 가중치 로딩·검증·고정 정책 추론 | `src/autonav/decision/ppo/policy.py` |
| PPO→SAC→PD 경계·token 연결 | 기존 `src/autonav/integration/ppo_sac.py` |
| 단일 PPO 추론 확인 | `scripts/evaluation/check_ppo_policy.py` |
| 실제 결합 주행 실행 | 기존 평가 진입점 확장 가능성을 먼저 확인하고 필요하면 `scripts/evaluation/evaluate_ppo_sac.py` |
| 모델 선택/실행 조건과 출처 | `configs/`와 `experiments/` |

신경망/수식/마스크/행동 순서와 기본 추론 방식(masked argmax)은 보존한다.
best021이라는 모델 식별자는 설정·출처 기록에 두고, 모델 이름마다 정식 구현을 복사하지 않는다.
독립 ITS4행동 PPO는 `decision/ppo/its_merge/`에 유지한다. 공유 Encoder는 기존 정식
추론 모듈을 재사용하고 PPO 추론이 training 패키지를 거쳐 가져오지 않도록 한다.
ZIP의 과거 PPO 학습/Frenet 코드는 복원용으로 보존한다. PPO 재학습기 전체 이관·재학습은
이번 추론/실행 통합의 완료 범위에 자동 포함하지 않는다.

### 3. 현재 구조의 모델 추론 동등성·호환성 검사

PPO 전달 원본과 새 위치의 구현에 동일 관측을 넣어 입력 텐서/logits/value/선택을 비교한다.
SAC도 원본 복원 실행과 새 구조의 파라미터 트리·dtype·출력을 비교한다. 이관이 필요하면
원본과 새 추론 실행의 식별자를 별도 기록하는 명시적 절차를 만들고, 확인된 모델/계약에만
적용한다. 현재 strict resume 검사를 우회하는 범용 fallback은 만들지 않는다.
수치 차이나 관측 불일치가 남으면 원인을 확인하고 이 단계를 완료 처리하지 않는다.

### 4. 실제 PPO+SAC 연결과 주행 검증 준비

기존 PPOSACBridge로 행동 결정 경계·새 token·COMMITTED·STOP/HOLD·마스크 거절을 검사한다.
강제 행동을 통한5행동 계약 검사와 실제 PPO 자발적 선택/주행 결과를 분리한다.
선택하지 않은 MERGE/STOP을 성공 표본으로 세지 않는다.
대표 장면부터 같은 시작 프레임·seed·설정으로 고정 모델 평가를 준비하고, 기존 SAC 개발
패널과 PPO 개발 패널을 원본 manifest 기준으로 연결한다. 중복 장면/조건은 분모에서 구분한다.
PPO+Frenet 과거 수치는 참고 이력이며 서로 다른 실행부의 결과를 같은 조건의 성능으로 섞지 않는다.
충돌·이탈·도달·행동 완료·검사 거절·fallback·HOLD와 PPO 실제 결정 횟수를 기록한다.
실제 주행 평가 프로세스는 기존 규약대로 사용자가 실행하도록 정확한 명령을 제공하고,
에이전트는 준비·단위/출력 비교 검사·완료된 결과 분석을 수행한다. 웹 서버도 자동 재시작하지 않는다.

### 5. 기존6단계를 통합 후 최종 회귀로 연결

전체 일반 회귀·웹·패키징·checkpoint 원본 보존 검사를 수행한다. 기존 PPO 행동 통계 실패를
새 통합 회귀와 구분한다. 실행 명령·데이터/모델 출처·기능별 수정 위치·AGENTS·대시보드를
함께 갱신한다. 이 단계에서도 성능 미달은 미달로 남긴다.

2026-12-04 사용자 승인: 위 순서로 진행한다. 각 단계의 검증·기록은 유지하되 중간
커밋·푸시는 하지 않고 전체 구현·검증 종료 후 관련 변경을 한 번에 커밋·푸시한다.
원본 보관과 변경 전후 출력 비교는 중간 커밋 대신 로컬 보관본으로도 확보한다.
