# 실행 설정과 공통 계약

**학습·평가의 실행 조건과 공통 입출력·수치 계약을 관리하는 폴더.**
현재 PPO·SAC 평가를 바꾸려면 [evaluation/ppo_sac.json](evaluation/ppo_sac.json)에서 시작한다.
환경·경로 생성기·모델 식별 파일과 실제 모델·데이터 경로를 이 파일이 연결한다.

## 무엇을 수정할까

| 파일 | 책임 | 주요 내용 |
| --- | --- | --- |
| [evaluation/ppo_sac.json](evaluation/ppo_sac.json) | 현재 고정 PPO·SAC 개발 평가 | seed, 환경·생성기·모델 참조, checkpoint와 manifest 경로 |
| [evaluation/behavior_comparison.json](evaluation/behavior_comparison.json) | 행동별 비교 계획 | 장면·시작 프레임·강제 행동/실제 PPO 조합 |
| [environment/five_behavior_development.json](environment/five_behavior_development.json) | 현재 개발 평가 환경 | 행동 주기·완료 조건, PD·예측·교통·보간 선택 |
| [environment/five_behavior_base.json](environment/five_behavior_base.json) | 기본 기록 재생 환경 | 별도 SAC 학습과 기본 환경 검사의 조건 |
| [planning/command_fan.json](planning/command_fan.json) | 현재 명령 기반 경로 생성 | 5행동 기준 경로, 7후보, 운동·안전 제약 선택 |
| [planning/adaptive_fan.json](planning/adaptive_fan.json) | SAC 경로 기반 7후보 생성 | 속도별 후보 간격과 저속 재출발; 명령 기준 경로와 다른 방식 |
| [training/sac.json](training/sac.json) | SAC 새 초기화 학습 | warmup·replay·학습 예산·저장/평가 주기 |
| [training/sac_actor_transfer.json](training/sac_actor_transfer.json) | SAC Actor 이관 학습 | Actor 출처·해시와 학습 조건; critic·optimizer·replay는 새로 초기화 |
| [training/ppo_sac.json](training/ppo_sac.json) | SAC 고정 PPO 추가 학습 | PPO 원본 가중치·새 optimizer, train 전용 장면, 수집/업데이트 예산 |
| [ppo/model_identity.json](ppo/model_identity.json) | PPO 모델 식별 | 모델 ID·가중치/metadata 해시·원본 커밋 |
| [contracts/driving.json](contracts/driving.json) | 공통 고정 계약 | 좌표·시간·자료형·관측·샘플링·제어·학습 수치 규약 |

## 실행 설정과 기록의 구분

- `sac.json`과 `sac_actor_transfer.json`은 스크립트 행동 공급자를 사용하는 SAC 학습이다.
  `ppo_sac.json`은 SAC를 고정하고 PPO만 업데이트한다. 두 정책의 동시 학습이 아니다.
  실제 WOMD 개발 학습·재평가를 수행했다. 최신 제한 실험의 추가학습 후 주행 결과는 같았으며,
  실행 완료와 성능 개선을 구분한다. 근거는 `docs/records/ppo-sac-integration-20261204.md`다.
- `contracts/driving.json`의 `learning`·`control`은 고정 규약이다. 해당 숫자를 바꾸는 것으로
  learner/PD가 자동 변경되지 않는다. 조정 가능한 실행 입력과 규약 변경은 구분한다.
- 환경의 `experimental_*.status`, 실행의 `training_permitted`, 모델/데이터 해시는
  실제 검증에 사용한다. 설명문으로 취급해 제거하지 않는다. 현재 평가 사용은 전역 기본 채택이나 성능 합격이 아니다.
- 행동 비교는 고유4장면을9회 실행하는 개발 진단이다. 반복 횟수는 독립 장면 수가 아니다.
  `KEEP`/`FOLLOW`는 계속 지정하고 `INITIAL_*`는 첫 행동만 지정한 뒤 PPO를 사용한다.
  강제 행동에서 계산된 PPO 예측은 실제 실행 선택과 구분한다.
- 승인된 보충 평가 장면의 원본 식별·사용 범위는
  [data/manifests/supplemental_evaluation_registry.json](../data/manifests/supplemental_evaluation_registry.json)에 있다.
  manifest가 원본 바이트 해시를 검사하므로 임의로 다시 저장하지 않는다.
- 과거 승인·실패·성능·인계 기록은 [experiments/](../experiments/README.md)와
  [계약 변경 이력](../docs/contracts/planning.md)에 둔다. 현재 설정에 과거 상태 설명을 누적하지 않는다.

## 실행과 변경 원칙

```bash
python -m scripts ppo-sac prepare --output outputs/ppo_sac_inputs_check
python -m scripts ppo-train prepare --output outputs/ppo_training_inputs_check
python -m scripts ppo-sac run --diagnostic-plan configs/evaluation/behavior_comparison.json --output outputs/ppo_sac_behavior_check
```

항상 새 output 경로를 사용한다. 모델·데이터 경로는 평가 설정에서 바꾸거나
`--manifest`, `--ppo-checkpoint`, `--sac-checkpoint`로 해당 실행에만 덮어쓴다.
모델을 바꿀 때는 해당 식별·이관 검증도 충족해야 한다. 경로만 바꿔 검사를 우회하지 않는다.

현재 형식은 JSON이다. 이름·책임 정리와 YAML 전환, 학습 변수 외부화는 별도 작업이다.
새 실험마다 날짜·v번호 파일을 복사하지 않고 역할별 정식 설정을 수정한다.
당시 설정·override·seed·Git·모델·데이터·결과는 실행 기록으로 남긴다.
서로 다른 지원 기능을 구분할 때만 새 설정을 만든다.

2026-12-05 이전 파일의 대응·제거 근거는 [정리 기록](../docs/records/configs-cleanup-20261205.md),
복원은 `python -m scripts catalog history configs-cleanup-20261205`를 따른다.
과거 인계 JSON을 현재 경로에 다시 두거나 원본 체크포인트의 당시 설정을 현재 설정으로 대체하지 않는다.

`environment/mapped_lane_rears_comparison.json`은 승인된 별도 교통 비교용이다.
수락 명령 차선별 뒤차를 유지·추가하며 기본 환경·학습 설정으로 채택하지 않는다.
실행별 평가 설정에서 `environment_configuration`으로 명시하고 원본 설정과 함께 보존한다.

`training/ppo_avoid_learning.json`과 `evaluation/ppo_avoid_learning.json`은 AVOID 중심
PPO 제한 실험의 학습/모델 연결 설정이다. SAC 고정, train 7개 회피 기회+2개 추종 대조,
actor/shared 이관·value/optimizer 새 초기화, 명시적 차선별 뒤차 실험 허용을 사용한다.
기본 `ppo_sac.json`과 교통 기본값은 유지한다. 실행 조건·결과·승인 범위는
`docs/contracts/planning.md`의 2026-12-09 항목과 실행 산출물에 기록한다.
