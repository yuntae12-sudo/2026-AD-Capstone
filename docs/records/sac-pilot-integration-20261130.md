# 제한 학습과 PPO 통합 준비 — 2026-11-30 15:00 KST

코드 feature/yuntae-sac-training / HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447 + 미커밋.
사용자 후속 지시: 일정과 PPO 통합을 우선하고 과도한 준비 조건 때문에 작업을 늦추지 말 것.
직전15주행/10원본/2115tick 및 수집652전이 검증을 근거로, 알려진 초기 뒤차 인계 한계를
포함한 별도 지도 뒤차 1,000update 제한 학습을 준비한다. 이전의 학습 보류는 이 설정에
대해서 해소한다. 기본 환경 채택이나 일반 주행 합격은 아니다. 물리검사/보상/7후보 유지.

## 변경

- `configs/experiments/sac_five_behavior_mapped_rear_training_v1.json`: 물리 설정은 비교본과 같고
  교통 상태만 USER_APPROVED_SEPARATE_TRAINING_EXPERIMENT로 구분.
- `sac_five_behavior_mapped1000_20261130.json`: training_permitted=true, driving_qualified=false.
  Actor10000 전이, critic/optimizer/replay 새로시작. warmup5000/행동최소64/SAC1000 유지.
  BC/teacher0. 추가 MERGE는 개발평가전용·학습제외. 진단 replay는 학습에 사용하지 않음.
- `reactive_rear.py`, `five_behavior_data.py`: 명시된 교통 프로토콜과 승인 상태가 일치할 때만
  mapped v3 학습 허용. 기존 비교 전용 구성은 여전히 비활성·비교로 보존.
- `src/integration/ppo_sac.py`: 외부 PPOObservation→정수인덱스 callback, 현재mask/token 검사,
  명령수락 후 새token으로 SAC·7후보·PD 1tick. COMMITTED는PPO호출없음, HOLD는SAC호출없음.
  4행동 STOP3을5행동 AVOID3으로 오인하지 않도록 행동목록명시. 거부는Receipt로 반환.
  PPO인코더/가중치/recurrent상태/상위보상/학습전이는팀담당이며임의정의하지않음.
- `scripts/check_ppo_sac_handoff.py`: 테스트용 행동 공급기와 고정SAC1000의 실제Waymax 연결 검사.
  실제팀PPO가중치·인코더는미연결. 팀코드경로비동기질문전달, 현재응답없음.
- 웹: 제한 학습/비교 교통상태 구분, 다음 수동학습·전체평가명령 표시, 과거49GIF 보존.
  `docs/architecture/ppo-sac-integration-quickstart.md`에 명령/연결예제.

## 검증

- `python scripts/train_sac_five_behavior.py check --configuration configs/experiments/sac_five_behavior_mapped1000_20261130.json --manifest outputs/sac_mapped_rear_20261130/registered/manifest.json --platform cpu --output outputs/sac_pilot_integration_20261130/input-check`
  통과. 5행동 train/validation 모두존재, MERGE 각1원본. 이 명령의주행/학습0.
- 관련전체275pytest PASS/기존NumPy경고11/61.59초. Node웹7PASS.
- 최초handoff-check는 환경step의(result,boundary) 반환을단일result로잘못해석해FAILED.
  원본실패보존, 연결부와mock반환을고치고대상11pytest재검증통과.
- `python scripts/check_ppo_sac_handoff.py --configuration configs/experiments/sac_five_behavior_mapped1000_20261130.json --manifest outputs/sac_mapped_rear_20261130/registered/manifest.json --checkpoint outputs/sac_five_behavior_pilot1000_20261123/checkpoints/episode-000049-update-0001000 --output outputs/sac_pilot_integration_20261130/handoff-verified`
  COMPLETE. 5조건/3원본/30tick(각6), 모두NEW/이벤트flag없음. KEEP/FOLLOW PPO호출각2,
  MERGE/AVOID/STOP각1. 명령ID/새token/0.1초진행/모델state불변확인. 장기성능평가아님.
  고정checkpointSHA68ca8e29cbc9b363126434eabbdb1c996c9b6dc82badc167ed4e8091c078e368.
- 학습 optimizer실행0. 새학습output은미생성. server시작·재시작/commit/push0.
  기존사용자웹PID352998유지. 실제49GIF/46세트decode·근거HTTP200·JS0·모바일overflow0확인.

## 다음

사용자는 quickstart의수동명령으로제한학습실행. 학습중기존SACcheckpoint로실제팀PPO의
관측인코더/행동번호를맞추고통합점검을진행할수있다. PPO연결을SAC최종성능검증뒤까지미루지않음.
초기뒤차jerk/새MERGE8초STOP완료미관측/개발평가1장면한계는보고서로유지한다.
학습후동일환경Rule-Based/SAC 비교와전체개발평가, 이후seed/test확대.

로컬산출물 `outputs/sac_pilot_integration_20261130/{input-check,handoff-verified}/report.json`,
`manual-training-plan.json`, `web-qa.json`, `tests.log`. 노션아래기록갱신예정.

최종 노션: 첫화면/01/02/03/04 모두 갱신 후 재조회로 실제 반영 확인.
- home: https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- decision: https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525
- implementation: https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802
- results: https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- next: https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32
input-check의133개실행소스SHA와현재파일일치, 실제점검bridge SHA일치, 새학습폴더미생성 확인.
