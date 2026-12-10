# 진단 스크립트

**특정 실패 원인이나 실험 조건을 점검하고, 그 근거를 만드는 실행기와 보조 코드**를 둔다.
현재 모델·설정 선택은 `python -m scripts catalog show preppo-20261202`와
[5행동 PPO 인계 안내](../../docs/onboarding/ppo-best021-handoff.md)를 따른다.

2026-12-05 옛 ITS와 그 실행부에 의존하는 과거 SAC 진단을 현재 개발 경로에서 제거했다.
`python -m scripts catalog history its-retirement-20261205`에 파일별 복원 근거가 있다.
예전 실행기 이름을 다시 만들거나 버전별 Python 복사본을 추가하지 않는다.

현재 5행동 후보·도로 연결은 `inspect_sac_behavior_contexts.py`,
`inspect_sac_merge_topology.py`, PD 검증은 `validate_pd_fixed_paths.py`에서 확인한다.
현재 웹이 읽는 보고서·진행 상태 판독은 `src/autonav/evaluation/sac/run_status.py`에 있다.
옛 다중 seed/continuation 터미널 감시와 특정 restart 결과 분석 실행기는 제거했다.
`analyze_sac_restart.py`, `monitor_sac_training.py`, `monitor_sac_continuation.py`는
`catalog history framework-responsibilities-20261205`로 복원한다. 원본 결과는 보존한다.
남은 진단·비교 옵션 전체가 현재 기본 실행이나 학습 허가를 뜻하지는 않는다.

```bash
python -m scripts ppo-sac --help
python -m scripts catalog inventory --all
python -m scripts catalog history its-retirement-20261205
```

공용 구현은 `src/autonav/`를 직접 import한다. 원본 모델 재현은
`python -m scripts legacy --help`의 소스 복원 절차를 따르며 과거 해시를 바꾸지 않는다.
실행기는 실제 시뮬레이션이나 학습을 수행할 수 있으므로 읽기 전용 여부를 확인하고
사용자가 직접 실행한다. [전체 실행 안내](../README.md)를 참고한다.

2026-12-05 추가 정리에서는 현재 실행기가 소비하지 않는 과거 KEEP/FOLLOW 진단 helper와
전용 검사, 일회성 stationary-rear 이관 실행기를 함께 제거했다. 복원 목록은
`catalog history structural-cleanup-20261205`를 따른다. 현재 추론 이관은
`src/autonav/planning/sac/inference_checkpoint.py`와 명시적 모델 대응 기록을 사용한다.
