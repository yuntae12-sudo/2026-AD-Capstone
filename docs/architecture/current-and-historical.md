# 현재 개발 코드와 과거 소스

현재 개발 대상은 5행동 PPO·SAC·PD다. 경로 생성은
`src/autonav/planning/references/command_reference.py`와 기능별 계산 파일을 수정한다.
이전 생성기39파일과 버전 선택 registry는 개발 경로에서 제거했다.
수치·상태 비교는 정리 전 출력 fixture로 계속 검증한다.

## 현재 사용할 설정

`python -m scripts catalog inventory`는 현재 인계 설정과 그 의존 설정만 표시한다.
`configs/README.md`에서 정식 통합, 독립 SAC 학습, 데이터/계약 설정의
역할을 확인한다. 현재 인계 후보는 성능 합격 모델이나 모든 실험의 기본값을 뜻하지 않는다.
현재 입력 설정의 바이트·가중치·관측·보상·검사 기준은 유지했다.

## 과거 설정과 코드

과거 비교 설정201개는 현재 폴더에서 제거했다. 당시 값을 현재 설정으로 덮어쓰거나
현재 생성기로 몰래 대체하지 않는다. 종료한 reference 옵션을 넘기면 명시적으로 거절한다.
원본 학습 설정은 `experiments/catalog.json`에서 `storage=git`와 정확한 커밋/경로/해시로
조회한다. 소스와 설정을 함께 복원해야 같은 구현을 확인할 수 있다.

```bash
python -m scripts catalog history framework-final-20261205
python -m scripts catalog verify-history framework-final-20261205 --require-local
python -m scripts catalog restore framework-final-20261205 --output outputs/recovered-framework
python -m scripts catalog restore framework-final-20261205 --snapshot --output outputs/recovered-framework-local
```

출력 폴더는 새 경로여야 한다. 복원 명령은 학습·평가·설치를 실행하지 않는다.
정리 직전 소스는 모델 학습 당시 소스와 다르다. 원본 checkpoint의 학습 재개는 해당
checkpoint의 원본 소스·설정·환경을 복원한다. 검증된 현재 추론 이관은
`experiments/sac-inference-migration.json`의 별도 절차를 따른다.

## 남긴 호환 기능

`src/__init__.py`와 `autonav/_legacy_modules.json`은 저장된 객체가 사용하는 이전 모듈
이름을 실제 구현으로 연결한다. `environment/womd_control/control.py`는 서로 다른
현재 모듈로 나뉜 자료형의 직렬화 이름을 보존한다. 알고리즘 복제본은 아니다.
단순 networks/policy/geometry/interpolation forwarder는 제거하고 중앙 별칭으로 연결했다.
현재 코드에서 이전 별칭을 새로 import하지 않는다.

셸의 저장장치 관리2개는 이 PC의 비추적 운영 도구다. 원본 데이터 복사·재마운트에
필요하므로 유지한다. 종료한 ITS 데이터 구축 코드는 제거하고 동결 데이터와 출처는 보존한다.

모델·데이터·연구 결과·실패 영상·당시 소스 보관본은 그대로 둔다. `outputs/`의 동결
소스는 현재 개발 코드가 아니다. [작업 및 검증 기록](../records/structural-cleanup-20261205.md).

## 2026-12-05 추가 정리

옛 데이터 구축 YAML 6개와 전용 실행기·진단·검사, 테스트 전용 실험 설정 5개를
현재 경로에서 제거했다. 공통 protobuf iterator는 `scenarios/womd20.py`, 테스트용
고정 경로 입력은 `tests/five_behavior/scenes.py`로 옮겨 기능을 유지했다.

```bash
python -m scripts catalog history structural-cleanup-20261205
python -m scripts catalog verify-history structural-cleanup-20261205 --require-local
python -m scripts catalog restore structural-cleanup-20261205 --snapshot --output outputs/recovered-structural-local
```

현재 설정은 12개다. 원본 모델·데이터·결과는 보존하며, 과거 설정 이름을 현재 설정에
자동 연결하지 않는다. 과거 전용 코드는 위 복원 경로에서 확인한다.
