# 경로 생성 기능 수정 위치

현재 SAC 인계 후보는 `command_reference.CommandReference`를 사용한다.
기존 기능 개선은 정식 구현을 수정하며 버전별 Python 복사본을 추가하지 않는다.

- `command_reference.py`: 명령/경로 연속 상태, 생성·보정·정렬의 실행 순서.
- `longitudinal.py`: 목표 속도, 거리 프로파일, 앞뒤 차량과 PD 응답 제약.
- `lateral.py`: XY 경로, 저속·차로 변경·회피 형상과 공간 잔차.
- `stop.py`: 정지 목표 거리, 뒤차 여유, STOP 경계 초과량.

기존 lateral/forecast/next-anchor 계산기는 독립 기능으로 공유한다.
버전별 과거 클래스는 별도 실험 설정과 비교용이며 현재 인계 구현을 수정하는 위치가 아니다.
이들의 제거와 호환 import 종료는 후속 단계에서 소비자·복원 근거 확인 후 진행한다.

자세한 실행 순서와 검증 범위는
[현재 SAC 명령 경로 생성기](../../../../docs/architecture/command-reference.md)를 따른다.
