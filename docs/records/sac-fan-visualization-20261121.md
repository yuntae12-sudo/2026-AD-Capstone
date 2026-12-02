# 7개 부채꼴 후보와 채택 경로 시각화

2026-11-21, `feature/yuntae-sac-training`, 기준 HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447`.
이 작업은 미커밋이다. 사용자의 최신 지시에 따라 커밋·푸시는 하지 않았다.

기존 GIF는 제출/실행 경로만 표시해, 후보가 7개라는 사실과 채택 이유를 확인할 수
없었다. 저장된 고정가중치 진단의 선택 기록을 연결해 모든 후보를 그리도록 바꿨다.
새 학습·Waymax 주행을 수행하지 않았고 기존 실험 수치는 변경하지 않았다.

## 변경

- `src/visualization/sac_fan.py`: 제안 직전 anchor와 저장된 횡변위 규칙에서 후보를
  복원한다. 제안 tick·선택 순서·선택된 좌표를 검사하고 미검사 후보는 valid=null로 남긴다.
- `scripts/prepare_sac_fan_visualization.py`: 원본 episode/checks/configuration을
  읽어 별도 paired evidence를 만든다. 원본 파일과 성능 기록은 보존한다.
- `src/visualization/sac_gif.py`: 후보7개·거절·미검사·채택 경로, 횡방향 확대도,
  검사 개수·후보 ID·횡변위를 표시한다. 채택은 보라색, 거절은 빨강,
  미검사는 회색 점선이다. 실제 제어 경로는 주황 점선으로 구분한다.
  선택이 바뀌는 tick을 stride에서도 보존하며 GIF 팔레트에 의미 색상을 고정한다.
- 대시보드는 부모 실험과 출발 모델 SHA가 맞는 `fan-media.json`만 연결한다.
  부채꼴 영상을 주 실험/이전 영상과 구분하고, 채택 순간 PNG도 제공한다.
- 별도 작업 복사본의 진단 recorder도 앞으로 모든 후보 좌표를 저장하도록 보완했다.
  현재 영상은 기존 기록을 복원한 것이며 recorder 변경 뒤 새 주행은 실행하지 않았다.

## 검증과 범위

관련 Python 테스트34개와 Node 판단 테스트11개 통과. 후보 복원/입력 보존,
미검사 판정/선택 순서,7개 선 표시,선택 색상·stride/GIF 시간,모델 연결·경로 이탈
거절 및 기존900px GIF 호환을 검사했다. Python compile·JS syntax·diff check도 통과했다.

실제 Chromium에서 부채꼴 기본 선택·두 GIF decode·상태 설명·갱신 중 재생 보존,
채택 PNG 열기·이전 영상 분리·모바일 가로 넘침 없음을 확인했다. 브라우저 오류0.
QA는 별도8766포트를 사용하며 사용자의8765서버는 종료하지 않는다.

로컬 산출물은 `outputs/sac_fan_ttc_review_20261121/candidate-visualization/`의
두 evidence/GIF/채택 PNG와 `outputs/sac_fan_visualization_20261121/`의 QA 기록이다.
1440×1150 GIF는 고속52frame·총10.9초, 정지42frame·총8.2초이며
각각 원래9.4/6.7초 주행과1.5초 최종 hold를 보존한다.

## 남은 문제

현재 선택은 가장 가까운 첫 검사 통과 후보다. Q 최댓값으로 고른 최적 경로가 아니다.
고정가중치의 고속 FOLLOW1회 개선과 정지 KEEP1회 실패는 이전 진단 결과이며,
이번 시각화 변경으로 성능을 새로 평가한 것이 아니다. 정지 재출발과 학습 정책의
확률·선택 정합성, 추가1,000회 학습은 여전히 남아 있다.
