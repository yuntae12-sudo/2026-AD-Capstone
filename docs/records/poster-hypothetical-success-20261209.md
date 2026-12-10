# 2026-12-09 22:36 KST — 가상 성공 Figure 시안

사용자가 “PPO-SAC-PD 결과가 잘 나왔으면 Figure가 어떻게 나왔을까”라는 가정의 포스터 그림을 요청했다. 실제 연구 결과를 대체하지 않는 4패널 개념 시안을 제작했다. 모든 곡선은 명시적 수식으로 생성한 합성 자료이며 모델 출력·실제 PD 추종·안전검사 통과·학습 성과가 아니다.

- 내용: 가상 FOLLOW→AVOID→KEEP, 계획/차량 경로, 속도, 횡방향 편차. 12초 예시이며 실제 평가 episode가 아니다. 도로는 도식이고 횡방향 축척을 확대했다.
- 로컬 산출물: `outputs/poster_hypothetical_success/ppo_sac_pd_hypothetical_success.{png,pdf,svg}`, `synthetic_curves.csv`, `verification.json`, `preview.png`.
- 생성기: `scripts/visualization/prepare_ppo_sac_concept_figure.py`.
- 코드 기준: `refactor/yuntae_261203`, HEAD `759a421b4cb02ccf593f548038dd93c1811e7991` 위 미커밋. 시작 시 기존 status 567항목을 보존했고 commit/push하지 않았다.
- 실제 실행: `/home/autonav/miniconda3/envs/its-merge/bin/python scripts/visualization/prepare_ppo_sac_concept_figure.py`. PNG 4800×3000 / 300dpi 및 PDF/SVG 생성, 합성 601표본, 전체 텍스트 캔버스 이탈0. PNG 시각검토로 제목·범례·축·가상 표시 확인. base Python은 matplotlib 미설치라 기존 its-merge를 사용했으며 설치하지 않았다.
- 검증 한계: 주행·학습·PPO/SAC 추론·PD 제어·안전검사 실행0. pytest/주행회귀는 실행 코드 변경 없는 시각화 작업으로 미실행. PDF 별도 렌더 검사는 하지 않았다. 기존 원본 포스터/실험 자료/웹은 수정하지 않았다.
- 기록 대조: 첫 화면의 12/09 최신 기록은 2048결정/1update 후 자발AVOID0, 주행 개선 미관찰이다. 02의 12/09 초기 검증 기록은 업데이트 전 과거 단계다. 이번 시안은 어느 기록의 수치도 변경하거나 성공 결과로 재분류하지 않는다.
- 다음: 실제 포스터에서 사용한다면 가상·예상 동작 그림으로만 사용한다. 실측 결과 Figure는 실제 결정/궤적/속도/추종오차 로그를 확보한 뒤 별도로 제작한다.
- Notion 대상: https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32 . 저장·재확인 결과는 후속 문단에 기록한다.

Notion 저장 후 다시 읽어 새 제목1개, 가상 예시 표시, 로컬 산출물 경로, 기존 원본 양식 포스터 제작 기록 보존을 확인했다. 실험 결과 페이지와 첫 화면의 실제 성능 결론은 수정하지 않았다.

## 2026-12-09 22:46 KST — 5행동 및 Rule-based 비교 가상 Figure 확장

사용자가 같은 가정으로 KEEP/FOLLOW/MERGE/AVOID/STOP 및 기존 Rule-based 대비 좋은 결과를 표현해 달라고 요청했다. 같은 정식 시각화 생성기에 `--suite`를 추가했다. 원래 회피 시안은 보존하고 새 산출물은 로컬 `outputs/poster_hypothetical_five_behaviors/`에 저장했다.

- Figure1: 5행동 경로 도식과 행동별 응답, 합성 PPO–SAC–PD/Rule-based 곡선. 두 방법의 해당 초기응답값은 같다. 도로/차체 도식은 물리 모델 출력이 아니다.
- Figure2: 행동별 성공률·충돌률·횡추종RMSE·종방향RMS jerk. 모든 수치는 명시적으로 수기 설정한 가상 값이며 기존 ASMC/Rule-based의 측정값이 아니다. 100사례/행동, 500고유사례 가정도 허구의 분모이며 실제 데이터·seed·평가 실행이 없다. Figure1의 곡선에서 집계한 값과도 구분했다.
- 산출물: 각 PNG/PDF/SVG 및 미리보기, 합성 궤적/반응/지표 CSV3개, README.txt의 한글 설명·영문 캡션, verification.json/file_checks.json, 패키지 ZIP.
- 실제 명령: `/home/autonav/miniconda3/envs/its-merge/bin/python scripts/visualization/prepare_ppo_sac_concept_figure.py --suite`.
- 검사: Figure1 6000×2850, Figure2 4800×3300, 각각300dpi. 텍스트 캔버스 이탈0, PNG 시각검토 및 PDF header/SVG 가상표기 확인. 지표10행의 성공+충돌≤100, 응답3005행 유한값, 행동별 두 초기응답 동일 확인. 실제 학습/평가/추론/안전검사/제어 실행0, pytest/주행회귀는 실행코드 변경 없는 시각화 작업으로 미실행.
- 코드 기준은 동일 HEAD/브랜치 위 미커밋. 시작 시 기존569항목 변경을 보존했다. 원본 포스터·실제결과·웹 변경0, commit/push0. 첫 화면은 최신 그림중심·작은비교표 PPTX를 가리키며 이번 가상 Figure와 구분한다.
- 다음: 가정 설명용 시안으로 사용하고 실제 성과로 표시하지 않는다. 실제 결과 Figure 제작은 동일 조건의 실측 로그와 분모를 확보한 뒤 별도 수행한다.

패키지 ZIP16파일 CRC 검증 통과. Notion04에 확장 기록을 저장한 후 다시 읽어 제목1개, 가상수치/분모표기, 기존 단일회피시안과 실제 원본Figure복원·비교표포스터 기록 보존을 확인했다. PDF 별도 렌더 도구(pdftoppm/mutool)는 없어 PDF header와 공통 렌더 원본/PNG 검토 범위로 한정했다.
