# 2026-12-08 17:04 KST — PPO–SAC–PD 포스터 최신화 인계

## 변경과 이유

기존 Canva `DAHceKUjkIg`의 PPO pending 설명과 과거 SAC 개별 성과를 최신 실제 연구 상태로 바꾸기 위한 근거 패키지를 작성했다. Canva 저장 문구·썸네일을 읽기만 했고 디자인/PPTX는 변경하지 않았다. 산출물은 `docs/poster/2026-12-08/integration_refresh/`와 그 안의 `ppo_sac_pd_poster_refresh.zip`이다.

## 코드·실험 기준

`refactor/yuntae_261203`, HEAD `759a421b4cb02ccf593f548038dd93c1811e7991` + 기존 미커밋. 이번 작업도 문서/시각자료 미커밋이다. 프로젝트 실행 소스·설정·모델·기존 로그 수정0, 새 학습/주행평가/forward inference/서버 시작/중단0, commit/push0. 자료 추출·그림 렌더·검증 스크립트는 해당 인계 폴더에만 추가했다.

원본과 최신1update PPO의 고정10장면 비교를 원본4개 report·결정529개에서 재검산: 각각3goal/3collision/4record end·1323ticks, emergency164→172. mask/argmax/forced 불일치0. 모델3개 actual actor head5출력과 metadata/state SHA 일치. 최신 학습2048결정/16103ticks/1update·SAC고정과 기존8192결정/4update를 분리했다.

대표 장면은 latest1update FOLLOW89f3…(194ticks,39 FOLLOW,거절/비상0,ROUTE_GOAL)와 별도 best021 STOP82b9…(jerk regression2,187ticks,비상0,재사용2,ROUTE_GOAL). 강제행동 진단과 구분했다. 과거 STOP372ticks/조건의11→0을 raw ticks에서 재계수하고 고정모델/목표 근거를 확인했다. 현재 연결된 SAC 자체의13회11장면1778ticks 검증은 과거 resumedSAC13회1823ticks와 구분했다.

## 실제 검증

기존 its-merge Python으로 패키지의 `scripts/extract_evidence.py`, `finalize_evidence.py`, `render_figures.py`, `snapshot_latest.py`, `verify_package.py`를 실행했다. 모델 byte/metadata/5행동 head 검사, 원본 report/decision/tick 재집계, 문서·CSV·상대링크·그림4종의SVG/PDF/4800px PNG·300dpi·텍스트경계·ZIP CRC 검증 통과. ZIP별 최종 SHA/파일수/검증시각은 `.zip.sha256`, `artifact_manifest.csv`, `evidence/qa.json`에 있다.

초기 base Python에는 Pillow가 없어 contact sheet 생성이 실패했고, 기존 its-merge 환경으로 성공했다(설치0). 첫 그림 경계 검사에서 axis 범위 밖 자동 tick label이 잡혀 명시적 ticks로 수정했다. STOP 그림 xlabel/legend 간격도 시각 검토 후 수정·재검증했다. PDF 외부 렌더러는 없어 PDF header/EOF와 동일 Matplotlib layout·PNG 시각 검토로 검증했으며 실제 Canva 인쇄배치 검사는 미실행이다. 프로젝트 pytest/추론 parity/주행 회귀는 소스 변경 없는 문서 작업이므로 이번 미실행; 과거 검사와 혼동하지 않았다.

## 남은 범위

실행 중인 별도20조건19장면+추가10장면의 확장rear/jerk PPO–ASMC 비교는 그대로 유지했다. 마지막 상태와 부분 완료·PID는 `evidence/latest_run_inventory.json`/`latest_runs.csv`이며 고정10장면 비교 그림에 합산하지 않았다. 일부 완료 분할 비교도 baseline 자격/측방실행 범위 때문에 DESCRIPTIVE_ONLY/comparable=false다. 독립test·전체5행동 자발성공·학습 후 주행개선은 미입증이다.

다음은 인계의 `poster_update_plan.md`대로 기존 A0 디자인을 편집하고 글자/로고/A0세로/PPTX·PDF export를 확인하는 작업이다. 사용자 제출 마감12/10 15시와 기존 결과확정 목표00시는 구분한다. 이번 작업에서는 실제 포스터를 편집하지 않았다.

## Notion 반영

- [03. 실험 결과와 실패 분석](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1): 새 검산·대표사례·검증 범위·과장 금지 기록.
- [04. 다음 작업과 재현·출처](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32): ZIP 경로·편집 우선순위·남은 확인·마감 구분.

각 페이지에 기록을 추가한 뒤 다시 fetch하여 제목1개·핵심 문장·기존 최신기록 보존을 확인했다. 원본 연구 진행 상태를 대체하지 않았다. readback은 패키지 `evidence/notion_*_readback.txt`, `notion_sync.json`에 보존했다.
