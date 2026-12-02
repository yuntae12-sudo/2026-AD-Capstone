# GPT 전달용 프로젝트 인계 프롬프트와 PDF

2026-11-22 KST. 본문 근거 snapshot 23:43:50, 후속 확인 23:52:09.
branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`. 기존 구현 변경은 미커밋이며 보존했다.

## 변경과 이유

사용자가 다른 GPT의 이해를 현재 작업과 맞추도록 목표·담당·실행/개발 상태를 자세한
프롬프트와 PDF로 요청했다. 지정 Notion 5개 페이지, 협업/계약/구현 문서, 관련 소스·설정,
저장 report/XML/media와 관련 실제 프로세스를 읽어 15쪽 한국어 PDF와 동일 내용 TXT를 만들었다.
본인 SAC/팀원 PPO 역할, 확정된 5행동, 7후보 first-valid 선택, 데이터 분모, 검증/성능 차이,
실패 분석, 다음 단계, 수신 GPT 응답 형식을 담았다.

23:43 snapshot에서는 joint 실행기 코드가 존재하고 이전 입력 점검 이후 소스가 바뀌어 있었다.
문서 작성 도중 별도 개발의 실행기 구현 완료 기록과 최종 검사 결과가 생겨 15쪽을 추가하고
표지에서 최신쪽 우선 읽기를 안내했다. 최종 상태는 **구현·22단위검사·최종 입력 점검 완료,
사용자 실제 smoke 실행 대기**다. 실제 joint 학습·성능 완료로 기록하지 않는다.

## 근거와 시점 차이

- 이전 78/78은 23:20 합성 환경 통합검사 결과. 23:43에는 기록40소스 중 checkpoint.py와
  five_behavior.py가 달라졌다. 과거 결과를 현재 runner 검증으로 재사용하지 않았다.
- 23:39 최초 joint 입력 점검의47소스 중4개가 23:43에 달랐던 이력은 보존했다.
- 최종 `outputs/sac_five_behavior_joint_input_check_final_20261122/report.json`의55소스와
  joint/environment/selector 설정 SHA는23:52:09에 모두 일치했다. 보고서는
  `INPUTS_CHECKED_NOT_EXECUTED`, runtime_reset_verified=false, policy_ticks0/learner_updates0다.
- `outputs/sac_five_behavior_joint_unit_final_20261122/pytest.xml`: 23:48:52 시작,
  22통과·실패/오류/skip0, 1.298초. joint_runner/logic 단위검사이며 이번 문서 작업의 재실행이 아니다.
- 기존 hybrid는 warmup5000/update1000, 유효6000전이·qualified=false. 저장 media에서
  Rule/before7/after7 각3scene×2mode=6episode, 모두 목표4/충돌2를 재집계했다.
- 최신 native manifest는115 mode/start행,47시작점/44scene, 입력51reset. MERGE train1/
  validation0 유지. 정책 주행·학습 성공으로 세지 않았다.
- 23:43 관련 Python 프로세스 확인에서는 사용자 웹 PID3750128만 있었다. 이 프로세스
  snapshot을 이후에도 live라는 보증으로 사용하지 않는다.

## 로컬 산출물

모두 Git 제외 로컬 `outputs/gpt_handoff_20261122/` 아래다. 공개 링크나 Notion 첨부 업로드가 아니다.

- `GPT_프로젝트_인계프롬프트_20261122.pdf`: 15쪽,232798bytes,
  SHA256 `b5cc646925f34d01aa956c5f58fcf70e7ec4fdd324aa34bd2e2e4028f7e1129e`.
- 같은 이름 `.txt`: 그대로 복사할 전체 프롬프트.
- `evidence_snapshot.json`, `supplement_snapshot.json`, `notion_snapshot.json`:
  본문과 후속 근거·SHA·저장 보고서/소스 확인 범위.
- `build_handoff.py`, `verify_handoff.py`, `handoff_content.json`, `qa_report.json`:
  생성·검증 재현. `revisions/`에23:43기준14쪽 초안 PDF/TXT 보존.
- `notion_readback.json`: 수정 페이지 재조회 확인.

## 검증

```bash
/tmp/brils-pdf-env/bin/python outputs/gpt_handoff_20261122/build_handoff.py
/tmp/brils-pdf-env/bin/python outputs/gpt_handoff_20261122/verify_handoff.py
git diff --check
```

15쪽 확인, 작성 본문의 PDF text 추출 전부 일치, 페이지 영역 밖 text0, replacement 문자0,
Notion 링크5개. saved media의 목표/충돌/tick/거절/제동/정지 집계와 manifest 분모 검산 PASS.
전체 초안 montage와 상세 페이지, 최종 표지/15쪽을 시각 검토했다.
프로젝트 pytest·Waymax reset/step·학습·평가·서버 시작은 문서 범위 밖으로 미실행.
프로젝트 source/config 수정·기존 프로세스 조작·commit/push0. 다른 작업의 변경을 보존했다.

Notion 삽입 최초 요청은 content 인자 누락으로 validation_error를 받아 저장되지 않았고,
정확한 인자로 수정해 성공했다. 이후 자동 생성된 파일명 HTTP 링크를 코드 표기로 정정했다.
최종 저장 페이지를 다시 읽어15쪽·23:52 후속 상태·최종PDF SHA·이전 기록 보존·중복 없음 확인.

## Notion 반영과 다음

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4):
  최신 공동 학습 실행기와 사용자 smoke 대기, PDF15쪽 위치 요약.
- [02 구조·구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802):
  당시 runner 부재 기록과 새 구현/검증 시점의 차이,23:52 후속 확인.
- [04 다음·출처](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32):
  인계 PDF/TXT의 범위·검증·로컬 경로·최종 SHA·다음 단계.

최신 사용자 실행 가이드는 `docs/architecture/five-behavior-training.md`다.
다음은 사용자가 smoke를 실행한 결과의 실제5행동 수집/update/checkpoint roundtrip을 확인한 뒤
필요 수정과 본 학습/행동별 평가로 이어가는 것이다. 증강 후순위, PPO 팀원 담당,
MERGE validation0, 독립 test/5행동 Rule 동조건 비교 미완료를 유지한다.
PDF 이후 결과가 나오면 새 source/report 기준으로 갱신한다.
