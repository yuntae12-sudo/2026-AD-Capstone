# 12월 3일 SAC 결과 / 12월 4일 PPO 통합 준비

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. Conda 실행 경로는 `conda activate its-merge` 후의 `${CONDA_PREFIX}/bin/python`으로 표기한다.

2026-12-01 Asia/Seoul. 사용자 목표 확정. 진행 중이며 성능 합격이나 전체 해결을 의미하지 않는다.

## 고정 기준

- 브랜치 `feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋. 기존 변경 유지, commit/push 없음.
- 완료된 실행 `outputs/sac_five_behavior_mapped1000_20261130_resumed`.
- 체크포인트 `checkpoints/episode-000057-update-0001000`, learner SHA `85e685c840ab3e1c1dfd91e96a4c2e150ea16ace50d2871e1106366fc854d8b4`.
- 설정 `configs/experiments/sac_five_behavior_mapped1000_20261130.json`, manifest `outputs/sac_mapped_rear_20261130/registered/manifest.json`.
- seed0, 기존 별도 지도 뒤차 환경·7후보·검사·PD·보상 유지. Rule reference는 같은 실행기의 SAC 잔차0이며 과거 Frenet teacher와 다르다.
- 팀 PPO 코드는 아직 전달받지 못했다는 사용자 답변. 실제 PPO 통합 미실행.
- 새 학습·서버는 사용자 직접 실행. 이번은 고정 모델 진단·현재 관측 기하 분석이며 optimizer/replay 추가0.

## 실행과 근거 (로컬)

`outputs/sac_deadline_rootcause_20261201/`에서 baseline-validation-rule / baseline-validation-sac는 개발validation STOP42bc frame62 + FOLLOW3146 frame2, baseline-train-rule / baseline-train-sac는 train AVOIDc6a3 frame2를 각 최대200tick 실행한다. 각 report.json의 COMPLETE 및 실제 분모로만 완료를 판단한다. train과 validation을 합쳐 일반화 성능으로 보고하지 않는다.

명령 공통 입구:

```bash
"${CONDA_PREFIX}/bin/python" -u scripts/validate_sac_transfer_drive.py \
  --configuration configs/experiments/sac_five_behavior_mapped1000_20261130.json \
  --manifest outputs/sac_mapped_rear_20261130/registered/manifest.json \
  --checkpoint outputs/sac_five_behavior_mapped1000_20261130_resumed/checkpoints/episode-000057-update-0001000 \
  --split validation --conditions 42bc78b332ed4a53:62:STOP 3146fdf68712e359:2:FOLLOW \
  --ticks 200 --policy-kind rule-reference --context-trace \
  --output outputs/sac_deadline_rootcause_20261201/baseline-validation-rule
```

SAC 대조는 `--policy-kind sac`와 새 output을 사용. train 대조는 `--split train --conditions c6a3b61571635ed5:2:AVOID`로 실행. 기존 output에 덮어쓰지 않는다.

## 확인된 원인과 아직 미확인인 범위

### 신호 STOP42bc

동일조건 Rule reference도136tick 기록 끝까지 거절0으로 목표 앞에서 대기한다. 현재 관측 기하 감사 `audit_geometry.py`, `geometry-audit.json`:

- 처음 선행차49는4.174m/s로 이동하며 목표 지점은 비어 있다.
- Rule tick135에서 선행차와 차체 간격3.143m, 종방향 앞뒤 범퍼 간격3.141m.
- 이 시점의 원래 신호 STOP 목표는 선행차49의 몸체와 겹친다. 중심선 목표 허용 범위 ±1m의21개 표본 모두 차체 중첩.
- 이것은 현재 시점 중심선 기하 근거다. 모든 횡방향 경로의 불가능 증명이나 미래 영구 정지 증명은 아니다.
- 따라서 목표 미도달은 보존하되 선행차 대기와 잘못된 조기제동을 구분한다. 완료 허용 범위/안전검사를 완화하거나 목표를 활성 명령 도중 옮기지 않는다.

### FOLLOW3146

초기 target493의 중심은1.289m 앞이지만 범퍼 순서는−3.790m, 실제 차체 충돌은 없고 차체 간 거리는0.920m다. 명령 시작부터 기존 추월금지 조건에 실패한다. 더 앞의492는 범퍼 순서38.786m로 유효하다. `_lead()`가 중심의 앞뒤만 확인해 시작부터 불가능한 FOLLOW를 생성하는 것이 확인됐다. 위험 객체를 삭제하지 않고 새 FOLLOW 대상 생성에서 기존 물리 순서 조건을 맞추는 비교 수정을 준비한다.

회귀 재현 `tests/five_behavior/test_follow_binding_order.py`: 수정 전2FAIL/2PASS, 로그 `follow-regression-before.log`. 아직 수정 후 주행 검증을 완료한 것은 아니다.

### train AVOIDc6a3

기존 학습 실패는120tick TASK_LOST / MANEUVER_TIMEOUT. 최초tick0 확률 경로가 curvature_rate0.5065906 >0.5로 거절되었고 횡방향 후보는 jerk 등에서 실패했다. 새 고정 모델 평균 경로와 Rule reference는 현재 비교에서 모두tick40 AVOID 완료. 기록 전체 종료 결과는 각 report.json 확인 후 확정한다. 평균 통과를 확률 경로 통과나 기존 학습 실패 해결로 표시하지 않는다.

`audit_avoid_action.py`는 저장된 첫 raw action을 같은 reset에서 재생하고 잔차1/.5/.25/0에 대한 검사 결과를 비교한다. 반사실 진단일 뿐 실제 설정/가중치/학습 분포 변경은 아니다. `avoid-action-audit.json`이 완료될 때 근거로 사용한다.

## 웹 / 노션

완료 실행의 `visualization/five-behavior/readiness.json`에 현재 고정 비교와 목표를 연결. 기존 사용자 웹 서버 유지. 실제 Chromium에서 목표 제목/진단 패널 표시 확인, JS오류0 (`web-goal-qa.json`, `web-goal.png`). GIF는 비교 완료 후 추가한다.

기존 Notion01/04에 목표와 실행 착수를 기록하고 다시 읽어 확인했다. 상세 결과03 및 첫 화면은 실제 비교 완료 수치에 맞춰 후속 동기화한다. 다른 채팅의 발표자료 기록은 보존한다.

## 일정 / 다음 작업

1. 12/1: 위3개 문제 같은 조건 비교 종료, 기하/저장행동 반사실 원인 분리. FOLLOW 대상 선정 최소 수정 검증.
2. 확인된 수정만 고정 모델 평균/확률 주행과 KEEP/FOLLOW·STOP·MERGE/AVOID 회귀에 적용. 명령 대상 변경은 새 manifest로 분리하고 기존 실패/manifest를 보존.
3. 사용자 직접 실행할 제한 학습/평가를 준비. 기존 replay와 다른 명령 의미를 몰래 섞지 않는다. 계약 변경 필요 시 설명·동의 후 진행.
4. 12/3까지 실제 확인된 최선 모델/설정·Rule 비교 GIF·미해결 보고서 확보 목표. 12/4 실제 팀 PPO 연결 준비. 전체 실패 해결·SAC 우월성을 약속하지 않는다.

## 15:10 KST 후속 결과 — 수정/회귀/확률 비교 완료

사용자는 AVOID 별도 비교를 허용하고 결과를 보고 채택하기로 했다. 이는 기본 채택이나
학습 실행 승인이 아니다. 비교 코드/계약/별도 비활성 설정을 구현했다. 모든 실제 실행은
가중치 고정이며 `summary.json` 및 각 보고서의 before/after 상태 해시가 동일하다.

| 비교 | 수정 전 | 수정 후 | 범위/남은 문제 |
| --- | --- | --- | --- |
| FOLLOW3146 SAC |195tick, 초기위반5, 거절42, 비상9, BRAKE29, 정지45|195tick, 초기위반0, 거절8, 비상1, BRAKE0, 정지21|STOP 정지/해제/재출발 확인. tick158 미래 정지경계1.18mm초과 남음|
| FOLLOW3146 Rule |초기위반5, 거절42, 비상9, BRAKE27|초기위반0, 거절35, 비상5, BRAKE23|후속 STOP 제동 남음|
| train AVOIDc6a3 확률, seed0 |120tick TASK_LOST, 거절109, 비상7/BRAKE100, 정지102|170tick ROUTE_GOAL, 거절3(REUSED), 비상/BRAKE0, 정지2|AVOID/STOP완료. 투영개입7회. 다른seed 일반화 미검증|
| FOLLOW3352 SAC |67tick 후방충돌, 초기위반5, 비상33|112tick 후방충돌, 초기위반0, 비상23|두 경우 모두 로그 차량1904와 충돌. 별도 반응형 뒤차는1895. 전체 교통 모델로 확장한 것 아님|

최초 Rule/SAC 기준 비교6회는3원본/1002tick(개발validation2원본+train1원본)이다.
FOLLOW 보완 후 다른4행동 회귀는4원본/511tick:
KEEP2424 48tick ROUTE_GOAL/REUSED1, MERGEa7ca 80tick RECORD_END/합류완료/거절0,
AVOID738b 196tick RECORD_END/회피·정지·재출발/REUSED1,
STOP82b9 187tick ROUTE_GOAL/정지·재출발/REUSED2. 모두 충돌/비상0, 앞선 동일 조건
최종1000 결과와 일치한다. 이를 전체43조건 또는 독립test 성능으로 확대하지 않는다.

### AVOID 실행 비용 / 원인 분리

- 저장된 최초 실패 행동 재생 제출 XY 오차0. 기존은 곡률 변화율0.5065906>0.5.
  같은 상태에서 잔차0.5/0.25/0은 통과. 새 투영은 같은 저장 행동을0.96484375배로 조정해 통과.
- 최종1000의 같은 초기 상태에서 seed0 확률32개를 양쪽에 동일하게 공급: 기존23/32,
  투영32/32 통과. 투영개입9/32. 독립 상태1개이며 주행 성공률이 아니다.
- 같은 상태·같은 행동·순서 교대 측정 중앙시간 기존0.36067초/투영0.37812초(약4.8% 증가).
  전체주행84.3→138.9초는 길이가120→170tick으로 달라 직접 속도비교로 쓰지 않는다.
- `avoid-samples-audit-v2.json`에서 메모리 상태 전후 SHA 동일·원본 checkpoint 파일 SHA
  불변 검증. 첫 감사의 `model_bytes_unchanged=false`는 원본msgpack 파일과 재직렬화한
  상태의 바이트 표현을 잘못 비교한 진단 오류였다. 원본v1 결과를 보존하고 전후 동일
  표현/원본 파일을 각각 비교하도록 고쳐33행동을 다시 실행했다. 모델 수정으로 해석하지 않는다.

### 검증 / 웹 반영

관련 최종 pytest28 PASS(7.28초). 초기 존재하지 않는 test 파일명으로 collection 실패한
로그와 수정 실행 로그를 모두 보존. `git diff --check` 통과. 기존 실행서버 유지.
기준 Rule/SAC GIF3개와 대상 수정 후 FOLLOW GIF1개, 별도 AVOID 확률 보완 전/후 GIF를
생성했다. 주 비교 패널은 Rule/SAC만, 확률 보완 전후는 진단 패널로 구분한다.
기준3개 GIF 전체501frame 디코드 및 실제 Chromium 로드·JS오류0. 추가영상/최종화면은
후속 검증 로그로 확인한다. 원본505 실패/기존13평가/발표 영상은 덮어쓰지 않았다.

### 남은 작업 / 수동 학습까지의 조건

1. FOLLOW3352의 반응형 대상1895와 실제 후방 충돌1904 불일치, 첫 충돌예측tick19를
   추적한다. 반응형 차량 수/선택 가정을 임의로 확대하지 않는다.
2. 새 AVOID 설정에서 validation/추가seed 확률 주행을 확인하고 Rule 대조를 확보한다.
   한train장면의 성공만으로 기본 채택하지 않는다.
3. 검증된 최종1000 Actor만 새 실행으로 옮기고 critics/optimizer/replay를 새로 시작하는
   명시적 초기화 경로와 제한 학습/평가 명령을 준비한다. 현재 초기화 코드는 과거10000
   source 형식만 직접 지원하므로 최종joint1000 이전을 몰래 같은resume로 취급하면 안 된다.
4. 소스/환경/실행 변환이 바뀌어 과거run의 strict resume/evaluate 명령을 그대로 쓰면
   버전 불일치가 발생한다. 이번처럼 `validate_sac_transfer_drive.py --checkpoint ...`의
   명시적 고정 추론 또는 향후 준비할 정식 전달/평가 경로를 사용한다.
5. 준비가 끝나면 비교 결과와 함께 설정 채택 범위를 사용자에게 확인하고 실행 명령을
   전달한다. 현재 두 새 진단 설정 모두 `training_permitted=false`, 새 학습은 미실행.

## 후속 확대검증과 다음 학습 입구 준비

- `projected-validation-{rule,sac,stochastic}` 완료: 개발validation AVOID67a4/738b/e311,
  각176/196/176tick, 각arm548tick. 3arm 모두 AVOID3/3 완료·충돌0. 회피 완료 뒤 STOP
  구간의 제동은 남았다고 당시 분류했다. **16:55 후속 정정: SAC67a4 비상7회는 모두
  회피 후 KEEP 구간이다.** Rule은67a4 비상5/BRAKE3, SAC 평균과확률은 비상7이며
  원래 평균13평가의 같은3장면과 동일하다. 다른seed 일반화는 미검증.
- `five_behavior_initialization.py`에 native joint checkpoint 형식을 명시적으로 지원.
  manifest/learner SHA·5행동 관측/행동 의미·BC0·update counter·factoryrecipe 검증 후
  Actor만 이전한다. 실제48 Actor leaf 동일, 나머지525 학습 상태 leaf는 fresh와 동일,
  update/BC/Actor step0, 원본 파일 불변. 초기 감사의 함수객체 identity 비교 실패는
  학습 상태 직렬화 leaf 비교로 바로잡고 원본 로그를 보존했다.
- 후보 설정 `configs/experiments/sac_five_behavior_candidate1000_20261201.json`은 비활성.
  입력 check 완료. `native-transfer-audit.json`, `manual-training-plan.json`에 근거와
  명령 초안. 새 학습은 미실행. 관련 초기화/runner pytest29PASS(기존NumPy경고1).
- 최신1000 모델과 보완 설정으로 PPO 대역 연결5행동×6tick=30tick 통과. 실제 팀 PPO
  미전달. `ppo-handoff-check/report.json`, `docs/architecture/ppo-sac-integration-quickstart.md`.
- FOLLOW3352에서 반응형1895와 로그1904는tick69부터 서로 접촉한 기록이39tick 있으며,
  1904가 이후 자차와 충돌한다. 단일 반응형차+나머지로그 환경의 비물리적 상호작용 범위다.
  최초자차경로거절tick19의 생성/예측 문제와 분리해서 추적해야 한다. 교통가정 변경 없음.
- 사용자에게 FOLLOW 수정+AVOID 투영을 **다음1000회 제한학습에만 채택할지** 확인 요청.
  기존 비교 허용을 학습 채택으로 해석하지 않는다. 답변 전 설정 비활성 유지.

## 15:35 KST 후속 — FOLLOW3352 최초 거절 원인 재현

코드 기준은 `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 기존 미커밋 변경이다. 이번 단계는
저장 행동의 진단 재생이며 정책·교통·안전 한계·학습 설정을 변경하지 않았다.

- `audit_follow_first_rejection.py`로 ordered FOLLOW3352 validation의 저장 행동을
  19tick 재생했다. 제출 XY와 tick19 자차 위치의 최대 오차 모두 0. seed0,
  `ordered-follow-manifest/manifest.json`, `ordered-second-follow-sac` trace 사용.
- tick19 중앙 후보는 미래1.245283초에 **옆 차량1901**과 예측 마진 접촉으로 거절.
  물리 차체 간격0.299635m로 기존0.3m 마진에 걸린다. 7후보 중6개는 같은 차량과
  예측 충돌, 우측 -0.6m 후보는 도로 검사 실패. 이후1904 후방 충돌과 다른 사건이다.
- 기록된 미래를 진단에만 대조하면 이 시점1901 위치 예측 오차0.543056m,
  해당 제안 차체와 실제 기록 차량 간격0.620122m로 마진 접촉이 없다. 각 후보의 첫
  예측 충돌 시점6개 모두 기록 차량과는 마진 미접촉. 이는 해당 샘플의 예측 오차이며
  후보 전체 구간의 안전 증명이나 향후 끼어들기 가능성 배제가 아니다.
- **동일한 SAC 주행 중 상태에서** 잔차0인 Rule reference는 -0.6m 후보가 통과했다.
  전체 Rule rollout 결과로 오해하지 않는다. 같은 후보의 SAC/Rule 최대 경로 차이는
  0.035594m. SAC 첫 도로 실패 샘플에서 실제 차체는 안쪽이나0.1m 도로 마진이
  벗어났고, Rule 차체/마진은 안쪽이다. 최초 교차 면적이 작다는 이유로 오차 허용이나
  안전 마진을 변경하지 않았다.
- 같은 raw 잔차의0.25/0.5배는 통과,0.75/1배는 거절. 추가 종방향 jerk
  ±0.5/±1.0m/s³ × 기존7후보 총28개를 진단 검사했으며 +0.5/+1.0의 -0.6m
  후보는 통과했다. 이 경로들은 **미실행**. 제한 격자 실패를 불가능성 증명으로 쓰지 않는다.
- 결론: 최초 거절은 예측 오차와 안전한 기준 경로에 잔차를 더하면서 생긴 실행 가능성
  손실이 함께 관여한다. 현재 안전검사 안에서도 통과 경로가 있어 전부 교통 환경 탓으로
  돌릴 수 없다. FOLLOW에 잔차 축소를 채택하거나 예측 모델을 변경하지 않았다.

재현 명령(로컬 산출물):
`"${CONDA_PREFIX}/bin/python" outputs/sac_deadline_rootcause_20261201/audit_follow_first_rejection.py`.
근거는 `follow-first-rejection-audit-v3.json`과 실행 로그. v1/v2 원본도 보존.
`render_follow_rejection.py`는 원본 route reset만 하고 저장 결과를 그리며 물리 step0.
`follow-first-rejection.png`는 관측/예측/기록 미래를 구분하고 기록 미래 yaw도 반영했다.
원인 확인을 위한 미래 기록은 실제 생성기·검사기에 공급하지 않았다.

다음 단계는 FOLLOW의 실행 가능성 보존 방안을 별도 비교 범위로 제시하는 것과,
AVOID 확률 seed 추가 검증 결과 정리다. 기존 다음1000 후보는 계속
`training_permitted=false`; 비교 허용을 채택으로 해석하지 않는다.

### 15:38 KST — 추가 AVOID 확률 주행 / 기록 반영

최종1000 모델 고정 train c6a3 1원본에서 확률 seed0/1/2 모두170tick ROUTE_GOAL,
AVOID·STOP·재출발 완료, 충돌/비상/BRAKE0. 거절3/2/4회는 REUSED,
잔차 축소개입7/4/5회. 이번 추가 실행은 seed1/2 총340tick이며 두 메모리 상태 전후
해시 동일. 독립3장면이나3개 학습seed 성능으로 해석하지 않는다. 원래 설정과의 전체
주행 대조는 seed0만 실행했다. 신규 학습 없음.

`avoid-diagnostic-seed1.json`, `avoid-diagnostic-seed2.json`은 기존 진단 설정에서
seed만 변경(설명 note 제외). 두 설정의 조건/manifest/checkpoint/200tick 상한/확률
주행은 동일하다. 명령은 노션03의15:37 기록과 각 실행 로그에 기록했다.

웹 `readiness.json` 최신 요약과 증거 링크에 최초 거절 감사/그림을 추가했다. 기존 서버
Chromium 검사에서 Rule/SAC GIF7개+별도 확률 비교GIF 모두 로드, JS오류0. 새 원인
문구와2개 신규 artifact HTTP200/JSON·PNG 내용 확인. `web-goal-qa.json` 참조.
노션 첫화면/03/04를 갱신 후 다시 읽어15:37 표기·1901 원인·seed0/1/2·비활성 상태,
이전 기록 보존을 확인했다. 01/02에는 새 결정/실행 코드가 없어 추가하지 않았다.

후보 설정의 상속된 `pilot_admission.status`가 과거실험 승인 문구여서 현재 초안 상태와
일치하도록 `DRAFT_PENDING_COMPARISON_ADOPTION`으로 바로잡고 최신 한계를 추가했다.
학습 허용 flag는 여전히 false. 실제 학습·평가 명령 문자열의 bash 문법/인수 분리를
검사했으나 명령을 실행하지 않았다(`manual-command-syntax-check.json`).

수정된 비활성 후보 설정으로 입력check 재실행 통과: `next-training-input-check-v2/report.json`,
INPUTS_CHECKED_NOT_EXECUTED, policy tick/learner update0. `git diff --check` 통과.
`source-snapshot/follow-seeds-review/`에 새 메타데이터 설정 보존. 웹에 제공되는 수동계획이
로컬과 동일하고 설정SHA도 일치. 노션04의15:39 보충 문구도 재조회 확인했다.
새 학습/서버 시작·commit/push 없음. 진행 중인 이 단계 진단 프로세스는 모두 완료.

## 2026-12-01 STOP 경계 검사 불일치 보완 — 주행 검증 중

기준 HEAD/브랜치는 위와 동일, 미커밋 작업이다. `ordered-follow-sac`의 저장 행동을
158tick 재생하여 제출 XY·자차 위치 오차0으로 STOP 최초 경계 실패를 확인했다.
`stop-boundary-audit.json`: 같은 상태에서 원래 SAC 잔차1/0.5/0배의 제안 경로 최대
경계 초과는 각각0.001182622/0.000625419/0.000067602m인데, 세 경우 모두 PD 가상
차량 초과0이다. 잔차0인 Rule reference도 미세하게 넘으므로 잔차만의 문제가 아니다.

확인된 누락은 `src/planning/sac_pd_reference_v30.py`의 기존 STOP 재생성 루프가
PD footprint만 확인하고 제안 reference footprint는 확인하지 않은 것이다.
같은 기존 목표·허용대역·0.02초 검사시각·보간 heading으로 두 경계 초과량의 최대치를
기존 재생성 루프에 공급하도록 수정했다. 기존2회 한도/0.003m 생성 여유는 유지했다.
명령 목표·검사기·PD·안전마진·보상·7후보·Actor·교통 가정은 바꾸지 않았다.
트래픽 STOP에 이미 있던 범위에서만 적용하며 새로운 규약 완화가 아니다.

검증: 실제 실패의 작은 기하 fixture `tests/fixtures/stop_reference_boundary_3146.json`
추출(reset만 수행), 회귀test 수정 전1FAIL로 누락 확인→보완 후 통과. 제안 reference와
PD·정지 heading·프로파일 관련 총32PASS(`stop-refinement-regression-tests-v2.log`).
첫 확대검사에서 새 synthetic test의 끝점 기대값이 보간 overshoot1.15µm를 누락해
1FAIL/31PASS였다. 해당 테스트의 근삿값 허용만2µm로 바로잡았고 생산 검사1µm는
변경하지 않았다. 실패 로그 보존. `source-snapshot/stop-boundary-before/`에 이전 코드 보존.

가중치 고정 검증 진행: `stop-boundary-patched-audit`는 이전 prefix를 정확히 재현한
후 tick158에서만 보완을 켜는 진단, `stop-refined-follow-{sac,rule}`은 처음부터 보완
설정으로 실제 실행한다. 주행 효과는 완료 보고서 확인 전 미검증이며 이 단계 학습 없음.

### 16:05 KST — STOP 보정 주행·회귀 완료, 정지 말기 실패 원인 분리

`stop-boundary-patched-audit.json`: 과거158tick prefix를 재생할 때만 새 reference 검사
함수를0으로 두어 기존 상태를 정확히 복원한 뒤 tick158에서 보완을 켰다(진단 전용).
제출 XY/자차 상태 오차0. SAC 원래 잔차/0.5/0 세 경우 모두 중앙 후보가 전체검사 통과,
기준 경계 여유는 각각3.065/3.024/2.992mm. 최종 검사기 자체를 수정하지 않았다.

처음부터 수정본으로 실행한 동일조건 Rule/SAC 각195tick 비교:

| 고정모델/규칙 | 이전 대상수정만 적용 | 이번 STOP 경계 보정 적용 |
| --- | --- | --- |
| Rule reference | 거절35, 비상5, BRAKE23, 정지48tick | 거절4, 비상/BRAKE0, 정지28tick |
| SAC1000 평균 | 거절8, 비상1, BRAKE0, 정지21tick | 거절6, 비상1, BRAKE1, 정지28tick |

두 경우 모두 RECORD_END, STOP완료1/재출발1, 충돌0. SAC는 기존tick158 경계 실패가
사라졌으나 tick190 저속 vector jerk26.70>20으로 비상, tick191 곡률 거절 후 BRAKE가
남는다. 목표에 가까워졌다는 이유로 이 실패나 정지tick 증가를 개선으로 재분류하지 않는다.

추가5원본/647tick 회귀 `stop-refined-regression-sac`: KEEP2424@102 48tick목적지,
MERGEa7ca@10 80tick기록종료/합류완료, AVOID738b@2 196tick회피·STOP완료,
STOP82b9@2 187tick목적지·정지/재출발, 신호STOP42bc@62 136tick선행차대기.
충돌/비상0, NEW/REUSED/HOLD/제동과 완료 수가 앞선 해당 조건 결과와 같다. 이는
새로운 독립5장면 확보나 전체43조건 검증이 아니다. 초기 실행의 KEEP frame10 오타는
조건검증에서 종료(exit2/주행0)됐고 정확한 기존frame102로 다시 실행했다. 원래 로그 보존.

#### 정지 말기 실패 추가 진단 — 잔차만의 문제는 아님

`stop-next-state-audit.json`: tick185~187 nominal LP의 예측 다음 속도/가속도와 실제
값 차이가 약1e-7 수준이다. tick188에서 1단계 longitudinal profile은 존재하지만,
다음 anchor까지 요구하는 coupled profile은 없다. 이후 기존 경로 재사용으로 이동한
tick189는 해당 1단계 LP도 불가능하다. submitted 경로의 PD값과 실제 사용한 REUSED
경로의 제어를 혼동하지 않는다. 현재 모델의 불가능성이지 모든 물리 경로 부재 증명은 아니다.

`stop-viability-audit-v2.json`: tick185의 저장 상태에서 잔차 없이 직선 PD 모델만
반복해도 기존2단계 solve가3번째 이후에 막힌다. 따라서 이 마지막 실패를 작은 SAC
잔차나 float오차만으로 설명할 수 없다. 후보 PD상태에 jerk 기반 비역행 필요조건을
보수적으로 추가한 진단도3번째 이후 실패했고, 끝구간을 완전 정지로 고정한 대안은
첫 solve부터 불가능했다. 두 대안은 **출력 폴더의 진단 코드만**, 실제 planner/학습
설정에 미채택. 반복 재계획 시 실행 가능한 상태를 유지하는 조건을 추가 분석해야 한다.

`stop-refined-follow-gifs/FOLLOW.gif`의 동일 runtime Rule/SAC8번째 비교영상을 웹에
추가하고 기존7개 및 별도 확률 비교를 보존했다. 보고서/요약/잔차0 반사실/미해결 근거도
연결했다. 후속1000은 여전히 비활성; `next-training-input-check-v3` 입력확인만 완료,
policy tick/learner update0. 새 학습·서버 시작·commit/push 없음.

16:10 이후 저장 확인: 기존 서버 Chromium에서 Rule/SAC8GIF와 별도확률GIF 로드,
JS오류0·최신647tick/미해결 요약 확인. HTTP로 읽은 summary/manual plan이 로컬과
동일, 후보 설정 SHA일치·학습허용false 확인. 단위32PASS와 `git diff --check` 통과.
`source-snapshot/stop-boundary-after/`, `stop-boundary-provenance.json`에 미커밋 변경 보존.
노션 첫화면/02/03/04를 갱신하고 재조회하여16:10 표기·저속 실패 잔존·이전 기록을
확인했다(`stop-notion-verification.json`). 01은 새로운 사용자 결정이 없어 수정하지 않았다.
이 단계 진단·주행·렌더링은 모두 완료. 다음 재개는 위 tick185~190의 반복 재계획
실행 가능성과 미채택 FOLLOW 잔차 보완이며, 전체 목표는 미완료다.

### 2026-12-01 16:45 KST — STOP 감속 목표 원인 분리와 고정 모델 비교

코드 기준은 같은 `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋이다. 새 학습·서버 실행·commit/push 없음.
아래 경로는 별도 표기가 없으면 로컬 `outputs/sac_deadline_rootcause_20261201/` 아래다.

**실패 재현:** `audit_stop_fallback.py`로 수정 후 SAC의 저장 raw 행동192tick을 재생해
제출 XY 오차0을 확인했다. 187tick 경로는188/189에 정상 재사용되며, 190에도 내용 검사는
통과한다. 그러나 생성 후3tick이라 기존 재사용 한도2tick을 넘는다. 새 경로는 jerk26.70,
제동 경로는47.08로 기존20 한계를 넘어 비상제동한다. 만료나 검사 한계를 완화하지 않았다.
`stop-fallback-audit.json`에 각각의 실제 실행 시도와 만료를 무시한 진단 검사를 구분했다.

**효과 없는 대안도 보존:** `stop-bounds-audit.json`에서 같은5점 보간의 Bernstein 구간을
4→8→16개로 나눠도 반복3회 후 재계획 불가능은 같았다. 과거3점 모델은 직선25회가
가능했지만 실제 보간을 변경하거나 채택하지 않았다. 다음 PD 상태의 `v+0.1a>=0` 제약도
반복3회 후 실패해 미채택(`stop-hold-tick-audit-v2.json`). v1의 설명문이 이전 secant
대안 설명을 담은 것을 확인해 CLI의 arm/output/steps를 명시하고 v2를 재실행했다.
이전 결과 파일을 덮어쓰지 않았다.

**확인된 생성 목표 문제:** `StopFeasibilityReference`의 rest 옵션은 희망속도가0이면
기존 PD 역산의 첫 경로 속도까지0으로 덮어쓴다. 저장185 상태에서 이 목표는 PD 감속을
−0.78→−1.74→−2.57→−2.92m/s²로 키워 다음 생성기의 실행 가능 범위를 잃었다.
동일한 운동/거리 제약·5점 보간에서 기존 PD 역산 목표를 유지하면 직선100회 연속
재계획이 가능하고 마지막 속도0.0002359m/s다. 이는100Waymax tick/100장면이 아니라
한 저장 상태의1D 반복 계산이다(`stop-rest-objective-100-audit.json`).

**구현한 비교 옵션:** `sac_command_reference.py`에 `traffic_progress_pd_v3`를 추가했다.
기존 `traffic_progress_rest_v2`의 traffic-only 범위와 전후방 진행 경계를 유지하면서
rest 덮어쓰기만 제외한다. 기본 옵션/기존 설정은 보존한다. 새 selector는
`configs/experiments/sac_fan_stop_pd_objective_20261201.json`, 고정 진단 설정은
`configs/experiments/sac_five_behavior_stop_pd_diagnostic_20261201.json`이며 학습 비활성이다.
목표·완료 조건·보상·검사 한계·PD 이득·7후보·Actor는 불변이다. 기존 구현의 선택적
생성 목표 비교이며, 새 안전 규약 채택이나 전체 학습 설정 채택이 아니다.

`test_stop_replan_objective.py`는 실제185 상태 fixture로 강제0의 반복 실패와 기존
PD 목표의30회 반복/정지속도 진입을 대조한다. map/signal STOP 범위 보존 및 기존
next-anchor/STOP tests 포함26PASS(`stop-pd-objective-tests-v2.log`). 앞선22PASS와
겹치는 검사이므로 합산하지 않는다. `git diff --check` 통과.

**동일조건 실제 비교:** 최종joint1000 고정 learnerSHA
`85e685c840ab3e1c1dfd91e96a4c2e150ea16ace50d2871e1106366fc854d8b4`, seed0,
validation3146@2 FOLLOW, 새 ordered manifest, 위 비교 설정. Rule은 같은 실행기의
잔차0이며 Frenet teacher가 아니다. 각195tick RECORD_END, 모델 상태 해시 불변·update0.

| 정책 | 경계 보정까지만 적용 | 기존 PD 감속 목표 유지 |
| --- | --- | --- |
| Rule | 거절4·비상/BRAKE0·정지28tick | 거절0·비상/BRAKE0·정지13tick |
| SAC1000 평균 | 거절6·비상1·BRAKE1·정지28tick | 거절1·REUSED1·비상/BRAKE0·정지13tick |

둘 다 충돌0·첫 STOP 완료1/재출발1을 유지한다. 단 첫 저속 진입/HOLD는 각각1tick 늦고,
두 번째 STOP은 이전tick189에 저속 조건을 만족한 것과 달리 기록 끝 속도
Rule0.29462055/SAC0.29400090m/s로 기준0.2를 넘는다. 목표 오차는 각각
0.32386583/0.32466197m다. **비상제동을 줄였지만 후속 정지는 지연됐으며 전체STOP 해결이 아니다.**
원본 `stop-refined-follow-*`와 새 `stop-pd-objective-{rule,sac}` 보고서 모두 보존한다.

실행은 기존 `validate_sac_transfer_drive.py` 고정모델 명령에서 configuration을 위 파일,
`--split validation --modes FOLLOW --conditions 3146fdf68712e359:2:FOLLOW --ticks 200
--context-trace`로 지정했다. Rule에만 `--policy-kind rule-reference`를 추가했다.
모델/manifest/설정/source SHA와 실행계획은 각 `report.json`, `plan.json`에 남긴다.
렌더 명령은 `render_sac_short_drive.py --before .../stop-pd-objective-rule --after
.../stop-pd-objective-sac --modes FOLLOW --output .../stop-pd-objective-gifs`이다.
195frame/1020×460의9번째 Rule/SAC GIF를 웹에 추가하고 이전8개는 보존한다.
별도 GIF frame190 확인은 처음 base Python에 Pillow가 없어 실패했고 its-merge로 재실행해
정상 확인했다. 새 학습 전후 영상으로 표시하지 않는다.

현재 다른6개 validation 조건과 train AVOID 확률seed0 회귀를 수행 중이다. 결과는 아래에
추가한다. FOLLOW 추가 실행변환 비교와 다음1000 학습 채택 질문은 답변 대기이며
`training_permitted=false`를 유지한다. 이 STOP 옵션도 기본/학습 채택하지 않았다.

#### 16:55 KST — 회귀 완료와 실패 행동 분류 정정

`stop-pd-objective-regression` 완료: 기존6개 validation 조건/823tick, 모델hash불변·
학습0·충돌0. KEEP2424@102 48tick 목적지, MERGEa7ca@10 80tick 합류완료,
STOP82b9@2 187tick 목적지/정지/재출발, 신호STOP42bc@62 136tick 앞차대기는
직전 결과를 유지했다. AVOID738b@2 196tick은 회피/STOP/재출발 유지지만 거절1→2,
정지10→11tick으로 소폭 악화했다. 모두 해당 장면의 과거 비교이며 독립 새 장면이 아니다.

AVOID67a4@22 176tick은 거절17·비상7·REUSED10·HOLD5·정지23tick으로 이전
`projected-validation-sac`와 같고 회피/STOP완료1씩이다. **비상7회는 모두 KEEP**
(125/130/136/148/149/153/154tick)이다. 최초125tick은 회피 완료 후 KEEP의
`PD_REFERENCE_INFEASIBLE`과 곡률변화율6.1561>0.5 거절이다. 회피 뒤 STOP이 있어
이를 STOP 실패로 묶었던 설명을 정정한다. 나머지 실행 내용/실패 기록은 보존한다.
두 실행의 source/config 버전은 다르므로 수치가 같음을 인용하되 이것만으로 단일변경
인과효과를 주장하지 않는다. `avoid67-post-command-failure.json`에 근거를 저장했다.
숫자 추출 첫 시도는 base Python의 NumPy 부재로 실패, its-merge 재실행 완료.

별도 `stop-pd-objective-avoid-stochastic`은 train c6a3@2·sampling seed0·170tick
ROUTE_GOAL, NEW167/REUSED3·거절3·비상/충돌0, 회피/STOP완료·재출발을 유지했다.
추가학습/새원본/다른학습seed 검증이 아니다. 집계는 `stop-pd-objective-regression-summary.json`,
모든 조건과source/config/모델 식별자는 각 보고서 및 `summary.json`을 따른다.

현재 단계의 주행·테스트·렌더링은 완료. 웹 증거 링크 표시 한도를8→10으로 늘려 기존8링크와
새 회귀/실패분류 링크를 함께 표시한다. 기존9GIF·별도확률GIF/과거 실패도 보존한다.
`manual-training-plan.json`에는 새 STOP 비교가 아직 학습 후보에 선택되지 않았음을 명시했다.
새 옵션을 적용한 `stop-pd-objective-provenance.json`/source snapshot은 보존하며 기본/학습
채택은 하지 않았다. 다음은 FOLLOW 비교 허용 답변 확인, 정지 지연과 후속KEEP 실패의
원인 점검 및 제한학습 선택 범위를 확정하는 것이다. 실제팀PPO 미전달·전체43/독립test 미실행.

최종 저장 확인: 기존 서버의9개 Rule/SAC GIF와 별도확률GIF를 Chromium에서 다시 로드,
JS오류0·823tick/KEEP분류/정지지연 표시 확인. HTTP summary/manual plan과 로컬JSON 일치.
노션 첫화면/02/03/04 갱신 후4페이지를 다시 읽어 핵심 수치·정지지연·채택대기 및 기존
16:10 기록 보존을 확인했다(`stop-pd-notion-verification.json`). 01은 새 설계 결정이 없어
수정하지 않았다. 관련 단위26PASS, 최종 `git diff --check` 통과. 이번에 시작한 모든
진단/회귀/렌더링은 종료됐으며 사용자 학습·서버 프로세스는 시작하거나 중단하지 않았다.

### 2026-12-01 17:13 KST — 회피 후 KEEP 첫 실패는 뒤차 예측과 지도 상한의 충돌

직전 goal turn은 STOP 비교 구현/회귀와 실패분류 정정으로 진전이 있었다. 이번 단계도
같은 branch/HEAD + 미커밋 기준이며 학습/서버/commit/push는 수행하지 않았다.
현재 노션 첫화면·03·04와 실제 기록/설정을 대조한 뒤 saved-action 진단을 진행했다.

`audit_keep67_progress.py`: validation67a4@22 AVOID로 시작한 저장 행동을125tick
정확히 재생(제출XY/자차 위치 오차0). tick125는 이미 KEEP이다. tick124의 전진 상한
1.986m에 대해 하한은0이었지만 tick125에 rear64 예측으로3초 하한10.677748m가
생긴다. 지도 상한은1.936466m로 양립할 수 없다. 이로 인해 생성기가
`PD_REFERENCE_INFEASIBLE`을 반환하고, 대신 제출된 raw SAC 경로의 곡률변화율6.1561이
기존0.5 한계를 넘어 최종 거절된다. 화면의 운동 한계 거절보다 상류에 원인이 있다.

**같은 차량이 앞차에서 뒤차로 바뀐 것은 아니다.** 64는 현재 route station 기준
38.350m 뒤에 있다. tick124의 World-X 속도−0.097656m/s에서 tick125에는−0.380859m/s가
관측돼, 이를3초 고정하면 자차 쪽으로 약1.14m 이동을 예측한다. 미래 차폭 겹침 판정에
새로 들어오면서 하한이 활성화됐다. 앞뒤 차량 개수만 비교해 분류 전환이라고 해석하지 않는다.

제약을 무조건 제거하는 방안은 **미적용**이다. 동일 상태에서 하한만0으로 둔 진단은
경로를 만들 수 있었지만7후보 중5개가 실제 전체검사의 예측 충돌,2개가 곡률변화율로
거절됐다. 중앙 후보의 첫 충돌 예측은+2.351054초다. 이 반사실 후보는 실행하지 않았고
원래 predictor/검사기/마진/보상/7후보를 변경하지 않았다. 잔차0 대조도 이 상태에서
통과 후보를 얻지 못했다. 모든 물리적 회피 경로가 없다는 증명은 아니다.

**미래 기록은 진단에만 사용:** +3초64의 CV 예측 위치와 실제 저장 위치의 World-X
오차는1.2890625m다. 실제 x는 거의 유지되지만 단일 관측의 횡이동을 오래 연장했다.
과거5관측(0.4초) 위치회귀의3초 X오차0.316406m, 과거11관측(1초)은0.087624m였다.
11관측 속도는 `(0.019620,14.367032)`m/s이며 총XY 예측오차는0.933101m로 여전히 남는다.
이는 한 시점의 오프라인 비교이며 주행 개선/안전성이나 다른 장면 일반성을 입증하지 않는다.
과거 데이터만으로 속도를 계산하고, 미래 좌표는 오차 계산에만 썼다. 다른 자차 경로에서
반응형 차량이 같은 미래를 보일 것이라고 가정하지 않는다.

처음 11관측 추출은 근거리만 저장된 `objects`에64가 없는 시점에서 KeyError로 실패했다.
전체 검사 대상의 관측을 저장한 `checker_predictions.actors`에서125tick 이하만 읽도록
고쳐 재실행했다. 미래 배열을 과거 데이터처럼 채워 넣지 않았다.

실행 명령: its-merge Python으로 `outputs/sac_deadline_rootcause_20261201/audit_keep67_progress.py`,
`render_keep67_prediction.py`. 기록은 같은 폴더의 `keep67-progress-audit.json`,
`keep67-forecast-vs-log.json`, `keep67-history-estimate.json`, `keep67-progress-summary.json`.
`keep67-prediction.png`를 생성/시각 확인했고 예측·실제 미래·미실행 후보를 명시했다.
원본 trace는 `stop-pd-objective-regression`이며 고정joint1000/seed0, 새 학습update0이다.

과거1초 관측 속도로 예측하는 **별도 비교 허용**을 AGENTS.md §8에 따라 요청했다.
예측 가정 변경이므로 답변 전 runtime predictor 구현/실제 주행 비교/기본채택은 하지 않는다.
FOLLOW 실행변환 및 다음1000 학습 채택도 별도 답변 대기이며 기존 설정 비활성 유지.
독립적으로 진행 가능한 다음 분석은 STOP의 정지 지연이며, 전체 목표는 미완료다.

웹은 새 원인 요약·그림을 연결하고 기존9GIF/실패기록을 유지했다. 증거링크 표시 한도를
10→12로 늘려 새 그림과 기존 링크를 함께 유지한다. 예측 비교는 미실행으로 표시한다.

저장 재확인: 노션 첫화면/03/04의17:13 결과·허용대기·기존16:47/16:55 기록을 다시 읽어
확인했다(`keep67-notion-verification.json`). 02/01은 runtime 구현/사용자 채택 변경이 없어
수정하지 않았다. 기존 서버 Chromium에서9GIF·새 그림/기존 증거 링크·JS오류0 확인,
summary JSON과 PNG의HTTP 응답이 로컬 바이트와 동일하다. `git diff --check` 통과.
이번 saved-action 진단과 그림 생성은 종료됐으며 새학습/서버/실행예측 변경 없음.

## 2026-12-01 유한 시간 STOP 목표 비교와 재출발 기록 수정

기준 브랜치 `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447` + **미커밋**.
기존 STOP 감속 목표 v3는 비상제동을 없앴지만 목표 부근 저속 접근이 길어져,
3146의 두 번째 STOP은 기록 끝에도 약0.294m/s였다. 비례 목표가 저속에서 감속을
줄이는 문제를 기존170tick 상태의 1D 반복 계산으로 분리했다. 기존 목표/허용대역/
PD/jerk를 유지한 finite-stop 목표는 정지속도 진입30→14모델step,60반복 모두 feasible.
이는 실제 Waymax나 독립60장면이 아니다. 과거 실패한 comfort-gain 변경은 재사용하지 않았다.

**선택적 구현, 기본/학습 미채택:** `src/planning/sac_finite_stop_objective.py`에서
관측 v/a와 기존 정지 생성 목표까지 거리로 cubic velocity의 종단 v/a=0을 계산한다.
기존 제어주기0.1초의 평균 가속도를 PD로 역산한다. 속도방향·기존편안한감속·jerk
한계를 해석적으로 확인한 nominal만 쓰고 그렇지 않으면 기존 목표를 유지한다.
명령 정지목표/허용오차·전체 검사·7후보·Actor·보상·예측·PD이득을 변경하지 않는다.
`sac_stop_feasibility.py`와 factory의 `traffic_progress_finite_stop_v4`로 연결하고,
`docs/contracts/planning.md`에 진단 범위와 기본 미채택을 명시했다.

실제 고정 비교는 `sac_five_behavior_finite_stop_diagnostic_20261201.json`,
`ordered-follow-manifest/manifest.json`, 최종joint1000 checkpoint
`outputs/sac_five_behavior_mapped1000_20261130_resumed/checkpoints/episode-000057-update-0001000`.
learner SHA `85e685c840ab3e1c1dfd91e96a4c2e150ea16ace50d2871e1106366fc854d8b4`.
seed0, 새학습/replay0, 각완료run의 state hash 불변. 공식독립test가 아닌 개발진단이다.

| validation3146@2 FOLLOW, 각195tick | 이전v3 Rule | 이전v3 SAC평균 | finite Rule | finite SAC평균 | finite SAC확률 seed0 |
| --- | --- | --- | --- | --- | --- |
| STOP완료 | 1 | 1 | 2 | 2 | 2 |
| 거절 | 0 | 1 | 0 | 0 | 1 |
| 비상/BRAKE/충돌 | 0 | 0 | 0 | 0 | 0 |
| 속도0.1미만tick | 13 | 13 | 66 | 67 | 65 |

**정지 비중 증가를 숨기지 않는다:** finite Rule/SAC평균은 첫 STOP 뒤 앞차 대기
HOLD50/47tick이고 모두126에 해제된다. 두 번째STOP은182에 정지속도 진입,
191에 완료/해제,193에0.2m/s초과 재출발. 마지막속도0.571/0.548m/s.
두 번째 해제 시 목표거리0.455/0.483m로 기존허용범위 안이다. 보상은 각각
−0.208112/−0.207333이며 전체 SAC 우월성/새로운 학습 성과를 의미하지 않는다.
확률 한 번의 거절은147 STOP reference경계 약0.01554m 초과이고 기존경로를 재사용했다.
train c6a3 확률은170tick 목적지·회피/STOP/재출발,거절3재사용·비상/충돌0으로 유지됐다.

**진단 기록 수정:** `scripts/validate_sac_transfer_drive.py`는 RESTARTED를 episode당
한 번만 기록해 두 번째재출발을 누락했다. `append_stop_restart`로 각 RELEASED명령을
한 번씩 기록하며 `per_stop_command_v2`를 표시한다. 완료된 Rule/SAC 원본보고서는
보존하고 저장ticks로 `finite-stop-restart-recount.json`을 별도 생성했다(128/193 확인).
실제환경·종료·완료판정 변경은 아니다. 새회귀/확률run은 수정된 logger로 실행했다.

단위검증: `finite-stop-tests-v2.log` **36PASS**, 별도 재출발 기록2PASS
(`stop-restart-diagnostic-tests.log`). 앞선35PASS와 중복 합산하지 않는다.
저장근거는 로컬 `outputs/sac_deadline_rootcause_20261201/`의
`stop-finite-objective-audit.json`, `finite-stop-provenance.json`, `finite-stop-summary.json`,
`finite-stop-{rule,sac,regression,follow-stochastic,avoid-stochastic}/`,
`finite-stop-gifs/manifest.json`. `summarize_finite_stop.py`는 저장결과만 집계한다.

재현 명령은 its-merge Python으로 `scripts/validate_sac_transfer_drive.py`,
`--configuration configs/experiments/sac_five_behavior_finite_stop_diagnostic_20261201.json`
`--manifest outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json`
`--checkpoint <위 최종1000경로> --ticks 200 --context-trace --split validation`
`--modes FOLLOW --conditions 3146fdf68712e359:2:FOLLOW --output <새 폴더>`.
Rule은 `--policy-kind rule-reference`, 확률은 `--stochastic`을 각각 추가한다.
원본plan/report에 실제입력/분할/모델/소스 식별자를 보존했다. 학습 명령이 아니다.

웹은 기존 실패/9GIF를 보존하고 같은finite설정의 Rule/SAC GIF를10번째로 추가했다.
195프레임/1020×460·중간HOLD화면 시각검사, 기존사용자 서버에서Chromium10GIF
표시검증 완료. 학습/서버 시작·재시작·commit/push 없음.

**추가 회귀 최종 결과:** validation6조건/고유6원본/776tick 충돌0. KEEP2424는48tick
목적지,MERGEa7ca80tick/명령완료,STOP82b187tick/정지·재출발/목적지,
신호STOP42bc136tick/앞차대기/미완료로 이전결과 유지. AVOID67a4176tick은 회피완료
후KEEP 비상7회·거절17회가 그대로 남았다. predictor 변경은 허용답변 대기·미실행.

AVOID738b는 이전v3 196tick RECORD_END에서149tick ROUTE_GOAL로 바뀌고 회피/STOP/
재출발이 확인됐다. 그러나 거절2→5회,정지11→19tick이다. 새거절137/138/145/147/148은
모두 **재출발 후KEEP**의 KINEMATIC_LIMIT이며 기존경로 재사용으로 진행했다.
첫137tick 곡률변화율0.675599>0.5가 현재anchor에서 검출됐다. 이전거절139/142는 STOP
단계였다. 같은시각/다른상태의 수치를 섞거나 이를 동일원인의 악화라고 단정하지 않는다.
후속KEEP 운동 한계의 실제 원인은 추가 재현이 필요하다. 안전한재사용은 새경로품질
해결을 뜻하지 않는다. 전6조건823→776tick 차이는 이 장면의 종료시점 차이이다.

이번5개 실행은 모두 종료했다. Rule/SAC평균/확률의3146 반복은 독립3장면이 아니며,
train c6a3와validation을 합쳐 일반성공률을 만들지 않았다. 전체43조건/독립test/
실제PPO연결/새학습은 미실행. 다음은738b 현재anchor 거절재현,KEEP67a4 예측/FOLLOW3352
실행변환의 허용범위 확인,검증후보의 제한학습 채택 판단이다. 기존manual-training-plan과
candidate1000은 계속 비활성이며 finite옵션을 학습설정에 몰래 넣지 않았다.

저장재확인: 첫화면/02/03/04를 갱신 후 다시 읽어17:50/17:51 기록·핵심결과·이전기록
보존·새결과1개를 확인했다(`finite-stop-notion-verification.json`). 03의자동AGENTS링크
정정은중복2건으로첫요청400오류,읽기재확인 후문맥을지정해해당1건만정정했다.
최종Chromium10GIF·JS오류0,새GIF/summary/media HTTP와로컬바이트동일,
`git diff --check` 통과. 처음바이트검사의 `/outputs/` URL은404였고서버의실제
`/media?path=` 경로로바꿔재확인했다. 서버구현/실행변경은없다.

## 2026-12-01 18:00 KST — 재출발 후 KEEP738b의 잔차 원인 분리

직전 finite-stop 회귀의 validation738b@2 AVOID→STOP→KEEP를 대상으로
저장 행동137tick을 재생했다. 제출XY·자차위치 오차0. 같은 상태에서 최종joint1000의
저장 SAC 잔차,잔차0 Rule reference,0.5/0.25배를 **전체 기존 검사**로 대조했다.
대안 경로는 실행하지 않았다. 첫137tick의 위치/속도/가속도/곡률은 동일한데,
첫 구간 jerk와 곡률변화율이 달라진다.

| 같은137tick | 원래SAC | 잔차0 Rule | 잔차0.5 | 잔차0.25 |
| --- | --- | --- | --- | --- |
| 중앙 후보 곡률변화율 절댓값 | 0.675599 | 0.320000 | 0.497800 | 0.408900 |
| 기존 전체 검사 | 7후보 모두실패 | 중앙통과 | 중앙통과 | 중앙통과 |

한계0.5를 유지했다. 기준경로와 원래SAC 중앙경로의 최대XY차이0.018573m,
최대횡차이14.7196mm다. GIF에서 비슷해 보이는 작은 위치차이도 미분한 운동량에서는
거절을 만들었다. 현재 anchor의 곡률은−0.000117926으로 모든 경우 같았다.
잔차를 추가해 발생하는 궤적미분 변화가 이 실패를 만들며, 이 시점의 관측 자체가
불가능해서 모든 경로가 실패하는 상황은 아니다. 충돌·도로마진 완화가 해결 대상이 아니다.

추가로 원본149tick 전체를 다시 재생하고 실패137/138/145/147/148의5개 상태에서
각각 동일한 대조를 했다. 재생/각상태 위치오차0,원래SAC는5개 모두통과후보 없음,
Rule은5개모두중앙통과,0.5배는5개모두통과후보가 있다. 단138tick의0.5배 중앙은
0.504984로실패하고 +0.044713m 옆후보가통과했다. **고정0.5배가 모든상황에서 유효한
중앙경로를 보장한다는 결론은 아니다.** 대안경로로 달린 뒤의 미래상태는 검증하지 않았다.
137/149재생의 중복을286독립tick/5독립장면으로 세지 않는다(원본1장면).

현재 허용된 잔차조정 비교는STOP/AVOID다. KEEP 확장은 실행변환 변경이므로
`AGENTS.md` §8에 따라 별도 비교 허용을 요청했고 답변 대기다. 승인 전 runtime
selector/mode설정·보상·Actor·안전검사·PD·7후보·기본/학습설정은 바꾸지 않았다.
FOLLOW3352와KEEP67a4 예측의 별도 허용 대기도 유지한다. 이 결과를 새학습성과나
전체 주행 해결로 표시하지 않는다. 다음은 허용범위 안의 동적잔차검사 비교와 회귀검증이다.

명령: its-merge Python으로 로컬 `outputs/sac_deadline_rootcause_20261201/`의
`audit_keep738_residual.py`, `audit_keep738_five_rejections.py`,
`render_keep738_residual.py`. 첫두개는 종료됐으며 학습/optimizer/replay0이다.
설정/manifest/최종1000 checkpoint는 직전 finite-stop 비교와 동일하다.
기준 branch/HEAD도 위와 같고 모두미커밋. 근거 `keep738-residual-audit.json`,
`keep738-five-rejections.json`, `keep738-residual-summary.json`, `keep738-residual.png`.
149tick진단 로그의진행분모는 복제스크립트의137을 출력하지만 실제loop/결과는149다.

웹 준비패널에 원인·같은상태검사·그림을 추가하고 기존10GIF/실패를 보존했다.
`web/sac_dashboard/five_behavior.js`에서 증거/설명12개 표시제한을 제거해 새 링크가
기존근거를 숨기지 않게 했다. node PATH미설치로 최초명령실패 후 기존Playwright의
`/tmp/sac-video-audit-tools/playwright/driver/node --test tests/web/test_sac_short_drive.cjs`
5PASS. 기존사용자 서버 Chromium에서10GIF·새그림링크·JS오류0 확인. 새서버/학습/
commit/push 없음. 노션 저장 확인은 아래 후속기록을 따른다.

노션 첫화면/02/03/04를 갱신 후 다시 읽어18:00 기록·기존17시대 결과 보존을 확인했다
(`keep738-notion-verification.json`). 새그림/JSON의HTTP응답은로컬바이트와동일하고,
Chromium에서새증거·기존KEEP67a4증거·10GIF가모두표시되며JS오류0이다
(`keep738-web-verification.json`). `git diff --check` 통과. 모든이번진단은종료했다.

## 2026-12-01 18:09 KST — 같은 finite 설정의 Rule/SAC 연속 주행 비교

같은상태 반사실과 연속주행 결과를 구분하기 위해 개발validation738b@2/67a4@22를
Rule reference로 추가실행했다. `finite-stop-rule-postavoid`와 기존SAC
`finite-stop-regression`의 environment/selector/source/manifest SHA,모델/seed0,
교통가정/완료조건/명령공급기를 실제 대조해 일치확인. 초기조건은 같고 이후 명령
발급시점은 각각의 주행결과에 따라 달라질 수 있다. 새학습/replay0,모델state불변.

| 장면·정책 | tick/종료 | 거절 | 비상/BRAKE | 정지0.1미만tick | 누적보상 |
| --- | --- | --- | --- | --- | --- |
| 738b Rule | 151/ROUTE_GOAL | 2 | 0/0 | 20 | −0.030353 |
| 738b SAC | 149/ROUTE_GOAL | 5 | 0/0 | 19 | −0.069522 |
| 67a4 Rule | 176/RECORD_END | 15 | 5/3 | 29 | −0.311141 |
| 67a4 SAC | 176/RECORD_END | 17 | 7/0 | 23 | −0.337032 |

모두충돌0,각장면의AVOID완료확인. RECORD_END를목적지성공으로세지 않는다.
738b Rule의2거절은초기AVOID3/4tick의횡가속도4.001257>4/접선가속도6.001854>6,
SAC의5거절은재출발후KEEP다. 두경로모두정지/재출발을거쳐목적지도달했다.
SAC이2tick일찍도착한것만으로주행품질우월성을주장하지 않는다.

67a4는Rule도125tick첫거절및비상제동이발생해SAC잔차만의문제가아님을확인했다.
Rule거절15/SAC17은모두KEEP. Rule첫거절표시는PREDICTED_COLLISION,
SAC은KINEMATIC_LIMIT이며이전생성하한/지도상한충돌진단과함께평가한다.
둘의상태진화가다르므로뒤시점의실패원인이모두동일하다고단정하지 않는다.
뒤차예측변경과KEEP/FOLLOW실행변환은여전히별도허용답변대기·미적용이다.

명령은 `scripts/validate_sac_transfer_drive.py`에 기존finite진단configuration,
ordered-follow manifest,최종1000checkpoint,`--ticks 200 --context-trace --split validation`
`--modes AVOID --conditions 738b41cf13a785f8:2:AVOID 67a4c6c86fe551bf:22:AVOID`
`--policy-kind rule-reference --output outputs/sac_deadline_rootcause_20261201/finite-stop-rule-postavoid`.
추가Rule327tick은기존SAC325tick과2원본을대조한것이지4독립장면이아니다.
집계 `compare_finite_postavoid.py`/`finite-postavoid-comparison.json`은위식별자일치를assert한다.
브랜치/HEAD는동일하고모두미커밋. 모델SHA/설정식별자는JSON에보존했다.

`render_sac_short_drive.py`로각조건을분리해Rule/SAC GIF151/176프레임을생성했다.
1020×460 시각검사및기존사용자서버Chromium재생확인. 기존10GIF보존+2개추가=12개.
웹에실패단계별수치·미채택을표시했다. `docs/architecture/ppo-sac-integration-quickstart.md`
의낡은3146실패요약을최신범위로수정하고기존30tick연결검사의설정을구분했다.
현재finite설정의테스트용PPO연결30tick검사는별도로실행중이며결과는후속기록한다.
실제팀PPO연결/전체개발평가/독립test/새학습은미실행이다.

후속연결검사 완료: `scripts/check_ppo_sac_handoff.py`에 위finite configuration/
manifest/checkpoint를 지정하고 `--output outputs/sac_deadline_rootcause_20261201/ppo-handoff-finite-check`
실행. 5행동각6tick/총30tick,명령접수·command_id/token·물리step증가assert통과,
모델불변·학습0. AVOID의1tick PREDICTED_OFFROAD→REUSED를보존한다.
실제팀PPO가아닌SCRIPTED_STAND_IN_NOT_TEAM_PPO이며performance_qualified=false.
주행성능합격/AVOID·STOP완료/실제통합을검증한것이아니다. 기존AVOID설정30tick과
새finite설정30tick을구분하고양쪽보고서를보존했다. 이번모든프로세스종료.

최종저장확인: 노션첫화면/02/03/04의18:12 기록·기존18:00 결과보존을다시읽어확인
(`postavoid-notion-verification.json`). 기존서버Chromium12GIF/새연결근거표시/JS오류0,
새GIF2개·비교JSON·연결보고서의HTTP바이트가로컬과동일함을확인했다
(`postavoid-web-verification.json`). `git diff --check` 통과. 실제팀PPO미전달,
비교허용답변대기와학습비활성은유지되며전체목표는미완료다.

## 2026-12-01 LP 내부 오류의 구현 수정과 주행 회귀

Rule738b 첫5tick을 저장행동으로 재생해 제출XY 오차0을 확인했다.
3tick의 `PD_REFERENCE_INFEASIBLE`는 HiGHS의 실제불가능 판정status2가 아니라
**status4 `(HiGHS Status 0: Not Set)`**였다. next-state witness 및 결합LP가 같은
내부오류로 실패했고 생성기가 raw잔차0 경로를 제출해 운동검사에서 거절됐다.
후속4tick에서는 존재하는 reference가 접선가속도6.001854>6으로 거절됐다.
next-witness만 제거한 같은상태 반사실은3tick 전체검사 통과/4tick 실패였으나
그 방식은 미적용이며,기존next-state조건을 유지하는 수치계산복구를 선택했다.

실제LP행렬·비용·경계·정밀도1e-9를 그대로 저장하여 다시 풀었다. SciPy1.15.3에서
presolve=True는status4,False는status0이다. 원본witness 행렬의 최대양의잔차는
2.4447e-9,결합LP는1.7462e-10으로 유한정밀도오차가 남음을 명시한다. 이것만으로
물리안전성을 인정하지 않으며 실제전체경로검사를 계속 적용한다.
공식상태구분/옵션근거: [SciPy linprog HiGHS 문서](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html).
status4는solver문제이고status2는infeasible이며,presolve는계산전문제단순화옵션이다.

**코드 수정:** `src/planning/sac_pd_reference_v11.py::solve_profile_lp`가 status4일
때만 presolve=False로 같은문제를1회 재시도한다. 비용·제약·feasibility tolerance·
원래options객체를 바꾸지 않으며,이미presolve=False면중복시도하지 않는다.
status0/1/2/3에는추가계산없고,재시도실패면기존실패처리를유지한다. 실제불가능한
경로를통과시키는규약완화가아니다. KEEP/FOLLOW잔차·예측·PD·보상·Actor·7후보 불변.
`docs/contracts/planning.md`에구현오류복구범위를추가했다.

검증: 실패LP를`tests/fixtures/avoid738_next_anchor_lp.npz`로보존하고관련회귀를작성.
수정전3FAIL/4PASS로실제문제와재시도누락재현,수정후 profile_solver_recovery/
next_anchor/conditional_next/finite_map_launch/finite_stop_objective **26PASS**.
실행명령은its-merge Python `-m pytest -q` 뒤위5개테스트파일이며 로그는
`profile-solver-before-tests.log`, `profile-solver-after-tests.log`다.
메타정보집계/궤적비교를base Python으로실행한2회는scipy/numpy없음으로실패해,
같은작업을its-merge로다시실행했다. 실제주행프로세스는처음부터its-merge였다.

**실제 회귀:** 동일finite설정/ordered-follow manifest/최종joint1000/seed0,
새Rule151tick+SAC344tick,개발원본2장면이다. 이전과런타임소스차이가v11파일1개뿐임을
`summarize_profile_retry.py`가환경/selector/source/manifest/모델식별자와함께확인한다.

| 대상 | 수정전 | 수정후 |
| --- | --- | --- |
| Rule738b | 151tick목적지,거절2,정지20tick | 151tick목적지,거절0,정지16tick |
| SAC738b | 149tick목적지,KEEP거절5 | 동일궤적(XY차이0),KEEP거절5 |
| SAC3146 | 195tick,STOP2회·재출발2회,거절0 | 동일궤적(XY차이0),동일결과 |

이번모든실행은비상/BRAKE/충돌0,모델state불변·학습/replay0.
Rule738b의3tick후실제가속도는이전−3.10978에서−1.94054m/s²로바뀌었고다음4tick도통과했다.
Rule의NEW139→144,HOLD10→7,보상−0.030353→−0.017328이다. SAC잔차문제해결이나
일반성능/다른seed개선으로해석하지 않는다. 67a4 공통예측문제·3352후방충돌·신호STOP
앞차대기는여전히남고,이번에그장면들을재검증했다고표시하지 않는다.

코드 feature/yuntae-sac-training/HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447+미커밋.
기존v11원본을재구성해기존보고서SHA와일치확인후before/after snapshot을보존했다.
로컬 `outputs/sac_deadline_rootcause_20261201/`의 `avoid738-initial-audit.json`,
`avoid738-lp-solver-audit.json`, `profile-solver-provenance.json`, `profile-solver-summary.json`,
`profile-retry-drive-deltas.json`, `profile-retry-{rule,sac}/`가근거다.
생성한같은소스Rule/SAC738b GIF151프레임/1020×460을확인하고기존12개에추가(총13개).
이전18:12 연결30tick은수정전소스기준임을통합안내에명시했다. 새학습/서버/commit/push
없으며학습설정비활성/추가비교허용답변대기유지. 이번실제주행및렌더링은모두종료했다.

노션첫화면/02/03/04 갱신후다시읽어18:29 내용·기존18:12 기록보존확인
(`profile-retry-notion-verification.json`). 기존서버Chromium13GIF/최신결과표시/JS오류0,
새GIF·요약·근거JSON의HTTP와로컬바이트동일확인(`profile-retry-web-verification.json`).
웹관련2파일6PASS,`git diff --check` 통과. 실제팀PPO/새학습/전체목표완료로표시하지않았다.


## 2026-12-01 18:42 KST — 계산 오류 수정 후 추가 회귀와 최신 비활성 학습 초안

실제 주행은18:35~18:37 완료했고 이 절은 후속 집계다. 같은 finite-stop 설정,
ordered-follow manifest, 최종 joint1000 Actor(learner85e685c840ab3e1c1dfd91e96a4c2e150ea16ace50d2871e1106366fc854d8b4),
seed0으로 validation3조건264tick과 train AVOID 확률1조건170tick을 추가 실행했다.
`profile-retry-expanded-summary.json`이 환경/selector/manifest/모델/명령공급기 동일,
소스 차이는 `src/planning/sac_pd_reference_v11.py`뿐임을 확인한다.

| 분할·조건 | 이번 결과 | 이전 finite-stop 대비 |
| --- | --- | --- |
| validation KEEP2424@102 | 48tick 목적지, 거절1/REUSED1 | XY차이0, 출처 동일 |
| validation MERGEa7ca@10 | 80tick 기록끝, MERGE완료, 거절0 | XY차이0, 출처 동일 |
| validation 신호STOP42bc@62 | 136tick 기록끝, 앞차대기·목표미완료, 거절0 | XY차이0, 출처 동일 |
| train AVOIDc6a3@2 확률seed0 | 170tick 목적지, AVOID/STOP·재출발, 거절3/REUSED3 | XY차이0, 출처 동일 |

추가434tick 모두 충돌/비상/BRAKE0, 학습/replay0, 모델state 불변. 개발validation 원본3,
train 원본1이며 과거와 같은 장면의 반복이다. 독립test/다른학습seed/전체성능 검증이
아니다. 현재 미해결 KEEP738b 잔차5거절·67a4 예측·3352 로그후방충돌은 그대로 남는다.
이번 단계의 프로세스는 모두 완료했다. 원본plan/report 및 `finish_profile_retry.py`에
입력과 집계 재현 근거를 남겼다. 기존13GIF는 보존하며 동일궤적의 중복GIF는 만들지 않았다.

새 `configs/experiments/sac_five_behavior_finite_candidate1000_20261201.json`은
기존AVOID-only 학습초안을 바꾸지 않은 별도 제안이다. 최신finite STOP+FOLLOW대상정렬+
AVOID잔차보완을 포함하며 KEEP/FOLLOW 새잔차변환/새예측은 미포함이다. warmup5000,
update1000, seed0, 최종joint1000 Actor-only, critic/target/optimizer/alpha/replay는새로시작.
training_permitted=false·default_adoption=false·driving_qualified=false 유지.
설정SHA 973a6f82cc27b019468e3db2468682d2ae6c4908f93465de4a2431c343345fef.

실제 `train_sac_five_behavior.py check --configuration <새설정> --manifest
outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json --platform cpu
--output outputs/sac_deadline_rootcause_20261201/manual-finite-input-check` 수행:
INPUTS_CHECKED_NOT_EXECUTED, policy_ticks0/learner_updates0/runtime_reset_verified=false.
실제 `audit_native_finite_transfer.py` 초기화 검사: Actor48개묶음 원본동일,
나머지525개상태 새초기화동일, update0/rollout0/replay생성·이전없음/원본파일불변.
기존초안도 `manual-input-check-current`와 `native-transfer-audit-current.json`으로재확인;
과거설정SHA의감사파일을덮어쓰지않았다. 이는학습이나주행성능검증이아니다.

`manual-finite-training-plan.json`에 사용자수동 train/evaluate 문자열·argv를 보존하고
실제CLI파서로확인했다. 아직새checkpoint가없으므로평가미실행이고학습실행도비활성이다.
최신종합설정의채택은확정전이며,기존에질문한실행변환/예측비교에대한답변대기도유지한다.
원래설정·기록·실패보존, 임의학습/서버/commit/push없음.
코드 feature/yuntae-sac-training/HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447+미커밋.
웹readiness/summary에완료된추가회귀와비활성초안/검증근거를반영했다.

기존서버 Chromium13GIF·최신434tick/비활성초안표시·JS오류0 및근거JSON4개
HTTP/로컬바이트일치를확인했다(`profile-retry-expanded-web-verification.json`).
노션첫화면/02/03/04 갱신후재조회로18:42내용·이전18:29기록·새상세절각1개확인
(`profile-retry-expanded-notion-verification.json`). `git diff --check` 통과.


## 2026-12-01 18:52 KST — 현재 소스의 Rule/SAC 대조 보완 및 비교표

최신LP오류복구 후 신호STOP/FOLLOW/train AVOID의 일부Rule 대조가 이전소스였으므로,
현재코드로 고정가중치의 한정주행을 추가했다. policy-kind만달리하고 source_sha256 전체,
environment/selector/manifest/hash·seed0·command_supplier·task/traffic·모델이같음을
`build_current_matrix.py`가assert한다. 실제현재파일SHA와도일치확인했다.

새실행: `profile-final-validation-rule`(FOLLOW3146@2+STOP42bc@62,331tick),
`profile-final-train-rule`(c6a3@2AVOID170), `profile-final-train-sac`(동일170).
총671새tick,학습/replay0·모델state불변. 기존현재소스SAC/738bRule를함께집계한
`current-matched-matrix.json`은총1302tick,개발validation3원본+train1원본이며
1302전체를이번새실행으로세지않는다. 독립test/다른학습seed/전체43평가는미실행.

| 조건 | Rule reference | SAC 평균 | 해석 |
| --- | --- | --- | --- |
| 신호STOP42bc | 136tick 기록끝,거절0·정지17tick | 동일종료/거절/정지 | 둘다앞차대기·목표미완료;STOP성공아님 |
| FOLLOW3146 | 195tick,위반0,STOP2/재출발2,정지66 | 195tick,위반0,STOP2/재출발2,정지67 | 이장면초기위반/정지재출발유지 |
| train AVOIDc6a3 | 170tick 목적지,회피/STOP/재출발,거절2 | 같은완료/거절수 | 거절은후속STOP129/142tick,AVOID실패아님 |
| 738b AVOID후KEEP(기존현재소스) | 151tick목적지,거절0 | 149tick목적지,KEEP거절5 | SAC잔차운동한계남음 |

모두충돌/비상/BRAKE0. AVOIDc6a3의후속STOP129tick은미래2.943초예측충돌,
142tick은곡률/곡률변화율거절이다. 두정책모두기존경로재사용으로진행했다.
Rule142첫곡률변화율0.521154, SAC142의첫값1.661203(한계0.5)로측정값은다르며,
같은tick이라는이유만으로정확한원인을동일하게단정하지않는다. 실제생성실패는보존한다.
새보고서의모든명령위반reward항0. 보상/정지비중차이와다른FOLLOW3352충돌/KEEP67a4
실패는함께보며이표로SAC우월성·최선모델·학습허용을선언하지않는다.

실제명령은its-merge `scripts/validate_sac_transfer_drive.py`에finite진단설정,
ordered-follow manifest,최종joint1000checkpoint,`--ticks 200 --context-trace`,
각split/conditions/policy-kind를전달했다. sourceplan/report에정확한입력보존.
모델learner85e685c840ab3e1c1dfd91e96a4c2e150ea16ace50d2871e1106366fc854d8b4,
branch feature/yuntae-sac-training/HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447+미커밋.
이번런타임/Actor/규약변경없음. 모든한정주행은완료했다.

`web/sac_dashboard/five_behavior.js`에선택적current_assessment 비교표를추가했다.
최신4조건과판단을먼저보여주고기존단계별notes/evidence는details로보존한다.
미제공된과거실행은기존렌더링유지. source/model/runtime식별자확인된matrix를반영하며
현재표의성능범위를새학습결과와구분한다. 관련웹11PASS,`git diff --check`통과.
`current-matched-matrix.md`에수치/실패행동/분모/미해결/다음명령상태를출력했다.

`render_sac_short_drive.py`로새Rule/SAC3GIF(AVOID170/FOLLOW195/STOP136프레임,
1020×460)를생성해기존13GIF보존후총16개로연결했다. 동일source검사를렌더러도수행.
첫/중간/끝AVOID와FOLLOW/STOP끝프레임을시각확인했다.
렌더확인보조import를base Python에서1회시도해PIL없음으로실패후its-merge로수행했다.
한번이미지읽기는파일생성완료전이어서실패후같은실행완료를기다려확인했다.
실제주행이나렌더링을중복재시작하지않았다. 서버재시작/새학습/commit/push없음.

웹 최초확인에서는 새3GIF를실험폴더밖에연결해 media검증에실패했고 GIF선택기대기
timeout이발생했다. 경로검사완화없이정식run의visualization/policy-comparison으로복사해
경로를수정했다. 재확인기존서버Chromium16GIF·현재1302tick표·JS오류0,
새3GIF/요약JSON HTTP바이트동일(`current-matrix-web-verification.json`). 관련media테스트1PASS.
headless Linux의한글폰트가없어스크린샷한글은대체문자로보였으며DOM한국어텍스트/표의
수치/배치/링크를확인했다. 사용자Windows브라우저의글꼴실측을대신했다고표시하지않는다.
노션첫화면/02/03/04 갱신후재조회로18:55절·기존18:42기록·신규상세절각1개를확인했다
(`current-matrix-notion-verification.json`). 03의직전434tick기록에서표뒤본문이표의행으로
들어간서식도내용보존후바로잡고재확인했다. 최종`git diff --check`통과.

## 2026-12-01 19:13 KST — train AVOID 이후 STOP 거절 원인과 실패한 대안

`profile-final-train-{rule,sac}`의c6a3@2/train/seed0을각143tick 저장행동으로재생했다.
제출XY·step후자차XY오차모두0. 원본과현재runtime SHA일치확인,학습/replay0.
`audit_c6_stop_rejections.py --policy rule|sac`, `c6-stop-{rule,sac}-audit.json`에
129/142tick의자차·PD기억·LP·후보·전체검사·기존계획재검사를보존했다.

- 129tick:두정책모두actor25의2.943319838초뒤마진접촉예측. 첫접촉시차체끼리겹침은
  false. 기존계획은128tick생성,남은2.9초·전체검사통과. 예측접촉시점은기존계획의
  검사끝보다뒤이므로재사용통과만으로3초전체에서더안전하다고해석하지않는다.
  당시관측속도[6.2231,-0.3076]m/s의예측과기록미래의보간위치는6.0335m차이
  (x−5.9950/y−0.6810). 실제이후가속/횡운동변화가있다. 미래는진단에만사용했으며
  예측/마진을바꾸지않았다(`c6-stop-prediction-audit.json`).
- 142tick:생성목표여유0으로기본LP불가능(status2). 기존물리여유Rule0.206803m/
  SAC0.195695m로는현재기준경로LP가풀리지만다음상태witness/결합LP가status2였다.
  따라서raw후보로돌아가곡률/곡률변화율에서거절됐다. 이전738b의status4내부오류와
  구분한다. 저장실패LP6개를동일행렬/비용/경계/정밀도에서presolve=False로재확인:
  5개status2·Rule결합1개status4 unknown,성공0. 물리적으로모든경로가불가능하다는
  증명이아니다(`c6-stop-lp-status-check.json`).
- 기존141tick계획은142tick에도2.9초검사를통과했다. 추가next-witness를진단용으로
  제외하면두정책의현재경로는7후보중중앙통과. 이사실만으로제약제거를채택하지않았다.

**반사실 실제진단:** `counterfactual_c6_stop_next.py`로Rule의142tick까지원래선택을
오차0으로재현하고,그tick에만위대안경로를기존전체안전검사를통과시켜실행했다.
143tick부터원래generator로복귀했더니143에또생성실패/KINEMATIC_LIMIT→REUSED,
144부터NEW로복구됐다. 후속28tick의NEW27/REUSED1은원래와같으며거절이142→143으로
이동했을뿐이다. 정지(<0.1m/s)는이28tick에서2→7,충돌0·비상/BRAKE0.
170tick에terminated=true/truncated=false/완료피드백을관찰했지만이진단은
terminal_reason필드직접저장을누락했으므로원본처럼ROUTE_GOAL코드를저장했다고
표시하지않는다. SAC반사실/다른장면확대는미실행. 제약제거는미적용·미채택이다.

이witness는한단계재계획의충분조건이며재귀적인안전보장이아니다.141tick의
NEXT_MODEL_REPAIRED와142의baseline성공은정합적이고,142의추가한단계조건실패는
별개다. 이번한정진단은143에실제로재생성이막힐수있음을확인했으므로,검사를
없애거절숫자만줄이는수정으로진행하지않는다. 현재정상재사용을통한복구와남은
생성실패를함께기록하고,실제주행실패가남은KEEP/FOLLOW·학습채택에우선순위를둔다.

로컬 `c6-stop-rootcause-summary.json`과`summarize_c6_stop.py`가근거를집계한다.
새진단물리tick은143×2+170=456,같은train원본1개이며독립장면/새학습이아니다.
반사실첫실행은raw_u를60벡터로만들어0tick에서계약오류로종료했다.정규(30,2)로
고친뒤v2로그로별도실행했고첫실패로그를보존했다.권한/규약/안전기준변경없음.
source feature/yuntae-sac-training/HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447+미커밋.
런타임변경/임의학습/서버/commit/push없음. 기존4조건표/16GIF/이전실패보존.
웹기존서버의최신분석문장·근거링크1개·현재비교표4행·기존16GIF선택지·JS오류0,
요약JSON HTTP/로컬바이트일치를확인했다(`c6-stop-web-verification.json`). 노션첫화면/
03/04에기록후재조회해19:13절·142→143실패이동·이전18:55기록·중복없음을확인
(`c6-stop-notion-verification.json`). `git diff --check`통과. 새규약/런타임미수정이므로
관련학습/물리테스트를과거통과이력과중복재실행하지않았다.


## 2026-12-01 19:19 KST — 사용자 결정 대기 인계

같은범위승인대기를3회연속재확인했다. runtime소스는현재동일조건표와SHA일치,
training_permitted=false·새checkpoint없음·실행중학습/진단없음. 직전2회는대기상태
재확인일뿐새개발진척이아니었다. 자동목표를blocked로전환했고완료/임의pause아님.
재개결정은기존통합질문의KEEP/FOLLOW잔차·과거관측예측별도비교허용이다. 기본학습
채택/사용자직접학습과실제팀PPO코드도미확정이다. AGENTS§8에따라승인을확대해석하지않음.
`goal-input-wait-audit.json`에연속회수3·상태·근거보존. 웹current_assessment.next에
결정대기를반영하고기존서버HTTP바이트일치확인. 상태문구변경만이며이단계에서브라우저
전체영상을재실행하지않음;직전16GIF검증기록보존. 기존표/영상/실패·비활성명령보존.
새런타임/학습/서버실행·commit/push없음. 노션첫화면/04에같은상태를기록했다.
노션첫화면/04 재조회로19:19·blocked·기존기록보존확인
(`blocked-handoff-notion-verification.json`). 저장/재확인완료,목표미완료상태로인계한다.


## 2026-12-01 19:35 KST — 사용자 허용 후 KEEP/FOLLOW/뒤차 속도 비교 재개

- 사용자 “그렇게 진행해보자. 빠르게 PPO랑 합칠 수 있을 정도 수준의 SAC가 필요해”에 따라 직전 세 **별도 비교**를 진행. 기본/학습 채택과 분리한다. 19:19 결정 대기는 해소됐다. 자동 목표 도구의 상태는 blocked로 남아 있지만 사용자 재개 요청에 따라 실제 작업은 진행 중이다.
- 코드: feature/yuntae-sac-training / HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋. `sac_residual_kinematics.py`와 factory에 KEEP 운동한계/FOLLOW 같은7후보 전체검사 크기 탐색 옵션. `prediction_velocity.py`와 환경에 KEEP 뒤차 과거11위치 선형 속도 비교. 계약을 함께 기록. 안전 한계/보상/PD/Actor/후보 수 변경 없음.
- 로컬 근거 `outputs/sac_integration_trials_20261201/authorization.json`, `source-before/`, 새 별도 diagnostic 설정3개 및 결합 회귀 설정. 학습은 모두 비활성. 공통 fixed learner SHA85e685c840ab3e1c1dfd91e96a4c2e150ea16ace50d2871e1106366fc854d8b4, seed0, ordered-follow manifest. 독립 test가 아니다.
- 검증: its-merge Python으로 `test_residual_kinematics.py test_follow_residual_safety.py test_prediction_velocity.py test_prediction_context.py test_prediction_position.py` **16 PASS**. `test_ppo_sac_bridge.py test_command_reference_v3.py test_residual_speed_budget.py` **20 PASS**. `git diff --check` 통과. 로그는 새 outputs의 unit-tests.log, integration-unit-tests.log.
- 개별 주행: KEEP738b 151tick 목적지/거절0, KEEP20decision 중12회 축소(추가 운동검사 총0.356초). FOLLOW3352 147tick 목적지/정지0/충돌·비상0, 거절2회(142/143)는REUSED. tick19 잔차0.71484375, 내부63후보검사 약20.08초. 후속 상태가 달라져 충돌 전개가 바뀐 것으로, 학습 성과가 아니다. 전체 FOLLOW 추가검사 시간과 같은소스 대조는 후속 집계.
- 뒤차 속도 대안67a4 176tick 기록끝/충돌0이나 거절22·EM2/BRAKE18·정지30. 예측 오차 한 시점 감소를 주행 개선으로 간주하지 않으며 현재 후보에 합치지 않는다.
- 진행 중: 같은소스 baseline Rule/SAC 3조건, KEEP/FOLLOW 결합 Rule/SAC 2조건 및 KEEP/FOLLOW/MERGE/STOP 회귀. 결과 파일/로그는 새 outputs 아래 각 폴더. training_updates/replay_insertions=0. 팀 PPO 코드 미전달; 새 학습/서버/commit/push 없음.
- 노션 01에 비교 허용 재개를 기록. 최종 결과 및 웹/노션 반영·재확인은 다음 단계에서 수행한다.


## 2026-12-01 19:50 KST — 비교 완료 및 사용자 확정 제한1000 실행 준비

- 로컬 `outputs/sac_integration_trials_20261201/summary.json`: 고정 모델3370tick, validation7원본/train1원본 반복, 학습/update/replay삽입0. `matched-comparisons.json`의 같은소스10쌍 비교 통과. 추가 wiring30tick은 별도 분모다.
- 같은 결합 설정 Rule/SAC: 738b 양쪽151tick 목적지/거절0; 3352 Rule148/SAC147tick 목적지/거절2(REUSED)/충돌·비상0. 기존 SAC3352 112tick충돌/거절26/비상23. 추가 SAC확률3352 seed0도147tick 목적지/거절2/정지0/충돌0. 모델 고정 실행부 보완이지 새 학습 성과가 아니다.
- 회귀4장면450tick은 전후 XY차이0·제어출처차이0; KEEP11e6 비상7회는 양쪽 동일. trainAVOIDc6a3 확률170tick도 전후 XY차이0/출처차이0·거절3/REUSED,회피·정지·재출발·목적지 유지. 독립test/다른학습seed는 미실행.
- 67a4 과거위치 속도 대안은 거절17→22, 비상7→2/일반제동0→18,정지23→30으로 미선택. 보고서/실패는 보존. 신호STOP42bc 앞차 대기는 과거 진단으로 이번에 재실행하지 않았다.
- 웹 최신2GIF 추가해 총18(기존16보존),같은조건표·근거·수동명령 반영. 기존 사용자 서버 Chromium에서18GIF로드/JS오류0 및 저장된 inspection.png 시각검사. 최신 승인 상태 후 재확인도 수행한다. 서버시작/재시작 없음.
- 사용자 “이번 1,000회 제한 학습에 적용” 확정 후 `sac_five_behavior_integration_candidate1000_20261201.json`만 활성화. 기본규약 채택=false/성능합격=false. 기존 mapped학습환경·7후보·안전한계/보상/PD 유지,KEEP/FOLLOW잔차·finiteSTOP·기존AVOID보완 포함,속도대안 제외. 과거 비활성 설정/명령은 별도 보존.
- Actor는최종joint1000만이전,critic/target/optimizer/alpha/replay새시작. seed0/warmup5000/최대1000update. 활성화후 `train_sac_five_behavior.py check` 실행 주행0/update0; `audit_native_active_transfer.py`로Actor48개/새상태525개동일·원본불변 재확인. 승인/설정hash/명령은 training-authorization.json,manual-training-plan.json. 학습 및 새모델평가는 사용자가 직접 실행한다. 에이전트는 시작하지 않았고 새 출력디렉터리도 아직 없다.
- 관련36테스트·diffcheck통과,결합설정PPO연결30tick모두NEW/OK·모델불변. 팀PPO미전달이며테스트공급기검사와실제통합구분. 브랜치/HEAD는앞기록동일+미커밋;commit/push없음.
- 노션01사용자확정/02구현/03성능·실패/04명령·다음단계/홈요약 갱신. 최종재읽기확인결과는 outputs의 notion-verification.json에 보존한다. 후속은 사용자학습→같은새설정전체개발평가→Rule비교/실패분석/실제PPO연결이며 목표전체완료는 아니다.
