# 정식 구현 중심 구조 정리 — 2026-12-05

## 재점검에 따른 정정

2026-12-05 KST 사용자 지적 후 `configs/`를 다시 조사했다. 아래 기록은 **부분 정리와 당시 회귀 결과**이며
전체 구조 정리 완료를 뜻하지 않는다. 남은 설정 23개 중 YAML 6개는 옛 ITS 데이터 구축·선정 규약이고,
JSON 5개는 테스트에서만 사용한다. 과거 실행기/테스트의 참조를 현재 사용 근거로 잘못 분류했다.
전체 일반 회귀 1107통과는 실제 결과지만, 남은 파일의 필요성을 증명하는 검사가 아니다.
다음 작업은 이 설정과 옛 소비 경로를 함께 정리하는 것이다. 최종 Git 반영 절차로 넘어갈 단계가 아니다.
상세는 [설정 역할 재점검](configs-role-review-20261205.md)을 따른다.

이번 작업은 `refactor/yuntae_261203`, 기준 HEAD
`759a421b4cb02ccf593f548038dd93c1811e7991` 위 **미커밋 변경**이다.
중간 커밋·푸시하지 말라는 사용자 지시를 `AGENTS.md`(로컬 비추적)와 협업 규칙에 재확정했다.
기존 로컬5커밋을 되돌리거나 합치지 않았고 main을 변경하지 않았다.

## 변경과 이유

현재 정식 구현을 지속적으로 수정할 수 있도록 과거 버전 구현·설정과 반복 연결을 정리했다.
파일 수 자체를 완료 기준으로 삼지 않는다.

- 과거 reference39파일과 registry를 제거했다. 현재 `CommandReference` 및 종/횡방향·정지 계산을 유지한다.
  종료한 옵션은 현재 구현으로 조용히 바꾸지 않고 복원 안내와 함께 거절한다.
- 현재 통합 입력·모델 설정은 그대로 유지했다. JSON/YAML224→23; 과거 설정201개는 Git/로컬 복원으로 연결한다.
  catalog는 `storage=git`를 지원하고 원본 커밋의 바이트를 기존 해시와 검사한다. 원본 학습 설정을 덮어쓰지 않는다.
- 단순 forwarder5개와 과거 데이터 facade1개를 제거하고 현재 소비자는 실제 모듈로 연결했다.
  필요한 `src.*` 직렬화 alias는 중앙 표에서 실제 구현으로 연결한다. 서로 다른 현재 자료형을 재노출하는
  `environment/womd_control/control.py`와 이전 이름의 pickle/import 정체성은 유지한다.
- 재사용 진단 계산을 `evaluation/sac/`로 옮겼다. 거의 같은 continuation validator와 branch audit는
  terminal-retention 조건을 명시적 인자로 유지하며 통합했다. 두 audit CLI는 하나의 `--terminal-retention`으로 선택한다.
- 호출 대상이 퇴역한 초기상태 캡처 실행기와 과거 PD 비교 실행기, 사용자가 없는 옛 추론 어댑터를 제거했다.
- 데이터 구축 셸3개는 `scripts/dataset/`, 목록 갱신기는 `scripts/maintenance/`에 둔다.
  로컬 비추적 저장장치 셸2개는 이 PC의 복사/재마운트에 필요해 원래 위치에 보존한다. 셸 실행은 하지 않았다.
- 현재 경로 표에서 퇴역 파일을 제거했다. 과거 프로세스 식별에는 명시적 source history를 참조한다.
- README/HANDOFF/Framework/현재·과거 안내/설정·실험 목록을 현재 기준으로 정리했다.
  버전별 코드 추가 금지, 수정 위치, Git 지시를 AGENTS에도 반영했다.
- 웹에는 현재 설정 개수와 공용 계산/경로 통합 건수를 표시한다. 원본 평가·영상·실패 기록을 보존한다.

현재 Python은 src/autonav172개, scripts86개, tests148개다.
새로 만든 계산 모듈 때문에 단순 삭제 수와 순감소 수는 다르다.
전체272개 이전 경로는 `historical.json`에 기록했다(삭제251, 새 위치/통합21).
독립 교통 모형·SAC fan과 현재 필요한 audit·시각화 기능을 보존한다.
동결 데이터 구축 코드·설정을 재현에 필요하다는 이유만으로 현재 개발 경로에 유지했던 판단은 위 재점검에서 정정했다.
과거 소스는 Git 복원으로 연결한다. 데이터/계약/모델 형식의 v문자열만으로 삭제하지 않는다.

## 복원과 보존

`experiments/historical.json`의 `framework-final-20261205`에 파일별 경로·원본 SHA와 새 위치를 기록했다.
Git 기준은 위 HEAD, 정리 전896파일 보관본은 로컬
`outputs/framework_final_20261205/source-before.tar.gz`다. 당시 모델 학습 소스와는 다르다.

```bash
python -m scripts catalog verify-history framework-final-20261205 --require-local
python -m scripts catalog restore framework-final-20261205 --snapshot --output outputs/recovered-framework-local
```

검증에서는 실제로 `outputs/framework_final_20261205/restore-proof`에896파일을 복원했다.
원본 checkpoint·데이터·결과는 보존하며 source hash 검사를 우회하지 않는다.
과거 실행의 해시와 현재 실행 코드가 다르면 당시 source를 사용한다. 원래 모델 재개와 현재 추론 이관은 별도다.

## 검증

환경: 기존 its-merge, CPU/x64, `PYTHONDONTWRITEBYTECODE=1`, `WANDB_MODE=offline`.
새 강화학습·실제 WOMD 평가·서버 실행은 하지 않았다. 아래 수치 검사는 고정 입력/회귀 범위다.

- `python -m tests.reference_baseline --output .../reference-before.json` 후 같은 명령의 `--compare`:
  5행동30틱의 관측·경로·선택·판정·PD·상태 **EXACT_MATCH**.
  출력 SHA256 `784c4e5475eb742965086f74cb56ebc267d14ca95fc360071f7b8115d99cf604`.
- 제거 전111개 경계/상태와 기록된 지도 끝2조건의 출력 fixture를 확보하고 정식 구현과 비교한다.
  테스트가 과거 생성기 계보를 import하지 않도록 바꿨다. 퇴역한 알고리즘 전용 검사는 Git에서 복원한다.
- `outputs/framework_final_20261205/check_frozen_parity.py`: PPO9관측/297입력텐서/logits/value/행동,
  SAC30관측/60출력/48parameter leaf가 원본과 정확히 일치, 최대오차0.
- 원본 snapshot의 PD 계산을 별도 PYTHONPATH에서 확인해 포팅한 회귀 기대값을 확인했다.
  목표 가속도 -2와 제약 프로파일을 거친 실제 출력 -0.434347826087194를 혼동하지 않는다.
  알고리즘이나 허용 오차를 바꾼 수정이 아니다.
- 중간 reference 검사: 이관 중 실행하여 구 설정 경로·포팅 기대값 관련9실패가 있었다.
  이후 전체 중간 검사1096통과/11실패: 새 파일 이관 중 로드된 이전 경로 및 목록/프로세스 기대값.
  해당 경로/검사 수정 후 집중156통과. 이 숫자를 최종 전체 통과로 합산하지 않는다.
- 최종 전체 회귀: **1107통과**, 236.88초, 경고14개. `regression-final.log`/XML 보존.
  전체 검사 종료 후 제품/테스트 코드는 더 수정하지 않았다.
- 현재 설정23개, 모델·입력·완료결과14개, 추적 데이터/outputs18개 바이트 불변.
  현재 Python import 정적 검사와 이전 별칭108개 대상 검사에서 누락0.
  전체 상위 폴더의 파일/링크 수·용량은 `structure-verification.json`에 기록했다.
- 웹 `node --test tests/web/*.cjs`: 51통과. 셸5개 `bash -n` 통과.
- catalog 현재/과거 artifact 검증, Git/로컬 복원 검증 통과. 실제 snapshot 복원896파일.
- 격리 wheel 빌드268항목, 정식 모듈 포함·퇴역 모듈 부재 확인. 압축해제 설치 형태와 외부CWD에서
  현재 import·이전 Policy 별칭 정체성·목록 명령 통과. 실제 환경 재설치는 하지 않았다.

개별 로그·전후출력·원본 비교·복원본은 로컬 `outputs/framework_final_20261205/`에 있다.
전체 일반 회귀 명령:

```bash
PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true WANDB_MODE=offline \
python -m pytest tests/ -m 'not slow' -q -p no:cacheprovider
```

## 남은 적용과 구분

위 부분 정리와 당시 전체 일반 회귀는 수행했다. 전체 구조 정리는 미완료이며 작업은 아직 커밋·푸시하지 않았다.
이전 버전 소스와 실행 안내를 현재 코드에 되살릴 필요가 없다. 새 기능 개선은 정식 파일에서 이어간다.
웹 상태 파일을 갱신했으며 새 backend 반영은 사용자 웹 터미널에서 기존 서버를 종료한 후
`python -m scripts web`로 다시 실행한다. 에이전트는 서버를 중단/시작하지 않는다.

기존 개발 진단9회/4고유조건/1058tick/목표도달7·TASK_LOST2는 원본 그대로이며 성능 합격이 아니다.
FOLLOW 후방 예측과 대상 유실 관련 제안은 별도 동작/규약 검토다. 이번 구조 정리가 그 실패를 해결한 것이 아니다.
GPU·새 주행·독립 test·전체 slow 데이터 검사·실행 중 웹 서버의 HTTP 화면 반영은 미실행이다.

노션의 기존01/02/첫 화면/04에 같은 Git 기준·미커밋·검증·다음 단계를 저장하고 재조회했다.
핵심1107/51·미커밋·기존5커밋 처리 확인과 이전 결과 보존을 확인했다.
- [01 결정](https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525)
- [02 구현·검증](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802)
- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4)
- [04 다음 적용](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)

기존 미푸시5커밋 처리 질문보다 남은 구조 정리가 먼저다.
새 커밋/푸시/이력 재작성 없이 변경 내용을 검토 가능한 상태로 유지한다.
