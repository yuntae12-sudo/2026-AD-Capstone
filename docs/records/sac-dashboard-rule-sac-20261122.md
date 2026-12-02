# 웹 최신화: Rule-Based와 SAC 학습 모델만 비교

2026-11-22 KST. branch `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447` 기준 미커밋. 커밋/푸시0.
기존 사용자 `AGENTS.md`와5행동 개발 코드·환경/지도 수정은 보존했다.

## 사용자 요청과 변경

사용자는 현재 진행 작업을 웹에 반영하고, 비교 GIF는 **Rule-Based와 SAC 학습 모델
두 조건**만 표시하라고 요청했다. 학습 전·후는 추가1,000회 학습 효과를 보기 위한
내부 진단이었지만 사용자가 원하는 주 비교와 달랐다. 7개 후보 구성은 계속 확정이다.

- `web/sac_dashboard/app.js`, `index.html`, `style.css`: 기본 성능 카드/표/장면별 결과를
  Rule-Based와 학습된SAC7후보 두 개로 정리했다. 학습전후 선택·별도 진단 전환은
  현재 hybrid 화면에서 제외하고 원본 보고서는 보존했다. 변화량도 Rule→SAC로 계산한다.
- 기존 `visualization/media.json`의18영상 중 **rule_after**6개만 연결했다.
  왼쪽Rule/오른쪽학습완료SAC의1440×1150 GIF다. 3고유개발장면×KEEP/FOLLOW6주행이며
  두 조건 모두4목표·2충돌이다. 새 정책/학습/평가 결과를 생성하거나 이전18파일을 삭제하지 않았다.
- `scripts/render_sac_evaluation.py`: 앞으로의 기본 변환은 Rule/SAC2열6개만 생성한다.
  실행 당시 모델/원본 검증과 예전 기록의보존 증거는 유지한다. 이번에는 실제6개GIF를
  재렌더하지 않고 기존2열영상을 재사용했다. preflight로6개모두2episode pairing을 확인했다.
- `scripts/update_sac_dashboard.py`: 코드·보고서·관련 실제 프로세스를 읽어
  `outputs/sac_dashboard_project/current.json`을 원자적으로 갱신하는 일회성 수동 명령.
  브랜치/HEAD/미커밋·5행동 코드 존재·검증보고서/현재소스일치·프로세스·KST시각을 기록한다.
  학습·평가·웹 서버를 시작하지 않는다. 보고서가 PASS여도 synthetic검증을 학습 성능으로
  재분류하지 않고 소스가 달라지면 이전코드의 기록으로 표시한다.
- 웹 상단에 `지금 진행하는 개발`을 추가했다. 현재5행동 확장 코드가 작업 트리에 있으나
  실행/학습/성능검증 보고서가 확인되지 않은 상태와, 아래 완료된KEEP/FOLLOW 모델의
  성능을 분리했다. 개발기록은 명시한시각의snapshot이며 실험API의5초갱신과 구분한다.
  실행없는 완료실험에서 “화면을 닫아도 학습중”이라는 고정 안내도 제거했다.

## 확인한 현재 상태와 근거

21:18:39 KST snapshot: 관련 학습/평가/변환 프로세스0, 기존사용자 웹PID3750128 유지.
`configs/experiments/sac_five_behavior_v1.json`은 `IMPLEMENTED_NOT_EXECUTION_VERIFIED`다.
`scripts/sac_five_behavior.py`에는 사용자 수동verify/inventory, 별도환경/관측/수집/보상/
mode-balanced replay 코드가 있다. 새5행동 정책이 학습돼 있다는 증거는 없었다.
이번 작업은 이 파일을 읽기만 했고 테스트/구현 완료나 성능을 대신 인증하지 않는다.
아직 없는 `docs/architecture/five-behavior.md` 조회는 실패했으며 소스/설정으로 확인했다.

선택한 기존실험은 로컬 `outputs/sac_hybrid_pilot1000_20261122/`다.
after learner SHA `bec9a25c558988e364e6b14c1cc01cda34a435058b592cbd5aacf1af3579659c`.
seed0·새수집5,000+SAC1,000update·총6,000전이·BC0/teacher0의완료기록이며
검사/PD와기존Rule기록의평가시점 검증은 [이전기록](sac-rule-before-after-gifs-20261122.md)을 따른다.
현재 별도로 변경되는5행동 작업 트리를 이 모델의 실행 코드나 새로운 성능으로 취급하지 않는다.

## 실제 검증

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python -m pytest -q \
  tests/training/test_sac_project_status.py \
  tests/visualization/test_sac_evaluation_media.py \
  tests/visualization/test_sac_gif.py \
  tests/training/test_sac_hybrid_dashboard.py \
  tests/training/test_sac_evaluation_progress.py
node --test tests/web/test_sac_dashboard.cjs
python scripts/update_sac_dashboard.py
```

38pytest·17Node 통과. 코드 존재/미검증 구분, synthetic PASS의 성능 오표시 방지,
소스 변경 후 이전 검증 구분, 정확한 모델/동일cohort의2조건만 노출, 이전기록 보존을 확인했다.
새5행동 자체의 시뮬레이터/학습 검증은 미실행이며 웹 작업의 검증과 구분한다.
compile/JS syntax/diff check 및 기존모델의6개2열변환preflight 통과.

기존사용자 서버8765에 브라우저로 접속해2카드각4/6·6영상선택·이미지1440×1150·
GIF/PNG/출처링크200·5초갱신시이미지보존·FOLLOW각2/3·Rule대비변화량·개발기록표시·
학습전후메뉴없음·390px화면overflow0·JSerror0을 확인했다. 서버 시작/재시작0.
로컬 `outputs/sac_evaluation_gifs_20261122/two-policy-browser.json`,
`two-policy-{tests,node,browser}.log`, `two-policy-{overview,video,mobile}.png`에 보존했다.

## 사용과 다음

[웹 비교 영상](http://localhost:8765/?run=sac_hybrid_pilot1000_20261122#videos)을 새로고침한다.
현재2열영상은이미있으므로 재평가/재학습할필요가없다. 다음학습후에는 기존evaluate가
평가→2열GIF→웹등록으로 이어지고, 저장주행만 변환할때는render-gifs를 쓴다.
코드개발/검증후상단의개발snapshot을갱신하려면 `python scripts/update_sac_dashboard.py`.
학습/평가/웹은 사용자가 직접 실행하며 이번작업의새학습/평가/변환/서버/커밋/푸시는0이다.

다음은 별도5행동 코드의 실행검증·장면적격성·학습연결을 실제 증거로 확인하는 것과
기존KEEP/FOLLOW 정지출발 실패를분석하는 것이다. 이번웹수정으로 그 범위의완료를 주장하지 않는다.
21:22 KST 개발snapshot도 같은 상태로 갱신했다. 노션 첫화면/01결정/02구현/04다음작업을
최신2조건비교와개발/실험구분으로 갱신하고 저장후4페이지를 다시읽어 제목각1회·기존본문/
5행동기준 보존·명령/38pytest/17Node 반영을 확인했다.
`outputs/sac_evaluation_gifs_20261122/two-policy-notion-verification.json`에 확인 결과를 저장했다.

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4)
- [01 결정](https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525)
- [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802)
- [04 재현·다음](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)
