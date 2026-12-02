# Rule-Based와 SAC 7후보 학습 전·후 비교 GIF

2026-11-22 KST. GIF 변환·명령어·웹 구현 및 확인, 완료 시 기록.
branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`·미커밋. 커밋·푸시0.
사용자 미추적 `AGENTS.md`와 기존 미커밋 변경을 보존했다.

## 사용자 확정과 이번 범위

사용자는 **횡방향 후보7개 확장은 확정**이며, 확장 이후의 학습 전·후 정책이
Rule-Based와 비슷하거나 나아졌는지 GIF로 판단하려는 요청임을 바로잡았다.
따라서 기본 비교를 **Rule-Based / 학습 전 SAC 7후보 / 학습 후 SAC 7후보**로 맞췄다.
기존 raw 출력/adapter 진단은 보존하되 이번 주 비교로 내세우지 않는다.
후보 수 확정은 안정 정책 확보나 모든 복구 세부 설정의 성능 승인을 뜻하지 않는다.
이번 작업은 보상·검사·PD·learner·후보 선택 설정을 바꾸지 않았다.

이번에는 저장된 episode/check JSON을 전경에서 영상으로 변환했다.
새 학습·SAC/Rule-Based 재평가·웹 서버 시작/재시작은0이다.
사용자가 실행한 기존 웹PID3750128을 유지했다.
처음 raw/adapter 중심으로 구성한 변환은 사용자 정정 후 자체 렌더러PID3761737만
중단했다. 부분5개는 `gif-work/`에 남고 웹에는 등록하지 않았다. 수정한 요청의
18개만 검증해 공개 디렉터리에 등록했다. 이 오류와 수정은 학습 결과 변경이 아니다.

## 저장 결과와 비교 조건

로컬 `outputs/sac_hybrid_pilot1000_20261122/`의 학습과 비교 평가는 이미 완료됐다.
seed0·새 자기경험5,000개 후 새SAC1,000update·총6,000유효전이·BC0/teacher0.
actor-only transfer이며 critic/target/optimizer/alpha/replay는 새 초기화한 실행이다.
학습 전은 기존10,000회 actor를 이전한 시점으로, 미학습 모델이 아니다.

- before learner: `f5b5392e682007ebac2d8ae1051a4eb528548276ad3742bb45520eaecedafe56`
- after learner: `bec9a25c558988e364e6b14c1cc01cda34a435058b592cbd5aacf1af3579659c`
- runtime code: `2ab359ded3437e915a8a2c2c750205f90c6531db58be994eaa3bf0e42be60e90`
- manifest: `outputs/sac_readiness_20261116/inventory/eligible_manifest_reset_v2.json`,
  SHA `1f254359864bff2bc610497f5c78430b91433bb88302c1931daec9056c48257f`
- selector: `configs/experiments/sac_fan_adaptive_v5.json`,
  SHA `edafe217fae20fc27a552b286f6b5f267efa1f2b09cec8700a5350e74c01b8f1`, override 없음.

14job/24episode는3고유 개발 validation 장면×KEEP/FOLLOW×학습전후×adapter유무다.
이번 주 비교는 각 조건당 같은6주행이며18개의 독립 장면이 아니다.
장면은 `8b4c1e7e09f5f4c3`, `83c142d159860844`, `8dd5939855c15b3f`다.
고정된 장면/설정이며 PPO 연결·MERGE/AVOID/STOP·독립 test는 이번 범위 밖이다.

Rule 기준은 로컬 `outputs/sac_rule_baseline_current_20261120/captures/`의 기존 기록이다.
6개의 동일 scene/provider/seed·초기 frame·지도 및 저장 episode SHA를 확인했다.
Rule 기록 당시 전체 code SHA는
`96fa1d625b0d8525b1de6de05a12cc132721a03ee47eb51dff3d6e25f02e30ef`로 SAC와 다르다.
다만 계약·환경·검사·PD·보상·FrenetTeacher의 공통11파일은 기준 기록의 frozen SHA와
현재 파일이 정확히 같다. 전체 소스가 모두 같다고 해석하지 않는다.
기준 보고서 전체16주행의 결과와 이번에 고른6주행의 결과도 섞지 않는다.

| 조건 | 목표/충돌 (각6episode) | 전체tick | 거절tick | 제동tick | 정지tick | 평균 보상 |
| --- | --- | --- | --- | --- | --- | --- |
| Rule-Based 기존 기록 | 4 / 2 | 509 | 108 (21.22%) | 100 (19.65%) | 134 (26.33%) | -6.681904 |
| 학습 전 SAC 7후보 | 4 / 2 | 556 | 80 (14.39%) | 75 (13.49%) | 29 (5.22%) | -6.670156 |
| 학습 후 SAC 7후보 | 4 / 2 | 557 | 93 (16.70%) | 87 (15.62%) | 44 (7.90%) | -6.693192 |

**이번1,000회 학습의 새로운 성공 증거는 없다.** 학습 후 거절·제동·정지가 학습 전보다
늘었다. 두 이동 장면4주행은 목표 도달, 정지출발 장면 KEEP/FOLLOW는 세 조건 모두
충돌이다. Rule보다 일부 tick 비율이 낮아도 모든 주행 지표의 우위를 입증하지 않는다.
Rule은 정지 상태에 머물고, SAC는 재출발하지만 나중에 충돌하는 차이를 영상으로 확인할
수 있다. 주변 차량은 ego에 반응하지 않는 기록 재생이며 작은 개발 집합의 성능이다.
실패 원인의 확정·추가 정책 수정·추가 학습은 이번에는 수행하지 않았다.

## 구현과 영상

- `scripts/render_sac_evaluation.py`: saved episode만 읽어 pairing/출처를 확인하고 변환한다.
  같은 물리 시각·공통 camera로2열/3열 비교, 종료 후 held 표시. 원본 좌표를 수정하지 않는다.
  source/model/config/manifest/변환 코드 fingerprint·전체 GIF decode/시간/크기·파일 SHA를
  확인한 뒤 atomic 등록하며 중단된 부분 산출물은 웹 밖에 둔다. 동일 입력은 검증 후 재사용한다.
- `src/visualization/sac_gif.py`, `sac_evidence.py`, `sac_rollout.py`:3열 지원·프레임 진행 callback·
  공통 pairing을 분리했다. offline 변환 경로에 simulator/JAX 로딩이 필요하지 않다.
  7개 후보·거절/미검사/첫 유효 채택·실제 제어 경로·거절 이유·속도·제동과 실제 궤적을 표시한다.
  저속 복구의 원래 SAC 출력은 별도 inset으로 남긴다. 첫 유효 후보를 Q 최적으로 부르지 않는다.
- `scripts/train_sac_hybrid_pilot.py`: `evaluate` 완료 후 GIF→웹 등록, `render-gifs` 변환 전용,
  `--no-gifs` 평가 전용, `--gif-stride` 기본2, 선택적 `--rule-reference`.
  실행 환경은 plan에 기록된 Python을 사용하며 GIF 실패와 평가 COMPLETE를 분리한다.
- `scripts/sac_evaluation_progress.py`:평가 이후 GIF 영상/프레임·경과/남은시간도 모니터한다.
- `web/sac_dashboard/app.js`, `index.html`:모델 SHA가 맞는 media manifest만 연결하고 기본
  성능3카드와 영상3열을 Rule/before7/after7로 정렬한다. 비교 종류·장면 선택·PNG·원본
  출처·복사 명령을 제공하며5초 갱신 때 같은 GIF를 다시 시작하지 않는다.
  기존 사용자 서버의 `/media`를 사용하므로 서버 재시작은 하지 않았다.

산출물은 모두 **로컬**이다.

- `outputs/sac_hybrid_pilot1000_20261122/visualization/media.json`
- `visualization/comparison-b7df0f999087/`: GIF18개 + PNG18개 + 출처 JSON18개.
  3열6개(2160×1150), 학습 전후2열6개, Rule/학습후2열6개(1440×1150).
  전체1,107프레임·기본1배 물리 재생+마지막1.5초 유지, GIF 합117,397,134bytes.
- `gif-progress.json`: COMPLETE·18/18영상·1,107/1,107프레임, 실제 변환 경과481.27초.
- `outputs/sac_evaluation_gifs_20261122/`:로그·검증·웹 desktop/mobile screenshot.

## 실제 실행과 검증

```bash
python scripts/render_sac_evaluation.py \
  --output outputs/sac_hybrid_pilot1000_20261122 --stride 2
python scripts/train_sac_hybrid_pilot.py render-gifs \
  --output outputs/sac_hybrid_pilot1000_20261122
python scripts/train_sac_hybrid_pilot.py evaluate-status \
  --output outputs/sac_hybrid_pilot1000_20261122
```

첫 명령으로18개 완료, 두 번째로18개 SHA 검증/재사용을 실제 확인했다. 재평가는0.
세 번째는 GIF COMPLETE·100%·18/18·1,107/1,107·경과8:01·ETA0을 표시했다.
변환과 캐시 재사용 확인 시 core SHA를 파일에서 재계산해 기존 실행과 일치했고,
learner/원본 기록도 출처 SHA로 검증했다. 이후21:04 정리 때 환경/지도 파일의 별도
미커밋 변경을 감지했다. 이 파일은 이번 시각화 작업에서 수정하지 않았으며 보존했다.
그 시점 현재 core는 `bc0458fbdfc588f732f43ad139dca1265c501418558838a5ee2883e5d93c9b8e`로
바뀌어 평가 당시 코드와 구분한다. 따라서 현재 작업 트리 전체와 평가 실행의 동일성을
최종 상태로 주장하지 않는다. 생성된 GIF의 평가 시점 source/model fingerprint는 유지한다.
완료된 export의 원본 입력·두 모델·manifest·공통파일·signature 증거를 재확인한 경우에만
그 보존 증거로 후속 변환을 허용하도록 보완했다. 변경된 원본/모델/위조 signature는 거절한다.
후속 preflight는18영상 준비를 통과했으며 새 주행·재렌더는 하지 않았다.

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python -m pytest -q \
  tests/visualization/test_sac_evaluation_media.py \
  tests/visualization/test_sac_fan.py tests/visualization/test_sac_gif.py \
  tests/training/test_sac_evaluation_progress.py \
  tests/training/test_sac_hybrid_pilot_readiness.py \
  tests/training/test_sac_hybrid_pilot_plan.py \
  tests/training/test_sac_hybrid_dashboard.py
node --test tests/web/test_sac_dashboard.cjs
```

56pytest·16Node 통과, compile/JS syntax/diff check 통과. Node는 기존 Playwright의 실행파일을 사용했다.
테스트의 가짜14job→GIF 호출·완료 평가 재사용·모델/출처 불일치 거절과 실제2frame GIF를
이번 학습/주행 성능 평가로 세지 않는다. 새 coordinator의 실제 GPU 평가→GIF 전 과정은
사용자 직접 실행 원칙에 따라 미실행이며 모의 연결과 실제 저장-record 변환을 구분한다.

기존 `http://localhost:8765`에 headless browser로 접속했다(웹 서버 추가 시작0).
3조건 카드 각4/6·3열 기본 영상6개·학습전후6개·Rule후6개·전체18개, 이미지 실제크기,
FOLLOW필터 각2/3, 원본GIF/PNG/출처 링크200,5초 poll 이미지 보존, CLI3종 표시,
390px 화면 overflow0·JS pageerror0을 확인했다. 첫 QA의 CSP 문자열평가·선택 유지로 인한
예상 크기·절대 URL 합치기는 QA 스크립트 문제로 수정한 후 최종 통과했다.
`browser-check.json`·`tests-final.log`·`node-tests.log`·`cli-cache-check.log`에 보존했다.

## 사용 및 다음 작업

[현재 비교 영상](http://localhost:8765/?run=sac_hybrid_pilot1000_20261122#videos)을 열고
한 번 새로고침한다. `이번 실험 → Rule-Based / 학습 전 / 학습 후`가 기본이다.
앞으로 사용자가 `evaluate --output <새 완료 학습 폴더>`를 실행하면 평가·GIF·웹 등록이
이어진다. 이미 완료된 이번 결과는 `render-gifs`만 쓰면 된다. 모니터는
`evaluate-status --watch --output <폴더>`이며 Ctrl+C는 모니터만 끝낸다.

다음은 고정된7후보 조건에서 정지출발의 첫 거절·복구·제동·후방 충돌 시점을 비교하고,
학습 후 지표 악화와 actor 행동/실제 경험의 관계를 좁혀 수정 대상을 정하는 것이다.
사용자가 별도로 확정한5행동 운전 기준은 보존하며 이번 작업으로 나머지 행동 지원을
완료했다고 주장하지 않는다. 새 학습/평가/서버와 커밋/푸시는 사용자가 직접 지시한다.

21:07 KST 기준 노션 기존01/02/03/04와 첫 화면에 확정 구성·구현·결과·재현을 기록하고
저장 후5페이지를 다시 읽어 반영·과거 기록/사용자5행동 기준 보존·신규 제목 중복0을 확인했다.
`outputs/sac_evaluation_gifs_20261122/notion-verification.json`에 확인 결과를 저장했다.
원격에 GIF를 업로드한 것은 아니다. 수정한 기존 페이지:

- [첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4)
- [01 결정](https://app.notion.com/p/41c7bb22b0b7815b9c72c08c33314525)
- [02 구현](https://app.notion.com/p/41c7bb22b0b781c7af98cfeebff5c802)
- [03 결과·136절](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1)
- [04 재현·다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)
