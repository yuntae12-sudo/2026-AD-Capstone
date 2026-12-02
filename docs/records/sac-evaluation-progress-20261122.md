# 비교 평가 명령의 실시간 진행률·시간 표시

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. `${CONDA_BASE}`는 `conda info --base`로 확인한 base 설치 경로다.

2026-11-22 KST. 구현/검증20:07 이후, 기존 평가 읽기 전용 snapshot20:18.
branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`·미커밋·커밋/푸시0.
사용자 `AGENTS.md`와 기존 변경을 보존했다.

## 요청과 실행 범위

사용자가 학습 완료 후 비교 평가도 명령 한 번으로 시작하고 터미널에서 진행률·경과 시간·
예상 남은 시간을 확인하도록 요청했다. 여기서 시작하는 작업은 비교 평가이며 새 학습이 아니다.
웹·학습·평가를 사용자가 직접 시작한다는20:00 원칙은 유지한다.
이번 개발에서는 새 본평가·학습·웹·브라우저 서버를 시작하거나 기존 평가를 재시작하지 않았다.

## 변경과 이유

- `scripts/sac_evaluation_progress.py`: 표준 라이브러리만 사용하는 조회·시간 추정·터미널
  출력 모듈. 저장된 plan/report에서 작업 수와 완료 주행 수를 읽고 진행 막대/%/경과/ETA를
  만든다. 실제 터미널은 같은 화면을 갱신하며 리디렉션 출력에는 ANSI를 넣지 않고
  카운터 변화 또는5초마다 일반 텍스트를 쓴다.
- `scripts/train_sac_hybrid_pilot.py::evaluate`: 사용자 실행 시 자식을 전경에서 기다리며
  약1초마다 진행을 읽어 화면과 `evaluation-progress.json`에 기록한다. 기존 job별 로그는
  유지한다. 시작/경과/남은시간·주행 카운터·job별 소요시간을 추가했다.
- 같은 스크립트의 `evaluate-status [--watch]`: 이전 버전으로 이미 실행 중인 평가도
  재시작 없이 읽는 전경 모니터. `--watch`는1초 간격이고 Ctrl+C는 모니터만 끝낸다.
  실행·프로세스 종료·평가 파일 수정은 하지 않는다. 기존 `status`에도 평가 요약이 나온다.
- 첫 주행 전 ETA는 계산 중이다. 이후 `경과 시간 / 완료 주행 수 × 남은 주행 수`의 추정이며,
  모델 초기화·장면/정책별 길이·검사 비용 차이로 변한다. 예약된 종료 시간으로 보지 않는다.
- 총14job 중 unadapted2job은 각각6주행, 나머지12job은 각각1주행으로 총24주행이다.
  작업과 주행 분모를 분리하고 현재job 안의0~6주행 진행도 표시한다. 이는3고유 개발장면×
  KEEP/FOLLOW×학습전후×복구유무의 반복이며24개 독립 장면이 아니다.
- 중복 실행은 실제 PID/시작정보로 거절한다. 기존 부분 결과/로그는 이전 progress를
  덮어쓰기 전에 검사한다. 완료 결과는 같은 모델/manifest일 때만 조회한다.
  실패/중단 시 이 명령이 만든 자식만 정리하며 다음 job을 시작하지 않는다.
- 조정기의 progress 저장은 표준 라이브러리 writer를 사용한다. 평가 자식은 저장된 plan의
  기존 Python과 명령을 그대로 사용한다. 모델·행동·보상·검사·PD나 실제 평가 코드는 수정하지 않았다.

## 실제 확인과 검증 범위

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python -m pytest -q \
  tests/training/test_sac_evaluation_progress.py \
  tests/training/test_sac_hybrid_pilot_readiness.py \
  tests/training/test_sac_hybrid_pilot_plan.py \
  tests/training/test_sac_hybrid_dashboard.py
```

최종32pytest 통과. 가짜 자식/임시 보고서로14job/24주행 완주, 중간0~6주행 표시, ETA 계산/
초기 미추정, 모델/학습보고서 보존, 중복/부분 결과 거절, 다른 모델 완료 결과 재사용 금지,
오류 시 후속 실행 중단, 중단 시 자기 자식만 정리, watch 중단 시 읽기 전용 상태를 검증했다.
실제 GPU 평가 루프를 새 실행한 검증으로 세지 않는다. compile/문서 링크/diff check를 확인했다.

base Python에서도 다음 단일 조회를 실행했다(새 평가를 시작하지 않음):

```bash
"${CONDA_BASE}/bin/python" scripts/train_sac_hybrid_pilot.py evaluate-status \
  --output outputs/sac_hybrid_pilot1000_20261122
```

20:18의 실제 사용자 평가 snapshot은 RUNNING·19/24주행(79.17%)·9/14job,
현재 `after-hybrid-8b4c1e7e09f5f4c3-fixed_follow`의0/1주행이었다.
경과 약22분7초·예상 남은 약5분49초였으며 관찰 시점의 추정값이다.
사용자 부모PID3747664/시작정보는 유지했고 새 평가를 시작하지 않았다.
`outputs/sac_evaluation_progress_20261122/current-monitor.txt`와 `review.json`에 보관했다.

실행 중 평가의 core runtime SHA는 학습 report의
`2ab359ded3437e915a8a2c2c750205f90c6531db58be994eaa3bf0e42be60e90`와 같았다.
저장된 학습 후 learner SHA
`bec9a25c558988e364e6b14c1cc01cda34a435058b592cbd5aacf1af3579659c`와,
완료된 job의 실제 평가 스크립트 SHA도 그대로임을 확인했다.
훈련 실행 당시 runner SHA와 이번에 수정한 runner SHA는 서로 다른 기준이며 기존 report를
새 코드 실행 결과로 바꾸지 않았다.

## 사용 방법과 한계

다음 새 평가부터는 기존 명령 한 번으로 진행 화면이 자동 표시된다.

```bash
conda activate its-merge
python scripts/train_sac_hybrid_pilot.py evaluate \
  --output outputs/sac_hybrid_pilot1000_20261122
```

위 출력의 현재 평가는 이미 사용자 실행 중이므로 이 명령을 중복 실행하지 않는다.
이미 실행 중인 구버전 부모는 새 코드로 바뀌지 않는다. 지금은 별도 터미널에서:

```bash
python scripts/train_sac_hybrid_pilot.py evaluate-status --watch \
  --output outputs/sac_hybrid_pilot1000_20261122
```

기존 프로세스는 끝난 뒤 시간 정보를 저장하지 않았으면 단일 조회에서 경과 시간이 미기록일 수 있다.
실행 중부터 붙은 monitor는 관찰한 경과 시간을 화면에 유지한다. 새 evaluate는 완료 후에도
시간 필드를 저장한다. ETA는 대략적인 추정이며 주행 성공률이나 성능 개선을 뜻하지 않는다.
새 coordinator의 실제 모델 평가 실행은 사용자 직접 실행 원칙에 따라 이번에는 미실행이다.

노션 기존02에 구현/검증,04에 기존 평가를 재시작하지 않는 모니터 명령과 현재 상태를 갱신하고
저장 후 두 페이지를 다시 읽어 실제 명령·32pytest·사용자직접실행 범위·이전 본문 보존·
신규 기록 중복 없음을 확인했다. 로컬 `outputs/sac_evaluation_progress_20261122/notion-verification.json`에 보관했다.
