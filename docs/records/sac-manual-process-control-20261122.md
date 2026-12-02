# 웹 포트 충돌 해결과 사용자 직접 실행 원칙

2026-11-22 KST. 사건 확인·기존 웹 종료20:00, 코드 검증20:02.
branch `feature/yuntae-sac-training`, 기준 HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447`·미커밋·커밋/푸시0.
사용자 `AGENTS.md`와 기존 변경은 보존했다.

## 사용자 확정

웹·학습·평가는 사용자가 터미널 명령으로 직접 실행한다.
사용자의 명시적 실행 요청 전에는 에이전트가 이 프로세스를 시작하거나 백그라운드에 남기지 않는다.
이번 작업에서도 새 웹 서버·학습·평가 프로세스를 시작하지 않았다.

## 실제 원인과 조치

사용자가 실행한 `python scripts/serve_sac_dashboard.py`는 이미 사용 중인8765포트에서
`OSError: [Errno 98] Address already in use`로 실패했다.
`ss -ltnp 'sport = :8765'`에서 PID3476254가127.0.0.1:8765를 점유했고,
`curl --max-time 5 -i http://127.0.0.1:8765/api/runs`는HTTP200과 두실험 목록을 반환했다.
서버가 죽은 상태가 아니라 이전에 에이전트가 띄운 서버와 중복 실행한 상황이었다.

기존 `outputs/sac_hybrid_web_20261122/deployment-review.json`의 new_web_pid3476254,
프로세스 cmdline과 cwd가 이 저장소 서버임을 확인한 후 해당 웹PID만SIGTERM으로 종료했다.
이후 `ss`에서8765 listener가 없는 것을 확인했다. 새 서버를 시작하지 않았다.
사용자가 실행한 평가PID3747664/start_ticks90835921은 전후 모두 live였고,
첫 job `before-unadapted`의 자식PID3747686도 유지됐다. 평가를 재시작하거나 중단하지 않았다.

## 구현과 검증

- `scripts/serve_sac_dashboard.py`: EADDRINUSE는 포트·브라우저주소·직접 다른 포트를
  지정하는 명령을 안내하고 exit2로 끝낸다. 기존 서비스를 자동 종료하지 않는다.
  다른 OSError는 원인을 숨기지 않는다.
- `tests/training/test_sac_dashboard_startup.py`: 실제서버 대신 생성자 stub으로8765/8766
  충돌과 다른 시작 오류를 검증했다. 실제 background 서버·브라우저는 새로 시작하지 않았다.
- `PYTHONPATH=. python -m pytest -q tests/training/test_sac_dashboard_startup.py`:
  3passed. `python -m py_compile scripts/serve_sac_dashboard.py`, `git diff --check` 통과.
  기존28pytest·Node15·browser 검증은 과거 결과이며 이번 재실행으로 세지 않는다.

## 현재 학습·평가 상태와 다음 작업

20:00~20:02 읽은 본학습 report는 COMPLETE, 새유효전이6,000개/수집5,000개,
새SAC1,000회, BC0/teacher0이었다. 이는 사용자 실행의 저장된 완료 결과이며 정책 성능 입증은 아니다.
평가는 사용자가 직접 시작한 RUNNING·첫 before-unadapted·완료job0/14였다.
진행은 `outputs/sac_hybrid_pilot1000_20261122/evaluation-progress.json`과 job.log에서 확인한다.

웹은 사용자가 아래 명령을 별도 터미널 하나에서 실행하고 브라우저 주소를 연다.

```bash
conda activate its-merge
python scripts/serve_sac_dashboard.py
```

[현재 실행 웹](http://localhost:8765/?run=sac_hybrid_pilot1000_20261122).
사용자가 서버를 새로 시작하기 전에는 접속 완료로 보고하지 않았다.
후속 확인에서는 새 웹PID3750128이8765를 사용했고 cmdline과 API HTTP200을 확인했다.
에이전트는 새 서버를 시작하지 않았으며, 사용자의 재실행 결과를 읽기 전용으로 확인했다.
평가도 같은 부모PID3747664로 이어졌고 후속 관찰에서는3/14job 완료였다.
사용자 평가가 끝난 후 주행 결과를 확인하며 안정정책·독립test·5행동 전체 지원 여부는 별도다.

노션 기존01에 운영 원칙, 홈/04에 학습 완료·사용자평가중·수동웹 실행,02에 오류·구현·검증을
갱신하고 모두 다시 읽어 운영 원칙·현재 상태·이전 기록 보존을 확인했다.
