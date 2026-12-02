# SAC 결과를 웹에서 보고 터미널에서 실행하기

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다.

저장소 폴더에서 실행한다. 웹은 로컬 `outputs/`의 기존 기록을 읽으며,
학습·보상·안전검사·PD를 변경하거나 자동으로 학습을 시작하지 않는다.
현재 지원하는 결과 형식은 matched context-continuation 실험과 아래 수동 실행이다.
모든 과거 SAC/PPO 실험 형식을 지원하는 범용 추적기는 아니다.

## 1. 웹 열기

```bash
conda activate its-merge
python scripts/serve_sac_dashboard.py
```

브라우저에서 **http://localhost:8765** 를 연다. WSL에서 실행했다면 같은 PC의
Windows 브라우저에서 연다. 웹 서버는 `127.0.0.1`에만 바인딩한다.
다른 컴퓨터의 브라우저로 보려면 SSH 포워딩을 사용한다.

```bash
ssh -L 8765:127.0.0.1:8765 <사용자>@<학습-PC>
```

포트가 사용 중이면 `python scripts/serve_sac_dashboard.py --port 8766`으로 실행한다.
웹 서버는 Python 표준 라이브러리만 사용하며 별도 npm 설치·빌드가 없다.
웹 터미널의 Ctrl+C는 웹만 종료하고 학습에는 영향을 주지 않는다.

화면에서 확인할 수 있는 항목:

- 후보/대조군 추가 학습량·진행률·실제 프로세스 상태·평가 진행 수, 5초 갱신.
- 전체/KEEP/FOLLOW별 목표 도달·충돌 종료·거절·제동·정지·평균 보상.
- Actor/Q loss·alpha·Q/TD target 기록의 구간 평균 그래프(최대250점).
- 장면별 종료와 거절 이유, 저장된 주행 GIF, 평가 JSON과 최근 로그.
- 현재 실험의 원본1,000 모델로 다시 시작하는 `plan`/`run` 명령 복사.

첫 화면은 **현재 주행 판단 → 지금 할 일 → 비교 대상 설명 → 학습 진행률** 순서다.
목표 도달/충돌 횟수와 평가 완료 여부로 문구를 계산하며, 학습 완료나 loss만으로
안정 정책을 선언하지 않는다. 중단된 프로세스는 로그 확인을 다음 작업으로 표시한다.
첫 표는 이번 SAC들과 기존 Rule 참조를 보여주고, 이전1,000 결과는 체크박스로 펼친다.
이전 후보와의 변화량은 양쪽 평가가 완료되고 scene/provider 목록이 같을 때만 표시한다.
표의 KEEP/FOLLOW 필터는 카드와 변화량에도 함께 적용된다.

영상은 기본적으로 **이번 실험**만 보여준다. 아직 없으면 대기를 표시한다.
`이전 1,000회 실험`을 선택하면 과거 영상임을 명시하고 한 영상씩 선택해 재생한다.
그래프/원본 보고서/로그/새 학습 실행 설명은 필요할 때 펼쳐 본다.
터미널 메뉴의 첫 명령은 **현재 학습을 확인**하는 명령이며 새 학습 명령과 구분한다.
수동 실행 형식은 상태 JSON을 watch로 확인하고, 원래 matched 실험은 진행률 모니터를 쓴다.

이전1,000회 결과와 Rule-based 참조는 **재사용**으로 표시한다. 이번 실험 GIF가
아직 없으면 대기로 표시하고 이전 영상을 별도 구분한다. 독립 test가 아닌 반복 개발
8장면×KEEP/FOLLOW16회다. 미평가는0% 대신 `—`로 표시하며 일부 완료한 평가는
`PARTIAL / WAITING`이다. 학습100%나 작은 loss가 안정 정책을 뜻하지 않는다.
충돌 열은 보고서의 **종료 사유** 기준이다. 별도 event collision/offroad 및 추종 RMS
후처리와 구분한다. 그래프의 첫1,000회는 물려받은 기록이며 새 업데이트로 세지 않는다.

## 2. 새 실행의 계획만 확인하기

현재 원본 실험을 preset으로 사용한다. 이 명령은 GPU 학습이나 결과 폴더 생성을 하지 않는다.

```bash
python scripts/sac_experiment.py plan \
  --preset outputs/sac_refresh_matched10000_20261121 \
  --arm both --updates 10000 \
  --output outputs/manual_sac_01
```

출력에서 시작 모델·checkpoint·manifest·실제 실행 명령을 확인한다.
`--arm candidate`, `--arm control`로 한 방식만 실행할 수도 있다.
기본 `both`는 후보 다음 대조군을 순서대로 실행한다.

**지원 범위:** 완료된 원본1,000회 모델에서 부모 가중치/optimizer/replay/RNG와
수집 상태를 복원한 후 **총10,000회 이내**로 이어가는 기존 학습기다.
`--updates 10000`은 새10,000회가 아니라 기존1,000+새9,000이다.
최종10,000 모델에서 추가10,000회로 연장하는 기능과 fresh seed 생성은 지원하지 않는다.
seed·수집방식·평균 구조는 원본을 따른다. 현재 preset의 B-f64 평균은 비교 실험으로
허용된 구조이며 규약의 기본 구조로 채택됐다는 뜻은 아니다.

## 3. 학습·감사·평가 실행하기

현재 비교와 대기 중 후속 분석이 모두 끝난 뒤 `plan`을 `run`으로 바꾼다.

```bash
python scripts/sac_experiment.py run \
  --preset outputs/sac_refresh_matched10000_20261121 \
  --arm both --updates 10000 \
  --output outputs/manual_sac_01
```

각 방식마다 **학습 → 실제 경험·저장 감사 → 개발 validation**을 실행한다.
중간 단계가 실패하면 다음 단계를 실행하지 않는다. 동일 출력 폴더 덮어쓰기와
기록된 실행 중 실험/후속 worker가 있으면 시작을 거절한다. 이 도구 사이에는 파일 잠금도
적용한다. 별도 터미널에서 원래 학습 스크립트를 직접 시작하는 경쟁까지 막지는 않는다.

새 실험은 웹 목록에 최대30초 안에 나타난다. 웹에서 실험을 선택한다.
`COMPLETE_PENDING_REVIEW`는 실행 완료이며 정책 채택·안정 주행 확보를 의미하지 않는다.
수동 도구는 기존 실험에만 예약된 Q/MC·실패분석·GIF worker를 복제하지 않는다.
그 분석·GIF의 별도 실행 연결은 이 도구의 범위 밖이다.

로그는 다음처럼 본다. 실제 파일명은 arm과 총 update 예산을 따른다.

```bash
tail -f outputs/manual_sac_01/candidate-train10000.log
cat outputs/manual_sac_01/status.json
```

오래 실행할 경우 이미 설치된 tmux를 사용할 수 있다.

```bash
tmux new -s sac-manual
# 세션 안에서 conda activate its-merge 후 위 run 명령 실행
# Ctrl+B 다음 D로 분리
tmux attach -t sac-manual
```

학습 실행 터미널에서 Ctrl+C를 누르면 현재 자식 프로세스까지 중단하고
`STOPPED`를 기록한다. **최종 저장 전 중단한 학습의 중간 checkpoint 재개는 지원하지
않는다.** 실패 원인을 확인하고 새로운 출력 폴더에서 실행한다. 기존 결과는 보존한다.

## 4. 화면이 갱신되지 않을 때

웹 서버 터미널이 살아 있는지, 주소/포트가 맞는지 확인한다. 화면의 연결 끊김 안내는
마지막 데이터가 이전 시점임을 뜻한다. `RUNNING` 기록만 남고 PID/start_ticks가
일치하지 않으면 실행 프로세스 없음으로 표시한다. 기록 파일을 고쳐 재시작하지 않는다.

검증 명령:

```bash
PYTHONPATH=. python -m pytest -q tests/training/test_sac_dashboard.py
node --test tests/web/test_sac_dashboard.cjs
```

이 테스트는 집계/부분 기록/경로 제한/실행 단계 중단을 검증한다. 실제 GPU 학습의
성능 검증은 별도의 학습/평가 결과로 판단한다.
Node는 화면 판단 로직 테스트에만 필요하며 웹 서버 실행에는 필요하지 않다.
웹 코드 업데이트 후에는 웹 서버만 Ctrl+C로 종료해 같은 명령으로 다시 실행하고
브라우저를 새로고침한다. 이 동작은 별도 실행 중인 학습 프로세스를 중단하지 않는다.

## 5. 부채꼴 후보와 채택 경로 보기

연결된 진단 영상이 있으면 `주행 영상`에서 `7개 부채꼴 진단`을 기본으로 표시한다.
`7개 부채꼴 비교 보기` 버튼으로도 전환할 수 있다. 왼쪽은 원래 SAC 평균,
오른쪽은 같은 가중치에 부채꼴 후보를 적용한 진단이다.

- 보라색 굵은 선: 채택된 첫 유효 후보.
- 빨간 선: 실제 검사에서 거절된 후보.
- 회색 점선: 조기 선택으로 검사하지 않은 후보. 통과한 것으로 표시하지 않는다.
- 주황 점선: 실제 제어에 사용한 경로. fan 후보가 전부 실패하면 기존 제동/재사용 경로일 수 있다.

아래 확대도에는 총7개 후보, 검사 개수, 후보 번호와 횡변위를 표시한다.
`채택 순간 확대 PNG`로 정지 화면도 확인할 수 있다. 선택 규칙은 가까운 첫 유효
후보이며 Q값으로 증명한 최적 경로는 아니다. 이 진단을 새 SAC 학습 결과와 구분한다.

기존 기록은 제출 경로와 저장된 횡변위 규칙에서 후보를 복원한다.
`scripts/prepare_sac_fan_visualization.py --help`의 입력을 사용해 별도 evidence를
만들며, 원본 episode와 학습 결과는 덮어쓰지 않는다. 초기/제안 tick·선택 순서·제출
좌표를 검산하고, 실제 검사하지 않은 후보의 판정은 생성하지 않는다.

진단 폴더의 `fan-media.json`에 부모 실험·출발 모델/SHA·GIF/PNG 경로를 명시하면
서버가 해당 실험의 별도 영상으로 연결한다. 경로는 outputs 안으로 제한한다.
웹 서버 코드를 갱신한 뒤에는 웹 서버만 재시작하고 새로고침한다.

## 6. 정지 후 뒤쪽 경로와 재출발 진단

`configs/experiments/sac_fan_restart_v3.json`은 기존 7개 후보 실험에 저속 전진
기준 경로를 추가하는 **별도 hybrid 진단**이다. 순수 SAC의 actor·확률 분포·decoder나
기본 학습 실행에는 연결하지 않았다. 가중치를 수정하거나 BC/teacher replay를 넣지 않는다.

현재 decoder는 측정 속도·가속도를 3초까지 연장한다. 정지 직전 음의 가속도와
학습된 음의 보정이 합쳐져 뒤쪽 XY가 생길 수 있다. 횡방향 fan만으로는 이를 고치지
못한다. 이 옵션은 KEEP/FOLLOW가 0.1m/s 미만이면 켜지고 2m/s에서 원래 SAC로
복귀한다. 실제 vector anchor를 보존하고 공통 보간의 속도·가속도·jerk를 제한한
전진 기준 경로를 계산한다. FOLLOW의 기존 목표·앞차를 유지하고, 7개 후보 모두에
원래 충돌/도로/운동/가상 PD 검사를 적용한다. 검사에 실패하면 기존 fallback이 작동한다.

```bash
python scripts/evaluate_sac_fan_recovery.py \
  --diagnostic outputs/sac_refresh_matched10000_20261121/control10000 \
  --manifest outputs/sac_readiness_20261116/inventory/eligible_manifest_reset_v2.json \
  --configuration configs/experiments/sac_fan_restart_v3.json \
  --scene 8dd5939855c15b3f --provider fixed_keep \
  --output outputs/my_restart_review
```

기존 출력 폴더에는 덮어쓰지 않는다. `candidate-checks.json`에 원래 SAC XY,
기준 경로 출처, 총7개 좌표와 실제 검사 결과를 남긴다. `center_rejected`는 선택 실험의
중앙 경로 거절 수이며 원래 SAC 평균의 거절 수가 아니다. 이 실행의 학습 업데이트와
replay 삽입은0이다. GIF에는 계산식 기반 재출발 경로임을 명시하고 확대도에서 원래
SAC 출력을 어두운 점선으로 비교한다.

실제 검증에서 재출발은 가능해졌지만 이후 도로 이탈 예측·재제동·충돌이 남았다.
따라서 이 결과를 안정 정책 확보나 SAC 학습 문제 해결로 해석하지 않는다.
실행 조건과 결과는 [재출발 기록](records/sac-forward-restart-20261121.md)을 참조한다.

`sac_fan_restart_v4.json`은 감속 중 원래 SAC 후보의 route 역행도 복구하는 별도
진단 옵션이다. `recover_reverse_paths`를 켜면 정지 직전0.3~1.5m/s에서 복구가
꺼져 있던 공백을 다룬다. 최적화 infeasible일 때도 실제 vector anchor와 원래 checker를
유지한다. 큰 뒤쪽 XY가 사라져도 제동 직후의 보간/jerk 위반이나 최초 도로·충돌
예측 거절이 해결됐다는 뜻은 아니다. 실제 최신 KEEP/FOLLOW2회는 이전과 제어·상태·
종료가 같았다. 기본 순수 SAC 학습은 그대로이며 새 학습을 시작하지 않았다.

웹의 `후방 후보 재검증 · v3→v4`는 이전 hybrid와 수정 후의 비교다.
작은 창의 검은 SAC 출력은 **제출하지 않은 원본**이고, 주 확대도의7개 후보와 구분한다.
새 진단은 우선 표시하지만 과거 영상은 보존한다. 전체tick·C2 보간을 다시 점검한
기록은 위 재출발 문서의 마지막 절을 본다.

## 7. 저속7후보 보완과 별도 hybrid SAC 파일럿

`sac_fan_adaptive_v5.json`은 속도에 맞춰 횡폭을 줄이고 저속 대체6후보에 전진 가속
곡선을 더하는 별도 진단이다. 7개·기존 검사와 공통PD를 유지한다. 첫 거절을 복구했으나
개발 정지4주행 모두 최종충돌이 남았다. [원인·실제 수치·한계](records/sac-adaptive-fan-pilot-20261121.md)를 본다.

아래 파일럿은 새 hybrid 환경의 RL이며 기존 순수SAC 재개가 아니다. 기존10,000 actor만
이전하고 critic/optimizer/alpha·replay는 새로 만든다. 새 자기경험5,000개 후
**1,000update**, batch256이다. replay/Q/entropy 행동은 후보 선택 전의 Gaussian u다.
선택 경로는 따로 저장하며 BC/teacher replay는0이다. 내부 복구 모드의 부분관측 효과,
adapter 개입에 의존할 가능성이 남아 있어 unadapted actor도 함께 평가한다.

```bash
conda activate its-merge
cd "$(git rev-parse --show-toplevel)"

# 읽기 전용 계획 확인. 이 명령은 학습을 시작하지 않는다.
python scripts/train_sac_hybrid_pilot.py plan \
  --output outputs/sac_hybrid_pilot1000_20261122

# 직접 학습을 시작할 때 실행. 새 경험5,000개 수집 + 새 SAC1,000회.
python scripts/train_sac_hybrid_pilot.py run \
  --output outputs/sac_hybrid_pilot1000_20261122
```

다른 터미널에서 진행률을 본다. 11월22일 보완 후 새 pilot은 웹에서 별도 실험으로
자동 검색된다. 웹 확인 방법은 아래8절을 본다.

```bash
watch -n 5 'python scripts/train_sac_hybrid_pilot.py status --output outputs/sac_hybrid_pilot1000_20261122'
```

시작 전 입력만 점검하려면 아래 명령을 사용한다. 출력 폴더를 만들거나 학습하지 않는다.
train/validation 분할·파일 checksum·양쪽 행동 자료·평가 장면·BC0·모델 유한값과 장치를 확인한다.

```bash
python scripts/train_sac_hybrid_pilot.py check \
  --output outputs/sac_hybrid_pilot1000_20261122
```

본학습을 시작하지 않고 연결만 검증하는 `smoke`는 KEEP32+FOLLOW32의 새64전이와
통합 수학검증1update다(11월22일 보완; 이전11월21일 검증은32전이).
규약상5,000 warmup을 통과한 학습이나 주행 성능으로 세지 않는다. 기존 결과 폴더에
덮어쓰지 않도록 다른 output을 지정한다. 중간episode의 exact resume는 미지원이다.

종료 후 비교 명령14개는 실행 폴더 `plan.json`의 `evaluation_jobs`에 있다. before actor의
0은 새 파일럿 업데이트0을 뜻하며 원래 actor의10,000 학습 이력을 지우지 않는다.
성공/충돌·거절/제동/정지/보상과 adapter 개입률 및 unadapted actor를 함께 비교한다.
학습 완료 후 다음 명령으로14개 평가 job을 순차 실행할 수 있다. 새 학습은 하지 않는다.

```bash
conda activate its-merge
python scripts/train_sac_hybrid_pilot.py evaluate \
  --output outputs/sac_hybrid_pilot1000_20261122
```

이 명령은 평가를 시작하면서 터미널 진행 화면을 자동으로 표시한다. 별도 watch 명령은
필요하지 않다. 가로 막대·진행률·완료 주행/전체 주행·완료 작업/전체 작업·현재 작업의
완료 주행 수·경과 시간·예상 남은 시간을 갱신한다. 이 계획은14작업/24주행이다.
unadapted2작업은 각각6주행이고 나머지12작업은 각각1주행이므로 두 분모를 구분한다.
이는3개 고유 개발 장면×2명령×학습전후×복구유무이며24개의 독립 장면을 뜻하지 않는다.

남은 시간은 현재까지의 경과 시간÷완료 주행 수로 추정한다. 첫 주행 전에는 계산 중이며,
모델 초기화·장면/정책별 주행 길이·검사 비용에 따라 추정이 달라진다. 종료 예정 시각을
보장하지 않는다. 실제 터미널은 같은 화면을 갱신하고 파일로 출력을 보낼 때는 일반 텍스트로
기록한다. 평가 대상·명령·모델·안전검사·PD는 진행 표시 때문에 변경하지 않는다.

**이미 실행 중인 이전 버전의 평가를 보려면**, 평가를 다시 실행하거나 중단하지 않고
새 터미널에서 아래 읽기 전용 모니터를 실행한다.

```bash
python scripts/train_sac_hybrid_pilot.py evaluate-status --watch \
  --output outputs/sac_hybrid_pilot1000_20261122
```

`--watch`를 빼면 한 번만 조회한다. 모니터의 Ctrl+C는 평가에 신호를 보내지 않는다.
이 조회는 표준 라이브러리만 사용하므로 base 환경에서도 가능하다. 이전 실행은 Linux
프로세스 시작 정보에서 경과 시간을 읽는다. 이전 평가가 이미 끝나고 시작/경과 시간을
기록하지 않았다면 단일 조회에서 시간이 미기록으로 표시될 수 있다. 새 명령으로 시작한
평가는 시작/경과/예상 남은 시간과 진행 카운터를 JSON에도 저장한다.

각 job의 stdout/stderr는 실행 폴더의 `<job-name>.log`, 진행은
`evaluation-progress.json`, 지표와 주행 원본은 각 평가 하위 폴더의 `report.json`과
episode JSON에 남는다. 통합테스트 결과에는 이 평가 명령을 실행할 수 없다.
중간 실패 시 남은 job을 실행하지 않고 실패를 기록하며 학습 모델은 보존한다.
평가 명령의 Ctrl+C/SIGTERM은 해당 명령이 시작한 현재 자식만 정리하고 완료 결과와 로그를
보존한다. 이미 실행 중이면 중복 실행을 거절하고 모니터 명령을 안내한다.
기존 평가 폴더에 덮어쓰지 않으므로 부분 실패 후에는 로그와 결과를 먼저 확인한다.
평가가 완료되면 같은 저장 기록으로 **GIF 생성 → 웹 등록**까지 이어진다. GIF 단계도
진행 막대·영상/프레임 수·경과/예상 남은 시간을 표시한다. `evaluate-status --watch`는
평가 뒤 GIF 단계도 계속 보여준다. GIF 오류는 평가 완료와 구분해 기록한다.

**7개 횡방향 후보는 사용자 확정 구성이다.** 기본 비교는 같은 장면의
**Rule-Based / SAC 학습 모델 7후보**의 두 조건이다. 11월22일 사용자 요청으로
학습 전후 비교는 기본 화면에서 제외했다. 과거 학습전/원래출력의 진단 기록은 보존한다.
Rule-Based는 같은 초기 상태·지도·seed와 공통
검사/PD/보상 소스가 확인된 기존 주행만 재사용하며 새 주행을 자동으로 시작하지 않는다.
다른 기준 기록을 지정하려면 `--rule-reference outputs/<기준 폴더>`를 사용한다.

평가가 이미 끝난 경우에는 **재평가 없이 GIF만** 생성한다.

```bash
conda activate its-merge
python scripts/train_sac_hybrid_pilot.py render-gifs \
  --output outputs/sac_hybrid_pilot1000_20261122
```

같은 모델·입력·변환 코드로 생성된 파일은 검증 후 재사용한다. 기본 `--gif-stride 2`는
0.1초 물리 시각을 유지하며 프레임을 줄이고 후보 채택 변화는 보존한다. 평가만 필요하면
`evaluate --no-gifs --output <폴더>`를 사용한다. 저장 위치는 실행 폴더의
`visualization/`이며 정식 등록은 `visualization/media.json`, 변환 진행은 `gif-progress.json`이다.
출처·파일 해시와 GIF 전체 프레임의 재생 시간/크기를 검사한 후 등록한다.

터미널 진행률 구현·검증은 [11월22일 평가 모니터 기록](records/sac-evaluation-progress-20261122.md)을 본다.

11월22일 사용자는 KEEP/FOLLOW 주행 기준표의 운전 의도를 확정했다.
[기준표](records/sac-keep-follow-criteria-20261121.md)는 성능 달성 선언과 구분한다.
이 학습 명령과 저장된 평가 모델의 지원 행동은 KEEP/FOLLOW다.
현재 별도 `src/environment/five_behavior/`, `src/training/sac/five_behavior.py`와
`scripts/sac_five_behavior.py`가 작업 트리에 추가되고 있다. 코드 존재와 실행 검증·실장면
장면 확보·5행동 정책 학습·PPO 통합 완료는 구분한다. 이 개발 코드의 결과를 기존
KEEP/FOLLOW 모델 GIF의 성능으로 보고하지 않는다.

## 8. Hybrid 학습을 웹에서 확인하기

**11월22일20:00 사용자 확정:** 웹·학습·평가 프로세스는 사용자가 터미널에서 직접 실행한다.
사용자의 명시적 실행 요청 전에 에이전트가 서버·학습·평가를 시작하거나 백그라운드에 남기지 않는다.
웹 서버는 별도 터미널 하나에서 실행한다.

```bash
conda activate its-merge
python scripts/serve_sac_dashboard.py
```

이 터미널을 유지하고 브라우저에서 아래 주소를 연다. 같은 명령을 다른 터미널에서 다시
실행하면 포트 충돌이 난다. 시작기는 기존 프로세스를 자동 종료하지 않고 이미 사용 중인
포트와 접속 주소를 안내한다. 다른 포트가 필요하면 사용자가 직접 `--port 8766`을 지정한다.

웹 서버가 최신 코드라면 새 <code>HYBRID_SAC_PILOT</code> 실행의 report를 자동으로 찾는다.
연결 검증용 smoke와 before snapshot은 본학습 목록에 넣지 않는다.
기본 선택은 실행 중인 실험이며 직접 과거 실험을 고르면 해당 선택을 유지한다.

[이번 실행 열기](http://localhost:8765/?run=sac_hybrid_pilot1000_20261122).
이전 화면을 열어두었다면 한 번 새로고침한다. 이후5초마다 실험 목록과 수치를 읽는다.

- 자기경험 수집5,000개와 SAC 업데이트1,000회를 각각 표시한다. 수집 중 업데이트0은 정상이다.
- 이전 actor10,000회는 새 업데이트 수에 더하지 않는다. 수집·업데이트 합계 진행률은 개수
  기준이며 남은 시간 비율이 아니다. 실제 PID/start_ticks가 다르면 실행 중으로 표시하지 않는다.
- 기본 성능 표와 영상은 **Rule-Based / SAC 학습 모델 7후보**, 두 조건이다.
  같은3고유 개발장면×KEEP/FOLLOW6주행의 결과를 조건별로 비교한다. train 수집 주행을
  validation 성능에 넣지 않으며, 원래 SAC 출력의 기존 진단 보고서는 보존한다.
- `주행 영상`에서 **왼쪽 Rule-Based / 오른쪽 SAC 학습 모델**의2열 GIF6개를 고른다.
  7개 후보·실제 검사 여부·채택 경로·실제 궤적·속도·거절/제동을 표시하고 같은 물리
  시각으로 재생한다. 먼저 종료된 패널은 마지막 상태를 유지하며 held로 표시한다.
  이전 학습전후/원래SAC 진단은 원본파일에 보존하며 기본 영상/표에 섞지 않는다.
  앞으로 변환 명령은 Rule/SAC2열6개만 생성한다. 기존18개 파일은 삭제하지 않는다.
- 이번 산출물은 로컬 `outputs/sac_hybrid_pilot1000_20261122/visualization/`에 있다.
  [이번 비교 GIF 열기](http://localhost:8765/?run=sac_hybrid_pilot1000_20261122#videos).
  이번 화면 수정은 기존 사용자 웹 서버를 재시작하지 않아도 한 번 새로고침하면 반영된다.
  학습 완료/영상 생성 완료가 안정 정책 확보를 뜻하지 않는다. 동일6주행의 목표/충돌은
  두 조건 모두4/2이며 정지출발 실패가 남아 있다. [최신 화면과 검증](records/sac-dashboard-rule-sac-20261122.md).

화면 상단의 `지금 진행하는 개발`은 별도의5행동 코드·검증 보고서·실행 작업을 확인한
**시각이 있는 개발 기록**이다. 선택한 과거 실험의5초 갱신 수치와 구분한다.
개발 코드를 수정하거나 새 검증을 끝낸 후 직접 갱신하려면:

```bash
python scripts/update_sac_dashboard.py
```

이 명령은 코드/저장 보고서/현재 프로세스를 읽고
`outputs/sac_dashboard_project/current.json`만 갱신한다. 학습·평가·서버를 시작하지 않는다.
코드가 존재하거나 synthetic 검증이 PASS여도5행동 정책의 학습·성능 검증으로 표시하지 않는다.
보고서의 source hash가 현재 파일과 다르면 이전 코드의 기록으로 구분한다.

11월22일00:48에 웹 서버만 최신 코드로 교체하고 실제8765포트에서 브라우저 표시를 확인했다.
그때 학습 PID3471783은 같은 시작시각·runtime/runner hash로 계속 실행 중이었다.
이 웹PID3476254는 이후20:00 사용자 수동 실행 원칙에 맞춰 종료했다. 실제8765포트가
비어 있고 사용자의 평가PID3747664가 계속 실행 중임을 확인했다. 이후 웹 실행은 사용자가 한다.
웹 변경은 학습 설정·보상·검사·가중치를 수정하지 않는다.
새 학습을 시작할 때마다 웹 서버를 재시작할 필요는 없다. 웹 Python 코드 자체를 수정하면
웹 서버를 다시 실행하고 브라우저를 새로고침한다.
