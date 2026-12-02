# 수집/업데이트 관계와 저장 위치 점검

> 2026-12-02 공유용 경로 정리: 개인 PC 절대경로를 저장소 상대경로·환경변수로 표기했다. 과거 실행 시점·결과는 변경하지 않았으며, 아래 명령을 이번에 재실행했다는 뜻은 아니다. 저장소 내부에서 실행한다. `WOMD_DATA_ROOT`는 WOMD 데이터 최상위 폴더의 실제 로컬 경로로 지정한다. `SAC_STORAGE_ROOT`는 사용자가 선택한 대용량 데이터·결과 저장 폴더의 실제 로컬 경로로 지정한다. `SAC_C_BACKUP_ROOT`는 이전 당시 C: 백업 폴더의 실제 로컬 경로로 지정한다.

2026-11-23 01:40 KST. feature/yuntae-sac-training / HEAD
34a300b883906bfe30d8e1cd4fd3c62594bf4447, 기존 미커밋 변경 유지.
이번은 읽기 전용 분석과 기록이며 설정 변경·이전·새 학습·테스트는 미실행이다.

## 수집과 학습

five_behavior_runner.py ready는 replay>=5000 및 행동별>=64를 요구한다.
이후 유효 transition마다 경험 추가 후 batch256으로 update1회를 수행한다.
최초 update는 5000번째 transition부터 가능하므로 본 실행 조회값은
5790 valid transitions, 791 updates였다. 목표1000 뒤 episode 종료까지
수집할 수 있으며 자동 validation은 별도다. 5000은 초기 대기 예산이지
전체 수집량 상한이 아니다. replay capacity10000과 누적 수집량도 다르다.

warmup 단축은 별도 비교 실험 제안이며 확정/적용 아님. 기존 수집량5000을
유지하고 update를 앞당기는 것만으로 수집·학습 연산 비용이 사라지지 않는다.
현재 runner는 수집→업데이트 순차 실행이며 별도 병렬 파이프라인이 아니다.
작은 replay에서 반복 학습하면 행동/장면/정지 편중을 확대할 수 있다.

## 저장 점검

실행 명령: df -h, du -sh/--max-depth=1, PowerShell Get-PSDrive와
HKCU Lxss 레지스트리의 DistributionName/BasePath 읽기.
Ubuntu-24.04 배포판은 Windows C:에 등록되어 있다.
프로젝트 outputs63GiB, data60GiB, 현재 joint train 폴더1.1GiB(증가 중).
Windows 가용 C70.0GiB / E379.2GiB. ${WOMD_DATA_ROOT}는 기존87GiB.
Linux df의 가용817GiB는 가상 디스크 안의 표시여서 실제 C의 여유로 해석하지 않는다.

## 이전 제안 — 아직 실행하지 않음

학습·자동평가·관련 쓰기 종료 뒤 E의 별도 프로젝트 폴더로 outputs/data를
복사하고 파일 수/크기/hash 및 checkpoint/GIF/manifest 참조를 검증한 뒤
기존 Linux 경로에서 접근을 유지하는 방식으로 전환할 수 있다.
outputs 하위 run만 symlink로 바꾸면 dashboard experiments()가 제외하며,
root 밖 접근 검사에도 걸릴 수 있다. outputs 루트 전체 연결 또는
명시적 --outputs E경로와 기존 절대 참조 정합 검증이 필요하다.
현재 열린 로그를 이동하고 새 위치에 로그/체크포인트가 분리되게 만들지 않는다.
원본 삭제와 공간 회수는 복사 확인 이후 별도 단계다.

WSL 배포판 전체를 E로 이전하면 기존 /home 경로와 Linux 파일시스템을
보존하는 대안이지만 모든 해당 Ubuntu 작업 종료가 필요하다. 현재 실행하지
않았다. 로컬 wsl.exe --help 호출은 exit255로 지원 옵션을 확인하지 못했으며
구체 --move 명령이 검증됐다고 주장하지 않는다.

공식 근거:
- https://learn.microsoft.com/en-us/windows/wsl/disk-space (VHD 가상 용량)
- https://learn.microsoft.com/en-us/windows/wsl/filesystems (Linux 도구의 파일 I/O 권장 위치)

현재 프로세스/웹 서버/파일 위치/학습 조건은 유지했다. 웹 동작 변경은 없으며
이전 실제 수행 시 run 발견·미디어·checkpoint 경로를 함께 검증해야 한다.

## 01:47 KST 후속 비교 — 이전 미실행

사용자는 두 방식의 선택을 재검토하며 평가/이전 순서를 질문했다.
저장 report를 다시 읽어 train COMPLETE, 51episode/6015전이/update1000 확인.
validation-update-0000620와 validation-update-0001000은 각각 COMPLETE,
각12episode/10고유scene. 최종은 KEEP/FOLLOW/AVOID/STOP 각3회이며 MERGE0,
qualified=false/full_five_mode_evaluated=false. 이는 자동 개발평가 범위이며
독립 test나 전체 Rule-based 비교 완료를 의미하지 않는다.
학습/평가 프로세스는 해당 명령 검색에서 발견되지 않았고 웹 서버는 실행 중이다.

PowerShell Get-Partition/Get-Disk/Get-PhysicalDisk 확인:
C Samsung SSD 970 EVO Plus 1TB NVMe; E CT500MX500SSD1 SATA SSD.
가용 C73.4GiB/E379.2GiB. 순차/임의 I/O 벤치마크는 미실행.

권고(사용자 확정 아님): Ubuntu-24.04 전체를 E로 이전하면 /home 경로,
Conda, symlink, 기존 실험 절대참조와 ext4를 보존하는 이점이 있어 이 프로젝트에
우선 권고한다. E SATA 자체 성능 때문에 C NVMe보다 빨라진다고 주장하지 않는다.
데이터만 /mnt/e로 이동하는 안은 수정 범위가 배포판보다 작지만 Windows 경계 I/O와
웹 root/symlink, 절대경로 검증 및 C VHD 공간 회수가 추가된다.

순서: 이미 끝난 자동 평가와 checkpoint를 보존/식별 → 다른 채팅·웹 등 해당
Ubuntu 작업 종료 가능한 시점에 이전 → 모델/데이터/웹 읽기와 소수 동일조건
실행 확인 → 추가 평가/Rule 비교. 이전만을 위해 자동12회를 다시 돌릴 필요 없음.
아직 신규 평가·파일 이전/삭제·WSL 종료·학습/서버 재시작·commit/push 없음.
기존 현재 소스와 실행 당시 source SHA 차이는 이전으로 해소되지 않는다.
공식 근거 추가: https://learn.microsoft.com/en-us/windows/wsl/faq

## 01:52 KST 사용자 선택: 데이터·결과만 E로 이전

사용자가 전체 Ubuntu 대신 데이터/결과 이전을 선택했다. 실제 이전은 아직 미실행.
Git 추적 data/manifests는 그대로 두고 outputs 및 data/womd(약63+60GiB)를 대상으로 한다.
E 목적지는 ${SAC_STORAGE_ROOT}/{outputs,data/womd}이다.

사용자 직접 실행용 scripts/copy_sac_storage_to_e.sh를 준비했다.
--plan은 읽기 전용, --copy는 복사 후 rsync 내용 checksum dry-run 검증만 한다.
원본 이동/삭제·경로전환·서버/학습 제어·VHD 축소는 수행하지 않는다.
기존 목적지에는 자체 marker가 있어야 재실행 가능하며 flock으로 동시복사를 막는다.
예전 run 간 symlink3개를 dereference하지 않고 보존한다. 디렉터리의
owner/group/mode 복제는 Windows 저장소에서 강제하지 않는다.
복사 중단 후 같은 명령으로 재복사 가능하나 검증은 매번 전체 내용에 대해 수행한다.
복사/검증 동안 관련 output/data writer가 없어야 한다; 에이전트가 임의로 종료하지 않는다.

```bash
cd "$(git rev-parse --show-toplevel)"
bash scripts/copy_sac_storage_to_e.sh --copy
```

완료 표시는 COPY_VERIFIED. checksum 검증은 파일 전체를 읽어 시간이 걸리며
검증 단계에서는 출력이 드물 수 있다. 이 시점에 C 공간은 회수되지 않는다.

검증: bash -n, --plan(실제 크기/mount 확인), git diff --check 통과.
임시 소규모 rsync 검증에서 복사/링크 동일성, 같은 크기·mtime의 내용 손상 탐지,
dry-run의 목적지 extra 보존과 source 불변을 확인했다. 실제 E 대용량 복사는 미실행.

후속 전환 시 주의: outputs에는 Git 추적 .gitkeep4개가 있다. outputs 루트
symlink 전환은 이들의 Git 삭제 표시를 만들 수 있으므로 경로전환 방식(bind mount
또는 local symlink 부작용의 명시적 처리)을 확정한 뒤 진행한다. 개별 run symlink는
기존 dashboard가 제외한다. 복사 완료 뒤 원본 보존 상태에서 웹·manifest·checkpoint
참조를 검증해야 하며, 원본 삭제와 Windows VHD 회수는 그 이후 단계다.
웹의 현재 저장 루트/실행 명령은 아직 바뀌지 않았다. commit/push0.

## 02:26 KST 복사 완료 확인·사용자 실행용 경로 전환 준비

사용자가 `COPY_VERIFIED` 완료 출력을 제공했다. E의 두 verify 파일이 각각
0bytes임을 확인했다. 이번에 `rsync -rltn --delete --itemize-changes`로
outputs와 data/womd의 size/mtime/link/목록을 다시 대조해 둘 다 차이0이었다.
이는 사용자 수행 전체 checksum 검증 뒤의 빠른 변경 확인이며 전체 내용을 다시
hash한 것은 아니다. 원본 폴더는 아직 C에 있고 백업 폴더/실제 bind mount는 없다.

**구현 완료·실제 전환 미실행:** `scripts/activate_sac_storage_on_e.sh`를 추가했다.
--plan은 전환 계획, --activate는 원본 rename 보존 후 E 폴더 bind mount,
--verify는 mount 동일성·임시 파일의 실제 E 쓰기·추적 파일 존재·dashboard
실험 발견 및 latest_checkpoint 참조 존재를 검사한다. 작은 임시 쓰기 파일만
검사 후 삭제하며 원본 삭제·서비스 실행·fstab 수정·VHD 회수는 하지 않는다.

- 코드 기준: feature/yuntae-sac-training / HEAD
  34a300b883906bfe30d8e1cd4fd3c62594bf4447, 새 스크립트/기록은 미커밋.
- 원본 보존 위치(전환 후): 로컬
  `${SAC_C_BACKUP_ROOT:?set_backup_root}/{outputs,data/womd}`.
  `.source`와 `.moved-*`는 재연결 상태 표식이므로 임의 삭제하지 않는다.
- 전체 원본 경로는 유지한다. outputs root symlink의 Git 추적 .gitkeep4개
  삭제 표시와 개별 run symlink의 웹 발견 제외를 피하기 위해 bind를 사용한다.
- 두 폴더의 변경/검증 로그를 먼저 검사하고 sudo 인증 뒤 rename한다. 복사와
  같은 flock을 사용한다. 중간 실패 시 원본은 백업에 남으며 같은 명령으로
  재시도 가능하다. 예기치 않은 mount/backup/mountpoint는 덮어쓰지 않는다.
- **재부팅 후 --activate 재실행 필요.** 자동 부팅 연결은 설정하지 않았다.
  연결이 풀리면 root 소유 mode000 mountpoint가 일반 사용자 쓰기를 차단해
  C에 결과가 다시 쌓이는 것을 방지한다. E가 없으면 연결을 중단한다.
- 실행/성능과 무관한 저장소 연결 도구다. 학습 조건·정책·보상·안전검사 변경0.

검증: `bash -n scripts/activate_sac_storage_on_e.sh`, 실제 --plan,
`git diff --check` 통과. 임시 fixture의 실제 rsync와 sudo 차단 stub으로4검사:
정상 두 폴더 대조 후 sudo 이전 원본 불변, 두 번째 폴더 변경/체크섬 결과 불일치/
잘못된 source marker 모두 원본 rename 전에 중단. 실제 sudo/mount/reboot는 미실행.

웹 정합: 실제 `scripts.sac_dashboard_data.experiments`로 C 원본과 E 복사본
각4개 실험 발견·이름 집합 일치 확인. 기존 report의 latest_checkpoint 참조
누락0. 웹 논리 경로/API/결과 분모는 그대로이며 서버는 시작하지 않았다.
실제 bind 후 위 검사를 다시 실행하고 브라우저 영상 확인은 사용자에게 인계한다.
학습 model 로딩/Waymax 주행/재부팅 검증은 미실행이며 이전 source SHA 불일치도
이 작업으로 해소되지 않는다. 기존 실험/영상/실패 결과를 수정하지 않았다.

사용자 실행(다른 채팅 포함 관련 모든 쓰기와 웹을 중지한 상태):

```bash
cd "$(git rev-parse --show-toplevel)"
bash scripts/activate_sac_storage_on_e.sh --activate
# STORAGE_ACTIVE_VERIFIED 확인 후, 웹 터미널에서:
conda activate its-merge
python scripts/serve_sac_dashboard.py
```

`http://localhost:8765`에서 기존 실험/영상 확인 후 C 백업 정리와 Windows
VHD 공간 회수로 진행한다. 아직 C 용량을 회수하지 않았다. 재부팅 후에도 먼저
동일 --activate 명령을 사용한다. 재검사만은 --verify(임시 쓰기 probe 포함).
원본 삭제/WSL 종료/새 학습/평가/웹 백그라운드 실행/commit/push0.

bind 의미 근거: https://man7.org/linux/man-pages/man8/mount.8.html
노션 기존04(재현/상태)와 첫 화면 저장소 행에 반영한 뒤 각각 재조회해 확인했다.
새 절1개, 기존01:52 복사 준비/01:49 학습 결과 절과 첫 화면 성능 요약을 보존했다.
- https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32
- https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4

## 02:29 KST 사용자 전환 실행·웹 확인 이후 실제 연결 검증

사용자가 전환 명령 뒤 웹이 잘 나온다고 보고했다. findmnt로 기존 outputs와
data/womd 모두 E의 해당 하위 디렉터리(9p)에 연결됨을 확인했다.
`bash scripts/activate_sac_storage_on_e.sh --verify`를 실행해 두 폴더의
mount identity, 임시 파일 E 쓰기/읽기, dashboard4개 발견, checkpoint 경로
존재 확인을 통과했다. 실제 학습 재개/모델 로딩/재부팅은 여전히 미검증이다.
서버는 사용자가 실행했으며 이번에 시작·중단하지 않았다.

C 백업은 outputs63GiB/data/womd60GiB이며 .source/.moved-*가 존재한다.
`findmnt -R`에서 백업 아래 mount는 발견되지 않았다. 원본 삭제/C 공간 회수는
미실행이며 아래 명령을 사용자에게 제공한다. 실제 사용하는 E 파일과 재연결
표식은 보존하고 C의 백업 두 디렉터리만 삭제한다.

```bash
cd "$(git rev-parse --show-toplevel)"
bash scripts/activate_sac_storage_on_e.sh --verify &&
rm -rI --one-file-system -- \
  "${SAC_C_BACKUP_ROOT:?set_backup_root}/outputs" \
  "${SAC_C_BACKUP_ROOT:?set_backup_root}/data/womd"
```

검사 성공 후 rm 확인에 y를 입력하는 사용자 직접 작업이다. 백업 루트/표식은
삭제하지 않는다. 삭제 이후 Windows의 C 실제 여유는 VHD 회수가 별도로 필요할
수 있다. WSL 종료/축소 명령은 아직 제공·실행하지 않았다.

추가 발견: E 드라이브가 .gitkeep4개를 mode777로 보여 Git100644→100755
변경으로 표시한다. `git diff -- outputs`는 내용 차이 없이 mode만4개이고,
전체 `git diff --summary`에서도 해당4개 이외 권한 변경은 없다.
사용자 직접 실행 안내: `git config --local core.filemode false`.
이는 이 저장소 전체의 실행 비트 차이를 무시하며 파일 내용 변경은 계속
추적한다. 실제 권한이나 index의 실행 비트를 바꾸지 않는다. 향후 의도적인
실행 비트 변경은 명시적 index 갱신이 필요하다. 설정 변경 자체는 미실행이다.

코드 기준은 같은 feature/yuntae-sac-training/HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447.
기록만 미커밋 추가, commit/push0. 노션 기존 첫 화면/04에 연결 실행 확인과
백업 정리 대기를 갱신하며 이전 준비 단계 기록은 보존한다.

## 02:30 KST C 백업 삭제 완료·Windows 공간 회수 미완료

사용자가 안내된 verify && rm을 실행하고 두 확인에 y를 입력했다.
읽기 확인 결과 백업 outputs와 data/womd 모두 lexists=false, 기존 두 경로는
E 목적지와 samefile=true이며 findmnt도 E 연결을 표시한다.
.source/.moved-outputs/.moved-data-womd는 보존됐다. 삭제를 다시 실행할 필요 없다.
Ubuntu df 사용량은 이전141GiB→18GiB로 감소했다. 단, PowerShell Get-PSDrive C
실측 여유는73.3GiB로 Windows C의 실제 공간 회수는 아직 확인되지 않았다.
Ubuntu 내부 반환과 Windows VHD 축소는 별개다. 다음은 해당 WSL의 다른 작업을
모두 종료할 수 있는 시점에 안전한 VHD 공간 회수 절차를 수행하는 것이다.
이번에 WSL 종료/compact/서버 제어/삭제를 직접 실행하지 않았다.
사용자 웹 정상 보고·기존 학습 결과는 유지한다. 재부팅 후 --activate 재연결 필요.
코드/브랜치/HEAD 기준 동일, 이번은 상태 기록 갱신이며 commit/push0.
노션 첫 화면 및04에 삭제 완료와 Windows 공간 회수 대기를 갱신한다.

## 02:33 KST Windows VHD 공간 회수 명령 준비 — 실제 실행 미완료

Windows HKCU Lxss 레지스트리에서 Ubuntu-24.04의 BasePath/VhdFileName을
조회하고 해당 파일 존재와 길이145.7GiB를 확인했다. Ubuntu-20.04와 Docker
VHD는 대상이 아니다. diskpart.exe 존재, Linux fstrim 및 /dev/sdd discard
지원값도 확인했다. 현재 Ubuntu 사용량18GiB/Windows C 여유73.3GiB는 직전 실측이다.

대상(로컬 Windows):
`C:\Users\dydwn\AppData\Local\wsl\{3546b8d1-5ca6-4a3f-884b-19addc953718}\ext4.vhdx`

사용자 실행 순서: 관련 작업 저장/종료 → Ubuntu에서 sync 후 sudo fstrim -v /
→ Ubuntu 터미널/VS Code WSL 연결/Docker Desktop 종료 → 관리자 PowerShell의
wsl --shutdown 및 wsl --list --verbose로 Stopped 확인 → diskpart 실행 후
아래 지정 VHD 선택과 compact. 축소 중 Ubuntu/WSL 사용 프로그램을 열지 않는다.

```text
select vdisk file="C:\Users\dydwn\AppData\Local\wsl\{3546b8d1-5ca6-4a3f-884b-19addc953718}\ext4.vhdx"
compact vdisk
exit
```

compact 성공 후 Windows C 여유를 확인한다. 회수량/소요시간은 미측정이며
123GiB 회수를 보장하지 않는다. fstrim 출력의 discard bytes는 실제 Windows
회수량이 아니다. 오류나 파일 사용 중 응답이면 이후 단계를 진행하지 않는다.
완료 후 PowerShell에서 wsl -d Ubuntu-24.04로 열고 프로젝트에서
`bash scripts/activate_sac_storage_on_e.sh --activate`를 먼저 실행한다.
STORAGE_ACTIVE_VERIFIED 뒤에만 웹/학습을 실행한다. Git/코드/Conda는 그대로다.

공식 근거:
- https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/compact-vdisk
- https://learn.microsoft.com/en-us/windows/wsl/basic-commands
- https://man7.org/linux/man-pages/man8/fstrim.8.html

compact는 detached 또는 readonly attached 동적 VHD에 수행하는 공식 명령이다.
wsl --shutdown은 모든 배포판과 WSL2 VM을 종료하므로 다른 채팅 포함 작업 종료가
필요하다. 이번에는 read-only 경로/도구 확인과 명령 준비만 했으며 fstrim, shutdown,
compact, 서버/학습 실행은 수행하지 않았다. 기존 branch/HEAD 동일, commit/push0.


## 02:43 KST 저장소 이전 완료 확인과 SAC 작업 재개 지점

사용자가 공간 회수/재연결 완료 후 중단된 작업과 다음 순서를 요청했다.
Windows 읽기 실측: C 여유73.3→215.0GiB, Ubuntu-24.04 VHD 파일145.7→21.5GiB.
다른 Windows 활동이 있으므로 두 차이를 같은 회수량으로 단정하지 않는다.
E 재연결은 사용자 STORAGE_ACTIVE_VERIFIED 출력으로 확인했고 웹PID1457 실행 중.
명령명 기준 조회에서 SAC 학습/평가/렌더 프로세스는 발견되지 않았다.

원본 report 재조회: joint_train_20261122 COMPLETE,51episode,6015전이,update1000.
최종 validation은 KEEP/FOLLOW/AVOID/STOP 각3episode, MERGE0 NOT_EVALUATED.
by_mode 합계 route goal0/12·충돌7/12, AVOID 행동완료0/3,
STOP 행동완료0/3·재출발 episode0. 이는 기존 개발평가 재조회이며 새 성능평가가 아니다.
55개 실행 source SHA를 현재 파일과 비교해 control.py/environment.py/
five_behavior_runner.py 3개 불일치가 유지됨을 확인했다. 이전 계측 변경으로 알려진
차이이며 새 resume/evaluate에서 정합을 검토해야 한다. 검사를 우회하지 않는다.

재개할 핵심은 MERGE/AVOID 후방 경로와 학습 후 actor 출력 확대 원인 분리/보완이다.
기존 고정2입력 결과(fixed-state-actor.json 및 sac-merge-avoid-reverse 기록)는
조사 근거이며 이번에 추론/주행을 다시 실행하지 않았다. 수정 완료로 해석하지 않는다.

권장 순서(새 구현/실험은 미실행):
1. 실행 당시/현재 코드 차이를 분류하고 고정 입력에서 출력 확대·경로 운동학 위반 원인 분리.
2. 목표 차로/지도 곡선을 보존하는 MERGE/AVOID 경로와 감속·정지 복구 보완.
   7후보/보상/안전검사/순수 SAC 원칙 유지, 규약 변경 필요 시 별도 명시.
3. 고정상태 검사→짧은 실제 주행 통과 후 새 버전의 사용자 실행 명령 준비.
   경로 decoder 의미를 바꾸면 기존 replay와 혼합하지 않는다. 현재 run은 기준선 보존.
4. 짧은 재학습/개발평가 및 동일 조건 Rule-based 비교. 이후 다른 seed/평가 확대.
보조 미완료: MERGE train1/validation0 데이터 부족, 함수별 CPU 병목 측정,
STOP 정지/재출발 검증, 독립 test/PPO 통합. 예전 profiler PID는 재사용하지 않는다.

이번 작업은 상태/인계 확인이며 새 학습·평가·코드 수정·commit/push0.
기준 feature/yuntae-sac-training / HEAD34a300b883906bfe30d8e1cd4fd3c62594bf4447,
기존 미커밋 변경을 유지한다. 노션 첫 화면/04의 저장소 완료와 재개 순서를 갱신한다.
