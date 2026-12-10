# 실험 이력과 재현 연결

**실험의 설정·소스·모델·데이터·결과와 재현 근거를 연결하는 폴더.**
실행 산출물은 `outputs/`, 현재 사용할 설정은 `configs/`에 둔다.

| 파일 | 역할 |
| --- | --- |
| `catalog.json` | 현재 PPO/SAC 인계와 모델 원본, 주요 과거 결과6묶음의 연결·해시 |
| `inventory.json` | 현재 개발 설정10개와 지원 Python 실행기의 목록 |
| `historical.json` | 개발 경로에서 제거/통합한 파일의 Git·로컬 복원 근거 |
| `sac-inference-migration.json` | 특정 SAC 모델의 현재 구조 추론 이관 검증; 원본 학습 재개와 구분 |
| 나머지 날짜별 JSON | 당시 구조 정리의 기준·변경·검증 기록. 현재 실행 설정이 아님 |

```bash
python -m scripts catalog list
python -m scripts catalog show ppo-sac-integration-20261204
python -m scripts catalog show preppo-20261202
python -m scripts catalog inventory
python -m scripts catalog inventory --all
python -m scripts catalog verify --require-local
python -m scripts catalog history framework-final-20261205
python -m scripts catalog verify-history framework-final-20261205 --require-local
python -m scripts catalog history framework-responsibilities-20261205
python -m scripts catalog verify-history framework-responsibilities-20261205 --require-local
```

`repository` artifact는 현재 작업 트리, `git`는 지정한 커밋의 원본 파일,
`local`은 이 PC에서 별도로 보관하는 모델/결과/ZIP/소스다. `verify`는 이 위치에서
실제 바이트를 해시와 비교한다. 파일 복구·모델 실행·학습 시작·성능 합격을 뜻하지 않는다.
원본 학습 설정을 현재 인계 설정으로 바꾸거나 과거 해시를 덮어쓰지 않는다.

현재 실행은 `ppo-sac-integration-20261204`의 `runtime.configuration`에서 찾는다.
그 기록의 artifacts는 전달·통합 당시 원본이며 현재 설정의 해시로 덮어쓰지 않는다.
`preppo-20261202`는 PPO 연결 전 SAC 인계 비교 기준이고, 원본 학습은 `integration1000-20261201`이다.
두 selector가 다르다. 원본 설정201개는 복원 가능한 Git/로컬 소스에 보존하고 현재
개발 폴더에서는 제거했다. `catalog restore`는 새 폴더에 소스만 복원한다.
[현재/과거 구분](../docs/architecture/current-and-historical.md)을 따른다.

2026-12-05 역할 정리로 당시 설정12개의 복원 근거를 `configs-cleanup-20261205`에 추가했다.
현재 설정은 [설정 안내](../configs/README.md)를 따른다. 보충 장면 등록부는 `data/manifests/`로 이동했다.

현재 통합 평가의 실행·성능은 `outputs/ppo_sac_behavior_diagnostic_run`과
[통합 기록](../docs/records/ppo-sac-integration-20261204.md)에서 확인한다.
catalog의 과거 CPU 추론 범위 설명이나 동결 config의 pending 문구가 이후 평가를 대체하지 않는다.
현재9episode는4개 원본 조건을 반복한 개발 진단이며 독립 test 성능 합격이 아니다.

목록을 갱신할 때는 후보를 만들고 분류·참조·diff를 검토한다.

```bash
python scripts/maintenance/update_inventory.py --output outputs/inventory-review.json
```

생성기는 catalog의 원본 해시를 변경하지 않는다. 기존 검토 분류와 신규 옵션을 확인한 후
`inventory.json`에 반영한다. 실험마다 설정/override·seed·분모·코드·모델·결과 위치를 기록한다.
상세 실험 결과·실패 기록은 보존하고 당시 구현은 Git에서 관리한다.
