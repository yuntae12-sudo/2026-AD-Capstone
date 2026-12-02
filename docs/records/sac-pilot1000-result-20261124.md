# 제한 pilot1000 완료 확인

2026-11-24 13:45 KST 확인. 사용자 수동 실행 결과를 읽었으며 추가 학습/평가/서버는
시작하지 않았다. report 파일 수정시각은2026-11-23 22:31 KST이며 문서 갱신일과 구분한다.
현재 브랜치 `feature/yuntae-sac-training`, HEAD
`34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋302항목.
실험 코드 식별자는 실행 report/plan의 `versions.source_sha256`를 따른다.

## 확인 결과

로컬 `outputs/sac_five_behavior_pilot1000_20261123/report.json`:
COMPLETE, 1000/1000update,49episode,6110유효경험,6235물리틱,
7170.730초(약1시간59분31초), CPU/seed0, BC0/teacher0.
수집량 KEEP2519/FOLLOW934/MERGE882/AVOID853/STOP922.
초기Actor10000에서1000update를 추가한 제한 실험이다. Critic/replay는 새 초기화.
설정 `configs/experiments/sac_five_behavior_pilot1000_v1.json`.
manifest `outputs/sac_stop_avoid_ready_20261123/avoid-reset/manifest.json`, SHA
`b8eb9be59a36eacb5fced6f026d83734534ef3902c6818bbb0b9587dc85641f1`.
초기Actor SHA `95f0ff79ed4994292bde8cd544df88ecdd1b52c15fc004db577f4dadcafcb993`.
`checkpoints/episode-000049-update-0001000`의 learner.msgpack/replay.npz/manifest.json
존재 확인. 이번 실제 모델 복원은 미실행이며 파일 존재 확인과 구분한다.

중간537update와최종1000update의 개발평가 모두 COMPLETE/12episode.
최종 고유10scene/12episode/1319tick이며 개발validation(독립test아님), 결정론적 평균정책.
행동은 시작 명령 기준이고 이후 명령 전환이 있어 전구간 고정행동 평가가 아니다.

| 시작 행동 | 최종 평가 결과(각3episode) |
| --- | --- |
| KEEP | 충돌2, 기록끝1; route목표0 |
| FOLLOW | 충돌0, 기록끝3; route목표0 |
| MERGE | 검증 장면0, 미평가 |
| AVOID | TASK_LOST1, CORRIDOR_VIOLATION2; 명령완료0 |
| STOP | 충돌0, 기록끝2, route목표1; 명령완료2, 재출발episode1 |

537→1000의 종료유형/완료율은 동일하고 전체후보 거절124→121.
행동별 KEEP63→49/FOLLOW22→29/AVOID29→29/STOP10→14로 일괄 개선이 아니다.
학습 전 같은조건 결과는 이번에 실행하지 않아 전후개선으로 결론내리지 않는다.
`qualified=false`, 안정주행 미달, PD/예측/보간 기본채택 미정 유지.

## 검증·웹·다음 작업

실제 작업은 Python JSON읽기로 report/두validation/plan/checkpoint파일을 대조했다.
웹 `/api/runs`에 새run 존재, `/api/run?id=sac_five_behavior_pilot1000_20261123`가
COMPLETE/process_alive=false를 반환함을 확인했다. 기존run readiness 최신 설명에
완료/실패/새GIF미생성을 표시하고 이전130보고서/70GIF를 보존했다.
기존 코드 변경 없이 데이터/문서만 수정했으며 학습/평가 재실행·단위검사 미실행.

다음은 같은조건 초기정책·Rule-Based 비교와 GIF/최초거절→제동→실패 분석이다.
추가학습을 자동 시작하지 않는다. 현재GIF는 과거고정Actor 비교이고 이번pilot의 새영상은
아직 생성하지 않았다. 프롬프트 복귀 후 Ctrl+C는 완료된 실행/저장 결과를 취소하지 않는다.
노션 첫화면·03·04에 완료/미달·다음작업을 반영하고 재조회하여 실제저장·기존기록보존·중복없음을 확인했다.
- https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4
- https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1
- https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32
