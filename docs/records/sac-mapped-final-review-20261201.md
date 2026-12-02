# mapped1000 재개 학습 완료와 5행동 평가 분석

2026-12-01 KST 기록. 사용자 직접 실행의 보고서·tick/decision 로그·checkpoint를 읽어 분석했다.
실제 완료 보고서 수정 시각: **2026-12-01 14:13:14 KST**. 코드 기준
`feature/yuntae-sac-training`, HEAD `34a300b883906bfe30d8e1cd4fd3c62594bf4447` + 미커밋.
실행 당시 source SHA와 현재 비교 대상 소스 모두 일치. 이번은 분석만 수행했고 코드·학습 설정 변경,
새학습·평가·주행·GIF 생성·서버 시작/재시작·commit/push는 하지 않았다.

## 완료와 저장 확인

- 실행 `outputs/sac_five_behavior_mapped1000_20261130_resumed`: **COMPLETE, 총1000/1000 update**.
- 이전505에서 추가495(update506~1000), 경험 추가504→누적6008. 재개6episode→누적57,
  고유 train원본 누적16, 물리tick 누적6096. update예산 후 episode종료까지 수집하므로 경험504와 update495는 다르다.
- 재개 실행 시간2610.691초 = **43분31초**(수집·학습·최종13회평가 포함).
  이전실행5480.915초와 합산한 프로그램 보고시간은8091.606초(약2시간15분), 중단/수정 대기시간 제외.
- CPU/seed0. 원래 Actor10000만 이전, 이후505모델·optimizer/replay/RNG 이관 후 재개.
  BC0/teacher replay0. 상위명령은 scripted supplier이며 실제팀PPO 아님.
- 설정 `configs/experiments/sac_five_behavior_mapped1000_20261130.json`,
  manifest `outputs/sac_mapped_rear_20261130/registered/manifest.json`.
  교통은 승인된 별도 `mapped_command_rear_idm_v3`, 움직이는 선택뒤차1대는반응형,
  정지기록은원래위치/유효기간 유지, 다른차는기록재생.
- 최종 checkpoint `checkpoints/episode-000057-update-0001000`의 pointer/manifest/learner/replay
  체크섬 일치, learner 역직렬화 후 모든수치유한·update1000/BC0,
  replay metadata6008와버전일치 확인. 이번 전체 replay 로드/학습재개는 미실행.
  learner SHA `85e685c840ab3e1c1dfd91e96a4c2e150ea16ace50d2871e1106366fc854d8b4`.

## 최종 개발평가: 13회/11고유원본/1823tick

`validation-update-0001000/report.json`은 COMPLETE, deterministic mean,
5행동 포함, 예정13회 모두완료. **전체 개발평가43 scene-mode와 독립test는 아니다.**
초기행동으로 묶은 episode이므로 이후KEEP/FOLLOW/STOP 전환을 포함한다.

| 초기 행동 | 평가 | 목적지 도달 | 행동 완료 | 비상tick | 거절/결정 |
| --- | --- | --- | --- | --- | --- |
| KEEP | 3 | 3 | 해당없음 | 7/242 | 8/242 |
| FOLLOW | 3 | 1, 나머지기록끝2 | 해당없음 | 10/454 | 45/435 |
| MERGE | 1 | 0, 기록끝1 | 합류1/1 | 0/80 | 0/80 |
| AVOID | 3 | 0, 기록끝3 | 회피3/3 | 7/548 | 19/509 |
| STOP | 3 | 1, 나머지기록끝2 | 정지2/3 | 1/499 | 5/484 |

모든13회에서 충돌종료·실제접촉0, 도로이탈 event0. 목적지5/13, 기록끝8/13은 성공으로세지않는다.
거절77/1750=4.40%, BRAKE+EMERGENCY54/1823=2.96%, EMERGENCY25/1823=1.37%,
속도<0.1m/s197/1823=10.81%. HOLD73tick 포함; 적법한정지와잘못된정지는구분해야한다.
평균episode reward−0.06704는 행동/길이가 달라 행동 간 성능 우열 근거로 쓰지 않는다.

실제 실행명령 기준 MERGE12tick과 AVOID85tick은 모두NEW·정지0.
초기AVOID episode의 제동/정지는 **회피 완료 후 KEEP/STOP**까지 포함한 수치다.
실제STOP은1074/1823tick으로 약58.9%여서 다섯행동의 평가시간이 균등하지 않다.

## 남은 문제와 로그가 말해주는 범위

1. **신호 STOP 목표앞 조기감속:** `42bc78b332ed4a53` frame62 SIGNAL_RED.
   136tick 전부NEW/거절0/비상0인데 마지막 속도0.0640m/s, 목표까지XY직선거리10.8021m,
   EXECUTING 상태로기록종료. 목표정지 완료0. E-stop때문에멈춘사례가아니다.
   마지막 center reference는 `PD_AWARE_DISTANCE_SHAPED_RESIDUAL`, known_distance10.2588m,
   requested_first_reference_speed0.06438m/s, desired_acceleration−0.05568m/s².
   멀리남은목표와감속참조의관계가점검대상이며, **규칙참조/학습잔차 중 원인은 동일조건Rule대조 전 미확정**.
2. **FOLLOW 초기명령과 후속STOP 분리:** `3146fdf68712e359` frame2는 이전초기화오류없이195tick완료,
   기록끝·충돌0·STOP완료/재출발1. 다만 tick0~4 `FOLLOW_OVERTAKING`5건,
   처음부터 `sample_index=0,time_from_now_s=0` 검사위반이다. 미래샘플의도로나TTC문제로단정하면안된다.
   초기명령 대상/차량형상/투영/검사정합을 대조해야 한다.
   제동/비상38tick 중 FOLLOW5·후속STOP33. 총거절42 중 COMMAND_VIOLATION39/운동한계3.
   마지막STOP경계초과는 route_m98.00467646 대 상한98.00450434(약0.000172m)로기록되어있다.
   초기FOLLOW5건과후속STOP경계를같은원인으로묶지않는다.
3. **STOP 세부상황:** 정지표시 `82b9452d05eb833a`는정지완료·해제·재출발후목적지도달187tick,
   거절2/비상0. 정체 `30f29436a0c0a507`은정지완료·HOLD15tick후기록끝,
   재출발0이지만해제도0이라재출발실패로단정하지않는다. 신호STOP은위와같이미완료.
4. **KEEP 한 장면의 제동:** `11e688db089d222` 예측충돌거절/비상7회후목적지도달.
   `24240293b71e6198`는도로이탈예측거절1회를기존경로재사용으로처리. 나머지2d장면거절0.

## 505→1000에서 실제로 좋아졌나

이전505모델에서완료된 **동일5회/4원본/501tick**만대조했다.
KEEP3회+FOLLOW2회로5행동전체비교가아니다. 정지뒤차버그수정전후소스차이도명시한다.

| 지표 | 505 | 1000 |
| --- | --- | --- |
| 목적지 도달 | 4/5 | 4/5 |
| 충돌 | 0 | 0 |
| 비상tick | 8 | 8 |
| 거절 | 10/486 | 11/486 |
| 속도<0.1m/s tick | 25 | 25 |
| 평균episode reward | 0.219868 | 0.217308 |

**뚜렷한새주행개선은확인되지않았다.** 오류해소로13회평가를끝낸것과추가SAC학습으로주행이좋아진것을구분한다.
새1000모델의동일조건 Rule reference·학습초기모델 비교는미실행이다.
현재실행부는7후보/명령reference 규칙보조를포함하므로이번통과전체를신경망단독성능으로돌리지않는다.

## 학습 수집은 고정모델 평가와 별도

재개6episode/4원본/504tick: 목적지5·AVOID시간초과1, 충돌0.
AVOID `c6a3b61571635ed5` frame2는120tick에서MANEUVER_TIMEOUT,
NEW20/REUSED5/BRAKE88/EMERGENCY7. 위validation AVOID3/3과다른train장면이다.
따라서AVOID가모든상황에서해결됐다는결론은틀리다.
누적57episode/16원본: 목적지33·기록끝16·시간초과7·충돌1(이전실행)이모두보존된다.
추가495update수치와저장모델은유한하지만 critic loss첫50평균0.02514→마지막50평균0.05499로
단조감소도아니다. loss와수치유한성만으로주행성능을판정하지않는다.

## 다음 작업

- 고정1000모델을보존하고 동일조건Rule reference/SAC 영상·지표 비교.
  신호STOP42bc와FOLLOW3146을먼저비교해공통참조·명령·학습잔차원인을분리한다.
- 추가학습예산부터늘리지말고이두문제와trainAVOID시간초과의최초거절을점검한다.
  수정은이번분석범위에서실행하지않았다.
- 전체개발43 scene-mode 평가는사용자가아래명령으로실행가능. 독립test·다seed는별도다.
- 실제팀PPO연결은병행하며 현재scripted명령평가와분리한다.

```bash
conda activate its-merge
python -u scripts/train_sac_five_behavior.py evaluate \
  --configuration configs/experiments/sac_five_behavior_mapped1000_20261130.json \
  --manifest outputs/sac_mapped_rear_20261130/registered/manifest.json \
  --checkpoint outputs/sac_five_behavior_mapped1000_20261130_resumed/latest-checkpoint.json \
  --platform cpu --all-scenes \
  --output outputs/sac_five_behavior_mapped1000_20261130_resumed/evaluation-manual
```

이번분석재현: `python outputs/sac_mapped_final_review_20261201/analyze.py` (its-merge).
로컬 `summary.json`, `checkpoint-audit.json`, `episodes.json`, `failure-evidence.json`에
분모·SHA·초기행동/실제행동·최초실패근거를보존했다.
웹 [재개 실행](http://localhost:8765/?run=sac_five_behavior_mapped1000_20261130_resumed)의
실제API에서 COMPLETE/1000/6008/평가13/13 확인. 기존GIF는과거실험이며 새1000모델GIF는미생성이다.

실제브라우저에서도 실행완료·평가13/13 표시와JS오류0을확인했다(`web-qa.json`).
원래학습/평가보고서를덮어쓰지않았다. 노션 기존
[첫 화면](https://app.notion.com/p/3d27bb22b0b780bea722c6327c911ab4),
[03 결과](https://app.notion.com/p/41c7bb22b0b78136958ddb23d3e56ad1),
[04 다음 작업](https://app.notion.com/p/41c7bb22b0b7819380fac2ee03edaa32)을갱신후재조회했다.
1000/6008/완료평가/남은문제·다음작업반영및상세기록새절1개씩·과거실패보존을확인했다.
