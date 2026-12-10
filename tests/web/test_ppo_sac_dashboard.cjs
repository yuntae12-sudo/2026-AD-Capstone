const test=require('node:test');
const assert=require('node:assert/strict');

test('AVOID opportunity audit separates forced execution from policy success',()=>{
  const {ppoDiagnosticSummary}=require('../../web/sac_dashboard/app.js');
  const v=ppoDiagnosticSummary({scope:'AVOID_SELECTION_EXECUTION_STUDY',runs:22,unique_scenes:8,
    summary:{AVOID_OPPORTUNITY:{PPO:{autonomous_avoid_decisions:0},INITIAL_AVOID:{safe_completion:4,conditions:6}}}});
  assert.match(v.body,/22회 \/ 고유 8장면/);
  assert.match(v.body,/PPO 자발적 AVOID 0회/);
  assert.match(v.body,/안전 완료 4\/6장면/);
  assert.match(v.note,/지정 실행은 PPO 판단 성공이 아님/);
});

test('finer sweep replay remains an explicit diagnostic',()=>{
  const {ppoFailureReplaySummary}=require('../../web/sac_dashboard/app.js');
  const v=ppoFailureReplaySummary({name:'fine',status:'RUNNING',process_alive:true,
    episode_index:130,physical_ticks:23,minimum_sweep_interval_s:.001,
    capture_ticks:[178,179],captured_ticks:[178],experimental_traffic:{selection_scope:'retain_rears_per_command_lane'},traffic_actor_ids:[1540,1573],generation_conflicts:1,first_generation_conflict:{tick:179}});
  assert.match(v.body,/실행 중/);assert.match(v.body,/1ms/);assert.match(v.note,/새 학습 0/);
  assert.match(v.note,/후보 미채택/);
  assert.match(v.note,/새 차선 뒤차 추가 비교 \/ 선택 차량 1540, 1573/);
  assert.match(v.note,/진단 상태 저장 1\/2건/);
  assert.match(v.note,/전진 거리 제약 충돌 1틱 \(최초 179틱\)/);
});

test('favorable PPO diagnostic counts never imply qualified superiority',()=>{
  const {asmcComparisonSummary}=require('../../web/sac_dashboard/app.js');
  const view=asmcComparisonSummary({name:'paired',paired_conditions:20,unique_scenes:19,
    summary:{ppo:{goal:7,collision:0},asmc:{goal:4,collision:6}},reasons:['UNMAPPED_MISSION']});
  assert.match(view.body,/충돌 0→6/);
  assert.match(view.note,/성능 우위 미판정/);
  assert.match(view.note,/UNMAPPED_MISSION/);
});

test('ASMC diagnostic never turns a tick budget into an episode or superiority claim',()=>{
  const {asmcPdSummary}=require('../../web/sac_dashboard/app.js');
  const view=asmcPdSummary({name:'native',status:'COMPLETE',completed_conditions:1,
    finished_episodes:0,physical_ticks:20,denominator:{selected_conditions:1,unique_scenes:1},
    outcomes:{TICK_BUDGET:1}});
  assert.match(view.body,/episode 종료 0회/);
  assert.match(view.body,/실제 20틱/);
  assert.match(view.note,/적합성 미검증/);
  assert.match(view.note,/성능 우위 미판정/);
});

test('saved failure diagnostics preserve failures and zero-activation limitation',()=>{
  const {ppoDiagnosticSummary,ppoComparisonSummary}=require('../../web/sac_dashboard/app.js');
  const failure=ppoDiagnosticSummary({name:'replay',runs:4,unique_scenes:2,
    rows:[{episode_index:130,outcomes:['CORRIDOR_VIOLATION','COLLISION'],ticks:[122,129]}]});
  assert.match(failure.body,/4회 \/ 고유 2장면/);
  assert.match(failure.body,/CORRIDOR_VIOLATION → COLLISION/);
  assert.match(failure.note,/독립 test 아님 · 후보 기본 채택 아님/);
  const regression=ppoDiagnosticSummary({runs:9,unique_scenes:4,refinement_attempts:0});
  assert.match(regression.note,/보정 호출 0회: 새 보정 효과는 미검증/);
  const pair={goals:7,collision_episodes:0,offroad_episodes:0};
  const comparison=ppoComparisonSummary({by_supplier:{PPO:{left:pair,right:pair}}});
  assert.match(comparison.body,/목표 7→7 · 충돌 0→0 · 도로이탈 0→0/);
});
const {ppoSacSummary}=require('../../web/sac_dashboard/app.js');
test('saved paired analyses distinguish matching, confounding and self comparison',()=>{
  const {ppoComparisonSummary}=require('../../web/sac_dashboard/app.js');
  const v=ppoComparisonSummary({name:'comparison',comparable:false,changed_axis:true,
    paired_conditions:9,unique_scenes:4,axis:'ppo',reasons:['different:source_sha256']});
  assert.match(v.body,/조건 차이 또는 미완료/);assert.match(v.body,/9쌍 \/ 원본 4장면/);
  assert.match(v.note,/독립 test 아님/);assert.match(v.note,/우월성 미판정/);
  assert.match(v.note,/different:source_sha256/);
  const self=ppoComparisonSummary({name:'self',comparable:true,changed_axis:false,axis:'generator'});
  assert.match(self.note,/비교 대상 동일 · 개선 실험 아님/);
});
test('PPO training budget completion never claims driving success',()=>{
  const {ppoTrainingSummary}=require('../../web/sac_dashboard/app.js');
  const v=ppoTrainingSummary({name:'test',status:'TRAINING_BUDGET_COMPLETE',training_updates:4,planned_updates:4,
    denominator:{train_scenes:27,train_conditions:28,independent_test_ready:false}});
  assert.match(v.body,/성능 미평가/);assert.match(v.body,/4\/4/);
  assert.match(v.note,/독립 평가 준비 미완료/);assert.match(v.note,/SAC 업데이트 0/);
  const c=ppoTrainingSummary({name:'probe',status:'COLLECTION_BUDGET_COMPLETE'});
  assert.match(c.body,/수집 예산 종료 · 학습 0/);
});
test('generator trial stays distinct from policy improvement',()=>{
  for(const diagnostic of [false,true]) {
    const view=ppoSacSummary({name:'trial',status:'PREPARED_NOT_RUN',diagnostic,current_lane_bounds_trial:true});
    assert.match(view.note,/전후방 경로 제약 비교 · 기본 채택 아님/);
    assert.match(view.note,/학습 0/);
  }
});
test('failed PPO collection exposes discarded decisions and missing checkpoint',()=>{
  const {ppoTrainingSummary}=require('../../web/sac_dashboard/app.js');
  const view=ppoTrainingSummary({name:'failed',status:'FAILED',planned_updates:4,
    decisions:700,physical_ticks:5502,error:'DATA_CORRUPTION',discarded_rollout_decisions:700});
  assert.match(view.body,/실패 · PPO 업데이트 0\/4/);
  assert.match(view.note,/오류: DATA_CORRUPTION/);
  assert.match(view.note,/폐기한 수집 결정 700회/);
  assert.match(view.note,/저장 체크포인트 없음/);
});
test('prepared and budget-limited PPO SAC runs are never called completed or qualified',()=>{
  const base={name:'fixture',denominator:{selected_conditions:20,unique_scenes:19},physical_ticks:2,completed_episodes:1};
  const prepared=ppoSacSummary({...base,status:'PREPARED_NOT_RUN'});
  assert.match(prepared.body,/주행 미실행/);
  const bounded=ppoSacSummary({...base,status:'BUDGET_LIMIT'});
  assert.match(bounded.body,/미완료 장면/);
  assert.match(bounded.body,/1\/20조건 · 원본 19장면/);
  assert.match(bounded.note,/성능 합격 미판정/);
});
test('paired diagnostic episodes do not inflate conditions or PPO selections',()=>{
  const view=ppoSacSummary({name:'comparison',diagnostic:true,status:'PREPARED_NOT_RUN',
    denominator:{selected_conditions:4,unique_scenes:4,planned_episodes:9},
    ppo_decisions:{FOLLOW:2},shadow_ppo_predictions:{FOLLOW:3}});
  assert.match(view.body,/0\/9회 · 고유 4조건 \/ 원본 4장면/);
  assert.match(view.note,/행동 지정 비교 포함/);
  assert.match(view.note,/예측\(미실행\)/);
  assert.doesNotMatch(view.note,/강제 초기 행동 없음/);
});

test('traffic partition comparison retains pairs and qualification limits',()=>{
  const {ppoDiagnosticSummary}=require('../../web/sac_dashboard/app.js');
  const v=ppoDiagnosticSummary({scope:'PAIRED_TRAFFIC_SCOPE_DEVELOPMENT_COMPARISON',pairs:9,unique_scenes:4,identical_cases:9,
    aggregate:{single:{outcomes:{ROUTE_GOAL:7,TASK_LOST:2}},multiple:{outcomes:{ROUTE_GOAL:7,TASK_LOST:2}}}});
  assert.match(v.body,/9쌍 \/ 고유 4장면/);assert.match(v.body,/자차 실행 동일 9\/9/);
  assert.match(v.body,/대상 유실 2→2/);assert.match(v.note,/PPO 우월성 미판정/);
});

test('train diagnostics and experimental PPO initialization remain distinct from validation',()=>{
  const {ppoSacSummary,ppoTrainingSummary}=require('../../web/sac_dashboard/app.js');
  const diagnostic=ppoSacSummary({diagnostic:true,denominator:{data_split:'train'}});
  assert.match(diagnostic.note,/train 장면 사전 진단/);
  assert.doesNotMatch(diagnostic.note,/개발 validation/);
  const training=ppoTrainingSummary({status:'RUNNING',experimental_training:'multi_lane_rears_frozen_sac',completed_commands:{AVOID:2}});
  assert.match(training.body,/가치 예측\/옵티마이저 새 초기화/);
  assert.match(training.body,/AVOID 완료 2회/);
  assert.match(training.note,/학습 완료는 주행 성능 입증이 아닙니다/);
});
