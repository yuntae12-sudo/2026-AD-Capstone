const test=require('node:test');
const assert=require('node:assert/strict');
const {ppoSacSummary}=require('../../web/sac_dashboard/app.js');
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
