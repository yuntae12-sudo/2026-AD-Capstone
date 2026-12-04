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
