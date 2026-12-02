const test = require('node:test');
const assert = require('node:assert/strict');
const {summary, commands, selectEvaluation} = require('../../web/sac_dashboard/five_behavior.js');

function fixture(){return {name:'joint',smoke:false,state:'RUNNING',phase:'MODE_COVERAGE',
  warmup:{collected:6000,target:5000},minimum_replay_per_mode:64,missing_collection_modes:['MERGE'],
  updates:0,update_target:1000,manifest:'my data/manifest.json',configuration:'configs/joint.json',evaluations:[]};}
test('enough global experience still waits for MERGE coverage',()=>{
  const s=summary(fixture());assert.match(s.nextTitle,/부족한 행동/);assert.match(s.nextBody,/MERGE/);
  assert.match(s.nextBody,/5000/);assert.match(s.nextBody,/64/);
});
test('completed smoke is not training or driving qualification',()=>{
  const s=summary({...fixture(),smoke:true,state:'COMPLETE',phase:'COMPLETE',checkpoint_roundtrip_verified:true});
  assert.match(s.title,/연결 점검/);assert.match(s.nextBody,/본 학습은 별도/);assert.notEqual(s.severity,'success');
});
test('stale RUNNING report warns that the actual process is absent',()=>{
  const s=summary({...fixture(),state:'PROCESS_NOT_RUNNING',phase:'STOPPED'});
  assert.match(s.nextBody,/프로세스가 없습니다/);assert.equal(s.severity,'failure');
});
test('update target can be met while waiting for episode finish',()=>{
  const s=summary({...fixture(),updates:1000,phase:'FINISHING_EPISODE'});
  assert.match(s.nextBody,/끝난 뒤 저장/);
});
test('commands preserve the selected configuration and quote shell paths',()=>{
  const d={...fixture(),name:"run's space"},c=commands(d,'stamp');
  assert.match(c.train,/--manifest 'my data\/manifest.json'/);
  assert.match(c.train,/--configuration 'configs\/joint.json'/);
  assert.match(c.resume,/run'\\''s space\/latest-checkpoint.json/);
  assert.match(c.evaluate,/--all-scenes/);assert.match(c.monitor,/^watch -n 5 /);
});
test('evaluation follows newest model unless user selected a historical one',()=>{
  const d={...fixture(),evaluations:[{id:'new',updates:1000},{id:'old',updates:500}]};
  assert.equal(selectEvaluation(d,null).id,'new');assert.equal(selectEvaluation(d,'old').id,'old');
  assert.equal(selectEvaluation({...d,evaluations:[]},null),null);
});
test('traffic scope distinguishes approved separate learning from old comparison',()=>{
  const {trafficDescription}=require('../../web/sac_dashboard/five_behavior.js');
  assert.match(trafficDescription({}),/기록 재생 교통/);
  assert.match(trafficDescription({traffic_semantics:{model:'bounded_rear_idm_v1'}}),/비교 전용/);
  const label=trafficDescription({traffic_semantics:{model:'bounded_command_rear_idm_v2'}});
  assert.match(label,/별도 반응형/);assert.match(label,/한 대/);assert.match(label,/선택되지 않은 차량/);
  const mapped=trafficDescription({traffic_semantics:{model:'mapped_command_rear_idm_v3'}});
  assert.match(mapped,/비교 전용/);assert.match(mapped,/원래 유한 경로/);
  assert.match(mapped,/기본 채택·학습 허용을 의미하지 않습니다/);
  const pilot=trafficDescription({traffic_semantics:{model:'mapped_command_rear_idm_v3',status:'USER_APPROVED_SEPARATE_TRAINING_EXPERIMENT'}});
  assert.match(pilot,/제한 학습/);assert.doesNotMatch(pilot,/비교 전용/);
});

test('verified migration command retains target and original input but uses new checkpoint/output',()=>{
  const {resumePlanMatches}=require('../../web/sac_dashboard/five_behavior.js');
  const d={...fixture(),updates:505,checkpoint:{path:'joint/checkpoints/saved'}};
  const p={schema:'sac_stationary_resume_plan_v1',status:'READY_NOT_STARTED',run:'joint',updates:505,target:1000,
    source_checkpoint:d.checkpoint.path,configuration:d.configuration,manifest:d.manifest,
    checkpoint:'outputs/fix/checkpoint',next_output:'outputs/joint_resumed',source_manifest_sha256:'sourcehash',learner_sha256:'modelhash'};
  const m={migration:{kind:'stationary_rear_bugfix_v1',source:'/repo/outputs/joint/checkpoints/saved',source_manifest_sha256:'sourcehash'},
    run_state:{progress:{updates:505}},hashes:{'learner.msgpack':'modelhash'}};
  const a={status:'PASS',updates:505,all_learner_optimizer_leaves_equal:true,next_balanced_batch_256_equal:true,all_run_state_equal:true};
  assert.equal(resumePlanMatches(p,d,m,a),true);
  assert.equal(resumePlanMatches({...p,updates:504},d,m,a),false);
  assert.equal(resumePlanMatches({...p,checkpoint:'outputs/../unsafe'},d,m,a),false);
  assert.equal(resumePlanMatches(p,d,m,{...a,status:'FAILED'}),false);
  assert.equal(resumePlanMatches({...p,learner_sha256:'different'},d,m,a),false);
  const c=commands({...d,resumePlan:p},'stamp');
  assert.match(c.resume,/--checkpoint 'outputs\/fix\/checkpoint'/);
  assert.match(c.resume,/--platform cpu --output 'outputs\/joint_resumed'/);
  assert.doesNotMatch(c.resume,/online-updates|warmup|latest-checkpoint/);
});
