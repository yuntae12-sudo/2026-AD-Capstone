const test=require('node:test'),assert=require('node:assert/strict');
const {readinessPolicyLabel}=require('../../web/sac_dashboard/five_behavior.js');
test('zero-residual reference is not mislabeled as learned actor output',()=>{
 const checkpoint={learner_sha256:'0123456789abcdef'};
 const rule=readinessPolicyLabel({policy_kind:'rule-reference',inference_checkpoint:checkpoint,model_updates:1000});
 assert.match(rule,/SAC 잔차 0/);assert.match(rule,/Frenet teacher 아님/);assert.doesNotMatch(rule,/사용 모델/);
 assert.match(readinessPolicyLabel({policy_kind:'sac',inference_checkpoint:checkpoint,model_updates:1000}),/공동 학습 1000회/);
});
const {readinessManifestMatches:matches,readinessReportMatches:report,readinessVerdict:verdict,readinessAuditMatches:audit}=require('../../web/sac_dashboard/five_behavior.js');
test('short-drive evidence is bound to the selected run and source actor',()=>{
 const m={schema:'five_behavior_short_drive_links_v1',run:'joint',actor_sha256:'source',arms:[{report:'trial/before/report.json'}]};
 assert.ok(matches(m,'joint'));assert.ok(!matches(m,'other'));
 assert.ok(!matches({...m,arms:[{report:'../report.json'}]},'joint'));
 assert.ok(matches({...m,arms:Array(8).fill(m.arms[0])},'joint'));
 assert.ok(matches({...m,arms:Array(11).fill(m.arms[0])},'joint'));
 assert.ok(matches({...m,arms:Array(14).fill(m.arms[0])},'joint'));
 assert.ok(matches({...m,arms:Array(65).fill(m.arms[0])},'joint'));
 assert.ok(matches({...m,arms:Array(130).fill(m.arms[0])},'joint'));
 assert.ok(!matches({...m,arms:Array(257).fill(m.arms[0])},'joint'));
 assert.ok(!matches({...m,arms:[]},'joint'));
 const r={scope:'SHORT_DRIVE_DIAGNOSTIC',training_updates:0,replay_insertions:0,initialization:{learner_sha256:'source'}};
 assert.ok(report(r,m));assert.ok(!report({...r,training_updates:1},m));
 assert.ok(!report({...r,initialization:{learner_sha256:'other'}},m));
});
test('completed failed drive is not training permission and running is not a pass',()=>{
 assert.match(verdict({status:'COMPLETE',training_ready:false}),/보류/);
 assert.match(verdict({status:'RUNNING',training_ready:true}),/미완료/);
 assert.match(verdict({status:'COMPLETE',training_ready:true}),/일반화 검증 아님/);
});
test('command feasibility evidence must match the scenario manifest and cannot be a rollout',()=>{
 const m={manifest_sha256:'manifest'};
 const r={scope:'COMMAND_FEASIBILITY_AUDIT',manifest_sha256:'manifest',training_updates:0,rollout_ticks:0,conditions:[]};
 assert.ok(audit(r,m));
 assert.ok(!audit({...r,manifest_sha256:'other'},m));
 assert.ok(!audit({...r,rollout_ticks:1},m));
 assert.ok(!audit({...r,scope:'SHORT_DRIVE_DIAGNOSTIC'},m));
 assert.ok(!audit({...r,manifest_sha256:undefined},{}));
});
test('native checkpoint diagnostics must bind the actual evaluated model',()=>{
 const m={actor_sha256:'initial'};
 const r={scope:'SHORT_DRIVE_DIAGNOSTIC',training_updates:0,replay_insertions:0,initialization:{learner_sha256:'initial'},inference_checkpoint:{learner_sha256:'trained'}};
 assert.ok(!report(r,m));
 assert.ok(!report(r,m,{checkpoint_sha256:'other'}));
 assert.ok(report(r,m,{checkpoint_sha256:'trained'}));
 assert.ok(!report({...r,inference_checkpoint:null},m,{checkpoint_sha256:'trained'}));
});
