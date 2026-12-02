const test=require('node:test'),assert=require('node:assert/strict');
const {policyComparisonMatches:matches}=require('../../web/sac_dashboard/five_behavior.js');
test('policy GIFs require the selected run, model checkpoint and local media paths',()=>{
 const d={name:'pilot',updates:1000,checkpoint:{path:'pilot/checkpoints/final'}};
 const m={scope:'MATCHED_POLICY_COMPARISON_MEDIA',run:'pilot',updates:1000,checkpoint:d.checkpoint.path,
  artifacts:[{path:'pilot/visualization/policy-comparison/KEEP.gif',evidence:'pilot/visualization/policy-comparison/KEEP.json'}]};
 assert.ok(matches(m,d));
 assert.ok(!matches({...m,updates:537},d));
 assert.ok(!matches({...m,checkpoint:'other/checkpoint'},d));
 assert.ok(!matches({...m,run:'other'},d));
 for(const path of ['../KEEP.gif','https://example.com/KEEP.gif','pilot/visualization/policy-comparison/../KEEP.gif'])
  assert.ok(!matches({...m,artifacts:[{...m.artifacts[0],path}]},d));
 assert.ok(!matches({...m,artifacts:[]},d));
});
