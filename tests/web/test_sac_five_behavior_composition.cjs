const test=require('node:test'),assert=require('node:assert/strict');
const {collectionMatches,collectionRatio,collectionStopRows}=require('../../web/sac_dashboard/five_behavior.js');
test('collection cannot be mistaken for another run or performance evaluation',()=>{
 const c={schema:'five_behavior_collection_composition_v1',run:'train',scope:'COLLECTION_COMPOSITION_NOT_PERFORMANCE'};
 assert.equal(collectionMatches(c,'train'),true);assert.equal(collectionMatches(c,'smoke'),false);
 assert.equal(collectionMatches({...c,scope:'DEVELOPMENT_VALIDATION'},'train'),false);
});
test('zero denominator is unmeasured rather than zero success',()=>{
 assert.equal(collectionRatio(0,0),'—');assert.equal(collectionRatio(1,4),'1 / 4 · 25.0%');
});
test('normal HOLD, stopping before goal, and unknown position remain distinct',()=>{
 const r=collectionStopRows({stop:{hold:5,goal_ahead:10,at_goal_pending:2,outside_goal_other:1,unknown:3}});
 assert.deepEqual(r.map(x=>x.count),[5,10,2,1,3]);
 assert.equal(r[0].label,'HOLD 대기');assert.equal(r[1].label,'목표 앞 정지');
 assert.equal(r[4].label,'위치·기준 미확인');
});
