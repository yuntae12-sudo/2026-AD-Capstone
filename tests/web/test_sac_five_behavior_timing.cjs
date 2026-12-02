const test=require('node:test'),assert=require('node:assert/strict');
const {timingMatches,timingRows,timingMilliseconds}=require('../../web/sac_dashboard/five_behavior.js');
test('timing belongs to its run and log-boundary scope',()=>{
 const t={schema:'five_behavior_external_timing_v1',run:'train',scope:'OBSERVED_LOG_BOUNDARIES_NOT_FUNCTION_PROFILE'};
 assert.equal(timingMatches(t,'train'),true);
 assert.equal(timingMatches(t,'smoke'),false);
 assert.equal(timingMatches({...t,scope:'GPU_KERNEL_PROFILE'},'train'),false);
 assert.equal(timingMatches(null,'train'),false);
});
test('bookkeeping is not presented as an independent additive stage',()=>{
 const stages={collection:{n:10},learner:{n:9},post_tick_bookkeeping:{n:10}};
 assert.deepEqual(timingRows({stages}).map(x=>x.n),[10,9]);
});
test('unmeasured and zero timing are different',()=>{
 assert.equal(timingMilliseconds(null),'—');
 assert.equal(timingMilliseconds(NaN),'—');
 assert.equal(timingMilliseconds(0),'0.0 ms');
});
