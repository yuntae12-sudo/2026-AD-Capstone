const test=require('node:test'),assert=require('node:assert/strict');
const {traceChoices,traceFrameList,traceCheckLabel,traceSignalColor,traceFailureLabel,traceCollisionLabel,tracePayloadMatches}=require('../../web/sac_dashboard/five_behavior.js');
test('WOMD flashing caution and unknown signals are never shown as green',()=>{
 assert.equal(traceSignalColor(8),traceSignalColor(5));
 assert.notEqual(traceSignalColor(8),traceSignalColor(6));
 assert.notEqual(traceSignalColor(0),traceSignalColor(6));
 assert.equal(traceSignalColor(7),traceSignalColor(4));
});
test('STOP filtering includes a KEEP-start episode that actually transitions to STOP',()=>{
 const index={episodes:[{uid:'first',initial_mode:'KEEP',modes:['KEEP','STOP']},{uid:'second',initial_mode:'FOLLOW',modes:['FOLLOW']}]};
 assert.deepEqual(traceChoices(index,'STOP').map(x=>x.uid),['first']);
 assert.deepEqual(traceChoices(index,'all').map(x=>x.uid),['second','first']);
 assert.deepEqual(traceFrameList({frames:[{tick:0,mode:'KEEP'},{tick:5,mode:'STOP'}]},'STOP'),[{tick:0,mode:'KEEP'},{tick:5,mode:'STOP'}]);
});
test('mode selection preserves intervening behavior and the physical playback clock',()=>{
 const {traceFrameDelay}=require('../../web/sac_dashboard/five_behavior.js');
 const frames=Array.from({length:21},(_,tick)=>({tick,time_s:tick*.1,mode:tick<10||tick===20?'FOLLOW':'KEEP'}));
 const visible=traceFrameList({frames},'FOLLOW');
 assert.equal(visible.length,21);assert.equal(visible[10].mode,'KEEP');
 assert.ok(Math.abs(traceFrameDelay(visible[9],visible[10])-100)<1e-9);
 assert.equal(traceFrameDelay(frames[9],frames[20]),1100);
 assert.equal(traceFrameDelay(frames[9],frames[20],2),550);
});
test('collection data must never masquerade as fixed-checkpoint evaluation',()=>{
 const {validTraceSource}=require('../../web/sac_dashboard/five_behavior.js');
 const p={schema:'five_behavior_recorded_trace_v1',run:'a',episode:{episode_uid:'1'},frames:[{}]};
 assert.equal(tracePayloadMatches(p,'a','1','validation-update-0001000'),false);
 assert.equal(tracePayloadMatches({...p,source:'validation-update-0001000'},'a','1','validation-update-0001000'),true);
 assert.equal(validTraceSource('../validation-update-0001000'),false);
 assert.equal(validTraceSource('validation-update-0001000'),true);
});
test('unevaluated fan candidates are unknown, never false failures or successes',()=>{
 assert.equal(traceCheckLabel({check:null},0),'미검사');
 assert.equal(traceCheckLabel({offset_m:0,check:{valid:true}},0),'통과 · 선택');
 assert.equal(traceCheckLabel({check:{valid:false,reason:'KINEMATIC_LIMIT'}},null),'KINEMATIC_LIMIT');
});
test('diagnostic labels show first physical violation and unresolved sampling resolution',()=>{
 const failure=traceFailureLabel({valid:false,reason:'KINEMATIC_LIMIT',first_failure:{constraint:'curvature',time_from_now_s:.12,measured_value:.4,limit_value:.3,unit:'1/m',position_world_xy_m:[1,2]}});
 assert.match(failure,/curvature/);assert.match(failure,/t\+0\.120s/);assert.match(failure,/0\.4001\/m \/ 한계 0\.3001\/m/);
 const unresolved=traceFailureLabel({valid:false,reason:'UNRESOLVED_SWEEP',sweep_diagnostics:{required_interval_s:.0015,minimum_supported_interval_s:.002,estimated_ego_max_speed_mps:61}});
 assert.match(unresolved,/1\.50ms/);assert.match(unresolved,/61\.00m\/s/);
});
test('collision label keeps actor and ego-relative longitudinal direction',()=>{
 assert.equal(traceCollisionLabel([{actor_id:8,center_side:'BEHIND',relative_longitudinal_m:-2,relative_longitudinal_velocity_mps:4}]),'actor 8 · 중심 BEHIND -2.00m · 상대속도 4.00m/s');
});
test('late or mismatched trace cannot replace another run episode',()=>{
 const p={schema:'five_behavior_recorded_trace_v1',run:'a',episode:{episode_uid:'1'},frames:[{}]};
 assert.equal(tracePayloadMatches(p,'a','1'),true);
 assert.equal(tracePayloadMatches(p,'b','1'),false);assert.equal(tracePayloadMatches(p,'a','2'),false);
});
test('rear geometry uses ego heading and distinguishes rejected proposals from selected paths',()=>{
 const {traceForwardExtent,traceReverseLabel}=require('../../web/sac_dashboard/five_behavior.js');
 const ego={xy:[100,200],yaw:Math.PI/2};
 assert.deepEqual(traceForwardExtent(ego,[[100,198],[100,203]]),{minimum:-2,endpoint:3});
 assert.equal(traceForwardExtent(null,[[0,0]]),null);
 assert.equal(traceForwardExtent(ego,[[NaN,1]]),null);
 const f={ego,decision:{original_xy:[[100,198]],selected_offset_m:null,candidates:[{offset_m:0,xy_world:[[100,198]],check:{valid:false}},{offset_m:1,xy_world:[[100,201]],check:null}]}};
 assert.match(traceReverseLabel(f),/후방 점 포함 후보 1\/2/);
 assert.match(traceReverseLabel(f),/선택 후보 없음/);
 f.decision.selected_offset_m=1;f.decision.candidates[1].check={valid:true};
 assert.match(traceReverseLabel(f),/선택 후보 후방 최대 0.00m/);
});
test('first rejection, emergency and rear proposal remain different events within one command',()=>{
 const {traceFailureSequence,traceFailureSequenceLabel}=require('../../web/sac_dashboard/five_behavior.js');
 const row=(tick,command_id,accepted,source,x)=>({tick,command_id,mode:'MERGE',ego:{xy:[0,0],yaw:0},decision:{original_xy:[[x,0]]},result:{accepted,source,check_reason:accepted?'OK':'PREDICTED_OFFROAD'}});
 const frames=[row(0,1,false,'EMERGENCY',2),row(1,1,false,'EMERGENCY',-1),row(2,2,true,'NEW',3),row(3,2,true,'NEW',4)];
 const a=traceFailureSequence({frames},frames[1]);
 assert.equal(a.rejectedTick,0);assert.equal(a.emergencyTick,0);assert.equal(a.rearTick,1);
 const b=traceFailureSequence({frames},frames[3]);
 assert.equal(b.rejectedTick,null);assert.equal(b.emergencyTick,null);assert.equal(b.rearTick,null);
 assert.match(traceFailureSequenceLabel({frames},frames[1]),/사건 시점만으로 원인을 확정하지 않습니다/);
});
test('missing geometry cannot be mistaken for proof of no rear proposals',()=>{
 const {traceFailureSequenceLabel}=require('../../web/sac_dashboard/five_behavior.js');
 const f={tick:1,command_id:1,mode:'AVOID',decision:{},result:{accepted:true,source:'NEW'}};
 assert.match(traceFailureSequenceLabel({frames:[f]},f),/경로 좌표 미기록/);
 assert.match(traceFailureSequenceLabel({frames:[f]},{...f,command_id:null}),/확인 불가/);
});
