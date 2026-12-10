const test = require('node:test');
const assert = require('node:assert/strict');
const {completeEvaluation, sameCohort, deriveSummary, visibleEvaluations, visibleMedia, mediaPeriod, chooseRun,mergeEvaluationMedia,projectSummary,catalogNote} = require('../../web/sac_dashboard/app.js');
test('source retirement preserves result history and does not imply qualification',()=>{
  assert.equal(catalogNote(undefined),'');
  assert.match(catalogNote({status:'AVAILABLE',records:5}),/성능 합격을 뜻하지 않습니다/);
  const message=catalogNote({status:'AVAILABLE',records:5,retired_scripts:22,retired_compatibility_files:70,
    active_configurations:10,evaluation_configuration:'configs/evaluation/ppo_sac.json'});
  assert.match(message,/22개/);assert.match(message,/원본 결과는 보존/);
  assert.match(message,/catalog inventory/);assert.match(message,/catalog history/);
  assert.match(message,/루트 호환 파일 70개/);
  assert.match(message,/현재 실행은 python -m scripts/);
  assert.match(message,/현재 개발 설정 10개/);
  assert.match(message,/현재 평가 설정: configs\/evaluation\/ppo_sac.json/);
});
function evaluation(label, goals=0, count=4, state='COMPLETE') {
  return {label, state, summary:{episodes:count, outcomes:{ROUTE_GOAL:goals,COLLISION:count-goals}},
    episodes:Array.from({length:count},(_,i)=>({scene_id:'scene'+Math.floor(i/2),provider:i%2?'fixed_follow':'fixed_keep'}))};
}
function data() {
  return {evaluation_target:4, state:'RUNNING', process_alive:true,
    arms:[{arm:'candidate',state:'COMPLETE',job_state:'COMPLETE',updates:10000,total:10000},
      {arm:'control',state:'RUNNING',job_state:'RUNNING',updates:7000,total:10000}],
    evaluations:[evaluation('candidate'),evaluation('control',0,0,'PARTIAL / WAITING'),evaluation('candidate1000'),evaluation('rule_reference',2)],workers:[]};
}
test('training completed with collisions is a failed driving result',()=>{
  const s=deriveSummary(data());assert.match(s.title,/목표 도달 0 \/ 4회/);assert.equal(s.severity,'failure');assert.match(s.nextTitle,/대조군 학습 중/);
});
test('unassessed policies remain pending, never zero success',()=>{
  const d=data();d.evaluations=d.evaluations.filter(e=>e.label!=='candidate');
  assert.equal(deriveSummary(d).severity,'pending');assert.match(deriveSummary(d).title,/기다리고/);
});
test('partial report marked COMPLETE is not a full evaluation',()=>{
  const d=data();const e=evaluation('candidate',0,2);assert.equal(completeEvaluation(d,e),false);
});
test('duplicate scene/provider pairs cannot qualify as full evaluation',()=>{
  const d=data(), e=evaluation('candidate');e.episodes[3]=e.episodes[0];assert.equal(completeEvaluation(d,e),false);
});
test('100 percent goal success does not automatically claim stable policy',()=>{
  const d=data();d.evaluations[0]=evaluation('candidate',4);const s=deriveSummary(d);
  assert.equal(s.severity,'review');assert.match(s.body,/판단하지 않습니다/);
});
test('interrupted process changes the next action even if artifacts look complete',()=>{
  const d=data();d.process_alive=false;assert.match(deriveSummary(d).nextTitle,/실행 상태와 로그/);
});
test('same-cohort deltas reject mismatched scene identities',()=>{
  const d=data(),a=evaluation('candidate'),b=evaluation('candidate1000');assert.equal(sameCohort(d,a,b),true);
  b.episodes[0].scene_id='different';assert.equal(sameCohort(d,a,b),false);
});
test('history is opt-in and Rule is an explicitly retained reference',()=>{
  assert.deepEqual(visibleEvaluations(data(),false).map(e=>e.label),['candidate','control','rule_reference']);
  assert.deepEqual(visibleEvaluations(data(),true).map(e=>e.label),['candidate','control','rule_reference','candidate1000']);
});
test('single-arm manual experiments do not await an absent control',()=>{
  const d=data();d.arms=d.arms.slice(0,1);d.state='COMPLETE_PENDING_REVIEW';d.process_alive=false;
  assert.equal(deriveSummary(d).waiting.length,0);assert.match(deriveSummary(d).nextTitle,/완료된 결과/);
});

test('live parent cannot hide a missing training child',()=>{
  const d=data();d.arms[1].process_alive=false;assert.match(deriveSummary(d).nextTitle,/실행 상태와 로그/);
});

test('fan diagnostics are separate from training and historical videos',()=>{
  const d={media:[{label:'이번 실험',path:'new.gif'},{label:'7개 부채꼴 진단',period:'fan',path:'fan.gif'},
    {label:'candidate · 이전 1,000회',path:'old.gif'}]};
  assert.deepEqual(visibleMedia(d,'fan').map(m=>m.path),['fan.gif']);
  assert.deepEqual(visibleMedia(d,'current').map(m=>m.path),['new.gif']);
  assert.deepEqual(visibleMedia(d,'history').map(m=>m.path),['old.gif']);
  assert.equal(mediaPeriod(d.media[1]),'fan');
});

test('newest active run replaces stale default, manual selection stays pinned',()=>{
  assert.equal(chooseRun(['new-hybrid','old-pure'],'old-pure',false,null),'new-hybrid');
  assert.equal(chooseRun(['new-hybrid','old-pure'],'old-pure',true,null),'old-pure');
  assert.equal(chooseRun(['new-hybrid','old-pure'],'',false,'old-pure'),'old-pure');
});

function hybridData(){
  return {kind:'hybrid_pilot',phase:'SELF_WARMUP',state:'RUNNING',process_alive:true,
    warmup:{collected:150,target:5000},arms:[{arm:'hybrid',updates:0,total:1000,job_state:'RUNNING',process_alive:true}],
    evaluation_target:6,evaluations:[],workers:[],jobs:[]};
}
test('hybrid collection is distinct from SAC updates and driving success',()=>{
  const s=deriveSummary(hybridData());
  assert.match(s.nextTitle,/자기 경험 수집 중/);assert.match(s.nextBody,/150 \/ 5,000/);
  assert.equal(s.severity,'pending');
});
test('hybrid updating and interruption are reported without inherited 10000 updates',()=>{
  const d=hybridData();d.phase='SAC_UPDATES';d.warmup.collected=5000;d.arms[0].updates=10;
  assert.match(deriveSummary(d).nextBody,/10 \/ 1,000/);
  d.state='INTERRUPTED';d.arms[0].job_state='INTERRUPTED';
  assert.match(deriveSummary(d).nextTitle,/실행 상태와 로그/);
});
test('hybrid history remains recorded while the main table contains only Rule and trained SAC',()=>{
  const d=hybridData();d.evaluation_order=['hybrid','hybrid_before','unadapted','unadapted_before'];
  d.evaluations=d.evaluation_order.map(label=>evaluation(label,0,0,'PARTIAL / WAITING'));
  assert.deepEqual(visibleEvaluations(d,false).map(e=>e.label),['hybrid']);
  assert.equal(d.evaluations.length,4);
});

test('published GIFs show exactly Rule and trained fixed-seven SAC',()=>{
  const d=hybridData();d.name='run';d.evaluation_progress={learner_sha256:'after'};d.media=[];
  d.evaluations=[evaluation('hybrid',4,6),evaluation('hybrid_before',4,6)];
  const manifest={scope:'HYBRID_EVALUATION_COMPARISON_MEDIA',experiment:'run',after_learner_sha256:'after',
    artifacts:[{path:'run/visualization/a.gif',preview_path:'run/visualization/a.png',evidence_path:'run/visualization/a.json',period:'current',comparison_kind:'rule_after'},
      {path:'run/visualization/old.gif',preview_path:'run/visualization/old.png',evidence_path:'run/visualization/old.json',period:'current',comparison_kind:'rule_before_after'}],
    evaluations:[evaluation('rule_reference',4,6),evaluation('hybrid_before',4,6),evaluation('hybrid',4,6)]};
  const merged=mergeEvaluationMedia(d,manifest);
  assert.deepEqual(visibleEvaluations(merged,false).map(e=>e.label),['rule_reference','hybrid']);
  assert.equal(visibleMedia(merged,'current').length,1);
  assert.equal(visibleMedia(merged,'current')[0].comparison_kind,'rule_after');
  assert.deepEqual(visibleMedia(merged,'current')[0].panel_labels,['Rule-Based','SAC 학습 모델 · 7후보']);
  assert.equal(merged.evaluations.find(e=>e.label==='hybrid_before').summary.episodes,6);
  assert.equal(mergeEvaluationMedia(d,{...manifest,after_learner_sha256:'other'}),d);
  assert.equal(mergeEvaluationMedia(d,{...manifest,artifacts:[{path:'../escape.gif'}]}),d);
});

test('workspace code and synthetic verification never imply a trained five-mode policy',()=>{
  const status={five_behavior:{code_present:true,verification:{status:'PASS',source_matches:false}},processes:[]};
  const result=projectSummary(status);
  assert.match(result.verification,/현재 코드 재검증 필요/);
  assert.match(result.policy,/아직 확인되지/);
  assert.match(result.processes,/확인 시각/);
});
