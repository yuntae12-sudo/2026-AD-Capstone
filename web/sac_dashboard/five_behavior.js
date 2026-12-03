'use strict';
// Shares the existing dashboard's DOM helpers; pure summaries also run in Node.
const FIVE_MODES = ['KEEP','FOLLOW','MERGE','AVOID','STOP'];
const FIVE_PHASES = {SELF_WARMUP:'초기 경험 수집 중',MODE_COVERAGE:'부족한 행동 경험 수집 중',SAC_UPDATES:'SAC 학습 중',EVALUATION:'행동별 평가 중',FINISHING_EPISODE:'현재 주행 종료·저장 대기',COMPLETE:'실행 완료',STOPPED:'실행 중단'};
const FIVE_STATES = {RUNNING:'진행 중',COMPLETE:'실행 완료',FAILED:'오류',INTERRUPTED:'강제 중단',STOPPED_AT_EPISODE_BOUNDARY:'저장 후 중단',PROCESS_NOT_RUNNING:'실행 프로세스 없음'};

function fiveSummary(d) {
  const title = d.smoke ? '5행동 실행 연결 점검' : '5행동 SAC 공동 학습';
  let nextTitle = FIVE_PHASES[d.phase] || '실행 기록 확인';
  let nextBody = '';
  if(d.state === 'PROCESS_NOT_RUNNING') nextBody='보고서는 진행 중으로 남아 있지만 이 실행의 프로세스가 없습니다. 마지막 저장 지점과 오류를 확인하세요.';
  else if(d.state === 'FAILED' || d.state === 'INTERRUPTED') nextBody=d.error||'오류 기록과 마지막 저장 지점을 확인하세요.';
  else if(d.state === 'STOPPED_AT_EPISODE_BOUNDARY') nextBody='에피소드 종료 상태를 저장했습니다. 재개 명령으로 이어갈 수 있습니다.';
  else if(d.phase === 'MODE_COVERAGE' || d.phase === 'SELF_WARMUP') nextBody=`전체 경험 ${d.warmup.target}개 이상, 각 행동 ${d.minimum_replay_per_mode}개 이상이 필요합니다. 부족한 행동: ${d.missing_collection_modes.join(' · ')||'없음'}.`;
  else if(d.phase === 'SAC_UPDATES') nextBody=`SAC ${d.updates} / ${d.update_target}회. 아래에서 행동별 경험과 학습 그래프를 확인하세요.`;
  else if(d.phase === 'EVALUATION') nextBody=`평가 ${d.active_evaluation?.completed_episodes||0} / ${d.active_evaluation?.expected_episodes||0} episode. 학습 중간 평가 결과는 해당 업데이트 시점의 모델 결과입니다.`;
  else if(d.phase === 'FINISHING_EPISODE') nextBody='업데이트 예산은 채웠습니다. 현재 episode가 끝난 뒤 저장과 남은 평가를 마칩니다.';
  else if(d.state === 'COMPLETE') nextBody=d.smoke ? (d.checkpoint_roundtrip_verified?'실행 연결과 저장·복원 확인을 마쳤습니다. 본 학습은 별도 명령으로 시작하세요.':'점검 종료 기록을 확인하세요. 저장·복원 확인 상태가 아직 없습니다.') : '학습 실행을 마쳤습니다. 아래 행동별 평가와 미평가 항목을 함께 확인하세요.';
  return {title,nextTitle,nextBody,severity:['FAILED','INTERRUPTED','PROCESS_NOT_RUNNING'].includes(d.state)?'failure':'pending',
    body:d.smoke?'실제 장면의 경험 수집·SAC 1회 업데이트·저장 복원을 확인하는 단계입니다. 본 학습과 주행 성능 평가를 구분합니다.':'명령·목표에 따라 기존 7후보를 실행하고, 다섯 행동의 자기 경험으로 하나의 SAC를 학습합니다. 상위 명령은 수집용 공급기입니다.'};
}

function trafficDescription(d){
  const model=d.traffic_semantics?.model||'log_replay';
  if(model==='mapped_command_rear_idm_v3'){
    const learning=d.traffic_semantics?.status==='USER_APPROVED_SEPARATE_TRAINING_EXPERIMENT';
    return (learning?'별도 지도 뒤차 제한 학습 · 초기 인계 등 알려진 한계를 포함합니다. ':'지도 경로·현재 선행차 인식 비교 전용 · ')+
      '선택된 뒤차 한 대의 기록 경로를 연결된 지도 안에서만 연장합니다. 연장이 불가능하면 원래 유한 경로를 유지하며, 나머지 차량은 기록 재생입니다. '+
      (learning?'일반 주행 성능 검증 완료를 뜻하지 않습니다.':'기본 채택·학습 허용을 의미하지 않습니다.');
  }
  if(model==='bounded_command_rear_idm_v2')return '별도 반응형 뒤차 실험 · 수락된 명령 차로의 관측 뒤차 한 대가 자차에 반응합니다. 선택되지 않은 차량은 기록 재생이며, 로그재생 실험과 분리해 평가합니다.';
  if(model==='bounded_rear_idm_v1')return '반응형 뒤차 비교 전용 · 초기 AVOID 목표 차로의 뒤차 한 대만 제어합니다. 학습 환경 채택 결과가 아닙니다.';
  if(model==='log_replay')return '기록 재생 교통 · 주변 차량은 자차에 반응하지 않고 원본 궤적을 따릅니다.';
  return '교통 모델: '+model+' · 실행 보고서의 조건을 확인하세요.';
}
function fiveDuration(seconds){const n=Math.max(0,Math.floor(seconds||0));return `${Math.floor(n/3600)}시간 ${Math.floor(n/60)%60}분 ${n%60}초`;}
function fiveReportLinks(d){$('joint-reports').replaceChildren(...d.links.map(l=>{const a=el('a',l.label);a.href='/media?path='+encodeURIComponent(l.path);a.target='_blank';a.rel='noopener';return a;}));}
function fiveCard(title,value,target,unit,note){const c=el('article',null,'card'),n=el('div',num(value),'number');n.append(el('small',` / ${num(target)}${unit}`));c.append(el('h3',title),n,bar(value,target),el('p',note));return c;}

function renderFiveOverview(d) {
  const s=fiveSummary(d);
  $('verdict').className='verdict '+s.severity;
  $('verdict-title').textContent=s.title;$('verdict-body').textContent=s.body;
  $('next-title').textContent=s.nextTitle;$('next-body').textContent=s.nextBody;
  $('scope-note').textContent='SAC · 7후보 · KEEP / FOLLOW / MERGE / AVOID / STOP';
  $('run-state').textContent=(d.smoke?'연결 점검 · ':'공동 학습 · ')+(FIVE_STATES[d.state]||d.state);
  $('execution-note').textContent=d.process_alive?'이 실행의 프로세스가 확인됩니다. 웹을 닫아도 작업은 계속됩니다.':'이 실행의 프로세스는 현재 없습니다. 저장된 결과를 표시합니다.';
  const done=FIVE_MODES.length-d.missing_collection_modes.length;
  $('verdict-stats').replaceChildren(...[['완료한 episode',num(d.episodes)],['누적 경험',num(d.valid_transitions)+'개'],['SAC 업데이트',`${num(d.updates)} / ${num(d.update_target)}`]].map(([k,v])=>{const b=el('div');b.append(el('span',k),el('strong',v));return b;}));
  $('experiment-explanation').replaceChildren(el('h3',d.smoke?'연결 점검과 본 학습을 구분합니다':'다섯 행동의 경험을 함께 학습합니다'),
    el('p','KEEP 차로 유지 · FOLLOW 앞차 추종 · MERGE 합류 · AVOID 회피 · STOP 부드러운 정지·재출발.'),
    el('p',`학습 데이터의 MERGE 고유 장면은 ${d.coverage.train?.MERGE?.unique_scenes||0}개입니다. 같은 장면을 반복한 경험 수와 서로 다른 장면 수를 구분합니다.`,'footnote'));
  const line=el('div',null,'total-line');line.append(el('span','행동별 학습 시작 조건'),el('strong',`${done} / 5행동`));
  $('total').replaceChildren(line,bar(done,5),el('p',d.ready_for_update?'전체 경험 수와 다섯 행동의 최소 저장량을 충족했습니다.':`부족한 행동: ${d.missing_collection_modes.join(' · ')||'없음'} · 전체 경험 최소량도 함께 충족해야 합니다.`,'footnote'));
  $('arms').replaceChildren(
    fiveCard('현재 저장된 경험',d.warmup.collected,d.warmup.target,'개',`학습 시작 최소량 · ${pct(Math.min(1,d.warmup.collected/d.warmup.target))}. 행동별 조건과 함께 확인합니다.`),
    fiveCard(d.smoke?'점검용 SAC 업데이트':'SAC 학습 진행',d.updates,d.update_target,'회',`${pct(d.updates/d.update_target)} · 학습 완료 비율이며 주행 성공률은 아닙니다.`));
  $('joint-mode-cards').replaceChildren(...FIVE_MODES.map(mode=>{
    const n=d.replay_by_mode[mode], c=el('article',null,'card mode-card');
    const top=el('div',null,'card-top');top.append(el('h3',mode),el('span',n>=d.minimum_replay_per_mode?'최소량 충족':'경험 수집 필요','tag'));
    c.append(top,el('strong',num(d.collected_by_mode[mode])+'개','mode-count'),el('p','누적 수집'),
      bar(n,d.minimum_replay_per_mode),el('p',`현재 저장 ${num(n)} / 최소 ${num(d.minimum_replay_per_mode)}개`),
      el('p',`실제 실행 ${num(d.actual_ticks_by_mode[mode]||0)} tick`,'footnote'));return c;
  }));
  const t=d.current_tick||{},age=Math.floor(d.activity_age_seconds||0),point=t.tick==null?'첫 tick 기록 대기':`tick ${t.tick} · ${t.mode||'—'} · ${t.stage||'—'} · ${t.source||'—'}`;
  $('joint-activity').replaceChildren(el('strong',point),el('p',`장면 ${t.scene_id||'—'} · 속도 ${t.speed_mps==null?'—':t.speed_mps.toFixed(2)+' m/s'}`),
    el('p',`마지막 기록 ${age}초 전 · 보고된 경과 ${fiveDuration(d.elapsed_seconds)} · ${d.device||'장치 확인 중'}`,'footnote'));
  if(d.process_alive&&age>=60)$('joint-activity').append(el('p','프로세스는 살아 있지만 새 기록을 기다리고 있습니다. 컴파일·계산·저장 중인지 실행 터미널에서 확인하세요.','notice'));
  $('joint-checkpoint').textContent=d.checkpoint?`최근 저장: episode ${d.checkpoint.episodes} · update ${d.checkpoint.updates}${d.smoke&&d.checkpoint_roundtrip_verified?' · 저장·복원 확인 완료':''}`:'완료된 저장 지점 대기';
  const transfer=d.initialization?.kind==='transfer_actor_only_fresh_critics_optimizers_alpha_replay';
  $('joint-resume-origin').textContent=(d.resumed_from?'재개 실행 · 이전 checkpoint의 누적 경험과 업데이트를 포함합니다.':transfer?'기존 Actor만 이전 · Critic·optimizer·replay는 새로 시작합니다.':'새 모델·새 자기 경험으로 시작한 실행입니다.')+(transfer?` 원본 Actor ${num(d.initialization.inherited_actor_updates)}회 + 이번 실행 ${num(d.updates)}회. 5행동 성능은 별도 검증 대상입니다.`:'');
  $('joint-resume-origin').textContent+=' '+trafficDescription(d);
  renderCollection(d);
  renderTiming(d);
  renderReadiness(d);
  const ev=d.active_evaluation;
  $('jobs').replaceChildren(...[['실행 단계',s.nextTitle],['개발 평가',ev?`${ev.completed_episodes} / ${ev.expected_episodes} episode`:d.evaluations.length?`${d.evaluations.length}개 평가 기록`:'평가 기록 대기'],['저장', $('joint-checkpoint').textContent]].map(([k,v])=>{const n=el('div',k,'job');n.append(el('span',v));return n;}));
  $('updated').textContent+=' · 집계 기록 '+new Date(d.report_updated_at).toLocaleTimeString('ko-KR');
}

function selectFiveEvaluation(d,previous){return d.evaluations.find(e=>e.id===previous)||d.evaluations[0]||null;}
function renderFiveResults(d){
  const choice=$('joint-evaluation');
  if(choice.dataset.run!==d.name){choice.dataset.pinned='false';choice.dataset.run=d.name;}
  const previous=choice.dataset.pinned==='true'?choice.value:null;
  choice.replaceChildren(...d.evaluations.map(e=>{const o=el('option',`update ${e.updates} · ${FIVE_STATES[e.status]||e.status} · ${e.completed_episodes}/${e.expected_episodes}`);o.value=e.id;return o;}));
  const evaluation=selectFiveEvaluation(d,previous);choice.disabled=!evaluation;
  if(evaluation)choice.value=evaluation.id;else choice.append(el('option','평가 기록 없음'));
  $('joint-evaluation-note').textContent=evaluation?
    `update ${evaluation.updates} 모델의 개발 평가 · ${evaluation.current_model?'현재 업데이트 시점':'현재 학습보다 이전 시점'} · ${evaluation.completed_episodes}/${evaluation.expected_episodes} episode. 독립 test가 아니며 전체 5행동 성능 입증과 구분합니다.`:
    '아직 개발 평가 결과가 없습니다. 학습 중 수집한 episode를 평가 성공률로 사용하지 않습니다.';
  $('joint-evaluation-progress').replaceChildren();
  if(evaluation)$('joint-evaluation-progress').append(bar(evaluation.completed_episodes,evaluation.expected_episodes));
  const selected=$('joint-provider').value, modes=FIVE_MODES.filter(m=>selected==='all'||m===selected);
  $('joint-evaluation-rows').replaceChildren(...modes.map(mode=>{
    const s=evaluation?.by_mode[mode],available=d.coverage.validation?.[mode]?.unique_scenes||0;
    const status=available===0?'미평가 · 장면 없음':!s?.episodes?'평가 대기':s.invalid_data_episodes?'데이터 오류 포함':evaluation.status==='COMPLETE'?'평가 완료':'부분 평가';
    const row=el('tr');[mode,status,`${s?.unique_scenes||0} / ${available}`,s?.scorable_episodes||0,pct(s?.route_goal_rate),pct(s?.collision_rate),pct(s?.task_completion_rate),
      mode==='STOP'&&s?.episodes?`${s.stop_restart_episodes} / ${s.stop_waiting_episodes}`:'—'].forEach(v=>row.append(el('td',String(v))));return row;
  }));
  $('joint-coverage-rows').replaceChildren(...FIVE_MODES.map(mode=>{const row=el('tr');[mode,d.coverage.train?.[mode]?.unique_scenes||0,d.coverage.validation?.[mode]?.unique_scenes||0].forEach(v=>row.append(el('td',String(v))));return row;}));
  $('joint-episode-rows').replaceChildren(...(evaluation?.episodes||[]).filter(r=>selected==='all'||r.initial_mode===selected).map(r=>{const row=el('tr');[r.initial_mode,r.scene_id,r.start_frame,r.terminal_reason,r.physical_ticks,r.rejected_proposals].forEach(v=>row.append(el('td',String(v??'—'))));return row;}));
  fiveReportLinks(d);
}

function fiveCommands(d,timestamp){
  const quote=s=>"'"+String(s).replaceAll("'","'\\''")+"'";
  const base='python scripts/training/train_sac_five_behavior.py ', input=' --manifest '+quote(d.manifest)+' \\\n  --configuration '+quote(d.configuration);
  const output='outputs/'+d.name, next='outputs/sac_five_behavior_joint_'+timestamp;
  const migrated=d.resumePlan;
  const checkpoint=migrated?migrated.checkpoint:output+'/latest-checkpoint.json';
  return {monitor:'watch -n 5 '+quote(base+'status --output '+quote(output)),
    smoke:base+'smoke'+input+' \\\n  --platform cpu --output '+quote(next+'_smoke'),
    train:base+'train'+input+' \\\n  --platform auto --output '+quote(next+'_train'),
    resume:base+'resume'+input+' \\\n  --checkpoint '+quote(checkpoint)+' \\\n  --platform '+(migrated?'cpu':'auto')+' --output '+quote(migrated?migrated.next_output:next+'_resume'),
    evaluate:base+'evaluate'+input+' \\\n  --checkpoint '+quote(output+'/latest-checkpoint.json')+' \\\n  --all-scenes --platform auto --output '+quote(next+'_validation')};
}
function renderFiveTerminal(d){
  // Keep copied commands stable across polling; change only when the run changes.
  const panel=$('joint-terminal');
  const commandKey=d.name+JSON.stringify(d.resumePlan||null);
  if(panel.dataset.run!==commandKey){
    const stamp=new Intl.DateTimeFormat('sv-SE',{timeZone:'Asia/Seoul',year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'}).format(new Date()).replace(/\D/g,'');
    const commands=fiveCommands(d,stamp);
    for(const [key,value] of Object.entries(commands))$('joint-'+key+'-command').textContent=value;
    panel.dataset.run=commandKey;
  }
  $('joint-resume-block').hidden=d.smoke||!d.checkpoint;
  $('joint-evaluate-block').hidden=d.smoke||!d.checkpoint;
  $('joint-running-note').textContent=d.process_alive?'현재 실행 중입니다. 진행 확인 명령으로 확인하고, 같은 학습을 중복 시작하지 마세요.':d.smoke?'연결 점검과 본 학습은 별도 실행입니다. 점검 모델을 본 학습에 재사용하지 않습니다.':'기존 checkpoint로 재개하거나 새 폴더에서 새로운 학습을 시작할 수 있습니다.';
  if(d.resumePlan){
    $('joint-running-note').textContent=`정지 뒤차 오류 보완·저장 복원 검증 완료. 원본 오류 기록은 보존하며 아래 재개 명령은 별도 이관 checkpoint를 사용합니다. ${d.updates}/${d.update_target}회에서 남은 ${d.update_target-d.updates}회만 진행합니다. 학습은 아직 시작하지 않았고 주행 성능 합격을 뜻하지 않습니다. 기록 전체가 정지한 차량은 원래 위치·유효 기간을 유지합니다.`;
    $('joint-resume-block').open=true;
    $('joint-evaluate-block').hidden=true; // Original checkpoint is version-incompatible after the fix.
    if(d.resumePlan.continuation_exists){
      $('joint-running-note').textContent='별도 재개 실행이 이미 발견됐습니다. 실행 선택에서 '+d.resumePlan.next_output.slice(8)+'의 최신 상태와 평가를 확인하세요. 이 원본의 505회 오류 기록은 보존됩니다.';
      $('joint-resume-block').hidden=true;
    }
  }
  if(d.collection?.compatibility?.status==='MISMATCH')$('joint-running-note').textContent+=' 현재 코드/설정과 실행 당시 기록이 다릅니다. 추가 평가·재개 전에 docs/architecture/framework.md의 원본 소스 복원 절차를 확인하세요. 위의 과거 복원 기록은 현재 코드에서의 재개 가능 여부를 보장하지 않습니다.';
}

function resumePlanMatches(p,d,m,a){
  const safe=s=>typeof s==='string'&&/^outputs\/[a-zA-Z0-9_/-]+$/.test(s)&&!s.split('/').includes('..');
  return p?.schema==='sac_stationary_resume_plan_v1'&&p.run===d.name&&p.status==='READY_NOT_STARTED'&&
    p.updates===d.updates&&p.target===d.update_target&&safe(p.checkpoint)&&safe(p.next_output)&&
    p.source_checkpoint===d.checkpoint?.path&&p.configuration===d.configuration&&p.manifest===d.manifest&&
    m?.migration?.kind==='stationary_rear_bugfix_v1'&&typeof m.migration.source==='string'&&m.migration.source.endsWith('/outputs/'+p.source_checkpoint)&&
    m.migration.source_manifest_sha256===p.source_manifest_sha256&&m.run_state?.progress?.updates===p.updates&&
    m.hashes?.['learner.msgpack']===p.learner_sha256&&a?.status==='PASS'&&a.updates===p.updates&&
    a.all_learner_optimizer_leaves_equal===true&&a.next_balanced_batch_256_equal===true&&a.all_run_state_equal===true;
}
async function loadResumePlan(d){
  try{
    const p=await get('/media?path='+encodeURIComponent(d.name+'/resume-plan.json'));
    if(typeof p.checkpoint!=='string'||!/^outputs\/[a-zA-Z0-9_/-]+$/.test(p.checkpoint)||p.checkpoint.split('/').includes('..'))throw new Error('invalid checkpoint');
    if(typeof p.audit!=='string'||!/^outputs\/[a-zA-Z0-9_/-]+\.json$/.test(p.audit)||p.audit.split('/').includes('..'))throw new Error('invalid audit');
    const [m,a]=await Promise.all([get('/media?path='+encodeURIComponent(p.checkpoint.slice(8)+'/manifest.json')),get('/media?path='+encodeURIComponent(p.audit.slice(8)))]);
    if(!resumePlanMatches(p,d,m,a))return {resumePlan:null};
    const runs=await get('/api/runs');
    return {resumePlan:{...p,continuation_exists:(runs.runs||[]).includes(p.next_output.slice(8))}};
  }catch(e){return {resumePlan:null};}
}

const FiveBehaviorDashboard={summary:fiveSummary,commands:fiveCommands,trafficDescription,selectEvaluation:selectFiveEvaluation,renderOverview:renderFiveOverview,renderResults:renderFiveResults,renderTerminal:renderFiveTerminal,loadResumePlan,resumePlanMatches};

function policyComparisonMatches(m,d){
  const safe=p=>typeof p==='string'&&p.startsWith(d.name+'/visualization/policy-comparison/')&&/^[a-zA-Z0-9_./-]+$/.test(p)&&!p.split('/').includes('..');
  return m?.scope==='MATCHED_POLICY_COMPARISON_MEDIA'&&m.run===d.name&&m.updates===d.updates&&
    typeof m.checkpoint==='string'&&m.checkpoint===d.checkpoint?.path&&
    Array.isArray(m.artifacts)&&m.artifacts.length>0&&m.artifacts.length<=100&&
    m.artifacts.every(x=>safe(x.path)&&x.path.endsWith('.gif')&&safe(x.evidence)&&x.evidence.endsWith('.json'));
}
async function loadPolicyComparison(d){
  try{
    const m=await get('/media?path='+encodeURIComponent(d.name+'/visualization/policy-comparison/media.json'));
    return {policyComparison:policyComparisonMatches(m,d)?m:null};
  }catch(e){return {policyComparison:null};}
}
function renderPolicyComparison(d){
  const panel=$('joint-policy-comparison');if(!panel)return;
  const m=d.policyComparison;panel.hidden=!m;if(!m)return;
  // Keep the playing GIF intact during the dashboard's five-second refresh.
  const key=d.name+':'+m.signature;
  if(panel.dataset.key===key)return;
  panel.dataset.key=key;panel.replaceChildren(el('h3','같은 장면 · Rule-Based / 학습한 SAC 비교'));
  for(const note of (m.notes||[]))panel.append(el('p',note,'footnote'));
  const select=el('select');select.id='policy-comparison-choice';select.setAttribute('aria-label','비교 방식과 장면');
  for(const [i,a] of m.artifacts.entries()){
    const option=el('option',a.title);option.value=String(i);select.append(option);
  }
  const caption=el('p'),outcomes=el('div'),img=el('img');img.id='policy-comparison-gif';img.style.width='100%';img.style.maxWidth='1020px';
  const link=el('a','기록·실패 시점·후보 경로 근거 JSON');link.style.display='block';
  const show=()=>{const a=m.artifacts[Number(select.value)];caption.textContent=a.title;img.alt=a.title;
    outcomes.replaceChildren(...(a.outcomes||[]).slice(0,2).map(note=>el('p',String(note))));
    img.src='/media?path='+encodeURIComponent(a.path);link.href='/media?path='+encodeURIComponent(a.evidence);};
  select.addEventListener('change',show);panel.append(select,caption,outcomes,img,link);show();
}
Object.assign(FiveBehaviorDashboard,{policyComparisonMatches,loadPolicyComparison,renderPolicyComparison});
if(typeof module!=='undefined')module.exports=FiveBehaviorDashboard;
if(typeof window!=='undefined')window.FiveBehaviorDashboard=FiveBehaviorDashboard;

// Recorded collection playback. No policy invocation or inferred fallback path.
const TRACE_SCHEMA='five_behavior_recorded_trace_v1';
const traceState={run:null,uid:null,data:null,position:0,timer:null,request:0,observer:null,index:null,mode:'all',source:null};
function traceChoices(index,mode){return (index?.episodes||[]).filter(e=>mode==='all'||e.modes.includes(mode)).slice().reverse();}
// The mode selector selects episodes, never removes time from their playback.
function traceFrameList(data,mode){return data?.frames||[];}
function traceFrameDelay(a,b,speed=1){return Math.max(1,((b.time_s??b.tick*.1)-(a.time_s??a.tick*.1))*1000/speed);}
function validTraceSource(source){return source==='collection'||/^validation-update-\d{7}$/.test(source);}
function traceExportPath(name,source,file){return name+'/visualization/five-behavior/'+(source==='collection'?'':source+'/')+file;}
function traceCheckLabel(candidate,selected){return !candidate.check?'미검사':candidate.check.valid?(candidate.offset_m===selected?'통과 · 선택':'통과'):candidate.check.reason;}
// WOMD TrafficSignalLaneState: 8 is FLASHING_CAUTION; 0 is UNKNOWN.
function traceSignalColor(state){return [1,4,7].includes(state)?'#f57f79':[3,6].includes(state)?'#88cf93':[2,5,8].includes(state)?'#eac970':'#73808c';}
function traceFailureLabel(check){
  if(!check)return '미기록';
  const s=check.sweep_diagnostics;
  if(s)return `검사 간격 ${(s.required_interval_s*1000).toFixed(2)}ms / 하한 ${(s.minimum_supported_interval_s*1000).toFixed(2)}ms · 자차 속도 추정 ${s.estimated_ego_max_speed_mps.toFixed(2)}m/s`;
  const f=check.first_failure;if(!f)return check.valid?'—':check.reason;
  const pos=Array.isArray(f.position_world_xy_m)?` · XY(${f.position_world_xy_m.map(x=>x.toFixed(2)).join(', ')})`:'';
  const value=Number.isFinite(f.measured_value)?` · ${f.measured_value.toFixed(3)}${f.unit||''} / 한계 ${Number(f.limit_value).toFixed(3)}${f.unit||''}`:'';
  return `${f.constraint} · t+${Number(f.time_from_now_s).toFixed(3)}s${value}${pos}`;
}
function traceCollisionLabel(contacts){return !contacts?.length?'—':contacts.map(c=>`actor ${c.actor_id} · 중심 ${c.center_side} ${Number(c.relative_longitudinal_m).toFixed(2)}m · 상대속도 ${Number(c.relative_longitudinal_velocity_mps).toFixed(2)}m/s`).join(' / ');}
function traceForwardExtent(ego,xy){
  if(!ego?.xy||!Number.isFinite(ego.yaw)||!Array.isArray(xy)||!xy.length)return null;
  const c=Math.cos(ego.yaw),s=Math.sin(ego.yaw);
  const v=xy.map(p=>(p[0]-ego.xy[0])*c+(p[1]-ego.xy[1])*s);
  if(!v.every(Number.isFinite))return null;
  return {minimum:Math.min(...v),endpoint:v[v.length-1]};
}
function traceReverseLabel(frame){
  const d=frame.decision,ego=frame.ego,raw=traceForwardExtent(ego,d?.original_xy);
  if(!raw)return '미기록';
  const candidates=d.candidates||[],behind=candidates.filter(c=>{const e=traceForwardExtent(ego,c.xy_world);return e&&e.minimum<-.01;});
  const chosen=candidates.find(c=>c.offset_m===d.selected_offset_m&&c.check?.valid);
  const selected=chosen?traceForwardExtent(ego,chosen.xy_world):null;
  return `원래 SAC 후방 최대 ${Math.max(0,-raw.minimum).toFixed(2)}m · 후방 점 포함 후보 ${behind.length}/${candidates.length} · ${selected?`선택 후보 후방 최대 ${Math.max(0,-selected.minimum).toFixed(2)}m`:'선택 후보 없음'} (현재 자차 방향 기준·실제 후진 판정 아님)`;
}
function traceHasRearProposal(frame){const e=traceForwardExtent(frame.ego,frame.decision?.original_xy);return e!==null&&e.minimum<-.01;}
function traceFailureSequence(data,frame){
  if(frame.command_id==null)return null;
  const frames=data.frames.filter(f=>f.mode===frame.mode&&f.command_id===frame.command_id).sort((a,b)=>a.tick-b.tick);
  const decisions=frames.filter(f=>f.decision);
  const rejected=decisions.find(f=>f.result.accepted===false);
  const emergency=frames.find(f=>f.result.source==='EMERGENCY');
  const rear=decisions.find(traceHasRearProposal);
  return {commandId:frame.command_id,rejectedTick:rejected?.tick??null,rejectedReason:rejected?.result.check_reason??null,
    emergencyTick:emergency?.tick??null,rearTick:rear?.tick??null,
    observedGeometry:decisions.filter(f=>traceForwardExtent(f.ego,f.decision.original_xy)!==null).length,totalDecisions:decisions.length};
}
function traceFailureSequenceLabel(data,frame){
  const s=traceFailureSequence(data,frame);if(!s)return '명령 ID 미기록 · 사건 순서 확인 불가';
  const tick=t=>t==null?'기록상 없음':`tick ${t}`;
  const rear=s.observedGeometry?tick(s.rearTick):'경로 좌표 미기록';
  return `명령 ${s.commandId} 구간 전체 기록: 첫 제출 거절 ${tick(s.rejectedTick)}${s.rejectedReason?' ('+s.rejectedReason+')':''} · 첫 비상제동 ${tick(s.emergencyTick)} · 첫 후방 제안 ${rear}. 후방 제안은 자차 방향 기준이며, 사건 시점만으로 원인을 확정하지 않습니다. 경로 좌표 ${s.observedGeometry}/${s.totalDecisions}결정 확인.`;
}
function tracePayloadMatches(payload,run,uid,source='collection'){return payload?.schema===TRACE_SCHEMA&&payload.run===run&&(payload.source||'collection')===source&&payload.episode?.episode_uid===uid&&Array.isArray(payload.frames)&&payload.frames.length>0;}
async function loadTraceIndex(d){
  const url=d.trace_api?'/api/trace-index?id='+encodeURIComponent(d.name):'/media?path='+encodeURIComponent(d.name+'/visualization/five-behavior/index.json');
  try{
    let idx=await get(url);
    if(idx.schema!==TRACE_SCHEMA||idx.run!==d.name)throw new Error('주행 기록 식별자 불일치');
    const sourceApi=Array.isArray(idx.sources);
    let available=idx.sources;
    if(!available){
      try{const exported=await get('/media?path='+encodeURIComponent(d.name+'/visualization/five-behavior/sources.json'));if(exported.run===d.name)available=exported.sources;}catch(e){/* Older server without exported evaluations. */}
    }
    available=(available||[{id:'collection',label:'학습 중 수집 · 최종 평가 아님'}]).filter(s=>validTraceSource(s.id));
    const selected=traceState.run===d.name&&available.some(s=>s.id===traceState.source)?traceState.source:(available[0]?.id||'collection');
    if(selected!=='collection'){
      if(d.trace_api&&sourceApi){try{idx=await get('/api/trace-index?id='+encodeURIComponent(d.name)+'&source='+selected);}catch(e){idx=null;}}
      if(idx?.source!==selected)idx=await get('/media?path='+encodeURIComponent(traceExportPath(d.name,selected,'index.json')));
    }
    if(idx.schema!==TRACE_SCHEMA||idx.run!==d.name||(idx.source||'collection')!==selected)throw new Error('평가/수집 기록이 일치하지 않습니다. 웹 서버를 재시작하세요.');
    return {...d,traceIndex:idx,traceSources:available,traceSource:selected,traceSourceApi:sourceApi};
  }
  catch(e){return {...d,traceIndex:null,traceError:e.message};}
}
function pauseTrace(){if(traceState.timer)clearInterval(traceState.timer);traceState.timer=null;const button=document.getElementById('trace-play');if(button)button.textContent='재생';}
function stopTrace(){pauseTrace();traceState.request++;traceState.observer?.disconnect();traceState.run=null;traceState.uid=null;traceState.data=null;}
function traceButton(text,fn,id){const b=el('button',text);if(id)b.id=id;b.addEventListener('click',fn);return b;}
function renderTrace(d){
  const idx=d.traceIndex;
  $('video-status').textContent=idx?`${idx.scope==='RECORDED_DEVELOPMENT_VALIDATION'?'고정 모델 개발 평가 · update '+idx.updates:(d.smoke?'연결 점검':'학습 중 수집 · 최종 모델 평가 아님')} · ${idx.completed_episodes} episode. 행동 선택은 해당 행동을 포함한 주행을 고르며, 중간 행동도 생략하지 않고 전체 시간축을 재생합니다. 독립 test와 구분합니다.`:(d.traceError||'재생 가능한 완료 기록을 기다립니다.');
  if(traceState.run!==d.name||!document.getElementById('trace-episode')){
    stopTrace();traceState.run=d.name;traceState.mode='all';
    const panel=el('div',null,'trace-panel'),controls=el('div',null,'trace-controls');
    const source=el('select');source.id='trace-source';source.setAttribute('aria-label','평가 또는 수집 기록');controls.append(source);
    source.addEventListener('change',async()=>{pauseTrace();traceState.request++;traceState.source=source.value;traceState.uid=null;traceState.data=null;const run=traceState.run,selected=source.value;const next=await loadTraceIndex(traceState.runData);if(traceState.run===run&&traceState.source===selected)renderTrace(next);});
    const mode=el('select');mode.id='trace-mode';mode.setAttribute('aria-label','포함 행동');
    for(const m of ['all',...FIVE_MODES]){const o=el('option',m==='all'?'전체 행동':m);o.value=m;mode.append(o);}
    const episodes=el('select');episodes.id='trace-episode';episodes.setAttribute('aria-label','재생 episode');
    controls.append(mode,episodes);panel.append(controls);
    const status=el('p',null,'notice');status.id='trace-status';panel.append(status);
    const canvas=el('canvas',null,'trace-canvas');canvas.id='trace-canvas';canvas.setAttribute('role','img');canvas.setAttribute('aria-label','저장된 자차·주변 차량·지도·7개 후보 경로 재생');panel.append(canvas);
    const legend=el('div',null,'trace-legend');
    for(const [name,color] of [['자차·기록 궤적','#c6eb87'],['선택 후보','#62d9e5'],['거절 후보','#e9a46c'],['미검사 후보','#73808c'],['원래 SAC 제안','#c497f1'],['목표 차로·정지점','#f4d979'],['주변 차량(원본 로그)','#8da4be']]){const item=el('span',name);item.style.color=color;legend.append(item);}panel.append(legend);
    const playback=el('div',null,'trace-controls');
    playback.append(traceButton('이전',()=>{pauseTrace();traceState.position--;drawTrace();}),traceButton('재생',toggleTrace,'trace-play'),traceButton('다음',()=>{pauseTrace();traceState.position++;drawTrace();}));
    const speed=el('select');speed.id='trace-speed';speed.setAttribute('aria-label','재생 속도');for(const s of [.5,1,2,5]){const o=el('option',s+'×');o.value=s;speed.append(o);}speed.value='1';speed.addEventListener('change',()=>{if(traceState.timer){pauseTrace();toggleTrace();}});playback.append(speed);
    const range=document.createElement('input');range.type='range';range.min=0;range.max=0;range.value=0;range.id='trace-position';range.setAttribute('aria-label','주행 시점');range.addEventListener('input',()=>{pauseTrace();traceState.position=Number(range.value);drawTrace();});playback.append(range);panel.append(playback);
    const jumps=el('div',null,'trace-controls');
    jumps.append(traceButton('첫 거절',()=>jumpTrace(f=>!f.result.accepted)),traceButton('첫 비상제동',()=>jumpTrace(f=>f.result.source==='EMERGENCY')),traceButton('첫 후방 제안',()=>jumpTrace(traceHasRearProposal)),traceButton('정지 시작',()=>jumpTrace(f=>f.result.speed_mps<.1)),traceButton('마지막 기록',()=>{pauseTrace();traceState.position=1e9;drawTrace();}));panel.append(jumps);
    const hud=el('div',null,'trace-hud');hud.id='trace-hud';panel.append(hud);
    const summary=el('div',null,'trace-summary');summary.id='trace-summary';panel.append(summary);
    const checks=el('details');checks.open=true;checks.append(el('summary','7개 후보의 검사 결과'));
    const wrap=el('div',null,'table-wrap'),table=el('table'),head=el('thead'),row=el('tr');for(const v of ['횡방향 편차','검사·선택','위반 항목','첫 위반 / 검사 해상도'])row.append(el('th',v));head.append(row);table.append(head);const body=el('tbody');body.id='trace-checks';table.append(body);wrap.append(table);checks.append(wrap);panel.append(checks);
    const evidence=el('details');evidence.append(el('summary','표시 범위와 원본 근거'));const notes=el('p','자차와 SAC 제안은 물리 step 전 기록된 위치입니다. 새 진단 로그가 있는 경우 자차의 실행 후 위치와 충돌 상대는 실제 충돌 검사 시점의 기록입니다. 주변 차량·신호는 원본 로그의 pre-step frame입니다. 시간 기준이 다른 표식을 섞어 읽지 말고, 마지막 step 뒤에 기록이 없는 상태나 fallback 경로는 만들어 그리지 않습니다.','footnote');evidence.append(notes);const provenance=el('pre');provenance.id='trace-provenance';evidence.append(provenance);panel.append(evidence);
    $('media').replaceChildren(panel);
    mode.addEventListener('change',()=>{pauseTrace();traceState.mode=mode.value;traceState.position=0;updateTraceChoices(d);});
    episodes.addEventListener('change',()=>loadTraceEpisode(traceState.runData,episodes.value));
    traceState.observer=new ResizeObserver(()=>drawTrace());traceState.observer.observe(canvas);
  }
  if(traceState.source!==d.traceSource){pauseTrace();traceState.request++;traceState.uid=null;traceState.data=null;}
  traceState.source=d.traceSource||'collection';
  $('trace-source').replaceChildren(...(d.traceSources||[{id:'collection',label:'학습 중 수집'}]).map(s=>{const option=el('option',s.label);option.value=s.id;return option;}));
  $('trace-source').value=traceState.source;
  traceState.index=idx;traceState.runData=d;
  updateTraceChoices(d);
}
function updateTraceChoices(d){
  const select=$('trace-episode'),choices=traceChoices(traceState.index,traceState.mode),before=traceState.uid;
  select.replaceChildren(...choices.map(e=>{const o=el('option',`#${e.ordinal} ${e.initial_mode} 시작 · ${e.scene_id} · ${e.modes.join('→')} · ${e.terminal}`);o.value=e.uid;return o;}));
  select.disabled=!choices.length;
  if(!choices.length){pauseTrace();traceState.request++;traceState.uid=null;traceState.data=null;$('trace-status').textContent='이 행동을 포함하는 완료 주행 기록이 없습니다.';drawTrace();return;}
  const uid=choices.some(e=>e.uid===before)?before:choices[0].uid;select.value=uid;
  if(uid!==traceState.uid)loadTraceEpisode(traceState.runData||d,uid);else drawTrace();
}
async function loadTraceEpisode(d,uid){
  pauseTrace();const request=++traceState.request;traceState.uid=uid;traceState.data=null;traceState.position=0;
  $('trace-status').textContent='기록된 지도·주변 차량·후보 경로를 읽는 중…';drawTrace();
  if(!/^[a-zA-Z0-9_-]{1,128}$/.test(uid))return;
  const source=traceState.source||'collection';
  const exported='/media?path='+encodeURIComponent(traceExportPath(d.name,source,uid+'.json'));
  const url=d.trace_api&&(source==='collection'||d.traceSourceApi)?'/api/trace?id='+encodeURIComponent(d.name)+'&episode='+encodeURIComponent(uid)+'&source='+source:exported;
  try{
    let payload;
    try{payload=await get(url);}catch(e){if(source==='collection'||!d.trace_api)throw e;}
    if(source!=='collection'&&!tracePayloadMatches(payload,d.name,uid,source))payload=await get(exported);
    if(request!==traceState.request||traceState.run!==d.name)return;
    if(!tracePayloadMatches(payload,d.name,uid,source))throw new Error('주행 기록의 run/source/episode가 일치하지 않습니다.');
    traceState.data=payload;drawTrace();
  }catch(e){if(request===traceState.request){$('trace-status').textContent='재생 불가: '+e.message;traceState.uid=null;}}
}
function toggleTrace(){
  if(traceState.timer){pauseTrace();return;}
  const frames=traceFrameList(traceState.data,traceState.mode);if(!frames.length)return;
  if(traceState.position>=frames.length-1)traceState.position=0;
  $('trace-play').textContent='일시정지';
  function schedule(){
    if(traceState.position>=frames.length-1){pauseTrace();return;}
    traceState.timer=setTimeout(()=>{traceState.position++;drawTrace();schedule();},traceFrameDelay(frames[traceState.position],frames[traceState.position+1],Number($('trace-speed').value)));
  }
  schedule();
}
function jumpTrace(predicate){pauseTrace();const frames=traceFrameList(traceState.data,traceState.mode),i=frames.findIndex(predicate);if(i>=0){traceState.position=i;drawTrace();}}
function drawTrace(){
  const canvas=document.getElementById('trace-canvas');if(!canvas)return;
  const width=canvas.clientWidth,height=canvas.clientHeight,ratio=window.devicePixelRatio||1;
  if(!width||!height)return;canvas.width=width*ratio;canvas.height=height*ratio;
  const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);ctx.fillStyle='#101a20';ctx.fillRect(0,0,width,height);
  const data=traceState.data,frames=traceFrameList(data,traceState.mode);
  if(!frames.length){ctx.fillStyle='#a0b1bb';ctx.font='14px sans-serif';ctx.fillText('재생할 위치 기록 대기',24,40);for(const id of ['trace-hud','trace-summary','trace-checks'])$(id).replaceChildren();$('trace-provenance').textContent='';return;}
  traceState.position=Math.max(0,Math.min(frames.length-1,traceState.position));const f=frames[traceState.position];
  $('trace-position').max=frames.length-1;$('trace-position').value=traceState.position;
  const known=data.frames.filter(x=>x.ego),points=known.map(x=>x.ego.xy);for(const g of data.frames)if(g.target_pose)points.push(g.target_pose.slice(0,2));
  const min=[Math.min(...points.map(p=>p[0]))-15,Math.min(...points.map(p=>p[1]))-15],max=[Math.max(...points.map(p=>p[0]))+15,Math.max(...points.map(p=>p[1]))+15];
  const scale=Math.min((width-40)/(max[0]-min[0]),(height-40)/(max[1]-min[1]));const center=[(min[0]+max[0])/2,(min[1]+max[1])/2];
  const screen=p=>[width/2+(p[0]-center[0])*scale,height/2-(p[1]-center[1])*scale];
  function line(xy,color,lineWidth=1,dash=[]){if(!xy?.length)return;ctx.strokeStyle=color;ctx.lineWidth=lineWidth;ctx.setLineDash(dash);ctx.beginPath();xy.forEach((p,i)=>{const [x,y]=screen(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();ctx.setLineDash([]);}
  for(const m of data.map){const target=m.kind==='lane'&&m.id===f.target_lane;line(m.xy,target?'#a59655':m.kind==='road_edge'?'#72828d':m.kind==='road_line'?'#586772':'#2c3d46',target?2:m.kind==='road_edge'?1.5:1,m.kind==='lane'?[5,6]:[]);}
  function box(b,color,label){const [x,y]=screen(b.xy);ctx.save();ctx.translate(x,y);ctx.rotate(-b.yaw);ctx.fillStyle=color;ctx.globalAlpha=.7;ctx.fillRect(-b.length*scale/2,-b.width*scale/2,b.length*scale,b.width*scale);ctx.globalAlpha=1;ctx.strokeStyle=color;ctx.strokeRect(-b.length*scale/2,-b.width*scale/2,b.length*scale,b.width*scale);ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(b.length*scale/2+3,0);ctx.stroke();ctx.restore();if(label){ctx.font='11px sans-serif';ctx.fillStyle=color;ctx.fillText(label,x+5,y-8);}}
  for(const a of f.actors)box(a,a.id===f.target_agent?'#f4d979':'#8da4be',a.id===f.target_agent?'대상 '+a.id:'');
  for(const m of data.map)if(m.kind==='stop_sign'&&m.xy.length){const [x,y]=screen(m.xy[0]);ctx.fillStyle='#f57f79';ctx.fillRect(x-3,y-3,6,6);ctx.font='10px sans-serif';ctx.fillText('STOP',x+5,y);}
  for(const light of f.signals){const [x,y]=screen(light.xy);ctx.fillStyle=traceSignalColor(light.state);ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fill();}
  let segment=[];for(const g of data.frames){if(g.tick>f.tick)break;if(!g.ego){line(segment,'#c6eb87',2);segment=[];}else segment.push(g.ego.xy);}line(segment,'#c6eb87',2);
  const d=f.decision;
  if(d){for(const c of d.candidates){const selected=c.check?.valid&&c.offset_m===d.selected_offset_m;line(f.ego?[f.ego.xy,...c.xy_world]:c.xy_world,selected?'#62d9e5':!c.check?'#73808c':'#e9a46c',selected?3:1,!c.check?[3,4]:[]);}line(d.original_xy,'#c497f1',1.5,[5,4]);if(d.selected_offset_m==null)line(d.submitted_xy,'#eb7979',2,[3,5]);}
  for(const c of f.result.collision_contacts||[])box({xy:c.actor_position_world_xy_m,yaw:c.actor_yaw_rad,length:c.actor_length_m,width:c.actor_width_m},'#ff6565',`충돌 상대 ${c.actor_id}`);
  if(f.ego_after&&(f.result.collision_contacts||[]).length)box(f.ego_after,'#ff6565','충돌 시 자차');
  if(f.target_pose){const [x,y]=screen(f.target_pose);ctx.strokeStyle='#f4d979';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.moveTo(x-9,y);ctx.lineTo(x+9,y);ctx.stroke();ctx.fillStyle='#f4d979';ctx.font='12px sans-serif';ctx.fillText('정지 목표',x+10,y);}
  if(f.ego)box(f.ego,'#c6eb87','자차');else{ctx.fillStyle='#f4d979';ctx.fillText('이 tick의 자차 위치는 저장되지 않았습니다.',20,40);}
  ctx.fillStyle='#d5e0e7';ctx.font='13px sans-serif';ctx.fillText(`${f.mode} · tick ${f.tick} · ${(f.time_s).toFixed(1)}s`,18,23);
  ctx.strokeStyle='#d5e0e7';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(20,height-25);ctx.lineTo(20+10*scale,height-25);ctx.stroke();ctx.fillText('10m',20,height-32);
  $('trace-status').textContent=`${data.episode.initial_mode} 시작 → 현재 ${f.mode} · ${data.episode.scene_id} · ${data.scope==='RECORDED_DEVELOPMENT_VALIDATION'?'고정 모델 개발 평가 (update '+data.updates+')':data.split+' 수집 자료'} · 종료 기록: ${data.episode.terminal_reason}`;
  const r=f.result,post=`${r.speed_mps.toFixed(2)}m/s`,target=r.stop_goal_distance_m==null?(f.target_distance_m==null?'—':f.target_distance_m.toFixed(2)+'m'):r.stop_goal_distance_m.toFixed(2)+'m';
  $('trace-hud').replaceChildren(...[['시점',`${f.tick} tick / 원본 frame ${f.raw_frame}`],['명령·실행 결과',`${f.mode} · ${r.stage} · ${r.source}`],['속도: 실행 전 → 후',`${f.ego?f.ego.speed.toFixed(2):'미기록'} → ${post}`],['정지 목표까지',target],['제출 경로 검사',r.accepted?'통과':r.check_reason],['경로의 후방 점',traceReverseLabel(f)],['첫 거절 지점',traceFailureLabel(r.check_diagnostics)],['충돌 상대',traceCollisionLabel(r.collision_contacts)],['보상',r.reward_training.toFixed(5)]].map(([k,v])=>{const n=el('div');n.append(el('span',k),el('strong',v));return n;}));
  const s=data.summary.by_mode[f.mode];$('trace-summary').replaceChildren(el('p',traceFailureSequenceLabel(data,f),'notice'),el('p',`${f.mode} 구간: ${s.ticks} tick · 경로 선택 실패 ${s.all_candidates_failed}/${s.decisions}회 · 정지 속도에서 검사 통과 ${s.stationary_accepted}회. ${r.source==='NEW'?'새 제출 경로가 실행에 사용됐습니다.':'실행 source는 '+r.source+'입니다. fallback의 실제 경로 좌표는 로그에 없습니다.'}`),...data.summary.notes.map(note=>el('p',note,'footnote')));
  $('trace-checks').replaceChildren(...(d?.candidates||[]).map(c=>{const tr=el('tr');[c.offset_m.toFixed(2)+'m',traceCheckLabel(c,d.selected_offset_m),c.check?.violations?.join(', ')||'—',traceFailureLabel(c.check)].forEach(x=>tr.append(el('td',x)));return tr;}));
  $('trace-provenance').textContent=JSON.stringify(data.provenance,null,2);
}
Object.assign(FiveBehaviorDashboard,{loadTraceIndex,renderTrace,stopTrace,traceChoices,traceFrameList,traceFrameDelay,validTraceSource,traceCheckLabel,traceSignalColor,traceFailureLabel,traceCollisionLabel,tracePayloadMatches,traceForwardExtent,traceReverseLabel,traceHasRearProposal,traceFailureSequence,traceFailureSequenceLabel});

// Collection composition uses actual commands, not the episode's starting label.
function collectionMatches(c,run){return c?.schema==='five_behavior_collection_composition_v1'&&c.run===run&&c.scope==='COLLECTION_COMPOSITION_NOT_PERFORMANCE';}
function collectionRatio(n,d){return d?`${n} / ${d} · ${(100*n/d).toFixed(1)}%`:'—';}
function collectionStopRows(c){return [['hold','HOLD 대기'],['goal_ahead','목표 앞 정지'],['at_goal_pending','목표 근처 · HOLD 전'],['outside_goal_other','목표 범위 밖 · 기타'],['unknown','위치·기준 미확인']].map(([key,label])=>({key,label,count:c.stop[key]||0}));}
async function loadCollection(d){
  const url=d.collection_api?'/api/collection?id='+encodeURIComponent(d.name):'/media?path='+encodeURIComponent(d.name+'/visualization/five-behavior/composition.json');
  try{const c=await get(url);if(!collectionMatches(c,d.name))throw new Error('수집 집계의 run/범위 불일치');return {collection:c,collectionError:null,collectionLive:!!d.collection_api};}
  catch(e){return {collection:null,collectionError:e.message,collectionLive:!!d.collection_api};}
}
function collectionTable(parent,headers,id){const wrap=el('div',null,'table-wrap'),table=el('table'),thead=el('thead'),tr=el('tr');for(const h of headers)tr.append(el('th',h));thead.append(tr);table.append(thead);const body=el('tbody');body.id=id;table.append(body);wrap.append(table);parent.append(wrap);}
function collectionRows(id,rows){$(id).replaceChildren(...rows.map(values=>{const tr=el('tr');for(const value of values){const td=el('td');if(value instanceof Node)td.append(value);else td.textContent=String(value??'—');tr.append(td);}return tr;}));}
function renderCollection(d){
  const panel=$('joint-composition');if(!panel)return;
  if(panel.dataset.run!==d.name){
    panel.dataset.run=d.name;panel.replaceChildren(el('h3','행동별 수집 경험 구성'));
    const note=el('p',null,'footnote');note.id='collection-note';panel.append(note);
    const status=el('p',null,'notice');status.id='collection-state';panel.append(status);
    const content=el('div');content.id='collection-content';panel.append(content);
    collectionTable(content,['행동','경험 수 · 비중','경험한 장면','방문 episode','한 장면 최대 비중','이동 · 정지 tick'],'collection-coverage');
    content.append(el('p','경험 수는 실제 저장된 전이, 이동·정지는 유효 물리 tick입니다. 정지 기준은 실행 후 속도 0.1m/s 미만입니다. 같은 장면을 다시 방문해도 고유 장면 수는 늘지 않습니다.','footnote'));
    const stopTitle=el('h4','STOP 정지 상태 구분');content.append(stopTitle);const stops=el('div',null,'collection-stop-grid');stops.id='collection-stop';content.append(stops);
    const stopNote=el('p',null,'footnote');stopNote.id='collection-stop-note';content.append(stopNote);
    content.append(el('h4','경로 실행과 명령 완료'));
    collectionTable(content,['행동','정책 결정','제출 거절 / 결정','7후보 모두 실패','비상제동 / 전체 tick','완료 / 관측 명령'],'collection-execution');
    const transitions=el('p');transitions.id='collection-transitions';content.append(transitions);
    content.append(el('p','HOLD를 정책 결정으로 세지 않습니다. 완료는 명령 ID별 중복 제거 수이며 KEEP/FOLLOW에는 이 완료 지표를 적용하지 않습니다. 전환 횟수·수집 종료 기록은 주행 성능 평가가 아닙니다.','footnote'));
    const sceneDetails=el('details');sceneDetails.append(el('summary','장면별 반복과 집중도'));
    const select=el('select');select.id='collection-mode';select.setAttribute('aria-label','장면 분포 행동');for(const mode of FIVE_MODES){const option=el('option',mode);option.value=mode;select.append(option);}select.addEventListener('change',()=>renderCollectionScenes(panel.collection));sceneDetails.append(select);
    const sceneNote=el('p',null,'footnote');sceneNote.id='collection-scene-note';sceneDetails.append(sceneNote);
    collectionTable(sceneDetails,['장면 ID','경험 수','해당 행동 내 비중','방문 episode'],'collection-scenes');content.append(sceneDetails);
    const details=el('details');details.append(el('summary','완료된 수집 주행의 종료 사유 · 시작 행동 기준'));
    collectionTable(details,['시작 행동','완료 episode','고유 장면','종료 사유','데이터 오류 포함'],'collection-outcomes');content.append(details);
    const reasons=el('details');reasons.append(el('summary','거절 사유와 실행 source'));
    collectionTable(reasons,['행동','제출 거절 사유','실행 source · tick'],'collection-reasons');content.append(reasons);
    const provenance=el('details');provenance.append(el('summary','집계 범위·원본·코드 정합성'));
    const explanation=el('p');explanation.id='collection-scope';provenance.append(explanation);const pre=el('pre');pre.id='collection-provenance';provenance.append(pre);content.append(provenance);
  }
  const c=d.collection;panel.collection=c;
  $('collection-content').hidden=!c;
  if(!c){$('collection-state').textContent='수집 구성 집계를 읽지 못했습니다. 웹 서버를 최신 코드로 재시작하면 자동 집계가 연결됩니다.';$('collection-note').textContent=d.collectionError||'완성된 기록 대기';return;}
  $('collection-note').textContent=`${d.smoke?'smoke 연결 점검':'본 학습 수집'} · ${new Date(c.generated_at).toLocaleTimeString('ko-KR')} 집계 · ${d.collectionLive?'5초마다 새 기록 반영':'저장 snapshot · 웹 서버 재시작 후 자동 반영'} · 주행 성능 평가와 구분합니다.`;
  const pending=c.alignment.ticks_awaiting_decision+c.alignment.decisions_awaiting_tick;
  $('collection-state').textContent=`이 output: 경험 ${num(c.local_transitions)}개 · 실제 ${num(c.ticks)} tick · 완료 ${c.completed_episodes} episode · 진행 중 ${c.active_episodes}개${pending?' · tick/결정 기록 연결 대기 '+pending+'건':''}${c.resumed_from?' · 재개 전 경험은 이 집계에 포함하지 않습니다.':''}`;
  collectionRows('collection-coverage',FIVE_MODES.map(m=>{const s=c.by_mode[m],motion=el('div',null,'collection-motion'),n=s.moving_ticks+s.stationary_ticks,track=el('div',null,'collection-motion-bar'),moving=el('span',null,'moving'),stationary=el('span',null,'stationary');moving.style.width=(n?100*s.moving_ticks/n:0)+'%';stationary.style.width=(n?100*s.stationary_ticks/n:0)+'%';track.append(moving,stationary);motion.append(track,el('span',`이동 ${num(s.moving_ticks)} · 정지 ${num(s.stationary_ticks)} (${pct(s.stationary_rate)})`),el('small',`무효 ${s.invalid_ticks} · 속도 미확인 ${s.unknown_speed_ticks}`));return [m,`${num(s.transitions)} · ${pct(s.share)}`,`${s.unique_scenes}개 · 시작점 ${s.unique_starts}개`,`${s.episode_visits}회 · 반복 ${s.repeated_visits}회`,pct(s.top_scene_share),motion];}));
  $('collection-stop').replaceChildren(...collectionStopRows(c).map(s=>{const card=el('div');card.append(el('span',s.label),el('strong',num(s.count)+' tick'));return card;}));
  $('collection-stop-note').textContent=`정지한 STOP tick만 분류합니다. 목표 허용 거리 ${c.stop_goal_tolerance_m==null?'실행 당시 설정 확인 불가':c.stop_goal_tolerance_m+'m'}. HOLD는 환경의 대기 단계 기록이고, 목표 앞 정지는 상황에 따라 필요할 수 있어 실패로 단정하지 않습니다. STOP 해제 ${c.stop_released_commands}명령 · 실제 이동 재개 ${c.stop_restarted_commands}명령(완료 episode 기준) · 대기 중 종료 ${c.stop_waiting_at_end_episodes}주행.`;
  collectionRows('collection-execution',FIVE_MODES.map(m=>{const s=c.by_mode[m];return [m,s.decisions,collectionRatio(s.rejected_decisions,s.decisions),`${s.all_candidates_failed}회`,collectionRatio(s.sources.EMERGENCY||0,s.ticks),['MERGE','AVOID','STOP'].includes(m)?`${s.completed_commands} / ${s.commands_observed}`:'—'];}));
  $('collection-transitions').textContent='실제 실행 명령 전환: '+(Object.entries(c.actual_mode_switches).map(([k,v])=>`${k} ${v}회`).join(' · ')||'없음');
  collectionRows('collection-outcomes',FIVE_MODES.map(m=>{const s=c.outcomes_by_initial_mode[m];return [m,s.episodes,s.unique_scenes,Object.entries(s.terminal_reasons).map(([k,v])=>`${k} ${v}`).join(' · ')||'—',s.invalid_data_episodes];}));
  collectionRows('collection-reasons',FIVE_MODES.map(m=>[m,...['rejection_reasons','sources'].map(k=>Object.entries(c.by_mode[m][k]).map(([x,n])=>`${x} ${n}`).join(' · ')||'—')]));
  $('collection-scope').textContent=c.notes.join(' ')+(c.compatibility.status==='MISMATCH'?' 현재 코드/설정이 실행 당시와 달라 추가 평가·재개 전 버전 정합 확인이 필요합니다.':' 코드/설정 비교는 의존성·장치 호환성 전체 검증을 대신하지 않습니다.');
  $('collection-provenance').textContent=JSON.stringify({compatibility:c.compatibility,alignment:c.alignment,stop_position_evidence:c.stop_position_evidence,inputs:c.provenance},null,2);
  renderCollectionScenes(c);
}
function renderCollectionScenes(c){if(!c)return;const mode=$('collection-mode').value,s=c.by_mode[mode];$('collection-scene-note').textContent=`${mode}: 경험한 ${s.unique_scenes}장면 · manifest에서 이 행동으로 시작 가능한 학습 장면 ${s.reset_eligible_train_scenes??'미확인'}개. 다른 행동으로 시작한 뒤 전환된 장면도 경험에 포함합니다.`;collectionRows('collection-scenes',s.scenes.map(x=>[x.scene_id,x.transitions,pct(x.share),x.visits]));}
Object.assign(FiveBehaviorDashboard,{loadCollection,collectionMatches,collectionRatio,collectionStopRows});

// Optional measured snapshot. A missing file means unmeasured, not zero time.
function timingMatches(t,run){return t?.schema==='five_behavior_external_timing_v1'&&t.run===run&&t.scope==='OBSERVED_LOG_BOUNDARIES_NOT_FUNCTION_PROFILE';}
function timingRows(t){return [['collection','경험 수집'],['learner','SAC 업데이트']].map(([key,label])=>({label,...t.stages[key]}));}
function timingMilliseconds(value){return Number.isFinite(value)?value.toFixed(1)+' ms':'—';}
async function loadTiming(d){
  try{const t=await get('/media?path='+encodeURIComponent(d.name+'/visualization/five-behavior/timing.json'));if(!timingMatches(t,d.name))throw new Error('시간 측정의 run/범위 불일치');return {timing:t};}
  catch(e){return {timing:null};}
}
function renderTiming(d){
  const panel=$('joint-timing');if(!panel)return;
  const t=d.timing;
  // Preserve an open explanation across five-second polling.
  const signature=JSON.stringify([d.name,t]);if(panel.dataset.signature===signature)return;
  const expanded=panel.querySelector('details')?.open||false;
  panel.dataset.signature=signature;panel.replaceChildren(el('h3','수집·학습 시간 측정'));
  if(!timingMatches(t,d.name)){panel.append(el('p','이 실행의 시간 측정 기록이 없습니다. 학습 진행 상태와 별도로 측정합니다.','footnote'));return;}
  const date=value=>new Date(value).toLocaleString('ko-KR',{timeZone:'Asia/Seoul',hour12:false});
  panel.append(el('p',`${date(t.started_at)} ~ ${date(t.finished_at)} KST · ${t.duration_seconds.toFixed(1)}초 관찰 · 저장된 측정값입니다.`,'footnote'));
  panel.append(el('p',`관찰 중 업데이트 ${t.initial_update} → ${t.final_update} · 관찰한 ${t.observed_updates}회 중 유한 수치 ${t.finite_updates}회. 주행 성공률과 다릅니다.`,'notice'));
  collectionTable(panel,['구간','표본 수','평균','중앙값','95백분위'],'timing-rows');
  collectionRows('timing-rows',timingRows(t).map(r=>[r.label,r.n,timingMilliseconds(r.mean_ms),timingMilliseconds(r.median_ms),timingMilliseconds(r.p95_ms)]));
  panel.append(el('p','수집에는 정책·후보 검사·환경 실행·경험 저장이, 업데이트에는 배치 준비·전송·검증·SAC 계산이 포함됩니다. 로그 사이의 근사 시간이며 순수 GPU 계산 시간이 아닙니다.','footnote'));
  const details=el('details');details.open=expanded;details.append(el('summary','측정 범위와 해석'));
  details.append(el('p','짧은 구간은 장면·정지 상태·긴 지연의 영향을 받습니다. 구간별로 비교한 뒤 병목을 판단해야 합니다. CPU 100%는 논리 코어 하나의 사용량입니다.','footnote'));
  details.append(el('p',`관찰 기간 프로세스 CPU: ${Number.isFinite(t.process_cpu_percent)?t.process_cpu_percent.toFixed(1)+'%':'미확인'} · 논리 코어 ${t.logical_cpus??'미확인'}개. 정책 추론·후보 검사·환경 step의 개별 함수 시간은 미측정입니다.`,'footnote'));
  for(const note of t.limitations||[])details.append(el('p',note,'footnote'));
  panel.append(details);
}
Object.assign(FiveBehaviorDashboard,{loadTiming,timingMatches,timingRows,timingMilliseconds});

function readinessManifestMatches(m,run){return m?.schema==='five_behavior_short_drive_links_v1'&&m.run===run&&Array.isArray(m.arms)&&m.arms.length>0&&m.arms.length<=256&&m.arms.every(a=>typeof a.report==='string'&&/^[a-zA-Z0-9_/-]+\/report\.json$/.test(a.report)&&!a.report.split('/').includes('..'));}
function readinessReportMatches(r,m,a={}){return r?.scope==='SHORT_DRIVE_DIAGNOSTIC'&&r.training_updates===0&&r.replay_insertions===0&&r.initialization?.learner_sha256===m.actor_sha256&&(!r.inference_checkpoint?!a.checkpoint_sha256:typeof a.checkpoint_sha256==='string'&&a.checkpoint_sha256.length>0&&r.inference_checkpoint.learner_sha256===a.checkpoint_sha256);}
function readinessVerdict(r){return r.status!=='COMPLETE'?'진행 중 또는 미완료':r.training_ready?'짧은 검사 통과 · 일반화 검증 아님':'엄격한 주행 기준 미달 · 안정 주행 판정 보류';}
function readinessPolicyLabel(r){return r.policy_kind==='rule-reference'?'Rule-Based 기준 경로 · SAC 잔차 0 · 동일 7후보/검사/PD (Frenet teacher 아님)':r.inference_checkpoint?`사용 모델: 공동 학습 ${r.model_updates}회 체크포인트 · ${r.inference_checkpoint.learner_sha256.slice(0,12)} · 변경 설정에서 추론만 실행`:'사용 모델: 초기 전이 Actor · 공동 학습 이전 가중치';}
function readinessAuditMatches(r,m){return r?.scope==='COMMAND_FEASIBILITY_AUDIT'&&r.manifest_sha256===m.manifest_sha256&&typeof m.manifest_sha256==='string'&&r.training_updates===0&&r.rollout_ticks===0&&Array.isArray(r.conditions);}
async function loadReadiness(d){
  try{
    const m=await get('/media?path='+encodeURIComponent(d.name+'/visualization/five-behavior/readiness.json'));
    if(!readinessManifestMatches(m,d.name))throw new Error('주행 검증 연결 식별자 불일치');
    const arms=await Promise.all(m.arms.map(async a=>{try{const r=await get('/media?path='+encodeURIComponent(a.report));if(!readinessReportMatches(r,m,a))throw new Error('고정 모델/검증 범위 불일치');return {...a,result:r};}catch(e){return {...a,error:e.message};}}));
    let audit=null;
    if(typeof m.audit_report==='string'&&/^[a-zA-Z0-9_/-]+\/report\.json$/.test(m.audit_report)&&!m.audit_report.split('/').includes('..')){
      try{const r=await get('/media?path='+encodeURIComponent(m.audit_report));if(readinessAuditMatches(r,m))audit=r;}catch(e){/* retain the driving reports when the audit is unavailable */}
    }
    const auditHistory=await Promise.all((m.audit_history||[]).slice(0,8).map(async entry=>{
      try{
        if(!/^[a-zA-Z0-9_/-]+\/report\.json$/.test(entry.report))return null;
        const r=await get('/media?path='+encodeURIComponent(entry.report));
        return readinessAuditMatches(r,entry)?{...entry,result:r}:null;
      }catch(e){return null;}
    }));
    return {readiness:{...m,arms,audit,auditHistory:auditHistory.filter(Boolean)}};
  }catch(e){return {readiness:null};}
}
function renderReadiness(d){
  const p=$('joint-readiness');if(!p)return;
  const data=d.readiness;p.hidden=!data;if(!data)return;
  const signature=JSON.stringify(data);if(p.dataset.signature===signature)return;p.dataset.signature=signature;
  p.replaceChildren(el('h3','다음 학습 전 짧은 주행 검증'));
  p.append(el('p','가중치를 고정한 주행 보완 점검입니다. 각 보고서에 실제 사용한 초기 Actor 또는 학습 완료 체크포인트를 표시합니다. 이번 점검의 학습 업데이트·replay 삽입은 0입니다.','notice'));
  p.append(el('p','보완 후보는 목표 차로·정지 목표를 반영하는 규칙 보조 경로입니다. 7후보·안전검사를 유지하며 SAC 자체의 학습 성능과 구분합니다.','footnote'));
  if(data.latest_review&&typeof data.latest_review.title==='string'){
    p.append(el('h4',data.latest_review.title.slice(0,200)));
    let reviewDetails=p;
    const current=data.latest_review.current_assessment;
    if(current&&Array.isArray(current.rows)&&current.rows.length){
      p.append(el('p',String(current.scope||'동일 조건 비교 · 학습 성능과 구분').slice(0,1600),'notice'));
      collectionTable(p,['검사 조건','Rule reference','SAC 고정 모델','현재 판단'],'readiness-current-comparison');
      collectionRows('readiness-current-comparison',current.rows.map(row=>
        ['condition','rule','sac','conclusion'].map(key=>String(row[key]??'미확인').slice(0,1200))));
      if(typeof current.next==='string')p.append(el('p',current.next.slice(0,1600),'notice'));
      reviewDetails=el('details');reviewDetails.id='readiness-review-history';
      reviewDetails.append(el('summary','이전 단계와 상세 근거 펼치기'));p.append(reviewDetails);
    }
    for(const note of (data.latest_review.notes||[])){
      if(typeof note==='string')reviewDetails.append(el('p',note.slice(0,1600),'notice'));
    }
    for(const item of (data.latest_review.evidence||[])){
      if(typeof item.label!=='string'||typeof item.path!=='string'||!/^[a-zA-Z0-9_/-]+\.(json|png)$/.test(item.path))continue;
      const link=el('a',item.label);link.href='/media?path='+encodeURIComponent(item.path);link.target='_blank';link.rel='noopener';reviewDetails.append(link,el('br'));
    }
  }
  if(data.manual_training?.status==='USER_AUTHORIZED_LIMITED_PILOT_WITH_KNOWN_LIMITATIONS'){
    p.append(el('h4','다음 1,000회 제한 학습 · 사용자 직접 실행'));
    p.append(el('p','실행 가능한 설정입니다. 아직 학습을 시작했다는 뜻은 아니며, 새 실행의 진행률은 해당 run을 선택해 확인하세요.','notice'));
    for(const key of ['train','evaluate']){
      const command=data.manual_training[key];
      if(typeof command==='string'&&command.length<6000){
        p.append(el('h5',key==='train'?'학습 시작':'학습 완료 후 전체 개발 평가'));
        const pre=el('pre');pre.style.whiteSpace='pre-wrap';pre.style.overflowWrap='anywhere';
        pre.append(el('code',command));p.append(pre);
      }
    }
  }
  if(data.audit){
    const r=data.audit,impossible=r.conditions.filter(c=>c.completion_impossible_in_logged_horizon===true);
    p.append(el('h4','AVOID 장면 완료 조건 점검'));
    p.append(el('p',`${r.status==='COMPLETE'?'점검 완료':'점검 미완료'} · ${r.conditions.length}/${r.expected_conditions}조건 중 ${impossible.length}조건은 기록된 대상 차량 궤적과 유한 지도에서 추월 완료가 불가능합니다. 나머지는 주행 가능성이 입증된 것이 아닙니다. 기존 manifest는 변경하지 않았습니다.`,'notice'));
    for(const c of impossible)p.append(el('p',`${c.split} · ${c.scene_id} · 목표 차량 ${c.target_id}: 필요한 최소 경로 좌표 ${Number(c.minimum_required_ego_s_m).toFixed(2)}m > 지도 최대 ${Number(c.target_route_length_m).toFixed(2)}m`));
    const link=el('a','장면 적합성 원본 보고서');link.href='/media?path='+encodeURIComponent(data.audit_report);link.target='_blank';link.rel='noopener';p.append(link);
  }
  for(const entry of data.auditHistory||[]){
    const details=el('details');details.append(el('summary',entry.label+' · 이전 적합성 기록'));
    const r=entry.result;details.append(el('p',`${r.conditions.length}조건 중 완료 기하 불가능 ${r.conditions.filter(c=>c.completion_impossible_in_logged_horizon===true).length}조건. 현재 선정본 결과와 구분합니다.`));
    const link=el('a','이전 장면 적합성 보고서');link.href='/media?path='+encodeURIComponent(entry.report);details.append(link);p.append(details);
  }
  data.arms.forEach((a,i)=>{
    let panel=p;
    if(a.archived){panel=el('details');panel.append(el('summary',a.label+' · 이전 시험 기록'));p.append(panel);}
    else panel.append(el('h4',a.label));
    const r=a.result;
    if(!r){panel.append(el('p','결과 확인 불가: '+a.error));return;}
    const episodes=r.episodes||[];
    panel.append(el('p',readinessPolicyLabel(r),'footnote'));
    if(r.task_semantics?.avoid_completion==='safe_evasion_v2')panel.append(el('p','AVOID 완료 v2: 목표 차로에 안정적으로 진입하고 대상의 예측 점유와 분리되면 완료합니다. 추월은 요구하지 않습니다. 행동 완료 후의 충돌·정지도 계속 집계합니다.','footnote'));
    panel.append(el('p',`${readinessVerdict(r)} · ${episodes.length}/${r.expected_episodes}회 · ${r.split} · ${r.deterministic?'평균 경로':'확률 표본'} · seed ${r.seed} · 상한 ${r.tick_limit/10}초/회`,'notice'));
    if(typeof a.note==='string')panel.append(el('p',a.note.slice(0,2000),'footnote'));
    panel.append(el('p',`보고된 고유 장면 ${new Set(episodes.map(e=>e.scene_id)).size}개 · 같은 장면의 반복과 행동 변경을 독립 장면으로 세지 않습니다.`,'footnote'));
    if(r.error)panel.append(el('p','실행 오류: '+r.error));
    if(r.missing_modes?.length)panel.append(el('p','검사할 장면 없음: '+r.missing_modes.join(', ')+' · 해당 행동 검증은 미완료입니다.','notice'));
    if(r.command_supplier==='moving_lead_follow_ablation_v2')panel.append(el('p','상위 행동 선택을 바꾼 원인 분리 시험: 움직이는 앞차에는 FOLLOW를 선택합니다. 같은 명령 조건의 SAC 성능 비교가 아니며 기본 실행기에 채택하지 않았습니다.','footnote'));
    if(r.current&&r.status==='RUNNING')panel.append(el('p',`${r.current.mode} · ${r.current.tick}/${r.current.cap} tick`));
    collectionTable(panel,['행동','관측 시간','종료','7후보 실패/결정','비상제동/tick','정지/tick','행동 완료'],`readiness-${i}`);
    collectionRows(`readiness-${i}`,episodes.map(e=>[`${e.initial_mode} · ${e.scene_id.slice(0,8)} @${e.start_frame}`,`${(e.physical_ticks/10).toFixed(1)}초`,e.terminal_reason||(e.horizon_censored?'관측 상한 · 성공 아님':'—'),`${e.all_fan_failed_decisions}/${e.policy_decisions}`,`${e.sources.EMERGENCY||0}/${e.physical_ticks}`,`${e.stopped_ticks}/${e.physical_ticks}`,e.completed_commands[e.initial_mode]||0]));
    const stops=episodes.filter(e=>e.initial_mode==='STOP'||e.stop_lifecycle_events?.length);
    if(stops.length&&stops.some(e=>Array.isArray(e.stop_lifecycle_events))){
      panel.append(el('p','STOP 단계: 목표 위치·속도 충족 / HOLD / 원인 해제 / 실제 재출발의 첫 확인 시각입니다. 정지 의무 충족과 동시에 해제되면 별도 HOLD 대기 tick은 없을 수 있습니다. 이후 다른 STOP의 성공을 뜻하지 않으며, 기록 없음은 미확인입니다.','footnote'));
      collectionTable(panel,['장면 @시작','목표 정지','HOLD','해제','재출발'],`stop-lifecycle-${i}`);
      collectionRows(`stop-lifecycle-${i}`,stops.map(e=>[`${e.scene_id.slice(0,8)} @${e.start_frame}`,...['AT_GOAL_STOPPED','HOLD','RELEASED','RESTARTED'].map(phase=>{
        const v=e.stop_lifecycle_events?.find(v=>v.phase===phase);return v?`${(v.tick/10).toFixed(1)}초`:'미확인';})]));
    }
    const link=el('a','원본 검증 보고서');link.href='/media?path='+encodeURIComponent(a.report);link.target='_blank';link.rel='noopener';panel.append(link);
  });
  const sets=(data.comparison_sets||[{label:'공유 지도 경계 보완',videos:data.videos||[]}]).map(s=>({...s,videos:(s.videos||[]).filter(v=>FIVE_MODES.includes(v.mode)&&/^[a-zA-Z0-9_/-]+\.gif$/.test(v.path))})).filter(s=>s.videos.length);
  if(sets.length){
    p.append(el('h4','같은 장면 · 정책 및 보완 비교 영상'));
    p.append(el('p','비교 종류와 양쪽 정책·설정은 선택 항목과 영상 제목에서 확인하세요. Rule-Based vs SAC는 동일 설정의 잔차 0 기준 경로와 고정 SAC 모델을 비교합니다(Frenet teacher 아님). 보완 전후 영상은 같은 모델에서 설정만 비교하며 새 학습 결과가 아닙니다. 위치는 step 전, 목표 거리·속도는 step 후 기록입니다.','footnote'));
    const group=el('select');group.id='short-drive-comparison';group.setAttribute('aria-label','주행 보완 비교 이력');
    sets.forEach((s,i)=>{const o=el('option',s.label);o.value=String(i);group.append(o);});
    const select=el('select');select.id='short-drive-mode';select.setAttribute('aria-label','짧은 주행 비교 행동');
    const img=el('img');img.alt='동일 장면의 정책 또는 보완 비교 주행';img.style.maxWidth='100%';img.id='short-drive-gif';
    const change=()=>{img.src='/media?path='+encodeURIComponent(sets[Number(group.value)].videos.find(v=>v.mode===select.value).path);};
    const chooseGroup=()=>{const old=select.value;select.replaceChildren();for(const v of sets[Number(group.value)].videos){const o=el('option',v.mode);o.value=v.mode;select.append(o);}if([...select.options].some(o=>o.value===old))select.value=old;change();};
    group.addEventListener('change',chooseGroup);select.addEventListener('change',change);p.append(group,select,img);chooseGroup();
  }
  p.append(el('p','관측 상한 종료를 완주로 세지 않습니다. MERGE validation 부족·독립 test·정지 후 재출발 검증은 별도이며 이 표의 완료가 학습 시작을 자동 승인하지 않습니다. 일부 행동만 검사한 결과는 5행동 검증을 대신하지 않습니다.','footnote'));
}
Object.assign(FiveBehaviorDashboard,{loadReadiness,readinessManifestMatches,readinessReportMatches,readinessVerdict,readinessAuditMatches,readinessPolicyLabel});
