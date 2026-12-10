'use strict';
const fiveUI=typeof module!=='undefined'?require('./five_behavior.js'):window.FiveBehaviorDashboard;
const $ = id => document.getElementById(id);
const labels = {joint:'5행동 SAC',candidate:'새 수집 SAC · 후보',control:'기존 수집 SAC · 대조군',candidate1000:'후보 · 이전 1,000회',control1000:'대조군 · 이전 1,000회',rule_reference:'Rule-Based · 비교 기준',hybrid:'SAC 학습 모델 · 7후보',hybrid_before:'학습 전 SAC · 7후보',unadapted:'학습 후 SAC 원래 출력',unadapted_before:'학습 전 SAC 원래 출력'};
const states = {RUNNING:'진행 중',WAITING:'대기',RESTORING:'기존 상태 복원 중',COMPLETE:'실행 완료',FAILED:'오류',STOPPED:'사용자 중단',INTERRUPTED:'사용자 중단',COMPLETE_PENDING_REVIEW:'실행 완료 · 결과 검토 필요'};
const num = n => Number(n).toLocaleString('ko-KR');
const pct = n => n == null ? '—' : (100*n).toFixed(1)+'%';
const el = (tag, text, cls) => {const n=document.createElement(tag);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n;};
let current=null, fetching=false, videoInitialized=false, selectionPinned=false;
function bar(value,total){const track=el('div',null,'bar');const fill=el('div',null,'bar-fill');fill.style.width=pct(total?Math.min(1,Math.max(0,value/total)):0);track.append(fill);track.setAttribute('role','progressbar');track.setAttribute('aria-valuemin','0');track.setAttribute('aria-valuemax',String(total));track.setAttribute('aria-valuenow',String(Math.min(total,Math.max(0,value))));return track;}
async function get(url){const r=await fetch(url,{cache:'no-store'});if(!r.ok)throw new Error('결과 파일을 읽지 못했습니다 ('+r.status+').');return r.json();}

// Summary text is computed from complete evaluation records, never training loss.
function completeEvaluation(d, e) {
  return Boolean(e && e.state === 'COMPLETE' && d.evaluation_target > 0 &&
    e.summary.episodes === d.evaluation_target && e.episodes.length === d.evaluation_target &&
    new Set(e.episodes.map(r => r.scene_id + '/' + r.provider)).size === d.evaluation_target);
}
function sameCohort(d, a, b) {
  if (!completeEvaluation(d, a) || !completeEvaluation(d, b)) return false;
  const keys = e => e.episodes.map(r => r.scene_id + '/' + r.provider).sort().join('|');
  return keys(a) === keys(b);
}
function deriveSummary(d) {
  const completed = d.arms.map(a => d.evaluations.find(e => e.label === a.arm))
    .filter(e => completeEvaluation(d, e));
  const candidate = completed.find(e => e.label === 'candidate') || completed[0];
  const waiting = d.arms.filter(a => !completed.some(e => e.label === a.arm));
  let title = '주행 평가를 기다리고 있습니다';
  let body = '학습이 진행되어도 실제 주행 평가는 별도로 확인해야 합니다.';
  let severity = 'pending';
  if (candidate) {
    const n = candidate.summary.episodes, goals = candidate.summary.outcomes.ROUTE_GOAL || 0;
    const collisions = candidate.summary.outcomes.COLLISION || 0;
    title = goals === 0 ? `${labels[candidate.label]}: 목표 도달 ${goals} / ${n}회` : `${labels[candidate.label]}: ${n}회 중 ${goals}회 목표 도달`;
    body = `개발 평가에서 ${collisions}회가 충돌로 종료됐습니다. ` +
      (goals === 0 ? '이번 정책으로 목표 주행을 달성하지 못했습니다.' : '일부 목표 도달만으로 안정적인 정책이라고 판단하지 않습니다.');
    severity = goals === 0 ? 'failure' : 'review';
  }
  let nextTitle, nextBody;
  const running = d.arms.find(a => a.job_state === 'RUNNING');
  const activeWorker = d.workers.find(w => w.alive);
  if (d.state === 'FAILED' || d.state === 'STOPPED' || d.state === 'INTERRUPTED' || (d.state === 'RUNNING' && !d.process_alive) ||
      d.arms.some(a => a.job_state === 'RUNNING' && a.process_alive === false) ||
      (d.jobs || []).some(j => j.state === 'RUNNING' && j.alive === false)) {
    nextTitle = '실행 상태와 로그를 확인하세요';
    nextBody = '실험이 중단됐거나 기록과 실제 프로세스 상태가 다릅니다. 진행률만으로 실행 중이라고 판단하지 않습니다.';
  } else if (running) {
    if (d.kind === 'hybrid_pilot' && d.phase === 'SELF_WARMUP') {
      nextTitle = 'SAC 업데이트 전 자기 경험 수집 중';
      nextBody = `${num(d.warmup.collected)} / ${num(d.warmup.target)}개 수집. 수집이 끝나면 새 SAC ${num(running.total)}회 업데이트를 시작합니다. 새 학습을 중복 실행할 필요는 없습니다.`;
    } else {
      nextTitle = d.kind === 'hybrid_pilot' ? 'SAC 새 정책 업데이트 중' : `${labels[running.arm]} 학습 중`;
      nextBody = `${num(running.updates)} / ${num(running.total)}회 업데이트. 이후 저장 검증과 주행 평가를 진행합니다. 지금 새 학습을 중복 실행할 필요는 없습니다.`;
    }
  } else if (d.kind === 'hybrid_pilot' && d.phase === 'EVALUATION') {
    nextTitle = '학습 전·후 주행 비교 평가 중';
    nextBody = `${d.evaluation_progress.jobs.length} / ${d.evaluation_progress.total_jobs}개 평가 작업 완료. 실제 주행 지표가 기록될 때까지 기다립니다.`;
  } else if (waiting.length) {
    nextTitle = '남은 주행 평가를 확인하세요';
    nextBody = waiting.map(a => labels[a.arm]).join(', ') + '의 최종 평가가 아직 완료되지 않았습니다. 같은 예산의 최종 비교는 보류합니다.';
  } else if (activeWorker) {
    nextTitle = '후속 분석 결과를 확인하세요';
    nextBody = '학습과 평가는 끝났습니다. 실패 원인·Q 예측·주행 영상의 후속 작업 상태를 확인합니다.';
  } else {
    nextTitle = '완료된 결과를 함께 검토하세요';
    nextBody = '성공·충돌·거절·제동·정지·보상을 함께 확인합니다. 실행 완료만으로 정책을 채택하거나 학습 예산을 늘리지 않습니다.';
  }
  return {title, body, severity, candidate, waiting, nextTitle, nextBody};
}
function jobName(name) {
  const workers = {'failure-analysis-job':'실패 원인 분석', visualization:'주행 영상 생성',
    'policy-diagnostics':'Q 예측과 실제 미래 보상 검사', 'capture-metrics-job':'충돌 이벤트·추종 오차 집계'};
  if (workers[name]) return workers[name];
  const match = /^(candidate|control)-(train\d+|audit\d+|validation)$/.exec(name);
  if (match) return labels[match[1]] + ' · ' + (match[2].startsWith('train') ? '학습' : match[2].startsWith('audit') ? '저장 검증' : '주행 평가');
  return name === 'review-full' ? '전체 비교 결과 검산' : name;
}
function renderOverview(d) {
  if(d.kind==='five_behavior_joint'){fiveUI.renderOverview(d);return;}
  const summary = deriveSummary(d);
  $('verdict').className = 'verdict ' + summary.severity;
  $('verdict-title').textContent = summary.title;
  $('verdict-body').textContent = summary.body;
  $('next-title').textContent = summary.nextTitle;
  $('next-body').textContent = summary.nextBody;
  $('execution-note').textContent=d.state==='RUNNING'&&d.process_alive ? '이 화면을 닫아도 실행 중인 작업은 계속됩니다.' : '현재 선택한 실험에서 실행 중인 학습·평가 프로세스는 없습니다.';
  $('verdict-stats').replaceChildren();
  if (summary.candidate) {
    const a = summary.candidate.summary;
    for (const [label, value] of [['목표 도달', `${a.outcomes.ROUTE_GOAL || 0} / ${a.episodes}회`],
      ['충돌 종료', `${a.outcomes.COLLISION || 0} / ${a.episodes}회`]]) {
      const box = el('div'); box.append(el('span', label), el('strong', value)); $('verdict-stats').append(box);
    }
  }
  $('run-state').textContent = states[d.state] || d.state;
  if (d.state === 'RUNNING' && !d.process_alive) $('run-state').textContent = '실행 프로세스 없음';
  if (d.kind === 'hybrid_pilot') { renderHybridProgress(d); return; }
  $('scope-note').textContent = '순수 SAC · BC / teacher replay 0 · 고정 KEEP / FOLLOW';
  const line = el('div', null, 'total-line');
  line.append(el('span', '계획한 추가 학습량 · ' + num(d.total_extra) + ' / ' + num(d.total_target)),
    el('strong', pct(d.total_target ? d.total_extra / d.total_target : 0)));
  $('total').replaceChildren(line, bar(d.total_extra, d.total_target),
    el('p', `시작 모델의 ${num(d.arms[0].inherited)}회는 추가 학습 분모에서 제외합니다. 복원·평가·영상 생성 시간도 제외합니다.`, 'footnote'));
  $('arms').replaceChildren(...d.arms.map(a => {
    const c = el('article', null, 'card'), top = el('div', null, 'card-top');
    top.append(el('h3', labels[a.arm]), el('span', a.state === 'COMPLETE' ? '학습 예산 완료' : states[a.state] || a.state, 'tag'));
    const n = el('div', num(a.updates), 'number'); n.append(el('small', ' / ' + num(a.total) + '회'));
    c.append(top, n, bar(a.extra, a.target), el('p', `새 학습 ${num(a.extra)} / ${num(a.target)}회 · ${pct(a.extra/a.target)}`));
    const phases = el('div', null, 'phase-list');
    for (const [suffix, text] of [[`train${a.total}`, '학습'], [`audit${a.total}`, '저장 검증'], ['validation', '주행 평가']]) {
      const job = d.jobs.find(j => j.name === a.arm + '-' + suffix);
      const stage = el('div', null, 'phase'); stage.append(el('span', text), el('b', job ? (states[job.state] || job.state) : '대기'));
      phases.append(stage);
    }
    c.append(phases, el('p', `주행 평가 ${a.evaluation_count} / ${d.evaluation_target}회 · 학습 완료와 주행 성공은 다릅니다.`));
    if (a.job_state === 'RUNNING' && !a.process_alive) c.append(el('p', '학습 프로세스를 찾지 못했습니다. 로그 확인 필요.', 'bad'));
    if (a.state === 'RESTORING') c.append(el('p', `기존 상태 복원 ${a.restoration.restored || 0} / ${a.restoration.total || a.inherited}`));
    return c;
  }));
  $('jobs').replaceChildren(...[...d.jobs, ...d.workers].map(j => {
    const n = el('div', jobName(j.name), 'job');
    n.append(el('span', (j.state === 'WAITING_FOR_COMPARISON' ? '전체 비교 완료 대기' : states[j.state] || j.state) + (j.alive ? ' · 프로세스 실행 중' : '')));return n;
  }));
  $('experiment-explanation').querySelector('h3').textContent = d.arms.length === 2 ? '이 실험은 무엇을 비교하나요?' : `이번 실행: ${labels[d.arms[0].arm]}만 실행`;
  renderExplanation(d);
}
function renderExplanation(d) {
  const box=$('experiment-explanation');
  if(d.kind==='hybrid_pilot') {
    box.replaceChildren(el('h3','Rule-Based와 학습된 SAC의 주행 비교'),
      el('p','왼쪽은 규칙으로 경로를 만드는 Rule-Based, 오른쪽은 학습을 마친 SAC 7후보 모델입니다. 같은 장면·명령에서 비교하며 BC·teacher 경험은 사용하지 않습니다.'),
      el('p','현재 비교 범위는 3개 개발 장면 × KEEP·FOLLOW입니다. 성공·충돌·거절·제동·정지와 실제 궤적을 함께 판단합니다. MERGE·AVOID·STOP과 상위 PPO 연결은 남아 있습니다.','footnote'));
  } else {
    box.replaceChildren(el('h3',d.arms.length===2?'이 실험은 무엇을 비교하나요?':`이번 실행: ${labels[d.arms[0].arm]}만 실행`),
      el('p','두 SAC의 자기 경험 수집 방법을 비교하고 주행 결과를 Rule-based와 대조합니다. 후보와 대조군 모두 강화학습이며 모방학습을 사용하지 않습니다.'));
    const key=el('div',null,'comparison-key');
    for(const [title,body] of [['새 수집 SAC · 후보','이동 중인 초기 상태에서 실제 후속 경험을 더 확보하는 방식'],['기존 수집 SAC · 대조군','KEEP/FOLLOW 경험을 보존하는 기존 수집 방식'],['Rule-based · 기준 비교','규칙으로 경로를 만드는 Frenet planner. 학습하지 않는 비교 대상']]) {
      const item=el('div');item.append(el('b',title),el('p',body));key.append(item);
    }
    box.append(key,el('p','같은 장면·명령·안전검사·PD 제어를 사용합니다. KEEP = 차로 유지, FOLLOW = 앞차 추종.','footnote'));
  }
}
function renderHybridProgress(d) {
  $('scope-note').textContent='SAC · 확정된 7후보 · BC / teacher replay 0 · KEEP / FOLLOW';
  const line=el('div',null,'total-line');
  line.append(el('span',`새 경험 수집 + SAC 업데이트 · ${num(d.total_extra)} / ${num(d.total_target)}`),el('strong',pct(d.total_extra/d.total_target)));
  $('total').replaceChildren(line,bar(d.total_extra,d.total_target),
    el('p',`수집·업데이트 개수 기준이며 소요시간 비율이 아닙니다. 기존 actor의 ${num(d.inherited_actor_updates)}회는 새 학습 횟수에 포함하지 않습니다.`,'footnote'));
  const a=d.arms[0], warm=d.warmup, collection=d.collection;
  const cards=[['자기 경험 수집',warm.collected,warm.target,'개',warm.collected>=warm.target?'수집 완료':d.state==='RUNNING'?'수집 중':states[d.state]||d.state],
    ['새 SAC 업데이트',a.updates,a.total,'회',a.updates>=a.total?'업데이트 완료':warm.collected<warm.target?'경험 수집 후 시작':states[a.state]||a.state]];
  $('arms').replaceChildren(...cards.map(([name,value,total,unit,state])=>{
    const card=el('article',null,'card'),top=el('div',null,'card-top'),number=el('div',num(value),'number');
    top.append(el('h3',name),el('span',state,'tag'));number.append(el('small',` / ${num(total)}${unit}`));
    card.append(top,number,bar(value,total),el('p',pct(value/total)));
    if(unit==='개')card.append(el('p',`KEEP ${num(collection.by_provider.fixed_keep||0)} · FOLLOW ${num(collection.by_provider.fixed_follow||0)} · ${num(collection.episodes)} episodes`));
    else card.append(el('p',`수집 ${num(warm.target)}개 이후 시작 · 학습 손실 기록 ${num(a.curve.rows)}회`));
    return card;
  }));
  if(!$('verdict-stats').children.length)for(const [name,value] of [['수집 경험',num(collection.valid_transitions)+'개'],['후보·복구 개입',num(collection.adapter_interventions)+'회']]) {
    const box=el('div');box.append(el('span',name),el('strong',value));$('verdict-stats').append(box);
  }
  const jobNames={'hybrid-warmup':'자기 경험 수집','hybrid-updates':'SAC 업데이트','hybrid-evaluation':'학습 전·후 주행 평가'};
  $('jobs').replaceChildren(...d.jobs.map(j=>{const box=el('div',jobNames[j.name]||j.name,'job');box.append(el('span',(states[j.state]||j.state)+(j.alive?' · 프로세스 실행 중':'')));return box;}));
  $('updated').textContent+=' · 학습 기록 '+new Date(d.report_updated_at).toLocaleTimeString('ko-KR');
  renderExplanation(d);
}
function visibleEvaluations(d, history) {
  if(d.kind==='hybrid_pilot')return ['rule_reference','hybrid'].map(name=>d.evaluations.find(e=>e.label===name)).filter(Boolean);
  if(d.evaluation_order)return d.evaluation_order.map(name=>d.evaluations.find(e=>e.label===name)).filter(Boolean);
  const order = [...d.arms.map(a => a.arm), 'rule_reference'];
  if (history) order.push(...d.arms.map(a => a.arm + '1000'));
  return order.map(name => d.evaluations.find(e => e.label === name)).filter(Boolean);
}
function renderResults() {
  if (!current) return;
  if(current.kind==='five_behavior_joint'){fiveUI.renderResults(current);return;}
  const d = current, provider = $('provider').value;
  const allDone = d.arms.every(a => completeEvaluation(d, d.evaluations.find(e => e.label === a.arm)));
  $('comparison-note').textContent = d.kind==='hybrid_pilot' ?
    '같은 개발 장면·명령에서 Rule-Based와 학습된 SAC 7후보 모델을 비교합니다. Rule-Based는 초기 상태·지도·공통 검사/PD를 확인한 기존 주행 기록입니다. 독립 test가 아닙니다.' :
    (allDone ? '각 SAC의 평가 기록이 완료됐습니다. ' : '최종 비교 대기: 아직 평가하지 않은 SAC의 성능은 알 수 없습니다. ') +
    '개발 장면을 반복 사용한 평가이며 독립 test가 아닙니다. Rule-based 행은 같은 조건의 기존 평가를 재사용합니다.';
  $('show-history').closest('label').hidden=d.kind==='hybrid_pilot';
  const subset = e => provider === 'all' ? e.summary : e.by_provider[provider];
  $('performance-cards').replaceChildren(...visibleEvaluations(d, false).map(e => {
    const s = subset(e), c = el('article', null, 'performance-card');
    c.append(el('h3', labels[e.label]));
    if (!s.episodes) { c.append(el('strong', '평가 대기', 'score pending-text'), el('p', '아직 주행 결과가 없습니다. 0% 성공이라는 뜻이 아닙니다.')); }
    else {
      c.append(el('span', e.reused ? '기존 평가 재사용' : completeEvaluation(d, e) ? '이번 평가 결과' : '일부 평가 · 최종 결과 아님', 'tag'));
      c.append(el('strong', `${s.outcomes.ROUTE_GOAL || 0} / ${s.episodes}회`, 'score'), el('p', '목표 도달'),
        el('div', `충돌 종료 ${s.outcomes.COLLISION || 0}회 · 기타 종료 ${s.episodes - (s.outcomes.ROUTE_GOAL || 0) - (s.outcomes.COLLISION || 0)}회`, s.outcomes.COLLISION ? 'bad' : ''));
    } return c;
  }));
  const fresh = d.evaluations.find(e => e.label === (d.kind==='hybrid_pilot'?'hybrid':'candidate')), old = d.evaluations.find(e => e.label === (d.kind==='hybrid_pilot'?'rule_reference':'candidate1000'));
  $('change-note').replaceChildren();
  if (sameCohort(d, fresh, old)) {
    const a = subset(fresh), b = subset(old);
    if (a.episodes && b.episodes) {
      $('change-note').append(el('b', d.kind==='hybrid_pilot'?'Rule-Based 대비 SAC 학습 모델':'같은 후보의 이전 1,000회 평가와 비교'));
      if(d.kind==='hybrid_pilot')$('change-note').append(el('span',`Rule-Based → SAC: 목표 도달 ${b.outcomes.ROUTE_GOAL||0}/${b.episodes} → ${a.outcomes.ROUTE_GOAL||0}/${a.episodes} · 충돌 ${b.outcomes.COLLISION||0} → ${a.outcomes.COLLISION||0}회`));
      for (const [key, name] of [['rejected', '경로 거절'], ['braking', '제동 개입'], ['stationary', '정지 비중']]) {
        const delta = 100 * (a[key] - b[key]);
        $('change-note').append(el('span', `${name} ${pct(b[key])} → ${pct(a[key])} (${delta>0?'+':''}${delta.toFixed(1)}%p)`));
      }
      $('change-note').append(el('small', '방문 상태와 전체 주행 길이가 달라질 수 있습니다. 수치 변화가 원인 분석이나 대조군과의 최종 비교를 대신하지 않습니다.'));
    }
  }
  const visible = visibleEvaluations(d, $('show-history').checked);
  $('metrics').replaceChildren(...visible.map(e => {
    const s = subset(e), row = el('tr');
    const state = !s.episodes ? '평가 대기' : completeEvaluation(d,e) ? '평가 완료' : '부분 평가';
    const values = [labels[e.label], state + (e.reused ? ' · 재사용' : ''), s.scenes+' / '+s.episodes,
      pct(s.success_rate),pct(s.collision_rate),pct(s.rejected),pct(s.braking),pct(s.stationary),s.mean_return==null?'—':s.mean_return.toFixed(3)];
    values.forEach((v,i) => row.append(el('td',v,i===4&&s.collision_rate>0?'bad':'')));return row;
  }));
  const reasonsMap = {KINEMATIC_LIMIT:'운동 한계 위반',PREDICTED_OFFROAD:'도로 이탈 예상',PREDICTED_COLLISION:'충돌 예상',UNRESOLVED:'검사 미해결',TRACKING_ERROR:'추종 오차'};
  const rows=[];
  for (const e of visible) for (const episode of e.episodes) {
    if (provider!=='all'&&episode.provider!==provider) continue;
    const tr=el('tr'); const reasons=Object.entries(episode.reasons||{}).filter(([k])=>k!=='OK').map(([k,v])=>(reasonsMap[k]||k)+' '+v).join(', ')||'없음';
    [labels[e.label],episode.scene_id,episode.provider.replace('fixed_','').toUpperCase(),
      {COLLISION:'충돌',ROUTE_GOAL:'목표 도달',TASK_LOST:'과제 유지 실패'}[episode.outcome]||episode.outcome,episode.ticks,reasons]
      .forEach(v=>tr.append(el('td',String(v))));rows.push(tr);
  }
  $('episodes').replaceChildren(...rows);
  $('reports').replaceChildren(...d.links.map(l=>{const a=el('a',l.label);a.href='/media?path='+encodeURIComponent(l.path);a.target='_blank';a.rel='noopener';return a;}));
}
function draw(canvas,points,key){const box=canvas.getBoundingClientRect(),scale=window.devicePixelRatio||1;canvas.width=Math.max(1,box.width*scale);canvas.height=210*scale;const c=canvas.getContext('2d');c.scale(scale,scale);const w=box.width,h=210,L=60,R=12,T=15,B=30;const valid=points.filter(p=>Number.isFinite(p[key]));if(!valid.length){c.fillStyle='#9eafa5';c.fillText('학습 기록 대기 중',L,90);return;}
  const xs=valid.map(p=>p.update),ys=valid.map(p=>p[key]);let lo=Math.min(...ys),hi=Math.max(...ys);if(hi===lo){hi+=Math.abs(hi)*.1||1;lo-=Math.abs(lo)*.1||1;}const x0=Math.min(...xs),x1=Math.max(...xs);const x=v=>L+(v-x0)/(x1-x0||1)*(w-L-R),y=v=>h-B-(v-lo)/(hi-lo)*(h-T-B);c.font='10px monospace';c.strokeStyle='#344035';c.fillStyle='#9eafa5';for(let i=0;i<4;i++){const value=lo+(hi-lo)*i/3,yy=y(value);c.beginPath();c.moveTo(L,yy);c.lineTo(w-R,yy);c.stroke();c.fillText(Math.abs(value)<.01?value.toExponential(1):value.toFixed(2),2,yy+3);}c.fillText(num(x0),L,h-7);c.fillText(num(x1),Math.max(L,w-62),h-7);c.strokeStyle='#c6eb87';c.lineWidth=1.7;c.beginPath();valid.forEach((p,i)=>i?c.lineTo(x(p.update),y(p[key])):c.moveTo(x(p.update),y(p[key])));c.stroke();if(valid.length===1){c.beginPath();c.arc(x(valid[0].update),y(valid[0][key]),3,0,Math.PI*2);c.fillStyle='#c6eb87';c.fill();}}
function renderCharts(){if(!current)return;const key=$('metric').value;const help={q1_loss:'Q1 loss는 예상 가치와 학습 목표의 차이입니다. 작아져도 실제 충돌이 줄었다는 뜻은 아닙니다.',q2_loss:'Q2는 두 번째 가치 추정기입니다. 실제 주행 결과와 별도로 읽어야 합니다.',actor_loss:'Actor loss는 정책을 업데이트하는 목적값입니다. 성공률이나 주행 점수가 아닙니다.',alpha:'Alpha는 탐색과 보상의 균형을 조절하는 값입니다. 높고 낮음만으로 정책 성능을 판단할 수 없습니다.',actor_q1_abs_max:'정책 행동에 대한 Q1 절댓값의 최댓값입니다. 실제 미래 보상과의 차이는 별도 검증이 필요합니다.',target_abs_max:'TD target은 가치 학습의 목표값입니다. 큰 값의 변화가 주행 개선을 뜻하지는 않습니다.'};$('metric-help').textContent=help[key];$('charts').replaceChildren(...current.arms.map(a=>{const card=el('div',null,'card');const canvas=el('canvas',null,'chart');canvas.setAttribute('role','img');canvas.setAttribute('aria-label',(labels[a.arm]||a.arm)+' '+key+' 학습 추이');const vals=a.curve.points.filter(p=>p[key]!=null);const last=vals.length?vals[vals.length-1][key]:null;card.append(el('h3',labels[a.arm]||a.arm),canvas,el('p','기록 '+num(a.curve.rows)+'회 · '+a.curve.bucket_size+'개씩 평균 · 마지막 구간 '+(last==null?'—':last.toPrecision(5)),'chart-caption'));requestAnimationFrame(()=>draw(canvas,a.curve.points,key));return card;}));}

function mediaPeriod(m) { return m.period || (m.label === '이번 실험' ? 'current' : 'history'); }
function visibleMedia(d, period, comparison='all') { return d.media.filter(m => mediaPeriod(m) === period && (period!=='current'||comparison==='all'||m.comparison_kind===comparison)); }
function projectSummary(status) {
  const five=status.five_behavior||{},verified=five.verification;
  if(five.joint_code_present){
    const input=five.joint_input;
    return {title:'7후보·5행동 실행기 연결',implementation:'명령별 수집·SAC 학습·저장·재개·평가와 대시보드가 연결돼 있습니다.',
      verification:input?(input.source_matches?'현재 코드의 원본 데이터 입력 확인 완료':'입력 확인 이후 소스 변경 · 기존 보고서와 구분'):'입력 확인 보고서 대기',
      policy:'수집·학습 진행과 주행 성능은 아래의 선택한 실행에서 따로 확인합니다.',
      processes:status.processes?.length?status.processes.map(p=>({training:'학습',evaluation:'평가',integration:'연결 점검',render:'영상 변환'}[p.role]||p.role)+' PID '+p.pid).join(' · '):'확인 시각에 실행 작업 없음'};
  }
  const verification=verified ? (verified.source_matches ? '기록된 실행 결과: '+verified.status : '이전 소스의 실행 기록 · 현재 코드 재검증 필요') : '현재 코드의 실행 검증 보고서 없음';
  return {title:five.code_present?'5행동 확장 코드 개발':'개발 상태 확인',
    implementation:five.code_present?'KEEP · FOLLOW · MERGE · AVOID · STOP 코드가 작업 트리에 있습니다.':'5행동 확장 코드가 아직 모두 준비되지 않았습니다.',
    verification, policy:'5행동 SAC 학습·성능은 아직 확인되지 않았습니다.',
    processes:status.processes?.length ? status.processes.map(p=>({training:'학습',evaluation:'평가',render:'GIF 변환',verification:'실행 검증',inventory:'장면 점검'}[p.role]||p.role)+' PID '+p.pid).join(' · ') : '확인 시각에 학습·평가·변환 작업 없음'};
}
function catalogNote(catalog) {
  if(catalog?.status!=='AVAILABLE')return '';
  const history=catalog.retired_scripts?' 과거 전용 scripts/ 파일 '+catalog.retired_scripts+'개는 개발 목록에서 분리했으며 원본 결과는 보존했습니다. 현재 설정은 python -m scripts catalog inventory, 복원 안내는 python -m scripts catalog history로 확인합니다.':'';
  const layout=Number.isInteger(catalog.active_configurations)?' 현재 개발 설정 '+catalog.active_configurations+'개. 공용 계산과 실행 경로의 이동·통합 '+(catalog.relocated_files||0)+'건은 복원 목록에서 확인합니다.':'';
  const compatibility=catalog.retired_compatibility_files?' 루트 호환 파일 '+catalog.retired_compatibility_files+'개를 정리했습니다. 현재 실행은 python -m scripts 또는 역할별 scripts 하위 경로를 사용합니다.':'';
  const configuration=catalog.evaluation_configuration?' 현재 평가 설정: '+catalog.evaluation_configuration+'.':'';
  return ' 실험 연결 목록 '+catalog.records+'개 · 목록 등록은 실행 검증이나 성능 합격을 뜻하지 않습니다.'+history+compatibility+layout+configuration;
}
function ppoSacSummary(run) {
  const d=run.denominator||{};
  const trial=(run.current_lane_bounds_trial?'전후방 경로 제약 비교 · 기본 채택 아님 · ':'')+
    ((run.minimum_sweep_interval_s||.002)<.002?'1ms 검사 지원 비교 · 기본 채택 아님 · ':'')+
    (run.footprint_refinement_trial?'차체 경계 보정 비교 · 기본 채택 아님 · ':'');
  const states={PREPARED_NOT_RUN:'입력 준비 · 주행 미실행',RUNNING:'평가 실행 중',COMPLETE:'평가 실행 완료',BUDGET_LIMIT:'틱 예산 종료 · 미완료 장면 포함',INTERRUPTED:'중단',INTERRUPTED_NO_PROCESS:'프로세스 없음 · 중단',FAILED:'실패'};
  if(run.diagnostic)return {title:'PPO + SAC 행동 비교 · '+run.name,
    body:(states[run.status]||run.status)+' · 처리 '+(run.completed_episodes||0)+'/'+(d.planned_episodes||0)+'회 · 고유 '+(d.selected_conditions||0)+'조건 / 원본 '+(d.unique_scenes||0)+'장면 · 자연 종료 '+(run.finished_episodes||0)+'회 · '+(run.physical_ticks||0)+'틱',
    note:trial+'행동 지정 비교 포함 · 반복 실행은 독립 장면이 아님 · 학습 0 · '+(d.data_split==='train'?'train 장면 사전 진단':'개발 validation')+' · 성능 합격 미판정. 실제 PPO 선택 '+JSON.stringify(run.ppo_decisions||{})+' · 지정 선택 때 PPO 예측(미실행) '+JSON.stringify(run.shadow_ppo_predictions||{})+' · 종료 사유 '+JSON.stringify(run.outcomes||{})};
  return {title:(run.partitioned_evaluation?'PPO + SAC 분할 평가 집계 · ':'PPO + SAC · ')+run.name,
    body:(states[run.status]||run.status)+' · 처리 '+(run.completed_episodes||0)+'/'+(d.selected_conditions||0)+'조건 · 원본 '+(d.unique_scenes||0)+'장면 · 자연 종료 '+(run.finished_episodes||0)+'조건 · '+(run.physical_ticks||0)+'틱',
    note:trial+'실제 PPO 선택 · 강제 초기 행동 없음 · 학습 0 · 개발 validation · 성능 합격 미판정. '+
      'PPO 결정 '+JSON.stringify(run.ppo_decisions||{})+' · 종료 사유 '+JSON.stringify(run.outcomes||{})};
}
function ppoComparisonSummary(run) {
  const pair=run.by_supplier?.PPO;
  const results=pair?.left&&pair?.right?' · 왼쪽→오른쪽 목표 '+pair.left.goals+'→'+pair.right.goals+' · 충돌 '+pair.left.collision_episodes+'→'+pair.right.collision_episodes+' · 도로이탈 '+pair.left.offroad_episodes+'→'+pair.right.offroad_episodes:'';
  return {title:'PPO + SAC 저장 결과 비교 · '+run.name,
    body:(run.comparable?'기록된 비교 조건 일치':'조건 차이 또는 미완료 · 기술적 비교만 가능')+' · '+(run.paired_conditions||0)+'쌍 / 원본 '+(run.unique_scenes||0)+'장면'+results,
    note:(run.axis==='generator'?'경로 제약 옵션 비교':run.axis==='sweep'?'검사 간격 지원 범위 비교':'PPO 모델 비교')+' · '+(run.changed_axis?'비교 대상 변경 있음':'비교 대상 동일 · 개선 실험 아님')+' · 강제 행동별 분리 집계 · 독립 test 아님 · 우월성 미판정'+((run.reasons||[]).length?' · 제한 '+run.reasons.join(', '):'')};
}
function ppoFailureReplaySummary(run) {
  return {title:'기록 실패 재현 · '+run.name,
    body:(run.process_alive?'실행 중':run.status)+' · episode '+run.episode_index+' · 실제 '+(run.physical_ticks||0)+'틱 · 검사 하한 '+((run.minimum_sweep_interval_s||.002)*1000)+'ms'+
      ' · 경로 보정 '+(run.refinement_enabled?'비교 후보':'기본')+' / '+(run.refinement_attempts||0)+'회'+(run.outcome?' · '+run.outcome:''),
    note:'기록 행동 지정 진단 · 새 학습 0 · 독립 test 아님 · 후보 미채택 · 개선 미판정'+
      (run.policy_after_recorded_prefix==='initial_greedy'?' · 기록 경계에서 벗어나면 초기 정책 사용':
       run.policy_after_recorded_prefix==='trained_greedy'?' · 기록 경계에서 벗어나면 해당 실행의 학습 정책 사용':'')+
      (run.experimental_traffic?.selection_scope==='retain_rears_per_command_lane'?` · 새 차선 뒤차 추가 비교 / 선택 차량 ${(run.traffic_actor_ids||[]).join(', ')||'대기'}`:'')+
      (run.capture_ticks?.length?` · 진단 상태 저장 ${(run.captured_ticks||[]).length}/${run.capture_ticks.length}건`:'')+
      (run.generation_conflicts?` · 전진 거리 제약 충돌 ${run.generation_conflicts}틱 (최초 ${run.first_generation_conflict?.tick??'?'}틱)`:'')};
}
function asmcComparisonSummary(run) {
  const p=run.summary?.ppo||{},a=run.summary?.asmc||{};
  const c=run.native_execution_coverage||{};
  return {title:'PPO–SAC / ASMC–PD 개발 진단 비교 · '+run.name,
    body:(run.paired_conditions||0)+'쌍 / 고유 '+(run.unique_scenes||0)+'장면 · PPO→ASMC 목표 '+(p.goal||0)+'→'+(a.goal||0)+' · 충돌 '+(p.collision||0)+'→'+(a.collision||0),
    note:(c.active_merge_ticks!==undefined?'ASMC 합류 준비/대기 '+(c.preparing_merge_ticks||0)+'틱 · 실제 실행 '+c.active_merge_ticks+'틱 · ':'')+
      (run.shared_world_matched?'공통 물리·지도·PD 입력 일치 확인 · ':'공통 입력 동일성 미확인 · ')+
      '성능 우위 미판정 · 독립 test 아님 · '+(run.reasons||[]).join(', ')};
}
function asmcPdSummary(run) {
  const d=run.denominator||{},current=run.current_episode;
  return {title:'ASMC + PD 진단 · '+run.name,
    body:(run.process_alive?'실행 중':run.status==='COMPLETE'?'진단 실행 종료':run.status||'상태 미상')+
      ' · 처리 '+num(run.completed_conditions||0)+'/'+num(d.selected_conditions||0)+'조건 · 고유 '+num(d.unique_scenes||0)+'장면'+
      ' · 실제 '+num(run.physical_ticks||0)+'틱 · episode 종료 '+num(run.finished_episodes||0)+'회'+
      (current?' · 현재 '+current.scene_id+' / '+num(current.ticks||0)+'틱':'')+
      ' · '+Object.entries(run.outcomes||{}).map(([key,value])=>key+' '+num(value)).join(', '),
    note:(run.womd_extensions?.length?'WOMD 판단 입력 확장 '+run.womd_extensions.length+'종 · ':'')+
      (run.terminal_protocol==='COMMON_PHYSICAL_FAILURE_AND_MAPPED_MISSION'?'공통 물리·지도 종료 기준 · ':'')+
      (run.invalid_control_references?'잘못된 제어 참조 '+run.invalid_control_references+'회 제동 처리 · ':'')+
      '개발 진단 · 틱 예산 종료는 episode 완료가 아님 · 전체 ASMC 기준선 적합성 미검증 · 성능 우위 미판정'};
}
function ppoDiagnosticSummary(run) {
  if(run.scope==='AVOID_SELECTION_EXECUTION_STUDY') {
    const cohort=run.summary?.AVOID_OPPORTUNITY||{},ppo=cohort.PPO||{},forced=cohort.INITIAL_AVOID||{};
    return {title:'AVOID 선택·실행 분리 비교 · '+run.name,
      body:`평가 종료 · ${run.runs||0}회 / 고유 ${run.unique_scenes||0}장면 · PPO 자발적 AVOID ${ppo.autonomous_avoid_decisions||0}회 · 첫 AVOID 지정 후 안전 완료 ${forced.safe_completion||0}/${forced.conditions||0}장면`,
      note:'AVOID 가능은 필요성 판정이 아님 · 지정 실행은 PPO 판단 성공이 아님 · 안전 완료는 기록된 후속 구간 기준 · 독립 test·재학습 개선 미입증'};
  }
  if(run.scope==='PAIRED_TRAFFIC_SCOPE_DEVELOPMENT_COMPARISON') {
    const a=run.aggregate?.single||{},b=run.aggregate?.multiple||{};
    return {title:'차선별 뒤차 교통 비교 · '+run.name,
      body:`검증 종료 · ${run.pairs||0}쌍 / 고유 ${run.unique_scenes||0}장면 · 자차 실행 동일 ${run.identical_cases||0}/${run.pairs||0} · 목표 ${a.outcomes?.ROUTE_GOAL||0}→${b.outcomes?.ROUTE_GOAL||0} · 대상 유실 ${a.outcomes?.TASK_LOST||0}→${b.outcomes?.TASK_LOST||0}`,
      note:'단일 뒤차→차선별 뒤차 · 중단 실행은 완료 사례만 검증·합산 · 학습 0 · 독립 test 아님 · 기본 채택·PPO 우월성 미판정'};
  }
  const rows=(run.rows||[]).map(r=>'episode '+r.episode_index+': '+(r.outcomes||[]).join(' → ')+' ('+(r.ticks||[]).join(' → ')+'틱)');
  const unchanged=run.refinement_attempts===0?' · 보정 호출 0회: 새 보정 효과는 미검증':'';
  return {title:'PPO–SAC 저장 진단 · '+run.name,
    body:'진단 종료 · '+(run.runs||0)+'회 / 고유 '+(run.unique_scenes||0)+'장면'+(rows.length?' · '+rows.join(' · '):' · 종료 '+JSON.stringify(run.outcomes||{})),
    note:'기록된 실패/행동 지정 검사 · 학습 0 · 독립 test 아님 · 후보 기본 채택 아님'+unchanged+(run.comparison_status?' · '+run.comparison_status:'')};
}
function ppoTrainingSummary(run) {
  const states={PREPARED_NOT_RUN:'학습 입력 준비 · 실행 전',RUNNING:run.collect_only_decisions?'수집 속도 측정 중 · 학습 0':'PPO 학습 중',COLLECTION_BUDGET_COMPLETE:'수집 예산 종료 · 학습 0',TRAINING_BUDGET_COMPLETE:'학습 예산 종료 · 성능 미평가',INTERRUPTED:'중단',INTERRUPTED_NO_PROCESS:'프로세스 없음 · 중단',FAILED:'실패'};
  const d=run.denominator||{};
  const coverage=run.action_coverage?' · 선택/가능 결정 '+Object.entries(run.action_coverage).map(([name,c])=>name+' '+c.selected+'/'+c.available).join(', '):' · 행동별 가능 횟수: 과거 로그 미기록';
  const experiment=run.experimental_training?' · 차선별 뒤차 실험 학습 · 가치 예측/옵티마이저 새 초기화 · AVOID 완료 '+(run.completed_commands?.AVOID||0)+'회':'';
  const execution=run.footprint_refinement_trial?' · 차체 경로 보정 비교 '+(run.refinement_attempts||0)+'회 · 검사 지원 '+(run.minimum_sweep_interval_s*1000)+'ms · 기본 채택 아님':'';
  return {title:'SAC 고정 · PPO 학습 · '+run.name,
    body:(states[run.status]||run.status)+' · PPO 업데이트 '+(run.training_updates||0)+'/'+(run.planned_updates||0)+' · 행동 결정 '+(run.decisions||0)+' · '+(run.physical_ticks||0)+'틱'+coverage+execution+experiment,
    note:'학습 '+(d.train_scenes||0)+'장면 / '+(d.train_conditions||0)+'조건 · SAC 업데이트 '+(run.sac_updates||0)+' · 종료 episode '+(run.finished_episodes||0)+' · 독립 평가 '+(d.independent_test_ready?'별도 결과 확인 필요':'준비 미완료')+' · 학습 완료는 주행 성능 입증이 아닙니다.'+(run.error?' · 오류: '+run.error+' · 폐기한 수집 결정 '+(run.discarded_rollout_decisions||0)+'회 · '+(run.latest_checkpoint?'저장 체크포인트 있음':'저장 체크포인트 없음'):'')};
}
async function renderProjectStatus() {
  try {
    const status=await get('/api/project');
    if(status.scope!=='SAC_PROJECT_STATUS')return;
    const summary=projectSummary(status);
    $('project-work').hidden=false;
    $('project-checked').textContent='개발 기록 확인: '+new Date(status.checked_at).toLocaleString('ko-KR',{timeZone:'Asia/Seoul'})+' KST · 자동 실행하지 않습니다.';
    $('project-cards').replaceChildren(...[[summary.title,summary.implementation,summary.verification],['확인 시각의 실행 작업',summary.processes,summary.policy]].map(([title,body,note])=>{
      const card=el('article',null,'card');card.append(el('h3',title),el('p',body),el('p',note,'footnote'));return card;
    }));
    for(const run of status.ppo_sac_runs||[]){
      const view=ppoSacSummary(run),card=el('article',null,'card');
      card.append(el('h3',view.title),el('p',view.body),el('p',view.note,'footnote'));
      const link=el('a','평가 보고서');link.href='/media?path='+encodeURIComponent(run.report_path);
      card.append(link);$('project-cards').append(card);
    }
    for(const run of status.ppo_training_runs||[]){
      const view=ppoTrainingSummary(run),card=el('article',null,'card');
      card.append(el('h3',view.title),el('p',view.body),el('p',view.note,'footnote'));
      const link=el('a','학습/수집 보고서');link.href='/media?path='+encodeURIComponent(run.report_path);
      card.append(link);$('project-cards').append(card);
    }
    for(const run of status.ppo_comparisons||[]){
      const view=ppoComparisonSummary(run),card=el('article',null,'card');
      card.append(el('h3',view.title),el('p',view.body),el('p',view.note,'footnote'));
      const link=el('a','짝비교 보고서');link.href='/media?path='+encodeURIComponent(run.report_path);
      card.append(link);$('project-cards').append(card);
    }
    for(const run of status.asmc_comparisons||[]){
      const view=asmcComparisonSummary(run),card=el('article',null,'card');
      card.append(el('h3',view.title),el('p',view.body),el('p',view.note,'footnote'));
      const link=el('a','ASMC 비교 및 제한 사항');link.href='/media?path='+encodeURIComponent(run.report_path);
      card.append(link);$('project-cards').append(card);
    }
    for(const run of status.asmc_pd_runs||[]){
      const view=asmcPdSummary(run),card=el('article',null,'card');
      card.append(el('h3',view.title),el('p',view.body),el('p',view.note,'footnote'));
      const link=el('a','ASMC 진단 보고서');link.href='/media?path='+encodeURIComponent(run.report_path);
      card.append(link);$('project-cards').append(card);
    }
    for(const run of status.ppo_failure_replays||[]){
      const view=ppoFailureReplaySummary(run),card=el('article',null,'card');
      card.append(el('h3',view.title),el('p',view.body),el('p',view.note,'footnote'));
      const link=el('a','실패 재현 보고서');link.href='/media?path='+encodeURIComponent(run.report_path);
      card.append(link);$('project-cards').append(card);
    }
    for(const run of status.ppo_saved_diagnostics||[]){
      const view=ppoDiagnosticSummary(run),card=el('article',null,'card');
      card.append(el('h3',view.title),el('p',view.body),el('p',view.note,'footnote'));
      const link=el('a','진단 근거');link.href='/media?path='+encodeURIComponent(run.report_path);
      card.append(link);$('project-cards').append(card);
    }
    const catalog=status.experiment_catalog;
    $('project-note').textContent='선택한 실험의 수집·학습·평가는 아래에서 자동 갱신합니다. 기존 KEEP/FOLLOW 결과와 새 5행동 결과를 실험 선택으로 구분합니다. '+(status.note||'')+catalogNote(catalog);
  } catch { $('project-work').hidden=true; /* Live run results remain available. */ }
}
function mergeEvaluationMedia(d,manifest) {
  if(d.kind!=='hybrid_pilot'||manifest.scope!=='HYBRID_EVALUATION_COMPARISON_MEDIA'||manifest.experiment!==d.name||manifest.after_learner_sha256!==d.evaluation_progress?.learner_sha256)return d;
  const prefix=d.name+'/visualization/';
  const safe=p=>typeof p==='string'&&p.startsWith(prefix)&&!p.split('/').includes('..')&&!p.includes('\\');
  const artifacts=(manifest.artifacts||[]).filter(m=>m.comparison_kind==='rule_after'&&safe(m.path)&&m.path.endsWith('.gif')&&safe(m.preview_path)&&safe(m.evidence_path)).map(m=>({...m,name:'Rule-Based / SAC 학습 모델 · '+String(m.provider||'').replace('fixed_','').toUpperCase()+' · '+(m.scene_id||''),panel_labels:['Rule-Based','SAC 학습 모델 · 7후보']}));
  const order=['rule_reference','hybrid'];
  const evaluations=order.map(label=>(manifest.evaluations||[]).find(e=>e.label===label));
  if(!artifacts.length||evaluations.some(e=>!completeEvaluation(d,e)))return d;
  if(!sameCohort(d,evaluations[0],evaluations[1]))return d;
  return {...d,media:[...artifacts,...d.media.filter(m=>mediaPeriod(m)!=='current')],
    evaluations:[...evaluations,...d.evaluations.filter(e=>!order.includes(e.label))],evaluation_order:order};
}
async function loadEvaluationMedia(d) {
  if(d.kind==='five_behavior_joint'){
    const [trace,collection,timing,readiness,comparison,resume]=await Promise.all([fiveUI.loadTraceIndex(d),fiveUI.loadCollection(d),fiveUI.loadTiming(d),fiveUI.loadReadiness(d),fiveUI.loadPolicyComparison(d),fiveUI.loadResumePlan(d)]);
    return {...trace,...collection,...timing,...readiness,...comparison,...resume};
  }
  if(d.kind!=='hybrid_pilot'||!d.media.some(m=>mediaPeriod(m)==='current'))return d;
  try {
    const manifest=await get('/media?path='+encodeURIComponent(d.name+'/visualization/media.json'));
    return mergeEvaluationMedia(d,manifest);
  } catch { return d; }
}
function renderMedia(d) {
  if(d.kind==='five_behavior_joint'){
    $('show-fan').hidden=true;
    document.querySelector('.video-controls').hidden=true;
    fiveUI.renderTrace(d);
    fiveUI.renderPolicyComparison(d);
    return;
  }
  fiveUI.stopTrace();
  $('joint-policy-comparison').hidden=true;
  document.querySelector('.video-controls').hidden=false;
  const hasFan = d.media.some(m => mediaPeriod(m) === 'fan');
  $('show-fan').hidden = !hasFan||d.kind==='hybrid_pilot';
  $('video-period').closest('label').hidden=d.kind==='hybrid_pilot';
  if(d.kind==='hybrid_pilot')$('video-period').value='current';
  if (!videoInitialized) { $('video-period').value=hasFan&&d.kind!=='hybrid_pilot'?'fan':'current'; videoInitialized=true; }
  $('video-period').querySelector('option[value="fan"]').textContent=d.kind==='hybrid_pilot'?'학습 전 7후보 진단':'7개 부채꼴 진단';
  const period = $('video-period').value;
  const history = period === 'history', fan = period === 'fan';
  const available = visibleMedia(d, period,d.kind==='hybrid_pilot'?'rule_after':'all');
  const previous = $('video-choice').value;
  $('video-choice').replaceChildren(...available.map(m => {
    const o = el('option', m.label.replace('candidate','후보 SAC').replace('control','대조군 SAC')+' · '+m.name);o.value=m.path;return o;
  }));
  if (available.some(m => m.path === previous)) $('video-choice').value=previous;
  $('video-choice').disabled = !available.length;
  if (!available.length) {
    $('video-choice').append(el('option', '영상 없음'));
    const worker = d.workers.find(w => w.name === 'visualization');
    $('video-status').textContent = fan ? '이 실행에 연결된 부채꼴 비교 영상이 없습니다.' : history ? '저장된 이전 영상이 없습니다.' : worker ?
      '이번 실험의 영상은 아직 없습니다. 영상 작업: '+(worker.state==='WAITING_FOR_COMPARISON'?'전체 비교 완료 대기':states[worker.state]||worker.state)+'.' :
      d.kind==='hybrid_pilot'?'이번 학습 모델의 주행 영상은 아직 없습니다. 학습·평가 후 생성할 수 있습니다. 학습 전 진단은 결과 시점 메뉴에서 별도로 확인하세요.':
      '이번 실행에는 저장된 영상이 없습니다. 수동 실행 도구는 GIF 생성을 자동 연결하지 않습니다.';
    $('media').replaceChildren(el('div', fan ? '부채꼴 영상 없음' : history ? '이전 영상 없음' : '이번 모델의 주행 영상 대기', 'empty'));
    return;
  }
  const m = available.find(x=>x.path===$('video-choice').value)||available[0];
  $('video-status').textContent = fan ? '이전 개발 단계의 7후보 진단입니다. 보라색=채택, 빨강=거절, 회색 점선=미검사, 주황=실제 제어 경로. '+(m.note||'') : history ? '이전 모델의 영상입니다. 이번 최종 모델의 성능 근거와 구분하세요.' : m.panel_labels ? '왼쪽부터 '+m.panel_labels.join(' / ')+'. SAC는 확정된 7후보 구성입니다. 보라색=채택 경로, 빨강=거절, 주황=실제 제어 경로. '+(m.note||'') : '이번 실험에서 저장된 영상입니다. 전체 평가 결과와 함께 확인하세요.';
  // Preserve playback across polling when the selected file has not changed.
  if ($('media').dataset.path === m.path && $('media').querySelector('img')) return;
  $('media').dataset.path=m.path;
  const f=el('figure',null,'media-card'),img=el('img');img.src='/media?path='+encodeURIComponent(m.path);
  img.alt=m.label+' '+m.name;const cap=el('figcaption',m.label.replace('candidate','후보 SAC').replace('control','대조군 SAC')+' · '+m.name+' ');
  const a=el('a','원본 열기');a.href=img.src;a.target='_blank';a.rel='noopener';cap.append(a);
  if(m.preview_path){const preview=el('a',m.preview_title||'후보 경로 확대 PNG');preview.href='/media?path='+encodeURIComponent(m.preview_path);preview.target='_blank';preview.rel='noopener';cap.append(document.createTextNode(' · '),preview);}
  if(m.analysis_path){const analysis=el('a',m.analysis_title||'거절 이유 분석 PNG');analysis.href='/media?path='+encodeURIComponent(m.analysis_path);analysis.target='_blank';analysis.rel='noopener';cap.append(document.createTextNode(' · '),analysis);}
  if(m.evidence_path){const evidence=el('a','원본 평가 출처');evidence.href='/media?path='+encodeURIComponent(m.evidence_path);evidence.target='_blank';evidence.rel='noopener';cap.append(document.createTextNode(' · '),evidence);}
  f.append(img,cap);$('media').replaceChildren(f);
}
function shell(s){return "'"+s.replaceAll("'","'\\''")+"'";}
function renderCommands(d){const output='outputs/manual_sac_'+new Date().toISOString().slice(0,10).replaceAll('-','')+'_01';const arm=d.arms.length===2?'both':d.arms[0].arm;const base=' --preset '+shell('outputs/'+d.name)+' \\\n  --arm '+arm+' --updates 10000 \\\n  --output '+shell(output);$('plan-command').textContent='python scripts/sac_experiment.py plan'+base;$('run-command').textContent='python scripts/sac_experiment.py run'+base;$('log-command').textContent='tail -f '+shell(output+'/'+d.arms[0].arm+'-train10000.log');$('monitor-command').textContent=d.scope==='MANUAL_REFRESH_CONTINUATION'?'watch -n 5 '+shell('cat '+shell('outputs/'+d.name+'/status.json')):'python scripts/monitor_sac_continuation.py --output '+shell('outputs/'+d.name);}
function renderLogs(d) {
  const open = new Set([...$('logs').querySelectorAll('details[open] summary')].map(n => n.textContent));
  $('logs').replaceChildren(...d.logs.map(log => {
    const details = el('details'); details.open = open.has(log.name);
    details.append(el('summary', log.name), el('pre', log.tail, 'log')); return details;
  }));
}
function renderTerminal(d) {
  if(d.kind==='five_behavior_joint'){fiveUI.renderTerminal(d);return;}
  const hybrid=d.kind==='hybrid_pilot';
  $('evaluate-command-block').hidden=!hybrid;
  $('render-command-block').hidden=!hybrid;
  $('new-run-note').textContent=hybrid?'자기 경험 5,000개 수집 후 새 SAC 1,000회 학습하는 별도 hybrid 실험입니다. 현재 실행 중이면 새 학습을 중복 시작하지 마세요.':'현재 도구는 기존 1,000회 모델 → 총 10,000회 이내의 재실험을 지원합니다. 마지막 10,000회 모델의 무제한 연장이나 새로운 seed 생성 기능은 아닙니다.';
  $('run-step-title').textContent=hybrid?'2. 새 경험 수집과 SAC 학습 실행':'2. 학습 → 저장 검증 → 개발 평가 실행';
  $('run-support-note').textContent=hybrid?'터미널 연결을 끊어도 계속하려면 tmux 세션 안에서 실행하세요. evaluate 명령은 비교 평가 뒤 Rule-Based와 학습된 SAC 7후보의 2열 GIF를 만들고 웹에 등록합니다. render-gifs는 저장된 평가만 영상으로 바꾸며 재주행하지 않습니다.':'터미널 연결을 끊어도 계속하려면 tmux 세션 안에서 실행하세요. 결과와 단계별 로그는 지정한 outputs 폴더에 저장됩니다. 이 실행 도구는 학습·감사·평가까지 수행하며 기존 실험의 Q 진단·GIF 자동 생성은 포함하지 않습니다.';
  if(!hybrid){renderCommands(d);return;}
  const timestamp=new Intl.DateTimeFormat('sv-SE',{timeZone:'Asia/Seoul',year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'}).format(new Date()).replace(/\D/g,'');
  const output='outputs/sac_hybrid_pilot1000_'+timestamp;
  const base='python scripts/training/train_sac_hybrid_pilot.py ';
  $('monitor-command').textContent=d.evaluation_progress?.status?base+'evaluate-status --watch --output '+shell('outputs/'+d.name):'watch -n 5 '+shell(base+'status --output '+shell('outputs/'+d.name));
  $('plan-command').textContent=base+'check --output '+shell(output);
  $('run-command').textContent=base+'run --output '+shell(output);
  $('evaluate-command').textContent=base+'evaluate --output '+shell('outputs/'+d.name);
  $('render-command').textContent=base+'render-gifs --output '+shell('outputs/'+d.name);
  $('log-command').textContent='tail -f '+shell('outputs/'+d.name+'/updates.jsonl');
}
function chooseRun(runs,before,pinned,requested) {
  if(pinned&&runs.includes(before))return before;
  if(runs.includes(requested))return requested;
  return runs[0];
}
function configureView(d){
  const joint=d.kind==='five_behavior_joint';
  $('verdict').querySelector('.eyebrow').textContent=joint?'실행 진행 상태':'주행 성능 판단';
  for(const id of ['joint-live','joint-results','joint-terminal'])$(id).hidden=!joint;
  for(const id of ['legacy-results','legacy-terminal'])$(id).hidden=joint;
}
async function refresh(){if(fetching||!$('run').value)return;fetching=true;try{const id=$('run').value;const values=await Promise.all([get('/api/run?id='+encodeURIComponent(id)),renderProjectStatus()]);let d=await loadEvaluationMedia(values[0]);if(id!==$('run').value)return;current=d;$('error').hidden=true;$('connection').textContent='● 연결됨 · 5초 갱신';$('updated').textContent='확인 '+new Date(d.updated_at).toLocaleTimeString('ko-KR');configureView(d);renderOverview(d);renderResults();renderCharts();renderMedia(d);renderTerminal(d);renderLogs(d);}catch(e){$('error').hidden=false;$('error').textContent=e.message+' 마지막 화면은 이전 데이터입니다. 웹 서버 터미널을 확인하세요.';$('connection').textContent='연결 끊김 · 재시도 중';}finally{fetching=false;}}
async function discover(){try{const d=await get('/api/runs');const before=$('run').value;const requested=new URLSearchParams(window.location.search).get('run');const preferred=chooseRun(d.runs,before,selectionPinned,requested);$('run').replaceChildren(...d.runs.map(n=>{const o=el('option',n);o.value=n;return o;}));if(preferred){$('run').value=preferred;if(before!==preferred)videoInitialized=false;}else{$('error').hidden=false;$('error').textContent='지원하는 실험 기록이 없습니다. 실험 결과 폴더를 확인하세요.';}await refresh();}catch(e){$('error').hidden=false;$('error').textContent=e.message;}}
if (typeof document !== 'undefined') {
$('run').addEventListener('change',()=>{selectionPinned=true;videoInitialized=false;refresh();});$('refresh').addEventListener('click',discover);$('provider').addEventListener('change',renderResults);$('metric').addEventListener('change',renderCharts);window.addEventListener('resize',renderCharts);
for(const button of document.querySelectorAll('[data-copy]'))button.addEventListener('click',async()=>{try{await navigator.clipboard.writeText($(button.dataset.copy).textContent);button.textContent='복사됨';setTimeout(()=>button.textContent='복사',1500);}catch{button.textContent='텍스트를 선택해 복사';}});
discover();setInterval(discover,5000);

$('joint-provider').addEventListener('change',renderResults);
$('joint-evaluation').addEventListener('change',()=>{$('joint-evaluation').dataset.pinned='true';renderResults();});
$('show-history').addEventListener('change', renderResults);
$('video-period').addEventListener('change', () => current && renderMedia(current));
$('video-choice').addEventListener('change', () => current && renderMedia(current));
$('show-fan').addEventListener('click', () => { $('video-period').value='fan'; if(current) renderMedia(current); });
$('learning-details').addEventListener('toggle', () => {if ($('learning-details').open) renderCharts();});
document.querySelector('nav a[href="#learning"]').addEventListener('click', () => {$('learning-details').open = true;});
}
if (typeof module !== 'undefined') module.exports = {completeEvaluation, sameCohort, deriveSummary, visibleEvaluations, mediaPeriod, visibleMedia, chooseRun,mergeEvaluationMedia,projectSummary,catalogNote,ppoSacSummary,ppoTrainingSummary,ppoComparisonSummary,ppoDiagnosticSummary,asmcPdSummary,asmcComparisonSummary,ppoFailureReplaySummary};
