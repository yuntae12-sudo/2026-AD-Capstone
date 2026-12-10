"""Export source-bound scientific figures and a Korean poster evidence sheet."""
import argparse
from collections import defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

from autonav.io import write_json


def paired_figures(source, output):
    """Export all autonomous paired conditions, retaining failures and denominators."""
    source=Path(source);output=Path(output)
    comparison=json.loads(source.read_text())
    if comparison.get('scope')!='PPO_SAC_PAIRED_REPORT_COMPARISON':
        raise ValueError('requires paired comparison report')
    for path,expected in comparison['input_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
            raise ValueError('comparison input changed: '+path)
    rows=[r for r in comparison['pairs'] if r['supplier']=='PPO']
    if not rows:raise ValueError('no autonomous PPO pairs')
    output.mkdir(parents=True,exist_ok=False)
    records=[]
    for row in rows:
        for side in ('left','right'):
            r=row[side]
            records.append(dict(scene_id=r['scene_id'],start_frame=row['start_frame'],model=side,
                outcome=r['outcome'],ticks=r['ticks'],goal=r['goal'],collision=r['collision'],
                avoid_selections=r['actual_ppo_decisions'].get('AVOID',0),
                avoid_completions=r['completed_commands'].get('AVOID',0),emergency_ticks=r['emergency_ticks']))
    with (output/'paired_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    labels=['Before update','After update'] if comparison['axis']=='ppo' else ['Before configuration','After configuration']
    bottom=np.zeros(2)
    outcomes=sorted({r['outcome'] for r in records})
    palette={'ROUTE_GOAL':'#178481','COLLISION':'#c95050','RECORD_END':'#b3bac2','TASK_LOST':'#d6a34d'}
    for outcome in outcomes:
        values=[sum(r['model']==side and r['outcome']==outcome for r in records) for side in ('left','right')]
        axes[0].bar(labels,values,bottom=bottom,label=outcome,color=palette.get(outcome,'#765ba7'))
        for i,v in enumerate(values):
            if v:axes[0].text(i,bottom[i]+v/2,str(v),ha='center',va='center')
        bottom+=values
    axes[0].set(title=f'All {len(rows)} paired development conditions',ylabel='Conditions')
    axes[0].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2)
    x=np.arange(2)
    for offset,key,label,color in [(-.18,'avoid_selections','Autonomous AVOID selections','#5075a3'),(.18,'avoid_completions','AVOID completions','#178481')]:
        values=[sum(r[key] for r in records if r['model']==side) for side in ('left','right')]
        bars=axes[1].bar(x+offset,values,width=.36,label=label,color=color)
        axes[1].bar_label(bars,padding=3)
    axes[1].set(xticks=x,xticklabels=labels,ylabel='Events',title='Selection and completion are separate')
    axes[1].set_ylim(0,max(1,axes[1].get_ylim()[1])*1.2)
    axes[1].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.12))
    fig.suptitle('Frozen SAC / PPO update comparison' if comparison['axis']=='ppo' else 'Frozen-policy execution comparison')
    fig.text(.5,.01,'Development only; record end is not goal success. No independent-test or superiority claim.\n'+('Recorded comparison conditions match.' if comparison['comparable'] else 'DESCRIPTIVE ONLY: '+', '.join(comparison['reasons'])),ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.14,1,.94))
    for extension in ('png','pdf','svg'):fig.savefig(output/('paired_outcomes.'+extension),dpi=220,bbox_inches='tight')
    plt.close(fig)
    write_json(output/'evidence.json',dict(status='SOURCE_VERIFIED_PAIRED_FIGURES',
        comparison=str(source.resolve()),comparison_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        conditions=len(rows),unique_scenes=len({r['raw_sha256'] for r in rows}),
        independent_test=False,performance_qualified=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sources=p.add_mutually_exclusive_group(required=True)
    sources.add_argument('--audit',type=Path)
    sources.add_argument('--paired',type=Path,help='autonomous before/after paired report')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('fresh output directory required')
    if args.paired:
        paired_figures(args.paired,args.output)
        return
    hashes={}
    def read(path,lines=False):
        path=Path(path).resolve();raw=path.read_bytes();hashes[str(path)]=hashlib.sha256(raw).hexdigest()
        return [json.loads(x) for x in raw.splitlines() if x.strip()] if lines else json.loads(raw)
    audit=read(args.audit)
    assert audit['status']=='VERIFIED_LOG_AUDIT'
    pipeline=read('outputs/ppo_selection_followup/learning-pipeline.json')
    assert pipeline['status']=='COMPLETE_NOT_PERFORMANCE_QUALIFIED'
    choice=read('outputs/ppo_selection_followup/retraining-choice-audit.json')
    traces=read('outputs/ppo_unseen_failure_diagnostic/ticks.jsonl',True)
    diagnostic=read('outputs/ppo_unseen_failure_diagnostic/report.json')
    road=read('outputs/asmc_unseen_lateral_verified_run/condition-001/road/drivable.json')
    assert 'fee3128d7a67af59' in road['map_id']
    args.output.mkdir(parents=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
        'svg.fonttype':'none','pdf.fonttype':42,'font.family':'DejaVu Sans','savefig.facecolor':'white'})
    colors=dict(initial='#7c8898',reference='#42556c',retrained='#127c80',asmc='#be762f')
    figures=[]
    pdf=PdfPages(args.output/'poster_figures.pdf')
    def save(fig,name,title,caption):
        fig.savefig(args.output/(name+'.svg'),bbox_inches='tight')
        fig.savefig(args.output/(name+'.png'),dpi=300,bbox_inches='tight')
        fig.savefig(args.output/(name+'.pdf'),bbox_inches='tight')
        pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        figures.append(dict(name=name,title=title,caption=caption))

    fig,ax=plt.subplots(figsize=(11,4.5));ax.axis('off');ax.set_xlim(-.4,12);ax.set_ylim(-.5,4.8)
    def block(x,y,w,text,color='#e9f2f2'):
        ax.add_patch(FancyBboxPatch((x,y),w,.9,boxstyle='round,pad=.08',fc=color,ec='#54656e'))
        ax.text(x+w/2,y+.45,text,ha='center',va='center',fontsize=10)
    def arrow(x,y,x2,y2):ax.annotate('',xy=(x2,y2),xytext=(x,y),arrowprops=dict(arrowstyle='->',color='#54656e'))
    for x,w,text in [(0,2,'WOMD observations\n+ valid-action mask'),(2.5,2,'PPO\n5 behavior choices'),(5,2,'Frozen SAC\nwaypoint proposals'),(7.5,1.7,'Safety checks\n+ fallback'),(9.8,1.8,'Common PD\n+ vehicle physics')]:
        block(x,3,w,text)
    for x,x2 in [(2,2.5),(4.5,5),(7,7.5),(9.2,9.8)]:arrow(x,3.45,x2,3.45)
    for x,w,text in [(0,2,'Same WOMD scene\n+ measured map'),(2.5,4.5,'WOMD-adapted ASMC\nnative decision + native planning'),(9.8,1.8,'Common PD\n+ vehicle physics')]:
        block(x,1,w,text,'#f8f0e6')
    arrow(2,1.45,2.5,1.45);arrow(7,1.45,9.8,1.45)
    ax.text(6,4.45,'System-level comparison under shared physical conditions',ha='center',weight='bold',fontsize=15)
    ax.text(6,.05,'Same scene/start, measured road, vehicle model, PD and physical termination rules.\nPlanning algorithms differ; native ASMC maneuver coverage remains unqualified.',ha='center',fontsize=10)
    save(fig,'01_system','시스템 구성과 비교 범위',
        'PPO는 행동, SAC는 경로 후보, PD는 추종 제어를 담당한다. 비교군은 WOMD 입력에 맞춘 ASMC 판단·원본 경로 계획과 공통 PD다. 경로 계획기도 다르므로 PPO 판단만의 효과를 분리한 실험으로 표현하지 않는다.')

    models=['reference','retrained','asmc'];labels=['Existing PPO\n4 prior updates','Retrained PPO\n1 update from original','WOMD ASMC + PD']
    outcome_keys=['ROUTE_GOAL','COLLISION','RECORD_END','MAP_COVERAGE_EXIT']
    outcome_labels=['Goal reached','Collision','Record ended','Map coverage exit']
    palette=['#178481','#c95050','#b3bac2','#d6a34d']
    fig,ax=plt.subplots(figsize=(10,4.9));bottom=np.zeros(3)
    csvrows=[]
    for outcome,label,color in zip(outcome_keys,outcome_labels,palette):
        values=np.array([pipeline['outcomes'][m].get(outcome,0) for m in models]);ax.bar(range(3),values,bottom=bottom,color=color,label=label,width=.55)
        for i,v in enumerate(values):
            if v:ax.text(i,bottom[i]+v/2,str(v),ha='center',va='center',weight='bold',color='white' if outcome in outcome_keys[:2] else '#243746')
        bottom+=values
    assert list(bottom)==[10,10,10]
    for model in models:csvrows.append(dict(model=model,**{k:pipeline['outcomes'][model].get(k,0) for k in outcome_keys}))
    with (args.output/'comparison_counts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['model']+outcome_keys);writer.writeheader();writer.writerows(csvrows)
    ax.set(xticks=range(3),xticklabels=labels,ylim=(0,10.6),ylabel='Scenes (n = 10 per system)',title='Fixed development comparison: no observed improvement after retraining')
    ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.22),frameon=False)
    fig.text(.5,-.07,'8 general + 2 AVOID-eligible scenes; one seed. Record end is not goal success. Not an independent test.',ha='center',fontsize=9)
    save(fig,'02_outcomes','동일 10장면의 결과 비교',
        '사전 고정한 일반 8장면·초기 AVOID 가능 2장면, seed 0. 기존 PPO와 재학습 PPO는 목표 3·충돌 3·기록 종료 4로 같다. ASMC는 목표 2·충돌 4·기록 종료 3·지도 범위 종료 1이다. 서로 다른 학습 이력/예산이며, 표본 10개의 개발 결과로 통계적·전체 성능 우월성을 주장하지 않는다.')

    stats=audit['updates'][0]['actions'];names=list(stats)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1,1.45]})
    rates=[100*stats[n]['selected']/stats[n]['available'] if stats[n]['available'] else 0 for n in names]
    ax.barh(names,rates,color=['#42556c','#42556c','#127c80','#127c80','#42556c']);ax.invert_yaxis();ax.set(xlim=(0,115),xlabel='Selected / available decisions (%)',title='Rare lateral-action training samples')
    for i,n in enumerate(names):ax.text(rates[i]+1,i,f"{stats[n]['selected']}/{stats[n]['available']}",va='center',fontsize=9)
    lateral=audit['lateral_decisions'];x=np.arange(len(lateral));vals=[d['raw_advantage'] for d in lateral]
    bx.bar(x,vals,color=['#127c80' if d['action']==3 else '#be762f' for d in lateral])
    mean=audit['updates'][0]['mean_advantage'];bx.axhline(mean,color='#c95050',ls='--',label=f'Batch mean = {mean:.3f}');bx.axhline(0,color='#54656e',lw=.7)
    bx.set(xticks=x,xticklabels=[('M' if d['action']==2 else 'A')+str(d['episode_index']) for d in lateral],ylabel='Unnormalized GAE advantage',title='All 11 lateral samples lie below the batch mean')
    bx.tick_params(axis='x',labelrotation=65);bx.legend(frameon=False,fontsize=9)
    fig.text(.5,-.02,'M: MERGE, A: AVOID; suffix = training episode index. Repeated scenes are not independent samples.',ha='center',fontsize=9)
    fig.tight_layout()
    save(fig,'03_training_signal','학습 표본과 정규화 신호',
        'AVOID는 가능 321회 중 9회, MERGE는 가능 4회 중 2회 선택됐다. 11개 모두 배치 평균보다 낮아 정규화 advantage가 음수다. AVOID 6개와 MERGE 2개는 원래 advantage가 양수였지만 중심화 후 음수로 바뀌었다. 이는 현재 PPO 계산을 재구성한 관찰이며, 정규화 자체의 오류나 그 행동의 객관적 열세를 입증하지 않는다. 가능 횟수는 행동별로 중복되며 정책이 방문한 상태에 의존한다.')

    fig,axes=plt.subplots(1,3,figsize=(12,4.5),sharey=True)
    groups=[('train',2,'MERGE: training starts'),('train',3,'AVOID: training starts'),('validation',3,'AVOID: validation starts')]
    probe=audit['initial_observation_probes'];probability_rows=[]
    for ax,(split,action,title) in zip(axes,groups):
        eligible=[r for r in probe if r['split']==split and r['mask'][action]]
        for i,model in enumerate(['initial','reference','retrained']):
            values=[100*r['models'][model]['probabilities'][action] for r in eligible]
            ax.bar(i,np.mean(values),color=colors[model]);ax.scatter(np.full(len(values),i),values,s=15,color='#243746',zorder=3)
            for row,value in zip(eligible,values):probability_rows.append(dict(split=split,scene_id=row['scene_id'],start_frame=row['start_frame'],action=['KEEP','FOLLOW','MERGE','AVOID','STOP'][action],model=model,probability_percent=value))
        unit='condition' if len(eligible)==1 else 'conditions'
        ax.set(xticks=[0,1,2],xticklabels=['Original','Prior 4','New 1'],title=f'{title}\n{len(eligible)} eligible initial {unit}')
    axes[0].set_ylabel('Masked action probability (%)');fig.suptitle('Same reset observations: original model vs two training branches',fontsize=14);fig.tight_layout()
    save(fig,'04_probabilities','동일 초기 관측에서의 행동 확률',
        '훈련 28조건과 고정 개발 평가 10조건을 같은 시작 관측으로 재구성해 원본·기존 4회 업데이트·새 1회 업데이트 모델을 비교했다. 점은 각 초기 조건, 막대는 가능한 조건의 평균이다. 실제 물리 주행은 0틱이며, 확률 증가를 주행 성공이나 기존 체크포인트의 연속 추가 학습 효과로 해석하지 않는다.')
    with (args.output/'initial_probabilities.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(probability_rows[0]));w.writeheader();w.writerows(probability_rows)

    grouped=defaultdict(list)
    for t in traces:grouped[t['case_id']].append(t)
    keys=['lateral-collision-ppo','lateral-collision-avoid']
    initial=grouped[keys[0]][0]['ego_before'];origin=np.array(initial['position']);yaw=initial['yaw']
    rotation=np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
    def local(x):return (np.asarray(x)-origin)@rotation.T
    paths=[local([grouped[k][0]['ego_before']['position']]+[t['ego_after']['position'] for t in grouped[k]]) for k in keys]
    points=np.concatenate(paths);lo=points.min(0)-[5,6];hi=points.max(0)+[6,6]
    polygons=[]
    for area in road['drivable_areas']:
        if area.get('holes'):raise ValueError('hole-aware rendering required')
        poly=local(area['polygon'])
        if np.all(poly.max(0)>=lo) and np.all(poly.min(0)<=hi):polygons.append(poly)
    fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,sharey=True)
    for ax,k,path,color,title in zip(axes,keys,paths,['#c95050','#127c80'],['Greedy PPO diagnostic: COLLISION at 9.4 s','Forced initial AVOID diagnostic: ROUTE_GOAL at 4.8 s']):
        ax.add_collection(PolyCollection(polygons,facecolor='#e8edef',edgecolor='#cbd4d8',linewidth=.35))
        ax.plot(path[:,0],path[:,1],color=color,lw=2.4,label='Ego trajectory');ax.scatter(*path[0],marker='o',color='#243746',s=25)
        ax.scatter(*path[-1],marker='X',color=color,s=60,zorder=5)
        ego=grouped[k][-1]['ego_after'];a=ego['yaw'];forward=np.array([np.cos(a),np.sin(a)])*ego['length']/2;side=np.array([-np.sin(a),np.cos(a)])*ego['width']/2;center=np.array(ego['position'])
        ax.add_patch(Polygon(local([center+forward+side,center+forward-side,center-forward-side,center-forward+side]),fc='none',ec=color,lw=1.2))
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),ylabel='Lateral (m)',title=title,aspect='equal');ax.grid(alpha=.15)
    axes[-1].set_xlabel('Longitudinal coordinate in initial ego frame (m)')
    fig.tight_layout()
    save(fig,'05_failure_case','동일 시작 상태의 행동 지정 진단',
        'fee3128d7a67af59 / 시작 frame 2. 회색은 같은 WOMD의 측정 도로, 선은 실제 기록된 ego 궤적이다. 자발 PPO 진단은 94틱 충돌, 첫 행동만 AVOID로 지정한 진단은 48틱 목표 도달이었다. 다른 종료 시점이며, 이 사례는 선택 문제의 근거다. 강제 행동 결과를 재학습 PPO의 자발 성능으로 합산하지 않는다. 성공 사례 대표성이나 충돌 상대 차량의 궤적은 이 그림이 주장하지 않는다.')
    pdf.close()

    sections=''.join(f'<section><h2>{i+1}. {html.escape(f["title"])}</h2><img src="{f["name"]}.svg" alt="{html.escape(f["title"])}"><p>{html.escape(f["caption"])}</p><p class="links"><a href="{f["name"]}.svg">SVG</a> · <a href="{f["name"]}.pdf">PDF</a> · <a href="{f["name"]}.png">PNG 300 dpi</a></p></section>' for i,f in enumerate(figures))
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PPO–SAC 포스터 근거 자료</title><style>body{font:16px/1.7 system-ui,sans-serif;color:#243746;background:#f4f7f8;max-width:1120px;margin:auto;padding:36px}header,section{background:white;padding:28px;margin-bottom:22px;border-radius:12px}h1{font-size:30px;line-height:1.3}h2{font-size:23px}img{width:100%;height:auto}a{color:#087777}.status{font-weight:bold;color:#a34432}small{color:#576976}@media print{body{padding:0;background:white}section{break-inside:avoid}.links{display:none}}</style><header><small>2026-12-08 · 개발 validation · 포스터 편집용 근거 자료 · 규격/저자 미정</small><h1>WOMD 환경에서 PPO–SAC 계층형 주행 정책과 ASMC–PD의 개발 비교</h1><p class="status">재학습 실행은 완료됐지만, 고정 10장면에서 주행 성능 개선은 확인되지 않았다.</p><p>연구 질문: 고정 SAC 경로 생성기 위의 PPO 행동 선택이 공통 PD 제어 조건에서 어떤 주행 결과를 보이는가?</p><p>방법: 원본 PPO를 시작점으로 2,048결정·1회 업데이트, SAC 고정. 별도 기존 4회 학습 모델 및 WOMD 적응 ASMC와 고정 10장면을 비교했다. 모델/원시 장면/설정·소스 해시와 종료 조건을 검사했다.</p><p>핵심 결과: 두 PPO는 목표 3/10·충돌 3/10으로 동일. 264개 결정의 점수는 변했지만 최종 행동은 모두 같다. AVOID는 학습 중 321번 가능했지만 9번만 선택됐으며 9개 모두 정규화 학습 신호가 음수였다.</p><p>해석과 한계: 사용 가능한 행동, 정책의 자발 선택, 실제 주행 성공은 서로 다르다. 희소한 측방 행동 경험과 강한 FOLLOW 선호가 남아 있다. 한 seed·소규모 개발 표본이며 독립 test가 아니다. ASMC의 MERGE 실제 실행과 AVOID 범위가 미검증이므로 전체 5행동 우월성을 주장할 수 없다. 기록 종료는 목표 성공이 아니다.</p><p><a href="poster_figures.pdf">전체 그림 PDF</a> · <a href="comparison_counts.csv">비교표 CSV</a> · <a href="initial_probabilities.csv">확률 CSV</a> · <a href="evidence.json">근거·재현 정보</a></p></header>'''+sections+'</html>'
    conclusion='''<section><h2>선택 문제 진단 결론</h2><p>출발 원본 대비 초기 훈련 관측에서 MERGE 평균 확률은 2.985%→1.006%(가능 1조건), AVOID는 3.943%→2.892%(가능 7조건)로 감소했다. 초기 개발 평가 관측의 AVOID도 4.873%→3.804%(가능 2조건)로 감소했다. 기존 4회 업데이트 모델보다 확률이 높다는 사실을 이번 학습의 개선 증거로 해석하면 안 된다.</p><p>학습에서 AVOID 선택의 기대 합계는 9.71회, 실제는 9회다. MERGE 가능 상태는 1개 훈련 장면에만 있었다. 현재 근거는 희소한 경험, 출발 정책의 강한 FOLLOW 선호, 측방 행동에 불리한 최종 학습 신호가 함께 남았음을 가리킨다.</p><p>정규화는 기존 PPO 규약이며, 양수 신호가 음수로 바뀐 것만으로 계산 오류라고 판단하지 않는다. 원본/현재 reward 구현 모두 100으로 나누는 스케일을 사용한다. 가치 추정의 환경 적합성, 장기 결과의 귀속, 경험 분포가 선택 개선에 미치는 영향은 추가로 분리 검증해야 한다. 새 보상·가중치·탐색 규칙이나 안전 기준은 적용하지 않았다.</p></section>'''
    page=page.replace('</header>','</header>'+conclusion)
    (args.output/'index.html').write_text(page)
    (args.output/'generator-source.py').write_bytes(Path(__file__).read_bytes())
    hashes[str(Path(__file__).resolve())]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    write_json(args.output/'evidence.json',dict(status='SOURCE_VERIFIED_FIGURES',figures=figures,
        input_and_generator_sha256=hashes,independent_test=False,performance_qualified=False,
        note='Poster evidence assets, not a final school-sized poster. English figure labels have Korean captions.'))
    with zipfile.ZipFile(args.output/'poster_assets.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(args.output.iterdir()):
            if path.suffix!='.zip':z.write(path,path.name)
    print('FIGURES_READY',args.output/'index.html')


if __name__=='__main__':main()
