"""Render an explicitly hypothetical poster figure; never loads a trained policy."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np


def main():
    out = Path('outputs/poster_hypothetical_success')
    out.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, 12, 601)
    smooth = lambda z: (lambda u: 6*u**5-15*u**4+10*u**3)(np.clip(z, 0, 1))
    vr = 8 - 2*smooth(t/3) + 3*smooth((t-5)/5)
    v = vr + .12*np.sin(1.6*t)*np.exp(-t/7)
    x = np.r_[0, np.cumsum((v[1:]+v[:-1])*.01)]
    yr = 3.6*smooth((t-3)/4)
    error = .09*np.exp(-((t-4.8)/1.25)**2) - .035*np.exp(-((t-7.4)/.9)**2)
    y = yr + error
    action = np.where(t<3, 'FOLLOW', np.where(t<7, 'AVOID', 'KEEP'))
    navy, purple, teal, orange = '#172554', '#7651B5', '#008F88', '#C87928'
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':12,
                         'axes.labelcolor':navy, 'text.color':navy,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.edgecolor':'#CAD0DC', 'xtick.color':'#536077',
                         'ytick.color':'#536077', 'svg.fonttype':'none', 'pdf.fonttype':42})
    fig = plt.figure(figsize=(16, 10), facecolor='white')
    fig.text(.065,.95,'PPO–SAC–PD | A successful avoidance maneuver', fontsize=23, weight='bold')
    fig.text(.065,.914,'HYPOTHETICAL EXAMPLE  •  Synthetic curves for poster layout; not measured results.',
             fontsize=13, color='#A15D1B')
    stages = [('PPO', 'Behavior selection',purple), ('SAC + reference','Trajectory planning',navy),
              ('Safety check','Path validation','#6C7688'), ('PD','Trajectory tracking',teal)]
    for i,(title,sub,color) in enumerate(stages):
        left=.065+i*.227
        fig.add_artist(FancyBboxPatch((left,.83),.204,.06, boxstyle='round,pad=0.007',
                       transform=fig.transFigure, facecolor='#F4F2FA', edgecolor='none'))
        fig.text(left+.012,.865,title,color=color,weight='bold',fontsize=13)
        fig.text(left+.012,.842,sub,fontsize=10.5,color='#536077')
        if i<3:fig.text(left+.209,.85,'→',fontsize=20,color='#9BA3B2')
    ax = fig.add_axes([.075,.555,.865,.205])
    ax.set_title('(a) Planned path and vehicle motion',loc='left',fontweight='bold',pad=17)
    ax.set_facecolor('#F4F6FA')
    for b in [-1.8,1.8,5.4]: ax.axhline(b,color='#A9B2C4',ls='--' if b==1.8 else '-',lw=1.2)
    ax.plot(x,yr,ls=(0,(5,3)),color=purple,lw=3,label='Illustrative planned path')
    ax.plot(x,y,color=teal,lw=2,label='Illustrative vehicle path')
    for sec in [0,3,5,7,11.5]:
        k=np.argmin(abs(t-sec))
        ax.add_patch(FancyBboxPatch((x[k]-2.2,y[k]-.8),4.4,1.6,
                     boxstyle='round,pad=0.02,rounding_size=.3',fc=teal,ec='white',lw=1.5,zorder=4))
        ax.text(x[k],y[k]+1.15,f'{sec:g} s',ha='center',fontsize=10,color=teal)
    ax.add_patch(Rectangle((62.8,-.9),4.4,1.8,fc=orange,ec='white',lw=1.5,zorder=4))
    ax.text(65,-1.48,'Obstacle',ha='center',va='top',color=orange,fontsize=10)
    ax.set(xlim=(-5,95),ylim=(-2.9,6.5),ylabel='Lateral position (m)',xlabel='Longitudinal position (m)')
    ax.set_yticks([0,3.6]); ax.set_xticks(np.arange(0,100,20))
    ax.legend(loc='upper left',bbox_to_anchor=(.37,1.28),ncol=2,frameon=False,fontsize=10)
    ax.text(.995,.02,'Schematic road; lateral scale enlarged',transform=ax.transAxes,ha='right',fontsize=9,color='#6C7688')
    ab = fig.add_axes([.075,.422,.865,.052])
    ab.set_title('(b) Hypothetical PPO action sequence',loc='left',fontweight='bold',pad=12)
    for lo,hi,label,c in [(0,3,'FOLLOW',purple),(3,7,'AVOID',navy),(7,12,'KEEP',teal)]:
        ab.barh(0,hi-lo,left=lo,height=.9,color=c,edgecolor='white',linewidth=2)
        ab.text((lo+hi)/2,0,label,ha='center',va='center',color='white',weight='bold')
    ab.set(xlim=(0,12),ylim=(-.5,.5),yticks=[],xticks=[0,3,7,12],xlabel='Time (s)')
    for sp in ab.spines.values():sp.set_visible(False)
    ac = fig.add_axes([.075,.115,.39,.205]); ad = fig.add_axes([.55,.115,.39,.205])
    for a in [ac,ad]:
        a.axvspan(3,7,color=purple,alpha=.06,zorder=0)
        a.grid(axis='y',color='#E8EBF1');a.set(xlim=(0,12),xlabel='Time (s)',xticks=[0,3,6,9,12])
    ac.set_title('(c) Smooth speed response',loc='left',fontweight='bold',pad=13)
    ac.plot(t,vr,color=purple,ls='--',lw=2.4,label='Illustrative reference')
    ac.plot(t,v,color=teal,lw=2,label='Illustrative vehicle')
    ac.set(ylabel='Speed (m/s)',ylim=(5.4,9.9))
    ac.legend(frameon=False,fontsize=9,loc='upper left')
    ad.set_title('(d) Small tracking deviation',loc='left',fontweight='bold',pad=13)
    ad.axhline(0,color='#A9B2C4',lw=1)
    ad.plot(t,error*100,color=teal,lw=2.5)
    ad.fill_between(t,0,error*100,color=teal,alpha=.12)
    ad.set(ylabel='Lateral deviation (cm)',ylim=(-6,13))
    ad.text(.98,.92,'Synthetic deviation, not PD validation',transform=ad.transAxes,
            ha='right',fontsize=9,color='#6C7688')
    fig.text(.075,.034,'Reading: choose AVOID → shift into the adjacent lane → continue with KEEP and low tracking deviation.',fontsize=11)
    fig.text(.075,.012,'Concept only. No simulator, PPO inference, SAC inference, safety validation, or PD controller was run.',fontsize=10,color='#A15D1B')
    for ext in ['png','pdf','svg']:
        fig.savefig(out/f'ppo_sac_pd_hypothetical_success.{ext}',dpi=300,facecolor='white')
    fig.savefig(out/'preview.png',dpi=110)
    with (out/'synthetic_curves.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['synthetic_only','time_s','x_m','planned_y_m','vehicle_y_m','reference_speed_m_s','vehicle_speed_m_s','lateral_deviation_m','hypothetical_action'])
        w.writerows(zip(['TRUE']*len(t),t,x,yr,y,vr,v,error,action))
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer();bounds=fig.bbox
    outside=[]
    for a in fig.findobj(matplotlib.text.Text):
        if a.get_visible() and a.get_text():
            b=a.get_window_extent(renderer)
            if b.x0 < -1 or b.y0 < -1 or b.x1 > bounds.x1+1 or b.y1 > bounds.y1+1:
                outside.append(a.get_text())
    report={'status':'ILLUSTRATIVE_NOT_EMPIRICAL','samples':len(t),'simulation_runs':0,
            'policy_inferences':0,'text_outside_canvas':outside,'png_pixels':[4800,3000],
            'source':'Analytical smoothstep curves; no experiment logs or checkpoints used.'}
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    assert not outside, outside
    print(json.dumps(report))


def render_suite():
    """Five analytical maneuver sketches and a separately invented metric table."""
    out = Path('outputs/poster_hypothetical_five_behaviors')
    out.mkdir(parents=True, exist_ok=True)
    navy, purple, teal, orange = '#172554', '#7651B5', '#008F88', '#C87928'
    gray = '#69768D'
    names = ['KEEP', 'FOLLOW', 'MERGE', 'AVOID', 'STOP']
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'text.color':navy, 'axes.labelcolor':navy,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.edgecolor':'#C8CFDB', 'xtick.color':gray,
                         'ytick.color':gray, 'svg.fonttype':'none', 'pdf.fonttype':42})
    t = np.linspace(0,12,601)
    def s(z):
        u = np.clip(z,0,1)
        return 6*u**5-15*u**4+10*u**3
    def integrate(v):
        return np.r_[0,np.cumsum((v[1:]+v[:-1])*.01)]
    # These are drawing inputs, not outputs from a vehicle or policy model.
    keep = .055*np.sin(1.15*t)*np.exp(-t/4)
    keep_rb = .18*np.sin(1.15*t)*np.exp(-t/8)
    gap = 14 + 1.8*np.exp(-t/3)*np.sin(.95*t)
    gap_rb = 14 + 3.5*np.exp(-t/6)*np.sin(.95*t)
    merge = -3.6 + 3.6*s((t-2)/5)
    merge_rb = -3.6 + 3.6*s((t-4)/4)
    avoid = 3.6*s((t-2)/4)
    avoid_rb = 3.6*s((t-4.5)/4)
    stop_v = 8*(1-s((t-2)/6))
    stop_rb = 8*(1-s((t-3)/4))
    xs = [6*t,6*t,6*t,6*t,integrate(stop_v)]
    ys = [keep,np.zeros_like(t),merge,avoid,np.zeros_like(t)]
    # Equal-size, axis-aligned 4.4 x 1.8 m rectangles; schematic separation only.
    dx = np.maximum(np.abs(xs[3]-45)-4.4,0)
    clearance = np.hypot(dx,np.maximum(np.abs(avoid)-1.8,0))
    clearance_rb = np.hypot(dx,np.maximum(np.abs(avoid_rb)-1.8,0))
    values = [keep*100,gap,merge,clearance,stop_v]
    rb_values = [keep_rb*100,gap_rb,merge_rb,clearance_rb,stop_rb]
    response_titles = ['Lane-centering error','Stable following gap','Smooth lane joining',
                       'Obstacle separation','Controlled deceleration']
    ylabels = ['Lateral error (cm)','Bumper gap (m)','Lateral position (m)',
               'Box separation (m)','Speed (m/s)']
    limits = [(-20,20),(9,19),(-4.2,.6),(0,15),(-.4,9.5)]
    captions = ['Stay near lane center','Match the lead vehicle','Join the through lane',
                'Clear the obstacle','Stop before the line']
    verification = {}

    def export(fig,stem):
        fig.canvas.draw()
        rr=fig.canvas.get_renderer(); bb=fig.bbox
        outside=[]
        for tx in fig.findobj(matplotlib.text.Text):
            if tx.get_visible() and tx.get_text():
                b=tx.get_window_extent(rr)
                # Matplotlib also holds ticks outside the axis limits; exclude those.
                if tx.axes is not None and not tx.axes.get_visible(): continue
                if b.x0 < -1 or b.y0 < -1 or b.x1 > bb.x1+1 or b.y1 > bb.y1+1:
                    outside.append(tx.get_text())
        assert not outside, outside
        for ext in ['png','pdf','svg']:
            fig.savefig(out/f'{stem}.{ext}',dpi=300,facecolor='white')
        fig.savefig(out/f'{stem}_preview.png',dpi=100,facecolor='white')
        verification[stem]={'text_outside_canvas':outside,
                            'pixels':list((fig.get_size_inches()*300).astype(int).tolist())}
        plt.close(fig)

    fig=plt.figure(figsize=(20,9.5),facecolor='white')
    fig.text(.05,.946,'Five behaviors | What successful operation could look like',fontsize=25,weight='bold')
    fig.text(.05,.905,'HYPOTHETICAL EXAMPLES  •  All trajectories and responses are synthetic; no controllers were executed.',
             fontsize=13,color='#A15D1B')
    fig.text(.05,.863,'TOP  Proposed-system paths; snapshots at 0, 5, 11 s',fontsize=12,weight='bold')
    fig.text(.515,.863,'BOTTOM  Illustrative response comparison',fontsize=12,weight='bold')
    from matplotlib.lines import Line2D
    legend=[Line2D([0],[0],color=teal,lw=2.6,label='PPO–SAC–PD (synthetic)'),
            Line2D([0],[0],color=gray,lw=2.2,ls='--',label='Rule-based + PD (synthetic)')]
    fig.legend(handles=legend,loc='upper right',bbox_to_anchor=(.96,.854),ncol=2,frameon=False,fontsize=11)
    top_axes=[]; bottom_axes=[]
    for i,name in enumerate(names):
        left=.05+i*.19
        a=fig.add_axes([left,.493,.155,.285]); top_axes.append(a)
        b=fig.add_axes([left,.135,.155,.23]); bottom_axes.append(b)
        a.set_title(f'({chr(97+i)}) {name}',loc='left',fontsize=16,fontweight='bold',pad=14)
        a.set_facecolor('#F4F6FA')
        a.set(xlim=(-4,79),ylim=(-5.6,6),xlabel='Longitudinal position (m)')
        if i==0:a.set_ylabel('Lateral position (m)')
        a.set_xticks([0,30,60]); a.set_yticks([-3.6,0,3.6])
        if name=='MERGE':
            roadx=np.linspace(-4,79,250)
            center=-3.6+3.6*s((roadx-12)/30)
            a.plot(roadx,center-1.8,color='#ACB5C5',lw=1.1)
            a.axhline(1.8,color='#ACB5C5',lw=1.1)
            a.plot([0,20],[-1.8,-1.8],color='#ACB5C5',ls='--',lw=1)
        else:
            for yy in [-1.8,1.8,5.4]:
                a.axhline(yy,color='#ACB5C5',lw=1,ls='--' if yy==1.8 else '-')
        a.plot(xs[i],ys[i],color=teal,lw=2.5,zorder=3)
        for sec in [0,5,11]:
            k=np.argmin(abs(t-sec))
            a.add_patch(FancyBboxPatch((xs[i][k]-2.2,ys[i][k]-.9),4.4,1.8,
                 boxstyle='round,pad=0.02,rounding_size=.3',fc=teal,ec='white',lw=.8,zorder=4))
        if name=='FOLLOW':
            for k in [0,550]:
                lead_x=xs[i][k]+gap[k]+4.4
                if lead_x<77:
                    a.add_patch(Rectangle((lead_x-2.2,-.9),4.4,1.8,fc=purple,ec='white',zorder=4))
            a.text(19,2.7,'Lead vehicle',color=purple,fontsize=10)
        if name=='AVOID':
            a.add_patch(Rectangle((42.8,-.9),4.4,1.8,fc=orange,ec='white',zorder=4))
            a.text(45,-3.2,'Obstacle',ha='center',color=orange,fontsize=10)
        if name=='STOP':
            a.plot([43,43],[-1.8,1.8],color=orange,lw=3)
            a.text(44,2.5,'Stop line',color=orange,fontsize=10,ha='center')
        a.text(.5,.04,captions[i],transform=a.transAxes,ha='center',fontsize=10)
        b.set_title(response_titles[i],loc='left',fontweight='bold',fontsize=12,pad=12)
        b.plot(t,rb_values[i],color=gray,ls='--',lw=2)
        b.plot(t,values[i],color=teal,lw=2.5)
        b.set(xlim=(0,12),ylim=limits[i],xlabel='Time (s)',ylabel=ylabels[i])
        b.set_xticks([0,4,8,12]); b.grid(axis='y',color='#E8EBF1')
        if i==0:b.axhline(0,color='#C8CFDB',lw=.8,zorder=0)
        if i==1:b.axhline(14,color=purple,ls=':',lw=1.1)
        if i==3:b.text(.98,.9,'0–15 m detail',transform=b.transAxes,ha='right',fontsize=9,color=gray)
    fig.text(.05,.064,'Schematic roads; lateral scale enlarged. Curves illustrate desired behavior, not contract compliance or measured superiority.',fontsize=11,color=gray)
    fig.text(.05,.031,'The Rule-based curves are invented examples, not outputs from the existing Rule-based / ASMC implementation.',fontsize=11,color='#A15D1B')
    export(fig,'figure_1_five_behaviors_hypothetical')

    # Deliberately hand-authored placeholders, independent of the example traces.
    metrics={
        'safe_completion_pct':([94,87,80,83,96],[98,96,94,95,99]),
        'collision_pct':([2,5,9,7,1],[1,2,3,2,0]),
        'lateral_rmse_m':([.18,.16,.31,.29,.10],[.07,.08,.13,.12,.06]),
        'longitudinal_jerk_rms_m_s3':([.90,1.70,2.10,2.40,2.60],[.55,.85,1.15,1.25,1.30])}
    titles=['(a) Safe task completion ↑','(b) Collision rate ↓',
            '(c) Lateral tracking error ↓','(d) Longitudinal jerk ↓']
    labels=['Illustrative completion (%)','Illustrative collisions (%)',
            'Illustrative RMSE (m)','Illustrative RMS jerk (m/s³)']
    maxima=[110,11,.37,3.1]
    fig=plt.figure(figsize=(16,11),facecolor='white')
    fig.text(.065,.951,'PPO–SAC–PD vs Rule-based | An illustrative favorable outcome',fontsize=22,weight='bold')
    fig.text(.065,.914,'HYPOTHETICAL DATA  •  All values are invented layout examples, not measurements or forecasts.',fontsize=12.5,color='#A15D1B')
    fig.text(.065,.879,'Imagined comparison: 100 distinct cases per behavior, identical cases and conditions for both methods.',fontsize=11.5)
    fig.legend(handles=[Rectangle((0,0),1,1,fc=gray,label='Rule-based + PD (hypothetical)'),
                        Rectangle((0,0),1,1,fc=teal,label='PPO–SAC–PD (hypothetical)')],
               loc='upper center',bbox_to_anchor=(.52,.853),ncol=2,frameon=False,fontsize=12)
    for j,(key,(rb,ours)) in enumerate(metrics.items()):
        left=.075+(j%2)*.485; bottom=.51 if j<2 else .17
        a=fig.add_axes([left,bottom,.39,.245])
        a.set_title(titles[j],loc='left',fontsize=16,fontweight='bold',pad=15)
        xx=np.arange(5)
        for shift,vs,col in [(-.18,rb,gray),(.18,ours,teal)]:
            bars=a.bar(xx+shift,vs,width=.32,color=col,zorder=3)
            txt=[f'{q:g}' if j<2 else f'{q:.2f}' for q in vs]
            a.bar_label(bars,labels=txt,padding=5,fontsize=10,color=col)
        a.set(xticks=xx,xticklabels=names,ylim=(0,maxima[j]),ylabel=labels[j])
        if j==0:a.set_yticks([0,20,40,60,80,100])
        a.grid(axis='y',color='#E8EBF1',zorder=0)
    fig.text(.075,.098,'Denominators are fictional: 100 cases/action/method (500 distinct imagined cases, paired across methods); no trials were run.',fontsize=10.5,color=gray)
    fig.text(.075,.072,'Completion and collision do not sum to 100%; other failures and incomplete cases occupy the remainder.',fontsize=10.5,color=gray)
    fig.text(.075,.046,'RMSE and RMS jerk are hand-set placeholders, not derived from Figure 1. No confidence intervals or statistical claims.',fontsize=10.5,color=gray)
    fig.text(.075,.020,'No existing Rule-based / ASMC result is represented here. These numbers are not performance targets or expected gains.',fontsize=10.5,color='#A15D1B')
    export(fig,'figure_2_rule_based_comparison_hypothetical')
    with (out/'hypothetical_comparison.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['status','behavior','method','imagined_cases',*metrics])
        for i,name in enumerate(names):
            for m,method in enumerate(['Rule-based + PD','PPO-SAC-PD']):
                w.writerow(['INVENTED_NOT_MEASURED',name,method,100,*[pair[m][i] for pair in metrics.values()]])
    with (out/'synthetic_behavior_responses.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['status','behavior','time_s','response_unit','proposed','rule_based'])
        for i,name in enumerate(names):
            w.writerows(zip(['SYNTHETIC_NOT_CONTROLLER_OUTPUT']*len(t),[name]*len(t),t,
                           [ylabels[i]]*len(t),values[i],rb_values[i]))
    with (out/'synthetic_maneuver_paths.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['status','behavior','time_s','x_m','y_m'])
        for i,name in enumerate(names):
            w.writerows(zip(['SYNTHETIC_NOT_CONTROLLER_OUTPUT']*len(t),[name]*len(t),t,xs[i],ys[i]))
    verification.update({'status':'HYPOTHETICAL_ONLY','simulation_runs':0,'model_inferences':0,
                         'metric_source':'Hand-authored placeholders; not calculated from synthetic traces',
                         'behavior_order':names,'samples_per_example':len(t)})
    (out/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',action='store_true',help='Render five behaviors and hypothetical Rule-based comparison')
    args=parser.parse_args()
    render_suite() if args.suite else main()
