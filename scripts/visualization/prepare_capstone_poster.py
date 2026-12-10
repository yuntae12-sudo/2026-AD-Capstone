"""Update verified results inside the supplied capstone poster's original layout."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE, MSO_ANCHOR, PP_ALIGN
from pptx.util import Mm, Pt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--assets',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('Use a new output; preserve reviewed files.')
    root=Path(__file__).resolve().parents[2]
    original=root/'paper/Capstone/캡스톤 디자인_성과발표회 포스터.pptx'
    sources={}
    def read(path,lines=False):
        path=Path(path);raw=path.read_bytes();sources[str(path)]=hashlib.sha256(raw).hexdigest()
        return [json.loads(x) for x in raw.splitlines()] if lines else json.loads(raw)
    original_hash=hashlib.sha256(original.read_bytes()).hexdigest()
    sources[str(original)]=original_hash
    result=read(root/'outputs/ppo_avoid_learning_study/final-summary.json')
    diagnostic=read(root/'outputs/ppo_avoid_focus_study/avoid-audit.json')
    assert result['status']=='COMPLETE_NO_OBSERVED_POLICY_IMPROVEMENT'
    assert result['evaluation']['pairs']==8
    assert diagnostic['summary']['AVOID_OPPORTUNITY']['INITIAL_AVOID']['avoid_completed']==5
    assets=args.assets;assets.mkdir(parents=True,exist_ok=True)
    import csv
    evidence=root/'docs/poster/2026-12-08/integration_refresh/evidence'
    def csv_rows(name):
        path=evidence/name
        sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        return list(csv.DictReader(path.open(encoding='utf-8-sig')))
    follow=csv_rows('historical_01_follow_metrics.csv')[0]
    avoid=csv_rows('historical_02_avoid_trajectory_metrics_timeseries.csv')
    stop=csv_rows('historical_03_stop_refinement_metrics.csv')
    assert round(float(follow['min_gap_m']),2)==3.68
    assert int(follow['follow_overtaking_flag_steps'])==0
    assert len(avoid)==170
    assert round(min(float(r['clearance_m']) for r in avoid if float(r['time_s'])<=8),2)==1.20
    assert all(float(r[k])==0 for r in avoid for k in ['collision_flag_steps','offroad_or_corridor_flag_steps','emergency_control_steps'])
    assert [sum(int(r['emergency_control_steps']) for r in stop if r['condition']==c) for c in ['Before','After']]==[11,0]
    read(evidence/'historical_qa_stop_fixed_model_goal_proof.json')
    prs=Presentation(original);slide=prs.slides[0];sh=list(slide.shapes)
    def text(shape,value,size=None):
        tf=shape.text_frame;p0=tf.paragraphs[0]
        pp=deepcopy(p0._p.pPr) if p0._p.pPr is not None else None
        rp=deepcopy(p0.runs[0]._r.rPr) if p0.runs and p0.runs[0]._r.rPr is not None else None
        tf.clear();tf.auto_size=MSO_AUTO_SIZE.NONE;tf.word_wrap=True
        for i,line in enumerate(value.split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
            if pp is not None:
                if p._p.pPr is not None:p._p.remove(p._p.pPr)
                p._p.insert(0,deepcopy(pp))
            r=p.add_run();r.text=line
            if rp is not None:r._r.insert(0,deepcopy(rp))
            if size is not None:r.font.size=Pt(size)
            p.line_spacing=1.05;p.space_before=Pt(0);p.space_after=Pt(0)
    text(sh[28],'Build a PPO–SAC–PD pipeline connecting behavior\nselection, trajectory planning and vehicle control.',23)
    text(sh[30],'Implement FOLLOW, AVOID and STOP maneuver execution.',23)
    text(sh[32],'Verify executed trajectories, vehicle response and stopping\nbehavior in WOMD driving scenes.',23)
    sh[31].top=sh[32].top=Mm(176)
    sh[15].text_frame.margin_right=Mm(3);sh[16].text_frame.margin_right=Mm(3)
    table=sh[35].table
    for i,row in enumerate(table.rows):
        row.height=Mm(14 if i==0 else 12.2)
        for cell in row.cells:
            cell.margin_top=cell.margin_bottom=Mm(1);cell.vertical_anchor=MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.line_spacing=1;p.space_before=p.space_after=Pt(0)
                for r in p.runs:r.font.size=Pt(21 if i==0 else 20.5)
    text(sh[36],'Five discrete behaviors guide continuous trajectory planning.\nTarget binding and safety checks constrain execution.',21)
    sh[36].top=Mm(343);sh[36].height=Mm(20)
    text(sh[70],'Command references define each maneuver; SAC refines\nthe path for execution through safety checks and PD control.',21)
    sh[70].height=Mm(24)
    text(sh[39],'Experimental setup',27)
    for index,value in [(97,'WOMD / Waymax'),(101,'Selected behavior demonstrations'),(105,'PD control | 0.1 s'),(109,'Reactive / replay traffic')]:text(sh[index],value,18)
    text(sh[43],'PPO policy',25);text(sh[44],'Integrated behavior selection',17)
    text(sh[46],'Command supplier',23);text(sh[47],'Used in the shown examples',17)
    # Preserve the original FOLLOW scene/speed/gap, AVOID path/snapshots and
    # fixed-model STOP comparison figures byte-for-byte in the presentation.
    text(sh[73],'3.68 m minimum gap  |  0 overtaking flags',26)
    text(sh[92],'SAC–PD execution: 8 s FOLLOW segment with an accelerating lead vehicle.',13)
    sh[92].height=Mm(7)
    text(sh[78],'1.20 m clearance  |  4.1 s complete  |  6.4 s pass',25)
    text(sh[81],'Executed a lateral bypass trajectory around the selected vehicle.\n170 control ticks with no collision, off-road or emergency flags.',18)
    sh[81].top=Mm(541);sh[81].height=Mm(20)
    text(sh[76],'11 → 0',49);sh[76].width+=Mm(5)
    text(sh[77],'Emergency-control\nsteps after execution\nrefinement',21)
    text(sh[93],'Two paired cases · 372 control ticks per condition · Same SAC weights and STOP targets',12.5)
    sh[93].top=Mm(660);sh[93].height=Mm(10)
    # A small matched-system table follows the original driving figures.
    sh[2].height+=Mm(58)
    sh[3].top+=Mm(58);sh[3].height-=Mm(58)
    sh[10].top+=Mm(58);sh[11].top+=Mm(58)
    label=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Mm(311),Mm(678),Mm(265),Mm(16))
    label.adjustments[0]=.5;label.fill.solid();label.fill.fore_color.rgb=RGBColor.from_string('3545A6');label.line.fill.background()
    tf=label.text_frame;tf.text='PPO–SAC | System Comparison';tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    tf.margin_top=tf.margin_bottom=0
    for p in tf.paragraphs:
        p.alignment=PP_ALIGN.CENTER
        for r in p.runs:r.font.name='Liberation Sans';r.font.size=Pt(27);r.font.bold=True;r.font.color.rgb=RGBColor(255,255,255)
    table=slide.shapes.add_table(3,3,Mm(316),Mm(697),Mm(255),Mm(27)).table
    for col,width in zip(table.columns,[119,68,68]):col.width=Mm(width)
    for i,row in enumerate([['System','Goals / 8','Collisions / 8'],['PPO–SAC–PD','2','1'],['ASMC–PD','2','3']]):
        table.rows[i].height=Mm(9)
        for j,value in enumerate(row):
            cell=table.cell(i,j);cell.text=value;cell.vertical_anchor=MSO_ANCHOR.MIDDLE
            cell.margin_top=cell.margin_bottom=0;cell.fill.solid();cell.fill.fore_color.rgb=RGBColor.from_string('25336F' if i==0 else ('EDF0F7' if i==1 else 'FFFFFF'))
            for p in cell.text_frame.paragraphs:
                p.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER;p.line_spacing=1
                for r in p.runs:r.font.name='Liberation Sans';r.font.size=Pt(17);r.font.bold=i==0;r.font.color.rgb=RGBColor.from_string('FFFFFF' if i==0 else '25336F')
    caption=slide.shapes.add_textbox(Mm(316),Mm(725),Mm(257),Mm(7))
    caption.text_frame.margin_left=caption.text_frame.margin_top=caption.text_frame.margin_bottom=0
    caption.text_frame.text='8 matched development conditions per system; same PD and vehicle physics.'
    for p in caption.text_frame.paragraphs:
        for r in p.runs:r.font.name='Liberation Sans';r.font.size=Pt(12.5);r.font.color.rgb=RGBColor.from_string('515963')
    for index,value,y in [(83,'Implemented a shared five-behavior decision, planning\nand control pipeline for WOMD driving scenes.',767),(85,'Demonstrated vehicle following, obstacle bypass and\nrefined stopping through executed trajectories.',790)]:
        text(sh[index],value,21.5);sh[index].top=Mm(y);sh[index].height=Mm(24)
        sh[index-1].top=Mm(y-1);sh[index-1].height=Mm(24)
    for index in [86,87,88]:sh[index]._element.getparent().remove(sh[index]._element)
    # Scale the supplied layout to the school A0 sheet. Group transforms scale
    # child geometry; text font sizes require explicit scaling in every shape.
    sx=Mm(841)/prs.slide_width;sy=Mm(1189)/prs.slide_height
    for shape in slide.shapes:
        shape.left=round(shape.left*sx);shape.top=round(shape.top*sy)
        shape.width=round(shape.width*sx);shape.height=round(shape.height*sy)
        if shape.has_table:
            for col in shape.table.columns:col.width=round(col.width*sx)
            for row in shape.table.rows:row.height=round(row.height*sy)
        for el in shape._element.iter():
            tag=el.tag.rsplit('}',1)[-1]
            if tag in ['rPr','defRPr','endParaRPr'] and el.get('sz'):el.set('sz',str(round(int(el.get('sz'))*sy)))
            if tag=='spcPts' and el.get('val'):el.set('val',str(round(int(el.get('val'))*sy)))
    prs.slide_width=Mm(841);prs.slide_height=Mm(1189)
    slide.notes_slide.notes_text_frame.text=('Research presentation: integrated five-behavior PPO/SAC/PD architecture; selected SAC/PD behavior demonstrations retain the supplied figures. FOLLOW uses historical Actor10000, one training scene, 80-tick segment, minimum route-based gap 3.67955m and zero overtaking flags. AVOID uses resumed SAC1000, one training scene, minimum footprint clearance 1.20m over the plotted 0–8s interval, completion4.1s and pass6.4s; 170-tick case has no collision/offroad/emergency flags. STOP compares execution refinements with fixed SAC weights and accepted targets: 2 matched cases,372ticks per condition,11→0 emergency-control steps. The supplied command selector generated these demonstration cases. Current PPO integration and these earlier execution demonstrations are separately identified; no invented PPO improvement or rule-based superiority is asserted. Evidence: docs/poster/2026-12-08/integration_refresh/evidence/historical_* and original poster. A compact table reports latest 8-condition PPO/SAC/PD goals2 collisions1 and ASMC/PD goals2 collisions3, using common PD and physics. The earlier behavior illustrations and latest whole-system table are separate experiments. User requested research/results/conclusions without a limitations or future-work section.')
    args.output.parent.mkdir(parents=True,exist_ok=True);prs.save(args.output)
    assert hashlib.sha256(original.read_bytes()).hexdigest()==original_hash
    manifest={'status':'BUILT_AWAITING_POWERPOINT_REVIEW','output':str(args.output),'size_mm':[841,1189],'original_unchanged':True,'source_sha256':sources,'style':'Original frame, section banners, pills, columns, identities and logos retained','raster_note':'Original result figures retained without resampling or replacement.','presentation_focus':'Research, implementation, FOLLOW/AVOID/STOP results and conclusions. Compact matched 8-condition PPO/ASMC goal/collision table follows the original figures. No limitations/future-work section.'}
    (assets/'build-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(args.output)

if __name__=='__main__':main()
