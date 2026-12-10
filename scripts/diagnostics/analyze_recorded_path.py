"""Compare an unchanged recorded state with a scoped footprint continuation probe.

Consumes only locally generated trusted replay captures. No physical step or
training update is performed. Probe patches are process-local and reverted.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely.geometry import Polygon, Point

from autonav.io import read_json, write_json
from autonav.evaluation.recorded_failure import restore_capture
from autonav.contracts.planning import Maneuver, encode_waypoints
from autonav.scenarios.road_geometry import box, project
from autonav.planning.references import sac_footprint_refinement as footprint
from autonav.safety.trajectory import sweep_resolution_trial


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    saved=read_json(args.capture.with_suffix('.json'))
    assert hashlib.sha256(args.capture.read_bytes()).hexdigest()==saved['state_sha256']
    report=dict(scope='RECORDED_STATE_PATH_DIAGNOSTIC',physical_ticks=0,training_updates=0,
        capture=str(args.capture.resolve()),capture_sha256=saved['state_sha256'],
        performance_qualified=False,candidate_adopted=False,variants={})
    for name in ('recorded','continued_footprint','front_bound_only_probe'):
        e,selector,proposal=restore_capture(args.capture)
        reference=selector.restart
        while hasattr(reference,'reference'):reference=reference.reference
        eligible=e.command.draft.maneuver==Maneuver.KEEP and reference.continuing(e)
        from autonav.planning.references.sac_predictive_progress import CurrentRouteView,target_lane_progress_envelope
        station=project(e.route.center,e.ego.position)[0]
        room=max(0.,e.route.length-station-e.ego.length/2-.15)
        envelope=target_lane_progress_envelope(CurrentRouteView(e),room)
        conflicts=np.flatnonzero(envelope.minimum>envelope.maximum)
        bounds=dict(physical_room_m=room,minimum_m=envelope.minimum.tolist(),maximum_m=envelope.maximum.tolist(),
            conflicting_times_s=((conflicts+1)*.1).tolist(),front_count=envelope.front_count,rear_count=envelope.rear_count)
        if name=='front_bound_only_probe':
            from autonav.planning.references.longitudinal import pd_bounded_profile
            def distances(env,speed,acceleration,desired,next_speed,remaining,budget):
                b=target_lane_progress_envelope(CurrentRouteView(env),remaining)
                return pd_bounded_profile(speed,acceleration,desired,next_speed,remaining,env.memory,budget,
                    longitudinal_kp=env.longitudinal_kp,maximum_positions=b.maximum,
                    velocity_ceiling=min(15.,env.route.speed_limit(env.ego.position)))
            reference.make_distances=distances
        area=getattr(e.route,'area',None)
        if area is None:area=Polygon(e.route.polygon)
        # The existing AVOID-only refinement expects the corridor's area view.
        # Expose the identical measured polygon for this process-local probe;
        # production contains()/contains_many() and their tolerances are intact.
        if name=='continued_footprint' and eligible and not hasattr(e.route,'area'):
            object.__setattr__(e.route,'area',area)
        original_enabled=footprint.enabled_for
        def enabled(env):
            return original_enabled(env) or (name=='continued_footprint' and eligible and env is e)
        with footprint.footprint_refinement_trial(True) as audit,sweep_resolution_trial(.001),patch.object(footprint,'enabled_for',enabled):
            selected,detail=selector.select(e,e.token,proposal)
        if name=='recorded':
            errors=[float(np.max(np.abs(np.asarray(a['xy_world'])-b['xy_world'])))
                for a,b in zip(detail['proposal_candidates'],saved['selection']['proposal_candidates'])]
            assert len(errors)==len(saved['selection']['proposal_candidates']) and max(errors)<1e-8,errors
            assert [c['reason'] for c in detail['checks']]==[c['reason'] for c in saved['selection']['checks']]
            assert np.max(np.abs(selected.xy_world-saved['selected_xy']))<1e-8
            report['baseline_max_error_m']=max(errors)
        geometry=[]
        for candidate,check in zip(detail['proposal_candidates'],detail['checks']):
            xy=np.asarray(candidate['xy_world'])
            prop=replace(proposal,xy_world=xy,raw_u=encode_waypoints(xy,e.ego.position,e.ego.yaw,e.ego.velocity,e.ego.acceleration))
            tr=e._trajectory(prop);failure=check.get('first_failure')
            if not failure:continue
            t=failure['trajectory_time_s'];pos=tr.evaluate(t);vel=tr.evaluate(t,1)
            yaw=float(np.arctan2(vel[1],vel[0])) if np.linalg.norm(vel)>=.01 else e.ego.yaw
            polygon=Polygon(box(pos,yaw,e.ego.length,e.ego.width,.1))
            geometry.append(dict(offset_m=candidate['offset_m'],check=check,
                reference_center_world=pos.tolist(),heading=yaw,
                center_inside_road=bool(area.covers(Point(pos))),
                buffered_box_inside_road=bool(area.covers(polygon)),
                outside_area_m2=polygon.difference(area).area,
                reference_lateral_distance_m=float(np.linalg.norm(pos-project(e.route.center,pos)[1]))))
        report['variants'][name]=dict(eligible=eligible,progress_bounds=bounds,selection=detail,geometry=geometry,
            refinement_audit=audit,ego=asdict(e.ego),command=e.command.draft.maneuver.value,
            route_id=e.route.route_id,route_area_wkt=area.wkt,route_center=np.asarray(e.route.center).tolist())
        # Numpy arrays in ego are serialized explicitly for this audit.
        for key,value in report['variants'][name]['ego'].items():
            if isinstance(value,np.ndarray):report['variants'][name]['ego'][key]=value.tolist()
        print(name,[c['reason'] for c in detail['checks']],flush=True)
        write_json(args.output/'report.json',report)
    report['status']='VERIFIED_SNAPSHOT_COMPARISON'
    report['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__),*Path('src/autonav').rglob('*.py')]}
    write_json(args.output/'report.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from shapely import wkt
    fig,axes=plt.subplots(1,3,figsize=(15,6),sharex=True,sharey=True)
    for ax,(name,result) in zip(axes,report['variants'].items()):
        origin=np.asarray(result['ego']['position']);area=wkt.loads(result['route_area_wkt'])
        for polygon in ([area] if area.geom_type=='Polygon' else area.geoms):
            xy=np.asarray(polygon.exterior.coords)-origin
            ax.fill(xy[:,0],xy[:,1],color='#e1e7eb')
        xy=np.asarray(result['selection']['proposal_candidates'][0]['xy_world'])-origin
        ax.plot(xy[:,0],xy[:,1],color='#127c80',label='Center candidate')
        for failure in result['geometry'][:1]:
            rect=box(np.asarray(failure['reference_center_world']),failure['heading'],
                result['ego']['length'],result['ego']['width'],.1)-origin
            ax.fill(rect[:,0],rect[:,1],facecolor='none',edgecolor='#c95050',label='First rejected footprint')
        ax.scatter([0],[0],color='black',s=20,label='Current ego')
        ax.set(xlim=(-8,8),ylim=(-18,8),aspect='equal',title=name+'\n'+str(result['selection']['checks'][0]['reason']),
               xlabel='World X offset (m)',ylabel='World Y offset (m)')
        ax.legend(fontsize=8)
    fig.suptitle('Same recorded state: candidate-generation probe, no driving or training')
    fig.tight_layout();fig.savefig(args.output/'path_comparison.png',dpi=200)
    fig.savefig(args.output/'path_comparison.pdf');plt.close(fig)
    return 0


if __name__=='__main__':raise SystemExit(main())
