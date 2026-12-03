"""Candidate-only STOP consistency; the full checker remains authoritative.

A traffic STOP can precede a red line. The unrelated farther map stop must
not disable current-lane front/rear constraints for that accepted traffic goal.
The optional rest objective avoids postponing braking after desired speed is
already zero. Neither option changes the goal, predictor, PD, or safety limits.
"""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_current_lane_progress import CurrentRouteView
from autonav.planning.references.sac_predictive_progress import target_lane_progress_envelope
from autonav.planning.references.sac_pd_reference import pd_reference_speed
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile


class StopFeasibilityReference:
    def __init__(self, reference, *, progress=True, rest=True, traffic_only=False, finite_stop=False):
        self.reference=reference
        self.progress=progress
        self.rest=rest
        self.traffic_only=traffic_only
        if finite_stop and rest:
            raise ValueError('finite STOP and forced-zero objectives are mutually exclusive')
        self.finite_stop=finite_stop

    @property
    def active(self):return self.reference.active

    def center(self,e,token,original):
        if (e.command.draft.maneuver!=Maneuver.STOP or
                (self.traffic_only and e.stop_reasons!={'traffic'})):
            return self.reference.center(e,token,original)
        root=self.reference
        while hasattr(root,'reference'):root=root.reference
        previous=root.make_distances
        evidence={}

        def distances(env,speed,acceleration,desired,next_speed,remaining,budget):
            requested=0. if self.rest and desired==0. else next_speed
            if not self.progress or env.stop_reasons!={'traffic'}:
                evidence.update(rest_objective=requested!=next_speed)
                return previous(env,speed,acceleration,desired,requested,remaining,budget)
            if self.finite_stop:
                from autonav.planning.references.sac_finite_stop_objective import finite_stop_acceleration
                nominal = dict(status='NOT_DECELERATING')
                if desired < speed:
                    # Same half-tolerance aim as StopApproachReference. The
                    # accepted command goal and hard stop boundary do not move.
                    aim = (project(env.route.center,env.command.draft.target_pose_world[:2])[0]
                           -project(env.route.center,env.ego.position)[0]
                           -.5*env.settings['stop_position_tolerance_m'])
                    wanted,nominal=finite_stop_acceleration(speed,acceleration,aim,budget,
                        acceleration_limit=min(5.5,env.settings['stop_comfort_decel_mps2']))
                    if wanted is not None:
                        requested=pd_reference_speed(speed,wanted,env.memory,
                                                     longitudinal_kp=env.longitudinal_kp)
                evidence['finite_stop_objective']=nominal
            # Same stable goal band as the existing traffic STOP solver, even
            # when an unrelated farther map stop is visible. Keep map extent.
            road=max(0.,env.route.length-project(env.route.center,env.ego.position)[0]
                     -env.ego.length/2-root.map_end_reserve(env))
            distance=min(road,root.goal_distance(env))
            envelope=target_lane_progress_envelope(CurrentRouteView(env),distance)
            times=np.arange(1,31)*.1
            if np.any(envelope.minimum>0.):
                floor=float(np.max(2*(envelope.minimum-speed*times)/times**2))
                requested=max(requested,pd_reference_speed(speed,floor,env.memory,
                                                          longitudinal_kp=env.longitudinal_kp))
            profile=pd_bounded_profile(speed,acceleration,desired,requested,distance,env.memory,budget,
                longitudinal_kp=env.longitudinal_kp,minimum_positions=envelope.minimum,
                maximum_positions=envelope.maximum,
                velocity_ceiling=min(15.,env.route.speed_limit(env.ego.position)))
            evidence.update(rest_objective=self.rest and desired==0.,
                front_count=envelope.front_count,rear_count=envelope.rear_count,
                map_stop_present=bool(env._map_stops()),maximum_goal_progress_m=distance,
                minimum_m=envelope.minimum.tolist(),maximum_m=envelope.maximum.tolist(),
                requested_first_reference_mps=requested,feasible=profile is not None)
            return profile

        root.make_distances=distances
        try:proposal,detail=self.reference.center(e,token,original)
        finally:root.make_distances=previous
        return proposal,dict(detail,stop_feasibility_trial=evidence)
