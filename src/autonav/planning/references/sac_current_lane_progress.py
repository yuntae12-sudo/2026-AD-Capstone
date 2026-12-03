"""Opt-in current-lane rear-clearance objective, not a safety certificate.

Apply the existing time-indexed predictor to KEEP/FOLLOW. An acceleration
objective that satisfies its position lower bounds under constant acceleration
prevents repeatedly postponing necessary acceleration to the end of the horizon.
All generated trajectories still require the unchanged full checker.
"""
import numpy as np
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_predictive_progress import target_lane_progress_envelope
from autonav.planning.references.sac_pd_reference import pd_reference_speed
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile


class CurrentRouteView:
    def __init__(self, environment):
        self.environment=environment;self.target_route=environment.route
    def __getattr__(self,name):return getattr(self.environment,name)


class CurrentLaneProgress:
    def __init__(self,reference,protect_current_speed=False,include_stop=False,balance_stop_clearance=False):
        self.reference=reference;self.protect_current_speed=protect_current_speed
        self.include_stop=include_stop
        self.balance_stop_clearance=balance_stop_clearance
    @property
    def active(self):return self.reference.active
    def center(self,e,token,original):
        reference=self.reference
        while hasattr(reference,'reference'):reference=reference.reference
        previous=reference.make_distances;evidence={}
        def distances(env,speed,acceleration,desired,next_speed,remaining,budget):
            modes=(Maneuver.KEEP,Maneuver.FOLLOW,Maneuver.STOP) if self.include_stop else (Maneuver.KEEP,Maneuver.FOLLOW)
            if env.command.draft.maneuver not in modes:
                return previous(env,speed,acceleration,desired,next_speed,remaining,budget)
            envelope=target_lane_progress_envelope(CurrentRouteView(env),remaining)
            if not envelope.rear_count:
                return previous(env,speed,acceleration,desired,next_speed,remaining,budget)
            times=np.arange(1,31)*.1
            acceleration_floor=float(np.max(2*(envelope.minimum-speed*times)/times**2))
            balanced_target=None
            if (self.balance_stop_clearance and env.command.draft.maneuver==Maneuver.STOP
                    and envelope.front_count and envelope.minimum[-1]>0
                    and envelope.minimum[-1]<=envelope.maximum[-1]):
                # Equalize spare front/rear clearance at the forecast endpoint,
                # instead of aiming only for the minimum acceptable progress.
                # This is a candidate objective; every time-indexed bound and
                # the STOP goal remain hard constraints. No safety certificate.
                balanced_target=float((envelope.minimum[-1]+envelope.maximum[-1])/2)
                acceleration_floor=max(acceleration_floor,
                    2*(balanced_target-speed*times[-1])/times[-1]**2)
            protect=bool(self.protect_current_speed and envelope.minimum[-1]>0 and speed>desired)
            # A rear actor reaches the ego's current longitudinal position
            # within the prediction horizon. Prefer retaining current speed
            # over optional cruise deceleration; all front/map/physics bounds
            # remain hard constraints and may require deceleration anyway.
            if protect:acceleration_floor=max(0.,acceleration_floor)
            first_floor=pd_reference_speed(speed,acceleration_floor,env.memory,longitudinal_kp=env.longitudinal_kp)
            requested=max(next_speed,first_floor)
            profile=pd_bounded_profile(speed,acceleration,desired,requested,remaining,env.memory,budget,
                longitudinal_kp=env.longitudinal_kp,minimum_positions=envelope.minimum,
                maximum_positions=envelope.maximum,velocity_ceiling=min(15.,env.route.speed_limit(env.ego.position)))
            evidence.update(mode=env.command.draft.maneuver.value,
                rear_count=envelope.rear_count,front_count=envelope.front_count,
                acceleration_floor_mps2=acceleration_floor,original_first_reference_mps=next_speed,
                requested_first_reference_mps=requested,feasible=profile is not None,
                current_speed_protected=protect,
                balanced_terminal_clearance_m=balanced_target,
                minimum_m=envelope.minimum.tolist(),maximum_m=envelope.maximum.tolist())
            return profile
        reference.make_distances=distances
        try:proposal,detail=self.reference.center(e,token,original)
        finally:reference.make_distances=previous
        return proposal,dict(detail,current_lane_progress_trial=evidence)
