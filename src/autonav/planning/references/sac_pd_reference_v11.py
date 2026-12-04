"""Experimental low-speed straight reference with unchanged-PD distance bounds."""
import numpy as np
from scipy.optimize import linprog
from autonav.planning.references.longitudinal import subdivided_bounds
from autonav.planning.interpolation import knot_derivatives, first_knot_velocity_weights
from autonav.planning.references.sac_pd_reference_v10 import MapEndRestartReference


from autonav.planning.references.longitudinal import solve_profile_lp


from autonav.planning.references.longitudinal import pd_response_matrices


from autonav.planning.references.longitudinal import pd_bounded_profile


class PDMapEndRestartReference(MapEndRestartReference):
    proposal_version='pd-bounded-map-end-restart-experimental-v11'

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if self.near_end_restart(e):
            return pd_bounded_profile(speed,acceleration,desired,next_speed,remaining,e.memory,budget,
                                      longitudinal_kp=getattr(e,'longitudinal_kp',6.0))
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_bounded_map_end_restart_experimental_v11',
                             straight_pd_distance_constraint=self.near_end_restart(e))
