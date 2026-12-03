"""Actual anchor regressions: retain a viable profile and repair an unsafe next LP."""
import json
from pathlib import Path
import numpy as np
from autonav.environment.womd_control.control import PDMemory
from autonav.environment.womd_control.interpolation import interpolation_scope
from autonav.planning.references.sac_pd_reference_v11 import pd_bounded_profile
from autonav.planning.references.sac_next_anchor import next_anchor_scope
from autonav.planning.references.sac_conditional_next import conditional_next_scope
from tests.five_behavior.test_next_anchor import next_parameters, parameters, CASES


def test_repair_only_when_next_anchor_is_infeasible():
    case=json.loads((Path(__file__).parents[1]/'fixtures/map_next_anchor_stop58740.json').read_text())
    v=np.asarray(case['ego']['velocity']);speed=np.linalg.norm(v)
    p=dict(speed=speed,acceleration=float(np.asarray(case['ego']['acceleration'])@v/speed),
           desired=.5,first_reference=case['first_reference'],distance=case['remaining'],
           memory=PDMemory(**case['memory']),budget=4.,longitudinal_kp=10.)
    with interpolation_scope('local_five_point_v1'):
        old=pd_bounded_profile(**p)
        assert old is not None and pd_bounded_profile(**next_parameters(p,old)) is None
        with next_anchor_scope(include_implicit_ceiling=True),conditional_next_scope() as audit:
            new=pd_bounded_profile(**p)
        assert new is not None and pd_bounded_profile(**next_parameters(p,new)) is not None
        assert audit[0]['status']=='NEXT_MODEL_REPAIRED'
        np.testing.assert_array_equal(pd_bounded_profile(**p),old)


def test_high_speed_viable_profile_is_not_changed_by_additional_witness():
    case=json.loads((Path(__file__).parents[1]/'fixtures/high_speed_next_738.json').read_text())
    p=dict(case['parameters'],memory=PDMemory(**case['memory']))
    with interpolation_scope('local_five_point_v1'):
        baseline=pd_bounded_profile(**p)
        with next_anchor_scope(include_implicit_ceiling=True),conditional_next_scope() as audit:
            guarded=pd_bounded_profile(**p)
        np.testing.assert_array_equal(guarded,baseline)
        assert audit[0]['status']=='NEXT_MODEL_FEASIBLE_ORIGINAL_RETAINED'


def test_explicit_traffic_bound_keeps_previously_validated_next_anchor_solver():
    with interpolation_scope('local_five_point_v1'):
        p=parameters(CASES[0])
        with next_anchor_scope():baseline=pd_bounded_profile(**p)
        with next_anchor_scope(include_implicit_ceiling=True,position_reserve_m=.0005),conditional_next_scope():
            guarded=pd_bounded_profile(**p)
        np.testing.assert_array_equal(guarded,baseline)
