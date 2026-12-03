from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from autonav.planning.references import sac_pd_reference_v11 as profile


def test_real_next_anchor_problem_remains_feasible():
    data=np.load(Path(__file__).parents[1]/'fixtures/avoid738_next_anchor_lp.npz')
    bounds=[(None if not np.isfinite(lo) else lo,None if not np.isfinite(hi) else hi)
            for lo,hi in data['bounds']]
    result=profile.solve_profile_lp(data['cost'],data['A'],data['b'],bounds,
        dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    assert result.success,result.message
    assert np.isfinite(result.x).all()
    assert np.max(data['A']@result.x-data['b'])<1e-7
    assert np.min(result.x)>=-1e-9


@pytest.mark.parametrize('status',[0,1,2,3])
def test_non_internal_failure_does_not_trigger_retry(monkeypatch,status):
    calls=[];result=SimpleNamespace(status=status,success=status==0)
    def solver(*args,**kwargs):calls.append(kwargs);return result
    monkeypatch.setattr(profile,'linprog',solver)
    assert profile.solve_profile_lp([1],[[1]],[1],[(0,None)],None) is result
    assert len(calls)==1


def test_internal_failure_retries_once_with_identical_problem(monkeypatch):
    calls=[];results=[SimpleNamespace(status=4,success=False),SimpleNamespace(status=0,success=True)]
    def solver(*args,**kwargs):calls.append((args,kwargs));return results[len(calls)-1]
    monkeypatch.setattr(profile,'linprog',solver)
    cost=[1];A=[[1]];b=[1];bounds=[(0,None)];options={'primal_feasibility_tolerance':1e-9}
    assert profile.solve_profile_lp(cost,A,b,bounds,options) is results[1]
    assert options=={'primal_feasibility_tolerance':1e-9}
    assert all(c[0][0] is cost and c[1]['A_ub'] is A and c[1]['b_ub'] is b and c[1]['bounds'] is bounds for c in calls)
    assert calls[1][1]['options']==dict(options,presolve=False)


def test_failed_retry_is_not_a_solution_or_an_unbounded_loop(monkeypatch):
    calls=[];result=SimpleNamespace(status=4,success=False)
    def solver(*args,**kwargs):calls.append(kwargs);return result
    monkeypatch.setattr(profile,'linprog',solver)
    assert profile.solve_profile_lp([1],[[1]],[1],[(0,None)],None) is result
    assert len(calls)==2


def test_no_duplicate_retry_when_presolve_already_disabled(monkeypatch):
    calls=[];result=SimpleNamespace(status=4,success=False)
    def solver(*args,**kwargs):calls.append(kwargs);return result
    monkeypatch.setattr(profile,'linprog',solver)
    assert profile.solve_profile_lp([1],[[1]],[1],[(0,None)],{'presolve':False}) is result
    assert len(calls)==1
