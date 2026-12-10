from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.contracts.planning import ContractError
from autonav.integration.ppo_sac import ACTION_NAMES, PPOSACBridge


def fixture(action=0, needs_ppo=True, needs_sac=True, accepted=True):
    calls=[]
    def validate(i, token):
        if i==1:raise ContractError('masked action')
    observation=NS(candidate_tokens=tuple('abcde'),validate_selection=validate)
    boundary=NS(token='old',needs_ppo_action=needs_ppo,needs_sac_action=needs_sac,
                ppo_observation=observation,terminated=False,truncated=False)
    updated=NS(**{**vars(boundary),'token':'new','needs_ppo_action':False})
    class Environment:
        token='old'
        def _require(self,token):
            if token!=self.token:raise ContractError('stale token')
        def select(self,action,token):
            calls.append(('ppo',action,token));self.token='new';return NS(accepted=accepted),updated
        def step_waypoints(self,proposal,token):
            calls.append(('step',token));return NS(next_boundary=updated),updated
        def step_forced(self,token):
            calls.append(('hold',token));return NS(next_boundary=updated),updated
    def proposer(e,token):calls.append(('sac',token));return 'proposal'
    selector=NS(select=lambda e,t,p:(p,{'selected':0}))
    def ppo(obs):calls.append(('call_ppo',));return action
    bridge=PPOSACBridge(Environment(),ppo,proposer,selector,action_names=ACTION_NAMES)
    return bridge,boundary,calls


def test_selected_command_uses_new_token_and_preserves_receipt():
    bridge,b,calls=fixture(np.int64(4));step=bridge.step(b)
    assert step.receipt.accepted and step.policy_proposal=='proposal'
    assert calls==[('call_ppo',),('ppo',4,'old'),('sac','new'),('step','new')]


@pytest.mark.parametrize('action',[-1,5,True,0.,[0],1])
def test_invalid_or_masked_actions_never_invoke_sac(action):
    bridge,b,calls=fixture(action)
    with pytest.raises(ContractError):bridge.step(b)
    assert calls==[('call_ppo',)]


def test_hold_and_committed_skip_ppo():
    bridge,b,calls=fixture(needs_ppo=False,needs_sac=False);bridge.step(b)
    assert calls==[('hold','old')]
    bridge,b,calls=fixture(needs_ppo=False);bridge.step(b)
    assert calls==[('sac','old'),('step','old')]


def test_rejected_command_returns_receipt_without_advancing():
    bridge,b,calls=fixture(accepted=False);step=bridge.step(b)
    assert not step.receipt.accepted and step.result is None
    assert calls==[('call_ppo',),('ppo',0,'old')]


def test_stale_and_terminal_boundary_do_not_call_policy():
    bridge,b,calls=fixture();b.token='expired'
    with pytest.raises(ContractError):bridge.step(b)
    assert not calls
    b.token='old';b.terminated=True
    with pytest.raises(ContractError):bridge.step(b)
    assert not calls


def test_four_action_schema_is_not_silently_interpreted_as_five():
    with pytest.raises(ContractError,match='map explicitly'):
        PPOSACBridge(None,None,None,None,action_names=('KEEP','FOLLOW','MERGE','STOP'))
