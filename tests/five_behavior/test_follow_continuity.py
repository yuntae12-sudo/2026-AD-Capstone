"""Do not drop target-route physics when the command changes to FOLLOW."""
import json
from types import SimpleNamespace
from pathlib import Path
import pytest
from autonav.contracts.planning import Maneuver
from autonav.planning.references.sac_command_reference import command_selector


def reference(version):
    selector=command_selector(json.loads(Path(f"configs/experiments/sac_fan_stop_corridor_v{version}.json").read_text()))
    root=selector.restart
    while hasattr(root,"reference"):root=root.reference
    root.lateral_recovery_route=("episode-a","target-route")
    return root


@pytest.mark.parametrize("mode,expected",[(Maneuver.KEEP,True),(Maneuver.FOLLOW,True),
    (Maneuver.STOP,False),(Maneuver.MERGE,False),(Maneuver.AVOID,False)])
def test_continuity_preserves_route_identity_and_command(mode,expected):
    e=SimpleNamespace(command=SimpleNamespace(draft=SimpleNamespace(maneuver=mode)),
                      token=SimpleNamespace(episode_uid="episode-a"),
                      route=SimpleNamespace(route_id="target-route"))
    old,new=reference(6),reference(7)
    assert new.continuing(e)==expected
    assert old.continuing(e)==(mode==Maneuver.KEEP)
    assert e.command.draft.maneuver==mode
    e.token.episode_uid="next-episode"
    assert not new.continuing(e)
    e.token.episode_uid="episode-a";e.route.route_id="other-route"
    assert not new.continuing(e)
