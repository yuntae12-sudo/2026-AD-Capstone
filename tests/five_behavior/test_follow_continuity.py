"""Do not drop target-route physics when the command changes to FOLLOW."""
import json
from types import SimpleNamespace
from pathlib import Path
import pytest
from autonav.contracts.planning import Maneuver
from autonav.planning.fan.configuration import command_selector


def reference():
    selector=command_selector(json.loads(Path("configs/planning/command_fan.json").read_text()))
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
    new=reference()
    assert new.continuing(e)==expected
    assert e.command.draft.maneuver==mode
    e.token.episode_uid="next-episode"
    assert not new.continuing(e)
    e.token.episode_uid="episode-a";e.route.route_id="other-route"
    assert not new.continuing(e)
