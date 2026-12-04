from scripts.diagnostics.validate_sac_transfer_drive import append_stop_restart


def test_two_releases_each_have_their_own_restart():
    events=[dict(phase='RELEASED',tick=126,command_id=3)]
    assert not append_stop_restart(events,127,.08,.2)
    assert append_stop_restart(events,128,.23,.2)
    assert not append_stop_restart(events,129,.38,.2)
    events.append(dict(phase='RELEASED',tick=191,command_id=5))
    assert not append_stop_restart(events,192,.097656,.2)
    assert append_stop_restart(events,193,.247656,.2)
    assert [(e['command_id'],e['tick']) for e in events if e['phase']=='RESTARTED']==[(3,128),(5,193)]


def test_no_restart_without_release_or_above_threshold_speed():
    events=[dict(phase='AT_GOAL_STOPPED',tick=10,command_id=2)]
    assert not append_stop_restart(events,11,1.,.2)
    events.append(dict(phase='RELEASED',tick=12,command_id=2))
    assert not append_stop_restart(events,13,.2,.2)
    assert append_stop_restart(events,14,.20001,.2)
