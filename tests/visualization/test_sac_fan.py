from copy import deepcopy
import numpy as np
import pytest
from PIL import Image
import matplotlib.pyplot as plt

from autonav.visualization.sac_fan import annotate_fan_episode
from autonav.visualization.sac_gif import draw_candidates, render
from autonav.planning.fan.sac_fan import FanGeometry
from tests.visualization.test_sac_gif import evidence


def example():
    data = evidence()
    ep = data["episodes"][1]
    config = dict(total_candidates=7, lateral_offsets_m=[0, -.2, .2, -.4, .4, -.6, .6])
    phase = np.arange(1, 31) / 30
    shape = 10*phase**3 - 15*phase**4 + 6*phase**5
    submitted = np.column_stack([phase*3, -.2*shape])
    ep["frames"][1].update(proposal_tick=0, raw_xy=submitted.tolist(),
                          executed_xy=submitted.tolist(), accepted=True, source="NEW", reason="OK")
    checks = [dict(tick=0, selected_offset_m=-.2, checks=[
        dict(offset_m=0, valid=False, reason="PREDICTED_OFFROAD"),
        dict(offset_m=-.2, valid=True, reason="OK")])]
    return data, config, checks


def test_reconstructs_all_seven_without_inventing_untested_verdicts():
    data, config, checks = example()
    original = deepcopy(data["episodes"][1])
    annotated = annotate_fan_episode(original, checks, config)
    assert original == data["episodes"][1]
    candidates = annotated["frames"][1]["proposal_candidates"]
    assert len(candidates) == 7 and sum(c["selected"] for c in candidates) == 1
    np.testing.assert_allclose(candidates[1]["xy_world"], original["frames"][1]["raw_xy"], atol=1e-12)
    assert candidates[0]["valid"] is False
    assert all(not c["checked"] and c["valid"] is None for c in candidates[2:])


def test_no_valid_candidate_has_no_highlighted_fan_path():
    data, config, checks = example()
    checks[0].update(selected_offset_m=None, checks=[dict(offset_m=x, valid=False,
                       reason="KINEMATIC_LIMIT") for x in config["lateral_offsets_m"]])
    annotated = annotate_fan_episode(data["episodes"][1], checks, config)
    assert not any(c["selected"] for c in annotated["frames"][1]["proposal_candidates"])


def test_kinematic_center_keeps_original_sac_geometry_and_provenance():
    data, config, checks = example()
    original = np.tile([-.02, 0.], (30, 1)).tolist()
    checks[0].update(original_sac_xy=original,
                     center_reference=dict(source="LOW_SPEED_FORWARD_REFERENCE", active=True))
    frame = annotate_fan_episode(data["episodes"][1], checks, config)["frames"][1]
    assert frame["original_sac_xy"] == original
    assert frame["candidate_selection"]["center_reference"]["source"] == "LOW_SPEED_FORWARD_REFERENCE"
    checks[0]["original_sac_xy"] = [[0, 0]]
    with pytest.raises(ValueError, match="original SAC"):
        annotate_fan_episode(data["episodes"][1], checks, config)


def test_adaptive_width_and_forward_bias_match_captured_selected_geometry():
    data, config, checks = example()
    config['fan_geometry']=dict(speed_adaptive=True,acceleration_bias_mps2=[0,.1,.1,.1,.1,.1,.1])
    ep=data['episodes'][1]
    center=np.c_[np.arange(1,31)*.1,np.zeros(30)]
    paths,definition=FanGeometry(**config['fan_geometry']).expand(center,0.,ep['frames'][0]['ego']['speed'])
    offsets=definition['lateral_offsets_m']
    ep['frames'][1]['raw_xy']=paths[1].tolist()
    checks[0].update(lateral_offsets_m=offsets,selected_offset_m=offsets[1],
                     checks=[dict(offset_m=offsets[0],valid=False,reason='PREDICTED_OFFROAD'),
                             dict(offset_m=offsets[1],valid=True,reason='OK')],
                     proposal_candidates=[dict(offset_m=offset,xy_world=path.tolist())
                                          for offset,path in zip(offsets,paths)])
    frame=annotate_fan_episode(ep,checks,config)['frames'][1]
    np.testing.assert_allclose(frame['proposal_candidates'][0]['xy_world'],center,atol=1e-12)
    np.testing.assert_array_equal(frame['proposal_candidates'][1]['xy_world'],paths[1])
    assert frame['proposal_candidates'][1]['acceleration_bias_mps2']==.1
    assert frame['candidate_selection']['fan_geometry']['scale']==.1
    checks[0]['lateral_offsets_m']=[0,-.2,.2,-.4,.4,-.6,.6]
    with pytest.raises(ValueError,match='configured speed rule'):
        annotate_fan_episode(ep,checks,config)


@pytest.mark.parametrize("change", ["order", "tick", "selection", "missing"])
def test_rejects_misaligned_or_invented_selection(change):
    data, config, checks = example()
    if change == "order": checks[0]["checks"][0]["offset_m"] = .6
    if change == "tick": checks[0]["tick"] = 1
    if change == "selection": checks[0]["selected_offset_m"] = .2
    if change == "missing": checks = []
    with pytest.raises(ValueError):
        annotate_fan_episode(data["episodes"][1], checks, config)


def test_all_seven_are_drawn_and_selected_geometry_is_emphasized():
    data, config, checks = example()
    annotated = annotate_fan_episode(data["episodes"][1], checks, config)
    frame = annotated["frames"][1]
    fig, ax = plt.subplots()
    draw_candidates(ax, frame, np.asarray)
    assert len(ax.lines) == 7
    selected = max(ax.lines, key=lambda line: line.get_linewidth())
    np.testing.assert_allclose(selected.get_xydata(), frame["raw_xy"])
    assert sum(line.get_linestyle() == "--" for line in ax.lines) == 5
    plt.close(fig)


def test_candidate_gif_has_detail_row_and_preserves_physical_timing(tmp_path):
    data, config, checks = example()
    data["episodes"][1] = annotate_fan_episode(data["episodes"][1], checks, config)
    path = tmp_path / "fan.gif"
    render(data, path)
    with Image.open(path) as gif:
        assert gif.size == (1440, 1150) and gif.n_frames == 2
        assert gif.info["duration"] == 100
        assert np.any(np.all(np.array(gif.convert("RGB")) == (121,51,210), axis=-1))
        gif.seek(1)
        assert gif.info["duration"] == 1500


def test_stride_does_not_skip_one_tick_recovery_selection(tmp_path, monkeypatch):
    from autonav.visualization import sac_gif
    data, config, checks = example()
    fan = annotate_fan_episode(data["episodes"][1], checks, config)
    for ep in data["episodes"]:
        ep["frames"] = [ep["frames"][0]] + [deepcopy(ep["frames"][1]) for _ in range(4)]
        for i, frame in enumerate(ep["frames"]):
            frame.update(tick=i, time_s=i*.1)
    data["episodes"][1]["frames"] = [fan["frames"][0]] + [deepcopy(fan["frames"][1]) for _ in range(4)]
    for i, frame in enumerate(data["episodes"][1]["frames"][1:], 1):
        frame.update(tick=i, time_s=i*.1)
        frame["candidate_selection"]["selected_id"] = "C1" if i == 3 else "C0"
    monkeypatch.setattr(sac_gif, "draw_frame", lambda _, tick: Image.new("RGB", (2, 2), (tick*40, 0, 0)))
    result = render(data, tmp_path / "events.gif", stride=2)
    assert result["frames"] == 5  # t=.3 recovery survives stride=2.
