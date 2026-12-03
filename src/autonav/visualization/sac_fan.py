"""Attach candidate geometry to saved fan rollouts without policy/simulator calls."""
from copy import deepcopy
import numpy as np
from autonav.planning.fan.sac_fan import FanGeometry


def annotate_fan_episode(episode, selections, configuration):
    """Keep early-exit candidates explicitly untested, never inferred as valid."""
    offsets = configuration["lateral_offsets_m"]
    if (configuration["total_candidates"] != 7 or len(offsets) != 7
            or offsets[0] != 0 or len(set(offsets)) != 7):
        raise ValueError("requires seven unique offsets, center first")
    frames = episode["frames"]
    if len(selections) != len(frames) - 1:
        raise ValueError("candidate selections and physical ticks differ")
    result = deepcopy(episode)
    geometry = FanGeometry(base_offsets_m=offsets, **configuration.get("fan_geometry", {}))
    for tick, selection in enumerate(selections):
        frame = result["frames"][tick + 1]
        if selection["tick"] != tick or frame["proposal_tick"] != tick:
            raise ValueError("candidate/frame proposal tick mismatch")
        anchor = frames[tick]["ego"]
        deltas, definition = geometry.deltas(anchor["yaw"], anchor["speed"])
        offsets = definition["lateral_offsets_m"]
        if "lateral_offsets_m" in selection and not np.allclose(selection["lateral_offsets_m"], offsets, atol=1e-12, rtol=0):
            raise ValueError("captured fan offsets differ from configured speed rule")
        chosen = selection["selected_offset_m"]
        checks = selection["checks"]
        if not 1 <= len(checks) <= 7:
            raise ValueError("invalid number of recorded checks")
        if [c["offset_m"] for c in checks] != offsets[:len(checks)]:
            raise ValueError("check order differs from configured selection rule")
        if chosen is None:
            if len(checks) != 7 or any(c["valid"] for c in checks):
                raise ValueError("missing selected candidate or incomplete failure")
        elif (chosen not in offsets or checks[-1]["offset_m"] != chosen
              or not checks[-1]["valid"] or any(c["valid"] for c in checks[:-1])):
            raise ValueError("selection is not the first checked valid candidate")
        submitted = np.asarray(frame["raw_xy"], np.float64)
        if submitted.shape != (30, 2) or not np.isfinite(submitted).all():
            raise ValueError("invalid submitted geometry")
        selected_index = offsets.index(chosen) if chosen is not None else 0
        primary = submitted - deltas[selected_index]
        supplied = selection.get("proposal_candidates")
        if supplied is not None and len(supplied) != 7:
            raise ValueError("incomplete captured candidate geometry")
        candidates = []
        for i, offset in enumerate(offsets):
            xy = primary + deltas[i]
            if supplied is not None:
                captured = np.asarray(supplied[i]["xy_world"], np.float64)
                if captured.shape != (30, 2) or not np.allclose(captured, xy, atol=1e-9, rtol=0):
                    raise ValueError("captured geometry differs from the fan definition")
                xy = captured
            selected = chosen is not None and offset == chosen
            if selected and not np.allclose(xy, submitted, atol=1e-9, rtol=0):
                raise ValueError("selected candidate differs from executed proposal")
            check = checks[i] if i < len(checks) else None
            candidates.append(dict(
                id=f"C{i}", offset_m=offset, acceleration_bias_mps2=definition["acceleration_bias_mps2"][i],
                xy_world=xy.tolist(),
                checked=check is not None, valid=check["valid"] if check else None,
                reason=check["reason"] if check else "NOT_CHECKED_EARLY_EXIT",
                violations=check.get("violations", []) if check else [], selected=selected,
            ))
        frame["proposal_candidates"] = candidates
        frame["candidate_selection"] = dict(
            rule="nearest_first_valid", selected_id=next((c["id"] for c in candidates if c["selected"]), None),
            checked_count=len(checks), total_count=7,
            geometry_source="recorded" if supplied is not None else "reconstructed_from_recorded_fan_definition",
            fan_geometry=definition,
        )
        if "center_reference" in selection:
            frame["candidate_selection"]["center_reference"] = deepcopy(selection["center_reference"])
        if "original_sac_xy" in selection:
            original = np.asarray(selection["original_sac_xy"], np.float64)
            if original.shape != (30, 2) or not np.isfinite(original).all():
                raise ValueError("invalid original SAC geometry")
            frame["original_sac_xy"] = original.tolist()
    return result
