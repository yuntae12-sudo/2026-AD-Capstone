"""Paired GIF from captured simulation evidence; rendering never calls a policy."""

from pathlib import Path
import textwrap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image

from autonav.environment.womd_control.geometry import box
from autonav.visualization.sac_evidence import frame_at, require_comparable

COLORS = dict(
    ego="#2465ba",
    agent="#8e9bae",
    target="#bf8b22",
    actual="#138878",
    raw="#4e71df",
    reject="#d84e4b",
    chosen="#d28a19",
    brake="#c63c56",
    candidate="#90a6b8",
    selected_candidate="#7933d2",
    original_sac="#303c4b",
)


def transform(points, origin, yaw):
    xy = np.asarray(points, float).reshape(-1, 2) - origin
    c, s = np.cos(yaw), np.sin(yaw)
    return xy @ np.array([[c, -s], [s, c]])


def selected_ticks(length, stride):
    if length < 1 or stride < 1:
        raise ValueError("positive length/stride required")
    return sorted(set(range(0, length, stride)) | {length - 1})


def draw_candidates(ax, frame, xy, *, labels=False):
    """Draw the defined candidate family; gray means no check was performed."""
    candidates = frame.get("proposal_candidates", [])
    for candidate in sorted(candidates, key=lambda c: c["selected"]):
        points = xy(candidate["xy_world"])
        selected = candidate["selected"]
        color = (COLORS["selected_candidate"] if selected else COLORS["reject"]
                 if candidate["checked"] and not candidate["valid"] else COLORS["candidate"])
        artists = ax.plot(points[:, 0], points[:, 1], color=color,
                          lw=3.2 if selected else 1.15,
                          ls="-" if selected or candidate["checked"] else "--",
                          alpha=1.0 if selected else .85, zorder=7 if selected else 5)
        if selected:
            artists[0].set_path_effects([effects.Stroke(linewidth=5.0, foreground="white"), effects.Normal()])
        if labels:
            acceleration = candidate.get("acceleration_bias_mps2", 0.)
            label = f"{candidate['id']} {candidate['offset_m']:+.3f}m"
            if acceleration:
                label += f" / a+{acceleration:.2f}"
            ax.annotate(label,
                        points[-1], xytext=(4, 0), textcoords="offset points",
                        color=color, fontsize=7, va="center", zorder=9)


def draw_candidate_detail(ax, ep, frame):
    tick = frame.get("proposal_tick")
    if tick is None or not frame["raw_xy"]:
        ax.text(.5, .5, "No proposal at reset", transform=ax.transAxes, ha="center")
        ax.set_axis_off()
        return
    anchor = ep["frames"][tick]["ego"]
    origin, yaw = np.asarray(anchor["xy"]), anchor["yaw"]
    xy = lambda p: transform(p, origin, yaw)
    ax.add_patch(Polygon(xy(ep["map"]["corridor"]), facecolor="#e3eee7",
                         edgecolor="#5a8067", lw=1.0, zorder=0))
    candidates = frame.get("proposal_candidates", [])
    if candidates:
        draw_candidates(ax, frame, xy, labels=True)
        points = np.concatenate([xy(c["xy_world"]) for c in candidates])
        selected = next((c for c in candidates if c["selected"]), None)
        state = frame["candidate_selection"]
        chosen = f"{selected['id']} ({selected['offset_m']:+.3f}m)" if selected else "none; fallback"
        title = f"7 candidates / {state['checked_count']} checked / selected: {chosen}"
        definition = state.get("fan_geometry", {})
        if definition.get("scale", 1.) != 1.:
            title += f" / width scale {definition['scale']:.3f}"
        reference = state.get("center_reference", {})
        if reference.get("source") == "LOW_SPEED_FORWARD_REFERENCE":
            original = xy(frame["original_sac_xy"])
            # The unsubmitted actor output is evidence, not one of the checked
            # fan paths. Give it its own axes so a -26m rejected output cannot
            # visually dominate a forward recovery candidate.
            inset = ax.inset_axes([.70, .54, .28, .35], zorder=15)
            inset.set_facecolor("#ffffff")
            inset.plot(original[:, 0], original[:, 1], color=COLORS["original_sac"], lw=1.2, ls=":")
            inset.axvline(0, color="#aab3bd", lw=.5)
            inset.set_title("Original SAC (not submitted)", fontsize=6, pad=2)
            inset.tick_params(labelsize=5)
            inset.set_xlabel("Forward [m]", fontsize=5, labelpad=0)
            title += f"\nRecovery reference; original SAC end {original[-1, 0]:+.2f}m (inset, unused)"
    else:
        points = xy(frame["raw_xy"])
        ax.plot(points[:, 0], points[:, 1], color=COLORS["raw"] if frame["accepted"] else COLORS["reject"], lw=1.8)
        title = "Original single proposed path"
    if frame["executed_xy"]:
        executed = xy(frame["executed_xy"])
        ax.plot(executed[:, 0], executed[:, 1], color=COLORS["chosen"], lw=1.4, ls=":", zorder=8)
    xmin, xmax = float(points[:, 0].min()), float(points[:, 0].max())
    span = max(xmax - min(0, xmin), .1)
    ax.set_xlim(min(0, xmin) - span*.02, xmax + span*.18)
    padding = .15 if candidates else (.25 if anchor["speed"] < .1 else 1.5)
    ax.set_ylim(min(-padding, float(points[:, 1].min())-.2),
                max(padding, float(points[:, 1].max())+.2))
    ax.set_title(title, loc="left", fontsize=9, pad=6)
    ax.set_xlabel("Forward from proposal anchor [m]", fontsize=8)
    ax.set_ylabel("Left [m]\n(lateral magnified)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=.2)


def draw_frame(evidence, tick):
    episodes = evidence["episodes"]
    has_candidates = any("proposal_candidates" in f for ep in episodes for f in ep["frames"])
    initial = episodes[0]["frames"][0]["ego"]
    origin, yaw = np.asarray(initial["xy"]), initial["yaw"]
    current = [frame_at(ep, tick) for ep in episodes]
    centers = transform([f["ego"]["xy"] for f, _ in current], origin, yaw)
    center = centers.mean(axis=0)
    # Both panels always use the same scale and center, including diverged paths.
    width = max(70.0, float(np.ptp(centers[:, 0])) + 45.0)
    height = max(54.0, float(np.ptp(centers[:, 1])) + 30.0)
    width = max(width, height * 1.25)
    height = width / 1.25
    columns = len(episodes)
    fig = plt.figure(figsize=(7.2 * columns, 11.5 if has_candidates else 9), dpi=100, facecolor="#f4f6f8")
    grid = fig.add_gridspec(
        4 if has_candidates else 3,
        columns,
        height_ratios=(4.4, 2.0, 1.0, .4) if has_candidates else (5.4, 1.15, 0.55),
        left=0.055,
        right=0.975,
        top=0.85,
        bottom=0.12 if has_candidates else 0.10,
        hspace=0.56 if has_candidates else 0.38,
        wspace=0.18,
    )
    fig.text(
        0.055,
        0.96,
        "WAYMAX  /  CLOSED-LOOP PATH COMPARISON",
        weight="bold",
        fontsize=17,
        color="#253549",
    )
    fig.text(
        0.055,
        0.925,
        f"{episodes[0]['scene_id']}  |  {episodes[0]['provider'].removeprefix('fixed_').upper()}  |  t = {tick / 10:.1f} s",
        fontsize=11,
        color="#506070",
    )
    fig.text(
        0.975,
        0.925,
        evidence.get("display_source", "VISUALIZATION PREVIEW  /  not a performance verdict"),
        ha="right",
        fontsize=9,
        color="#6e7884",
    )
    duration = max(len(ep["frames"]) - 1 for ep in episodes) / 10
    max_speed = max(f["ego"]["speed"] for ep in episodes for f in ep["frames"])
    for col, (ep, (frame, held)) in enumerate(zip(episodes, current)):
        ax = fig.add_subplot(grid[0, col], facecolor="#f9fafb")

        def xy(points):
            return transform(points, origin, yaw)

        def line(points, **kwargs):
            if len(points) > 1:
                pts = xy(points)
                ax.plot(pts[:, 0], pts[:, 1], **kwargs)

        ax.add_patch(
            Polygon(
                xy(ep["map"]["corridor"]),
                facecolor="#e3eee7",
                edgecolor="none",
                zorder=0,
            )
        )
        for feature in ep["map"]["lines"]:
            pts = xy(feature["xy"])
            low, high = pts.min(axis=0), pts.max(axis=0)
            if np.any(low > center + [width / 2 + 12, height / 2]) or np.any(
                high < center - [width / 2, height / 2]
            ):
                continue
            edge = feature["kind"] == "road_edge"
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                color="#9ea9b5" if edge else "#c8d0da",
                lw=1.2 if edge else 0.7,
                ls="--" if feature["kind"] == "lane" else "-",
                zorder=1,
            )
        line(ep["map"]["route"], color="#9bb8a6", lw=1.2, ls=":", zorder=2)
        history = ep["frames"][: min(tick + 1, len(ep["frames"]))]
        line([f["ego"]["xy"] for f in history], color=COLORS["actual"], lw=3, zorder=4)
        if frame.get("proposal_candidates"):
            draw_candidates(ax, frame, xy)
            line(frame["executed_xy"], color=COLORS["chosen"], lw=1.4, ls=":", zorder=8)
        else:
            line(frame["raw_xy"], color=COLORS["raw"] if frame["accepted"] else COLORS["reject"],
                 lw=2, ls="--", zorder=5)
            line(frame["executed_xy"], color=COLORS["chosen"], lw=1.7, zorder=6)
        for v in frame["objects"] + [frame["ego"]]:
            is_ego = v is frame["ego"]
            color = (
                COLORS["ego"]
                if is_ego
                else (
                    COLORS["target"]
                    if v["id"] == frame["target_id"]
                    else COLORS["agent"]
                )
            )
            vertices = xy(box(np.asarray(v["xy"]), v["yaw"], v["length"], v["width"]))
            collision = (
                (v["id"] in frame["colliding_ids"])
                if not is_ego
                else bool(frame["colliding_ids"])
            )
            ax.add_patch(
                Polygon(
                    vertices,
                    facecolor=color,
                    edgecolor=COLORS["reject"] if collision else "#ffffff",
                    lw=2 if collision else 0.6,
                    zorder=8 if is_ego else 7,
                )
            )
            if is_ego:
                p = xy([v["xy"]])[0]
                heading = v["yaw"] - yaw
                ax.arrow(
                    *p,
                    2 * np.cos(heading),
                    2 * np.sin(heading),
                    width=0.15,
                    color="white",
                    zorder=9,
                )
        ax.set_xlim(center[0] - width / 2 + 10, center[0] + width / 2 + 10)
        ax.set_ylim(center[1] - height / 2, center[1] + height / 2)
        ax.set_aspect("equal")
        ax.grid(alpha=0.12)
        ax.set_xlabel("Forward from initial heading [m]", fontsize=9)
        if col == 0:
            ax.set_ylabel("Left from initial heading [m]", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_title(ep["label"], loc="left", fontsize=12, fontweight="bold", pad=11)
        outcome = frame["outcome"] or (
            ep["outcome"] if tick >= len(ep["frames"]) - 1 else None
        )
        badge = f"{frame['source']}  |  {frame['ego']['speed']:.2f} m/s"
        if outcome:
            badge += f"  |  {outcome}" + (" [held]" if held else "")
        reason = "\n".join(
            textwrap.wrap(
                frame["reason"]
                + (
                    ": " + ", ".join(frame["violations"]) if frame["violations"] else ""
                ),
                55,
            )
        )
        if frame.get("proposal_candidates"):
            center_candidate = frame["proposal_candidates"][0]
            state = frame["candidate_selection"]
            reason += f"\nCenter: {center_candidate['reason']}\nSelected: {state['selected_id'] or 'none (fallback)'}; checked {state['checked_count']}/7"
            if state.get("center_reference", {}).get("source") == "LOW_SPEED_FORWARD_REFERENCE":
                reason += "\nKINEMATIC RESTART REFERENCE (hybrid)"
                if state["center_reference"].get("profile_status", "").startswith("INFEASIBLE"):
                    reason += "\nReference optimizer: INFEASIBLE; check still required"
        ax.text(
            0.025,
            0.975,
            badge + "\n" + reason,
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            color="#ad3545" if frame["source"] in ("BRAKE", "EMERGENCY") else "#253549",
            bbox=dict(
                boxstyle="round,pad=.5",
                facecolor="white",
                alpha=0.94,
                edgecolor="#dde3e9",
            ),
            zorder=12,
        )
        if has_candidates:
            draw_candidate_detail(fig.add_subplot(grid[1, col]), ep, frame)
        metrics = fig.add_subplot(grid[2 if has_candidates else 1, col])
        times = [f["time_s"] for f in history]
        metrics.plot(
            times, [f["ego"]["speed"] for f in history], color=COLORS["ego"], lw=1.8
        )
        for f in history[1:]:
            if f["source"] in ("BRAKE", "EMERGENCY"):
                metrics.axvspan(
                    f["time_s"] - 0.1, f["time_s"], color=COLORS["brake"], alpha=0.13
                )
        metrics.axvline(tick / 10, color="#7c8794", lw=0.8)
        metrics.set_xlim(0, max(duration, 0.1))
        metrics.set_ylim(0, max(max_speed * 1.15, 1))
        metrics.set_ylabel("m/s", fontsize=8)
        metrics.grid(alpha=0.15)
        metrics.tick_params(labelsize=8)
        strip = fig.add_subplot(grid[3 if has_candidates else 2, col])
        for f in history[1:]:
            strip.broken_barh(
                [(f["time_s"] - 0.1, 0.1)],
                (0, 1),
                facecolors=COLORS["actual"] if f["accepted"] else COLORS["reject"],
            )
        strip.set_xlim(0, max(duration, 0.1))
        strip.set_ylim(0, 1)
        strip.set_yticks([])
        strip.set_xlabel("Simulation time [s]  /  proposal acceptance", fontsize=8)
        strip.tick_params(labelsize=8)
    handles = [
        Line2D([0], [0], color=COLORS[c], lw=2, ls=ls, label=label)
        for c, ls, label in (
            ("actual", "-", "Actual ego trail"),
            ("raw", "--", "Accepted proposal"),
            ("reject", "--", "Rejected proposal"),
            ("chosen", "-", "Selected control path"),
            ("brake", "-", "Braking (speed-chart shading)"),
        )
    ]
    if has_candidates:
        handles.extend([
            Line2D([0], [0], color=COLORS["candidate"], lw=1.2, ls="--", label="Defined candidate / not checked"),
            Line2D([0], [0], color=COLORS["selected_candidate"], lw=3.2, label="Selected fan path (first valid)"),
        ])
        if any("original_sac_xy" in f for ep in episodes for f in ep["frames"]):
            handles.append(Line2D([0], [0], color=COLORS["original_sac"], lw=1.3,
                                  ls=":", label="Unsubmitted SAC (separate inset)"))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.032),
        ncol=4 if has_candidates else 5,
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.5,
        0.017,
        "Vehicles: blue = ego, gray = logged actors, gold = FOLLOW target. Proposals are from the preceding control tick.",
        ha="center",
        fontsize=8,
        color="#647182",
    )
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    return image


def render_ticks(evidence, stride=1):
    require_comparable(evidence["episodes"])
    length = max(len(ep["frames"]) for ep in evidence["episodes"])
    ticks = selected_ticks(length, stride)
    # Do not skip a one-tick recovery decision when downsampling the movie.
    events = set(ticks)
    for episode in evidence["episodes"]:
        previous = None
        for frame in episode["frames"]:
            selection = frame.get("candidate_selection")
            if selection is not None:
                state = (selection["selected_id"], selection["checked_count"], frame["source"])
                if state != previous:
                    events.add(frame["tick"])
                previous = state
    return sorted(events)


def render(evidence, output, stride=1, progress_callback=None):
    ticks = render_ticks(evidence, stride)
    length = max(len(ep["frames"]) for ep in evidence["episodes"])
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    frames = []
    palette = None
    fan = any("proposal_candidates" in f for ep in evidence["episodes"] for f in ep["frames"])
    for tick in ticks:
        frame = draw_frame(evidence, tick)
        if tick == ticks[-1]:
            frame.save(output.with_suffix(".png"))
        if fan:
            if palette is None:
                # Keep semantic line colors stable, even when a thin selected
                # path occupies too few pixels for adaptive quantization.
                palette = frame.quantize(colors=240)
                table = palette.getpalette()[:240*3]
                reserved = [tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
                            for color in COLORS.values()]
                reserved += [(255,255,255)] * (16-len(reserved))
                palette.putpalette(table + [value for color in reserved for value in color])
            frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
        else:
            frames.append(frame.quantize(colors=128))
        if progress_callback is not None:
            progress_callback(len(frames), len(ticks))
    # Physical time remains 1x even when rendering every Nth simulation tick.
    durations = [(b - a) * 100 for a, b in zip(ticks, ticks[1:])] + [1500]
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
        optimize=False,
    )
    return dict(
        frames=len(frames),
        simulation_duration_s=(length - 1) * 0.1,
        playback="1x plus 1.5 s final hold",
        dimensions=frames[0].size,
    )
