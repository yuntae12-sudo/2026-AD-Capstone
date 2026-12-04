"""Preserved KEEP/FOLLOW episode metrics for historical SAC experiments."""
from collections import Counter
import numpy as np


def summarize_episodes(episodes):
    result = {}
    for behavior in ("KEEP", "FOLLOW"):
        rows = [r for r in episodes if r["behavior"] == behavior]
        ticks = sum(r["ticks"] for r in rows)
        if not rows or not ticks:
            continue
        events = sum((Counter(r["events"]) for r in rows), Counter())
        sources = sum((Counter(r["sources"]) for r in rows), Counter())
        tracking_count = sum(r["tracking_count"] for r in rows)
        result[behavior] = dict(
            episodes=len(rows),
            ticks=ticks,
            success_rate=sum(r["outcome"] == "ROUTE_GOAL" for r in rows) / len(rows),
            collision_rate=sum("COLLISION" in r["events"] for r in rows) / len(rows),
            offroad_rate=sum("OFFROAD" in r["events"] for r in rows) / len(rows),
            mean_return=float(np.mean([r["return_training"] for r in rows])),
            mean_episode_ticks=ticks / len(rows),
            raw_rejection_rate=1 - sum(r["accepted"] for r in rows) / ticks,
            braking_intervention_rate=(sources["BRAKE"] + sources["EMERGENCY"]) / ticks,
            stationary_fraction=sum(r["stationary_ticks"] for r in rows) / ticks,
            tracking_position_rms=(
                (sum(r["tracking_position_squared"] for r in rows) / tracking_count)
                ** 0.5
                if tracking_count
                else None
            ),
            tracking_samples=tracking_count,
            sources=dict(sources),
            events=dict(events),
            outcomes=dict(Counter(r["outcome"] for r in rows)),
        )
    return result
