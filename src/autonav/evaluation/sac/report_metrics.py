"""Read-only report parsing, episode aggregates and display curve buckets.

Standard library only; web and video consumers share these exact calculations.
"""
from collections import Counter
import json
import math
from pathlib import Path

def read_json(path):
    try:
        data = json.loads(Path(path).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def summarize(episodes):
    ticks = sum(e["ticks"] for e in episodes)
    outcomes = Counter(e["outcome"] for e in episodes)
    return dict(episodes=len(episodes), scenes=len({e["scene_id"] for e in episodes}),
                ticks=ticks, outcomes=dict(outcomes),
                success_rate=outcomes["ROUTE_GOAL"] / len(episodes) if episodes else None,
                collision_rate=outcomes["COLLISION"] / len(episodes) if episodes else None,
                **{k: sum(e[k] for e in episodes) / ticks if ticks else None
                   for k in ("rejected", "braking", "stationary")},
                mean_return=math.fsum(e["return_training"] for e in episodes) / len(episodes)
                if episodes else None)


def curve(path, limit=250):
    """Bucket means over complete JSONL rows; incomplete trailing writes are ignored."""
    keys = ("actor_loss", "q1_loss", "q2_loss", "alpha", "actor_q1_abs_max", "target_abs_max")
    rows = []
    try:
        with Path(path).open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                try:
                    row = json.loads(line)
                    if isinstance(row, dict) and isinstance(row.get("update"), (int, float)):
                        rows.append(row)
                except ValueError:
                    continue
    except OSError:
        pass
    width = max(1, math.ceil(len(rows) / limit))
    points = []
    for start in range(0, len(rows), width):
        batch = rows[start:start + width]
        point = {"update": batch[-1]["update"]}
        for key in keys:
            values = [r[key] for r in batch if isinstance(r.get(key), (int, float))
                      and math.isfinite(r[key])]
            point[key] = math.fsum(values) / len(values) if values else None
        points.append(point)
    return dict(points=points, rows=len(rows), bucket_size=width)
