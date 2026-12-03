"""Shared diagnostic case selection; does not initialize JAX or a learner."""

def select_cases(rows):
    """First actually terminal branch per provider, selected without any Q values."""
    selected = {}
    for i, row in enumerate(rows):
        if (row["lineage"]["kind"] == "failure_branch"
                and row["terminal_reason"] in ("COLLISION", "OFFROAD")
                and (row["terminated"] or row["truncated"])):
            selected.setdefault(row["provider"], i)
    if not selected:
        raise ValueError("no actual terminal branch cases")
    if not set(selected) <= {"fixed_keep", "fixed_follow"}:
        raise ValueError("initial diagnostic is KEEP/FOLLOW only")
    return selected
