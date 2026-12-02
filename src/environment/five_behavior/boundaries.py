"""Legal crossing extent across WOMD boundary feature fragments."""


def continuous_dashed_end(boundaries, index, neighbor_end):
    """Extend only through touching/overlapping broken-white intervals.

    Unknown/solid markings stop the crossing even when a dashed feature overlaps
    them. An uncovered index gap is never inferred to be a dashed boundary.
    The caller still checks physical merge topology, mapped road and traffic.
    """
    bounds = tuple(boundaries)
    covering = [b for b in bounds if b.lane_start_index <= index <= b.lane_end_index]
    if not covering or any(int(b.boundary_type) != 1 for b in covering):
        return index
    limit = max(index, int(neighbor_end))
    for b in bounds:
        if int(b.boundary_type) != 1 and b.lane_end_index >= index:
            limit = min(limit, max(index, int(b.lane_start_index)))
    reach = index
    while True:
        extended = max([reach] + [min(limit, int(b.lane_end_index)) for b in bounds
            if int(b.boundary_type) == 1 and b.lane_start_index <= reach <= b.lane_end_index])
        if extended == reach:
            return reach
        reach = extended
