from types import SimpleNamespace
import pytest
from autonav.environment.five_behavior.boundaries import continuous_dashed_end


def boundary(start, end, kind=1):
    return SimpleNamespace(lane_start_index=start, lane_end_index=end, boundary_type=kind)


@pytest.mark.parametrize('bounds,index,end,expected', [
    ([boundary(0,422), boundary(422,546)],417,600,546),
    ([boundary(422,546), boundary(0,422)],417,600,546),
    ([boundary(0,422), boundary(420,546)],417,600,546),
    ([boundary(0,422), boundary(423,546)],417,600,422),
    ([boundary(0,422), boundary(422,546)],417,450,450),
    ([boundary(0,546), boundary(450,500,2)],417,600,450),
    ([boundary(0,546), boundary(450,500,0)],417,600,450),
    ([boundary(0,546), boundary(400,500,2)],417,600,417),
    ([boundary(450,546)],417,600,417),
    ([],417,600,417),
])
def test_contiguous_legal_boundary_without_gap_or_solid_crossing(bounds,index,end,expected):
    assert continuous_dashed_end(bounds,index,end)==expected
