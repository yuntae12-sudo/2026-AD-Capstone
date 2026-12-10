import numpy as np
from autonav.planning.references.sac_lateral_physics import tangential_jerk_linearization


def test_tangential_jerk_gradient_matches_independent_finite_differences():
    rng=np.random.default_rng(73)
    vx=rng.uniform(.1,10,40);ax=rng.normal(size=40);jx=rng.normal(size=40)
    matrices=tuple(rng.normal(scale=.1,size=(40,30)) for _ in range(3))
    y=rng.normal(size=30)
    vy,ay,jy=[m@y for m in matrices]
    value,jac=tangential_jerk_linearization(vx,ax,jx,vy,ay,jy,matrices)
    def actual(y):
        vy,ay,jy=[m@y for m in matrices]
        speed=np.hypot(vx,vy)
        return (ax*ax+ay*ay+vx*jx+vy*jy)/speed-(vx*ax+vy*ay)**2/speed**3
    np.testing.assert_allclose(value,actual(y))
    for i in range(30):
        delta=np.eye(30)[i]*1e-6
        np.testing.assert_allclose(jac[:,i],(actual(y+delta)-actual(y-delta))/2e-6,atol=2e-8)
