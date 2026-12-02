"""Seven deterministic candidates for the explicitly hybrid SAC experiment.

Geometry is a downstream action adapter, not a Gaussian policy sample. The
unchanged full checker must accept a candidate before it can be executed.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FanGeometry:
    base_offsets_m: tuple = (0., -.2, .2, -.4, .4, -.6, .6)
    shape: str = "quintic"
    speed_adaptive: bool = False
    reference_speed_mps: float = 4.
    minimum_scale: float = .1
    acceleration_bias_mps2: tuple = (0., 0., 0., 0., 0., 0., 0.)
    acceleration_bias_speed_limit_mps: float = 4.

    def __post_init__(self):
        offsets = tuple(float(x) for x in self.base_offsets_m)
        biases = tuple(float(x) for x in self.acceleration_bias_mps2)
        if (len(offsets) != 7 or offsets[0] != 0 or len(set(offsets)) != 7
                or len(biases) != 7 or biases[0] != 0
                or not np.isfinite(offsets + biases).all()
                or self.shape not in ("quintic", "septic")
                or type(self.speed_adaptive) is not bool
                or not np.isfinite([self.reference_speed_mps, self.minimum_scale,
                                    self.acceleration_bias_speed_limit_mps]).all()
                or self.reference_speed_mps <= 0 or not 0 < self.minimum_scale <= 1
                or self.acceleration_bias_speed_limit_mps <= 0):
            raise ValueError("invalid seven-candidate fan geometry")
        object.__setattr__(self, "base_offsets_m", offsets)
        object.__setattr__(self, "acceleration_bias_mps2", biases)

    def definition(self, speed):
        if not np.isfinite(speed) or speed < 0:
            raise ValueError("finite nonnegative speed required")
        scale = min(1., max(self.minimum_scale, (speed / self.reference_speed_mps)**2)) if self.speed_adaptive else 1.
        biases = self.acceleration_bias_mps2 if speed < self.acceleration_bias_speed_limit_mps else (0.,) * 7
        return dict(shape=self.shape, scale=scale,
                    lateral_offsets_m=[x * scale for x in self.base_offsets_m],
                    acceleration_bias_mps2=list(biases))

    def deltas(self, yaw, speed):
        if not np.isfinite(yaw):
            raise ValueError("finite body yaw required")
        definition = self.definition(speed)
        q = np.arange(1, 31, dtype=np.float64) / 30
        shape = (10*q**3 - 15*q**4 + 6*q**5 if self.shape == "quintic"
                 else 35*q**4 - 84*q**5 + 70*q**6 - 20*q**7)
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        normal = np.array([-forward[1], forward[0]])
        offsets = np.asarray(definition["lateral_offsets_m"])
        biases = np.asarray(definition["acceleration_bias_mps2"])
        delta = offsets[:, None, None] * shape[None, :, None] * normal
        delta += .5 * biases[:, None, None] * (q[None, :, None]*3.)**2 * forward
        return delta, definition

    def expand(self, center_xy, yaw, speed):
        center = np.asarray(center_xy, np.float64)
        if center.shape != (30, 2) or not np.isfinite(center).all():
            raise ValueError("finite future 30x2 center required")
        delta, definition = self.deltas(yaw, speed)
        return center[None] + delta, definition
