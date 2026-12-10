"""Compatibility exports for the split trajectory, control and safety modules."""

from dataclasses import dataclass, replace

import numpy as np

from autonav.contracts.planning import ControlCommand, DT, Source, WaypointProposal
from autonav.scenarios.road_geometry import box, overlaps, project, wrap
from autonav.planning.interpolation import current_interpolation, validate_interpolation, knot_derivatives

from autonav.contracts.control import Ego
from autonav.contracts.control import PDMemory
from autonav.contracts.control import TrackingError
from autonav.safety.types import CheckResult
from autonav.planning.trajectory import Trajectory
from autonav.control.vehicle_model import advance
from autonav.control.pd import pd_control
from autonav.control.pd import emergency
from autonav.control.tracking import tracking_error
from autonav.safety.trajectory import SceneObjects
from autonav.safety.trajectory import _scene_check
from autonav.safety.trajectory import _scene_checks
from autonav.safety.trajectory import _following_order
from autonav.safety.trajectory import _reference_kinematics
from autonav.safety.trajectory import _failure_at
from autonav.safety.trajectory import check_trajectory
