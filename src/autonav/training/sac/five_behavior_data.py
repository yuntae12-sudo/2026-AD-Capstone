"""Compatibility exports for configuration, scene loading and provenance."""
from autonav.paths import repository_root
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np

from autonav.contracts.planning import Maneuver, to_wire
from autonav.provenance import file_hash

ROOT = repository_root()
MODES = tuple(m.value for m in Maneuver)

from autonav.io import read_json
from autonav.io import write_json
from autonav.scenarios.five_behavior_manifest import NativeScenes
from autonav.scenarios.five_behavior_manifest import reset_selected
from autonav.training.sac.configuration import load_configuration
from autonav.training.sac.provenance import traffic_semantics
from autonav.training.sac.provenance import experiment_versions
