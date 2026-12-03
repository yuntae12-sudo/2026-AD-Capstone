#!/usr/bin/env python3
"""Compatibility entrypoint; implementation: scripts/visualization/visualize_sac_waymax.py."""
import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module('scripts.visualization.visualize_sac_waymax', run_name="__main__")
else:
    _implementation = importlib.import_module('scripts.visualization.visualize_sac_waymax')
    globals().update({k: v for k, v in vars(_implementation).items() if not k.startswith("__")})
    sys.modules[__name__] = _implementation
