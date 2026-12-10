"""Original ASMC planning runtime behind a synchronous observation boundary.

This component consumes commands; it does not substitute a behavior policy.
Use one runtime per process: ROS model time is process-global.
"""
import ctypes as C
import json
from pathlib import Path

import yaml


class NativePlanningRuntime:
    def __init__(self, library, configuration):
        self.lib = C.CDLL(str(Path(library).resolve()))
        self.lib.planning_create.argtypes = [C.c_char_p]
        self.lib.planning_create.restype = C.c_void_p
        self.lib.planning_error.restype = C.c_char_p
        self.lib.planning_step.argtypes = [C.c_void_p, C.c_char_p]
        self.lib.planning_step.restype = C.c_char_p
        self.lib.planning_destroy.argtypes = [C.c_void_p]
        self.lib.planning_reference.argtypes = [C.c_void_p, C.c_double, C.POINTER(C.c_double)]
        self.lib.planning_reference_geometry.argtypes = [C.c_void_p]
        self.lib.planning_reference_geometry.restype = C.c_char_p
        self.handle = self.lib.planning_create(json.dumps(configuration, allow_nan=False).encode())
        if not self.handle:
            raise ValueError(self.lib.planning_error().decode())

    def _open(self):
        if not self.handle:
            raise RuntimeError('native planning runtime is closed')

    def step(self, now, *, observation=None, command=None):
        self._open()
        request = dict(now=now)
        if observation is not None:
            request['observation'] = observation
        if command is not None:
            request['command'] = command
        result = self.lib.planning_step(self.handle, json.dumps(request, allow_nan=False).encode())
        if result is None:
            raise ValueError(self.lib.planning_error().decode())
        return yaml.safe_load(result)

    def reference_pose(self, station):
        self._open()
        result = (C.c_double * 4)()
        if self.lib.planning_reference(self.handle, station, result):
            raise ValueError(self.lib.planning_error().decode())
        return tuple(result)

    def close(self):
        if self.handle:
            self.lib.planning_destroy(self.handle)
            self.handle = None

    def reference_geometry(self):
        self._open()
        result=self.lib.planning_reference_geometry(self.handle)
        if result is None:raise ValueError(self.lib.planning_error().decode())
        return yaml.safe_load(result)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
