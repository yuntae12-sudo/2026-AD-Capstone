"""Compatibility module; implementation is in autonav.planning.interpolation."""
import importlib as _importlib
import sys as _sys
_module = _importlib.import_module("autonav.planning.interpolation")
globals().update({k:v for k,v in vars(_module).items() if not k.startswith("__")})
_sys.modules[__name__] = _module
