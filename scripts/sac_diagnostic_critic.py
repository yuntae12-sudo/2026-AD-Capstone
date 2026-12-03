"""Compatibility module; implementation is in autonav.planning.sac.critic_factory."""
import importlib as _importlib
import sys as _sys
_module = _importlib.import_module("autonav.planning.sac.critic_factory")
globals().update({k:v for k,v in vars(_module).items() if not k.startswith("__")})
_sys.modules[__name__] = _module
