"""Compatibility module for the approved scene split registry."""
import importlib, sys
_module=importlib.import_module("autonav.scenarios.supplemental_evaluation")
globals().update({k:v for k,v in vars(_module).items() if not k.startswith("__")})
sys.modules[__name__]=_module
