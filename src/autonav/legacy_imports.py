"""Preserve old module identities without copying algorithm implementations."""
import importlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys

_MODULES = json.loads(Path(__file__).with_name("_legacy_modules.json").read_text())


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        module = importlib.import_module(self.target)
        self.canonical_spec = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = self.canonical_spec


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        canonical = _MODULES.get(fullname)
        if canonical is None or fullname == "src":
            return None
        spec = importlib.util.find_spec(canonical)
        package = spec.submodule_search_locations is not None
        loader = _PackageLoader(canonical) if package else _AliasLoader(canonical)
        return importlib.util.spec_from_loader(fullname, loader, is_package=package)


class _PackageLoader(importlib.abc.Loader):
    """Keep old child names from overwriting canonical package attributes.

    For example, src.policies.ppo maps to decision.ppo.its_merge, so aliasing
    its parent object would incorrectly replace decision.ppo itself.
    Leaf modules/classes still use the exact canonical objects.
    """
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        canonical = importlib.import_module(self.target)
        module.__getattr__ = lambda name: getattr(canonical, name)
        module.__file__ = canonical.__file__


def install():
    if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())
