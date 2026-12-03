"""Compatibility for old source imports; new code imports autonav directly.

Only import names are aliased. Checkpoint/source hashes are never translated.
Install this checkout with `python -m pip install -e . --no-deps` first.
"""
from autonav.legacy_imports import install

install()
