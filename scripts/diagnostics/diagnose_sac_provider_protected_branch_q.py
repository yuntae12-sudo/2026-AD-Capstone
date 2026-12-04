#!/usr/bin/env python3
"""Compare a frozen policy at independently audited historical train branch failures."""
import os

os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from autonav.evaluation.sac.diagnostics import select_cases
from autonav.evaluation.sac.policy_diagnostics import main_branch_q


def main():
    from scripts.diagnostics import sac_provider_protected_diagnostic_audit as collection_audit

    main_branch_q(audit=collection_audit.audit,
        audit_file=collection_audit.__file__, entrypoint_file=__file__, description=__doc__)


if __name__ == "__main__":
    main()
