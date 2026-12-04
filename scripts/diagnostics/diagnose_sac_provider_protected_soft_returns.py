#!/usr/bin/env python3
"""Read-only refresh/retention policy returns at preselected actual train states.

Condition on the model's mean first action, then use its original stochastic
Policy through the contract terminal boundary. Small MC samples estimate a
policy return; they are not exact expected Q targets or independent test scenes."""
import os

os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from autonav.evaluation.sac.diagnostics import discounted_terms
from autonav.evaluation.sac.policy_diagnostics import main_soft_returns


def main():
    from scripts.diagnostics import sac_provider_protected_diagnostic_audit as collection_audit

    main_soft_returns(audit=collection_audit.audit,
        audit_file=collection_audit.__file__, entrypoint_file=__file__, description=__doc__)


if __name__ == "__main__":
    main()
