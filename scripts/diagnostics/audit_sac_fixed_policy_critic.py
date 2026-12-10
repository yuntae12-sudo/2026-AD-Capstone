#!/usr/bin/env python3
"""CPU-only audit of fixed-policy critic evaluation, not policy qualification."""

import argparse
from autonav.evaluation.sac.replay_audit import audit_fixed_policy as audit
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.diagnostic, args.source)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "actual_transitions", "complete_rollouts", "draws")}))


if __name__ == "__main__":
    main()
