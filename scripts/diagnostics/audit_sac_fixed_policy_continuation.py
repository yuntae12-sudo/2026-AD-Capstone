#!/usr/bin/env python3
"""Audit frozen-policy diagnostic continuation, including inherited cutoffs."""

import argparse
from autonav.evaluation.sac.replay_audit import audit_continuation as audit
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("diagnostic", "parent", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.diagnostic, args.parent, args.source)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "total_critic_steps", "new_actual_transitions", "new_draws")}))


if __name__ == "__main__":
    main()
