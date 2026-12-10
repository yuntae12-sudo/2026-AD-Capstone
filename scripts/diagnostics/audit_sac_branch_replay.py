#!/usr/bin/env python3
"""Audit saved replay lineage with an explicit terminal-retention sampling mode."""
import argparse
import hashlib
import json
from pathlib import Path
from autonav.evaluation.sac import branch_audit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--terminal-retention", action="store_true", help="require the original terminal-retention sampling identity")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = branch_audit.audit(args.directory, args.manifest, terminal_retention=args.terminal_retention)
    result["audit_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["implementation_sha256"] = hashlib.sha256(Path(branch_audit.__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))
