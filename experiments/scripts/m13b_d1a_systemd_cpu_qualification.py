"""Manual owner-host qualification of the fixed CPU-only systemd process tree.

This script starts one disposable transient user service. It never imports
torch, opens project data, draws seeds, trains, queries CUDA or launches science.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from synaploom.research import m13b_d1a_systemd_cpu_supervisor as supervisor


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--confirm-cpu-only", action="store_true", required=True)
    args = parser.parse_args(argv)
    output = args.output_root.expanduser()
    if output.resolve().is_relative_to(ROOT):
        parser.error("evidence must be outside the Git checkout")
    if output.exists() or output.is_symlink():
        parser.error("output root must be a new path")
    if not output.parent.is_dir():
        parser.error("output parent must already exist")
    readiness = supervisor.preflight()
    print(json.dumps({"preflight": readiness}, sort_keys=True))
    if readiness["status"] != "READY":
        return 2
    report = supervisor.run_fixture(output)
    print(json.dumps(report, sort_keys=True))
    return 0 if report.get("qualification_pass") else 2


if __name__ == "__main__":
    raise SystemExit(main())
