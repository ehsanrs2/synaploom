"""Emit full-width CPU model identity only; no dataset or GPU command."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch
import synaploom.research.m13b_d1a_artifact_admission as admission
from synaploom.research.m13b_d1a_actual_cpu_training_path import source_inventory


ROOT = Path(__file__).resolve().parents[2]


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args],
                                   text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-only", action="store_true", required=True)
    args = parser.parse_args()
    if not args.model_only:
        parser.error("only model identity mode supported")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("tracked checkout must be clean")
    expected = ROOT / "src/synaploom/research/m13b_d1a_artifact_admission.py"
    if Path(admission.__file__).resolve() != expected.resolve():
        raise RuntimeError("runtime import is outside checked source")
    before = source_inventory()
    commit, tree = git("rev-parse","HEAD"),git("rev-parse","HEAD^{tree}")
    result = admission.fullwidth_model_candidate()
    if (source_inventory()!=before or git("rev-parse","HEAD")!=commit
            or git("status","--porcelain","--untracked-files=no")):
        raise RuntimeError("local source changed during model identity check")
    result.update({
        "source_commit_observed":commit,
        "source_tree_observed":tree,
        "source_py_inventory":before,
        "uv_lock_sha256":sha256((ROOT/"uv.lock").read_bytes()).hexdigest(),
        "runtime":{"python":sys.version,"platform":platform.platform(),
                   "torch":str(torch.__version__),
                   "torch_cuda_build":torch.version.cuda,
                   "torch_build_config":torch.__config__.show()},
        "source_authenticated":False,
        "runtime_frozen":False,
        "final_protocol_frozen":False,
    })
    result["record_sha256"]=admission._digest(result)
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
