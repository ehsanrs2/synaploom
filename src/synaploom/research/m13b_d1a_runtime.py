"""Common CPU-only executable and loaded-origin checks."""
from hashlib import sha256
import importlib.metadata
import os
from pathlib import Path
import platform
import sys
import torch

ROOT = Path(__file__).resolve().parents[3]


def import_paths(inventory: dict[str, str]) -> dict[str, str]:
    """Bind every loaded package name to its own tracked source location."""
    source_root = ROOT / "src/synaploom"
    paths = {}
    for name, module in tuple(sys.modules.items()):
        if name == "synaploom" or name.startswith("synaploom."):
            parts = name.split(".")[1:]
            expected = "/".join([*parts, "__init__.py"]) if hasattr(module, "__path__") else (
                "/".join(parts) + ".py")
            origin = getattr(getattr(module, "__spec__", None), "origin", None)
            location = getattr(module, "__file__", None)
            if (expected not in inventory or not location or not origin
                    or Path(location).resolve() != source_root/expected
                    or Path(origin).resolve() != source_root/expected):
                raise ValueError("unexpected SynapLoom runtime import location")
            paths[name] = expected
    return paths


def runtime() -> dict:
    # CPU-only package/OS inventory. No CUDA initialization or device queries.
    distributions = sorted(
        (str(d.metadata["Name"]), str(d.version))
        for d in importlib.metadata.distributions() if d.metadata["Name"])
    return {"python": sys.version, "platform": platform.platform(),
            "interpreter_sha256": sha256(Path(sys.executable).read_bytes()).hexdigest(),
            "torch_init_sha256": sha256(Path(torch.__file__).read_bytes()).hexdigest(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "machine": platform.machine(), "torch": str(torch.__version__),
            "torch_cuda_build": torch.version.cuda,
            "torch_build_config": torch.__config__.show(),
            "cpu_threads": torch.get_num_threads(),
            "cpu_affinity_count": len(os.sched_getaffinity(0)),
            "packages": distributions,
            "cuda_visibility_disabled": os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "cuda_initialized": torch.cuda.is_initialized()}
