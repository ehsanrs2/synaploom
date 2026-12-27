"""Opt-in generated RTX 3060 fault injection. Run one boundary at a time."""
import os
from contextlib import ExitStack
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import uuid

import pytest


# This shim is installed next to a private, byte-identical copy of the guard.
# Its worker deliberately hangs at one exact boundary. No study entry point.
SHIM = """
import os, runpy, sys, time
from torch.optim.optimizer import register_optimizer_step_post_hook

worker = runpy.run_path(SCRIPT)
namespace = worker["main"].__globals__
root = worker["ROOT"] / sys.argv[-1]

def hang(*args):
    worker["io"]._write_new(root, "pending", {"phase": PHASE, "pid": os.getpid()})
    os.link(root / "pending", root / "boundary")
    worker["io"]._sync_dir(root)
    time.sleep(120)
    raise RuntimeError("guard did not stop worker")

if PHASE == "allocated":
    def allocate():
        worker["_allocate"]()
        hang()
    namespace["_allocate"] = allocate
else:
    register_optimizer_step_post_hook(hang)
worker["main"]()
"""


@pytest.mark.skipif(os.getenv("D1A_CUDA_LOSS") not in ("allocated", "optimizer"),
                    reason="requires explicit engineering GPU allocation")
def test_owner_loss(tmp_path):
    phase = os.environ["D1A_CUDA_LOSS"]
    script = Path(__file__).resolve().parents[2] / "experiments/scripts/m13b_d1a_generated_cuda.py"
    probe = runpy.run_path(str(script))
    io, host, guard = probe["io"], probe["host"], probe["guard"]
    base = probe["ROOT"]
    probe["journal"]._private(base)
    assert host.preflight()["status"] == "READY"
    with io._lock(base):
        assert not probe["_gpu_pids"]()
        root = base / uuid.uuid4().hex
        root.mkdir(mode=0o700)
        io._sync_dir(base)
        unit = "synaploom-generated-" + root.name + ".service"
        arm = "fixed_sparse_mlp"
        copied = Path(shutil.copyfile(probe["GUARD"], tmp_path / probe["GUARD"].name))
        (tmp_path / script.name).write_text(f"SCRIPT={str(script)!r}\nPHASE={phase!r}\n" + SHIM)
        probe["_launch"].__globals__["GUARD"] = copied
        owner = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(40)"])
        origin = guard.now()
        try:
            record = guard.reservation(origin, 30000)
            record.update(owner=owner.pid, ticks=guard.ticks(owner.pid), unit=unit, case=arm,
                          fault=phase, guard_sha256=host._sha(copied.read_bytes()))
            io._write_new(root, "start", record)
            with ExitStack() as stack:
                service = stack.enter_context(probe["_launch"](root, arm, unit))
                stack.callback(owner.kill)
                while not (root / "boundary").exists() and service.poll() is None:
                    time.sleep(probe["_remaining"](origin + 25_000_000_000, .02))
                marker, _ = io._read(root, "boundary")
                pid = marker["pid"]
                assert marker["phase"] == phase and probe["_gpu_pids"]() == {pid}
                group = host._show("systemctl", unit)["ControlGroup"]
                assert host._valid_cgroup_path(group) and group.endswith("/" + unit)
                pids = {int(x) for x in Path("/sys/fs/cgroup" + group + "/cgroup.procs").read_text().split()}
                assert pids == {pid, int((root / "guard").read_text())}
                identities = [dict(pid=p, start_ticks=host._proc_start_ticks(p)) for p in pids]
                assert all(i["start_ticks"] for i in identities)
                io._write_new(root, "observed", dict(group=group, identities=identities))
                killed = guard.now()
                owner.kill()
                owner.wait(timeout=1)
                assert service.wait(timeout=4) != 0
                assert host._wait_release(group, identities, time.monotonic() + 2)[0]
                assert not probe["_gpu_pids"]()
                elapsed = guard.now() - killed
                assert elapsed < 5_000_000_000 and guard.now() < record["deadline"]
                io._write_new(root, "blocked", dict(released=True, latency_ns=elapsed))
                print(root.name, phase, elapsed)
        finally:
            owner.kill()
            owner.wait(timeout=2)
