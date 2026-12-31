"""Opt-in fault injection confined to a fresh generated CPU service."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import uuid

import pytest

pytestmark = pytest.mark.skipif(os.getenv("D1A_LIVE_CPU") != "1", reason="requires user systemd")


@pytest.mark.parametrize("loss", ["before", "after", "deadline", "abort"])
def test_generated_guard(tmp_path, loss):
    script = Path(__file__).resolve().parents[2] / "experiments/scripts/m13b_d1a_watchdog.py"
    root = tmp_path / uuid.uuid4().hex
    root.mkdir(mode=0o700)
    unit = f"synaploom-generated-{root.name}.service"
    owner = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(20)"])
    try:
        g = runpy.run_path(str(script))
        record = g["reservation"](g["now"](), 2000 if loss == "deadline" else 9000)
        record.update(owner=owner.pid, ticks=g["ticks"](owner.pid), unit=unit, case="cpu-hang")
        (root / "start").write_text(json.dumps(record))
        if loss == "before":
            owner.kill()
            owner.wait(timeout=1)
        with subprocess.Popen([
            "systemd-run", "--user", "--quiet", "--wait", "--collect", "--unit=" + unit,
            "-p", "RuntimeMaxSec=12s", "-p", "KillMode=control-group", "--",
            sys.executable, "-I", str(script), str(root), "cpu-hang"
        ]) as service:
            alive = root / "alive"
            if loss == "before":
                assert service.wait(timeout=3) != 0
                assert not alive.exists() and not (root / "guard").exists()
                return
            until = time.monotonic() + 1.5
            while not (alive.exists() and alive.stat().st_size) and time.monotonic() < until:
                time.sleep(.01)
            child = Path("/proc") / str(int(alive.read_text()))
            group = (child / "cgroup").read_text().strip().removeprefix("0::")
            assert group.endswith("/" + unit)
            if loss == "abort":
                (root / "abort").touch()
            if loss == "after":
                owner.kill()
                owner.wait(timeout=1)
            assert service.wait(timeout=4) != 0
            elapsed = (g["now"]() - record["origin"]) / 1e9
            print(loss, elapsed)
            if loss == "deadline":
                assert 2 <= elapsed < 4
            assert not child.exists()
            events = Path("/sys/fs/cgroup" + group + "/cgroup.events")
            assert not events.exists() or "populated 0" in events.read_text()
    finally:
        owner.kill()
        owner.wait(timeout=2)
