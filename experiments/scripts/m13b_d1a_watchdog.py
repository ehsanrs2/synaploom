"""Linux generated-service guard. No Torch import, data path or arbitrary command."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time
import uuid


def now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def ticks(pid):
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])


def boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def reservation(origin, duration_ms):
    pid = os.getpid()
    return dict(owner=pid, ticks=ticks(pid), boot=boot(), origin=origin,
                deadline=origin + duration_ms * 1_000_000)


def admit(record):
    if (record["boot"] != boot() or not record["origin"] <= now() < record["deadline"]
            or ticks(record["owner"]) != record["ticks"]):
        raise RuntimeError("stale reservation")


def guard(root, case):
    token = root.name
    if uuid.UUID(token).hex != token:
        raise ValueError("invalid service token")
    unit = "synaploom-generated-" + token + ".service"
    group = Path("/proc/self/cgroup").read_text().strip().removeprefix("0::")
    if not group.endswith("/" + unit) or not os.getenv("INVOCATION_ID"):
        raise RuntimeError("dedicated transient unit required")
    record = json.loads((root / "start").read_bytes())
    if record["unit"] != unit or record["case"] != case:
        raise ValueError("service mismatch")
    owner = os.pidfd_open(record["owner"])
    kill = os.open("/sys/fs/cgroup" + group + "/cgroup.kill", os.O_WRONLY)
    admit(record)
    fd = os.open(root / "guard", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(str(os.getpid()))
        f.flush()
        os.fsync(f.fileno())
    if case == "cpu-hang":
        command = [sys.executable, "-I", "-c",
                   "import os,time,pathlib,sys; os.setsid(); pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)",
                   str(root / "alive")]
    else:
        script = Path(__file__).with_name("m13b_d1a_generated_cuda.py")
        command = [sys.executable, "-I", str(script), "--worker", case, token]
    admit(record)
    abort = root / "abort"
    if abort.exists() or select.select([owner], [], [], 0)[0]:
        raise RuntimeError("owner exited")
    child = subprocess.Popen(command)
    while child.poll() is None:
        left = (record["deadline"] - now()) / 1e9
        if left <= 0 or abort.exists() or select.select([owner], [], [], min(.02, left))[0]:
            os.write(kill, b"1")
            raise RuntimeError("group termination returned")
    return child.returncode


if __name__ == "__main__":
    sys.exit(guard(Path(sys.argv[1]), sys.argv[2]))
