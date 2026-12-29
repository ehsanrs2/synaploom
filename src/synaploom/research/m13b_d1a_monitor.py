"""Private host telemetry for D1-A. No driver configuration or process signalling."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import xml.etree.ElementTree as ET


def now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def identity(pid):
    fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    return f"{pid}/{int(fields[19])}"


def snapshot():
    raw = subprocess.check_output(["nvidia-smi", "-q", "-x", "-i", "0"], timeout=1)
    gpu, = ET.fromstring(raw).findall("gpu")
    if (gpu.findtext("product_name") != "NVIDIA GeForce RTX 3060"
            or gpu.findtext("display_active") != "Enabled"):
        raise ValueError("device or display changed")

    def number(node, key, unit):
        value, suffix = node.findtext(key).split()
        if suffix != unit or int(value) < 0:
            raise ValueError("bad telemetry")
        return int(value)

    graphics, compute = {}, []
    processes = gpu.find("processes")
    if (processes.text or "").strip():
        raise ValueError("unknown inventory")
    for item in processes:
        pid = int(item.findtext("pid"))
        kind = item.findtext("type")
        if kind == "G":
            graphics[identity(pid)] = number(item, "used_memory", "MiB")
        elif kind == "C":
            compute.append(pid)
        else:
            raise ValueError("unknown context")
    return dict(uuid=gpu.findtext("uuid"), graphics=graphics, compute=compute,
                temp=number(gpu, "temperature/gpu_temp", "C"),
                free=number(gpu, "fb_memory_usage/free", "MiB"),
                util=number(gpu, "utilization/gpu_util", "%"))


def violation(base, row, allowed, busy, initial=False):
    if row["uuid"] != base["uuid"]:
        return "device"
    if not set(row["compute"]) <= allowed:
        return "foreign_compute"
    if (not row["graphics"] or not row["graphics"].keys() <= base["graphics"].keys()
            or sum(row["graphics"].values()) > sum(base["graphics"].values()) + 512):
        return "graphics"
    if row["free"] < (8192 if initial else 2048) or row["temp"] >= 80:
        return "headroom"
    if busy >= 3 or (initial and row["util"] > 40):
        return "idle_load"
    if row["gap_ns"] > 3_000_000_000 or abs(row["offset_ns"] - base["offset_ns"]) > 100_000_000:
        return "monitor_gap_or_suspend"
    return None


class Monitor:
    def __init__(self, root, expected_uuid):
        self.root = root
        self.expected_uuid = expected_uuid
        self.hasher = sha256()
        self.samples = 0
        self.base = self.unit = self.worker = self.fault = None
        self.last = now()
        self.busy = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def _allowed(self, row):
        if not self.unit:
            return set()
        allowed = set()
        for pid in row["compute"]:
            if self.worker and identity(pid) != self.worker:
                continue
            group = Path(f"/proc/{pid}/cgroup").read_text().strip()
            if group.endswith("/" + self.unit):
                allowed.add(pid)
        return allowed

    def bind(self, unit, worker=None):
        with self.lock:
            self.check()
            self.unit, self.worker = unit, worker

    def check(self):
        if self.fault or now() - self.last > 3_000_000_000:
            self.fault = self.fault or "monitor_lost"
            raise RuntimeError(self.fault)

    def sample(self):
        with self.lock:
            self.check()
            try:
                if self.inhibitor.poll() is not None:
                    raise RuntimeError("inhibitor lost")
                row = snapshot()
                stamp = now()
                row.update(boottime_ns=stamp, gap_ns=stamp-self.last,
                           offset_ns=stamp-time.monotonic_ns(), unit=self.unit)
                self.busy = self.busy + 1 if not self.unit and row["util"] > 40 else 0
                first = self.base is None
                if first:
                    self.base = dict(row, uuid=self.expected_uuid)
                reason = violation(self.base, row, self._allowed(row), self.busy, first)
                self.fault = self.fault or reason
                line = json.dumps(dict(row, fault=self.fault), sort_keys=True) + "\n"
                self.log.write(line)
                self.log.flush()
                os.fsync(self.log.fileno())
                self.hasher.update(line.encode("ascii"))
                self.samples += 1
                self.last = stamp
                self.check()
            except Exception:
                self.fault = self.fault or "telemetry_loss"
                raise

    def _loop(self):
        while not self.stop.wait(.7):
            try:
                self.sample()
            except Exception:
                return

    def __enter__(self):
        self.log = os.fdopen(os.open(self.root / "telemetry", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w")
        try:
            self.inhibitor = subprocess.Popen(
                ["systemd-inhibit", "--what=sleep:idle", "--mode=block", "--who=SynapLoom",
                 "--why=D1A", "/bin/sh", "-c", "echo ready; exec cat >/dev/null"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            import select
            if (not select.select([self.inhibitor.stdout], [], [], 2)[0]
                    or self.inhibitor.stdout.readline() != b"ready\n"):
                raise RuntimeError("sleep block unavailable")
            self.sample()
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            return self
        except BaseException:
            self._close()
            raise

    def _close(self):
        self.stop.set()
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join(2)
            if self.thread.is_alive():
                self.fault = "monitor_not_stopped"
        if hasattr(self, "inhibitor"):
            self.inhibitor.stdin.close()
            if self.inhibitor.wait(timeout=2) != 0:
                self.fault = "inhibitor_failed"
            self.inhibitor.stdout.close()
        self.log.close()

    def verify_log(self):
        with (self.root / "telemetry").open("rb") as stream:
            from hashlib import file_digest
            actual = file_digest(stream, "sha256").hexdigest()
        if not self.samples or self.hasher.hexdigest() != actual:
            raise ValueError("telemetry damaged")
        return actual

    def __exit__(self, kind, value, tb):
        try:
            if kind is None:
                self.sample()
        finally:
            self._close()
        self.check()
