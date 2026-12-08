"""One-slot systemd/cgroup CPU fixture qualification; never a science launcher.

The fixture starts exactly one fixed Python parent and one fixed child inside a
transient user service. Both ignore SIGTERM; the child starts a new session.
systemd must terminate the complete service cgroup at RuntimeMaxSec. The
supervisor writes a durable START before dispatch and fails closed after crash.

No user command, model, feature, seed, torch, CUDA, training, score or GPU API is
accepted or imported. All timing values here are engineering-fixture limits,
not approved scientific worker or cleanup budgets.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time
import uuid
from typing import Any

KIND = "M13B_D1A_SYSTEMD_CPU_TREE_QUALIFICATION_V1"
SLOT_ID = "cpu-systemd-tree-probe-0"
RUNTIME_MS = 4000
STARTUP_MS = 5000
STOP_MS = 300
OBSERVE_MS = 8000
MAX_RECORD_BYTES = 65536
UNIT_PREFIX = "synaploom-d1a-cpu-"

_CHILD_CODE = r"""
import json,os,signal,sys,time
signal.signal(signal.SIGTERM,signal.SIG_IGN)
def ticks(pid):
    raw=open("/proc/%d/stat"%pid,"r",encoding="ascii").read()
    fields=raw[raw.rfind(")")+2:].split()
    return int(fields[19])
value={"pid":os.getpid(),"start_ticks":ticks(os.getpid()),
       "session_id":os.getsid(0)}
raw=(json.dumps(value,sort_keys=True,separators=(",",":"))+"\n").encode("ascii")
fd=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
os.write(fd,raw);os.fsync(fd);os.close(fd)
while True: time.sleep(1)
"""

_PARENT_CODE = r"""
import json,os,signal,subprocess,sys,time
signal.signal(signal.SIGTERM,signal.SIG_IGN)
child_marker,ready_marker=sys.argv[1],sys.argv[2]
child=subprocess.Popen([sys.executable,"-I","-S","-c",CHILD_CODE,child_marker],
    stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
    env={"CUDA_VISIBLE_DEVICES":"","PYTHONNOUSERSITE":"1",
         "PYTHONDONTWRITEBYTECODE":"1","PATH":"/usr/bin:/bin"},
    start_new_session=True,close_fds=True)
deadline=time.monotonic()+4
while not os.path.exists(child_marker):
    if child.poll() is not None or time.monotonic()>deadline: os._exit(91)
    time.sleep(.005)
child_value=json.load(open(child_marker,"r",encoding="ascii"))
raw=open("/proc/%d/stat"%os.getpid(),"r",encoding="ascii").read()
fields=raw[raw.rfind(")")+2:].split()
parent={"pid":os.getpid(),"start_ticks":int(fields[19]),
        "session_id":os.getsid(0)}
value={"parent":parent,"child":child_value}
payload=(json.dumps(value,sort_keys=True,separators=(",",":"))+"\n").encode("ascii")
fd=os.open(ready_marker,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
os.write(fd,payload);os.fsync(fd);os.close(fd)
while True: time.sleep(1)
""".replace("CHILD_CODE", repr(_CHILD_CODE))


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       allow_nan=False, ensure_ascii=True) + "\n").encode("ascii")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_new(root: Path, name: str, value: dict[str, Any]) -> str:
    raw = _canonical(value)
    fd = os.open(root / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                 os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    _sync_dir(root)
    return _sha(raw)


def _read_record(root: Path, name: str) -> tuple[dict[str, Any], str]:
    fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError("journal record is not regular")
        raw = source.read(MAX_RECORD_BYTES + 1)
    if len(raw) > MAX_RECORD_BYTES:
        raise ValueError("oversized journal record")
    value = json.loads(raw)
    if type(value) is not dict or _canonical(value) != raw:
        raise ValueError("noncanonical or damaged journal record")
    return value, _sha(raw)


def _lock(root: Path) -> int:
    fd = os.open(root / "session.lock", os.O_RDWR | os.O_CREAT |
                 os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _boottime_ns() -> int:
    if not hasattr(time, "CLOCK_BOOTTIME"):
        raise RuntimeError("CLOCK_BOOTTIME unavailable")
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def _elapsed_ms(origin_ns: int) -> int:
    return (_boottime_ns() - origin_ns + 999_999) // 1_000_000


def _which_required(name: str) -> str:
    value = shutil.which(name)
    if not value or not Path(value).is_absolute():
        raise RuntimeError(f"required executable unavailable: {name}")
    return value


def preflight() -> dict[str, Any]:
    """Read-only host check. It does not start units or inspect a GPU."""
    problems: list[str] = []
    systemd_run = shutil.which("systemd-run")
    systemctl = shutil.which("systemctl")
    if not systemd_run:
        problems.append("systemd-run missing")
    if not systemctl:
        problems.append("systemctl missing")
    cgroup2 = Path("/sys/fs/cgroup/cgroup.controllers").is_file()
    if not cgroup2:
        problems.append("cgroup v2 controller file missing")
    try:
        proc_cgroup = Path("/proc/self/cgroup").read_text(encoding="ascii")
    except OSError:
        proc_cgroup = ""
    if "0::" not in proc_cgroup:
        problems.append("unified cgroup v2 process entry missing")
    if not hasattr(time, "CLOCK_BOOTTIME"):
        problems.append("CLOCK_BOOTTIME missing")
    manager_ready = False
    if systemctl:
        try:
            result = subprocess.run(
                [systemctl, "--user", "show-environment"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=5, check=False)
            manager_ready = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            manager_ready = False
    if not manager_ready:
        problems.append("user systemd manager unavailable")
    return {
        "kind": KIND, "status": "READY" if not problems else "BLOCKED",
        "uid": os.getuid(), "systemd_run": systemd_run,
        "systemctl": systemctl, "cgroup_v2": cgroup2,
        "clock_boottime": hasattr(time, "CLOCK_BOOTTIME"),
        "user_manager_ready": manager_ready, "problems": problems,
        "science_executable": False, "gpu_authorized": False,
    }


def _unit_name() -> str:
    return UNIT_PREFIX + uuid.uuid4().hex + ".service"


def _valid_unit_name(value: Any) -> bool:
    return (type(value) is str and value.startswith(UNIT_PREFIX)
            and value.endswith(".service") and "/" not in value
            and len(value) == len(UNIT_PREFIX) + 32 + len(".service")
            and all(c in "0123456789abcdef"
                    for c in value[len(UNIT_PREFIX):-len(".service")]))


def _systemd_argv(unit: str, child_marker: Path, ready_marker: Path,
                  *, systemd_run: str) -> list[str]:
    """Fixed argv builder; no shell and no caller-provided executable."""
    if not _valid_unit_name(unit):
        raise ValueError("invalid fixture unit name")
    if not Path(sys.executable).is_absolute():
        raise ValueError("Python executable path must be absolute")
    properties = {
        "Type": "exec", "Restart": "no", "KillMode": "control-group",
        "KillSignal": "SIGTERM", "SendSIGKILL": "yes", "FinalKillSignal": "SIGKILL",
        "TimeoutStartSec": f"{STARTUP_MS}ms",
        "RuntimeMaxSec": f"{RUNTIME_MS}ms",
        "TimeoutStopSec": f"{STOP_MS}ms",
        "TimeoutStopFailureMode": "terminate", "NotifyAccess": "none",
        "Delegate": "no", "StandardInput": "null",
        "StandardOutput": "null", "StandardError": "null",
        "WorkingDirectory": "/",
    }
    argv = [systemd_run, "--user", "--quiet", "--no-block", f"--unit={unit}"]
    argv.extend(f"--property={key}={value}" for key, value in properties.items())
    argv.extend([
        "--setenv=CUDA_VISIBLE_DEVICES=",
        "--setenv=PYTHONNOUSERSITE=1",
        "--setenv=PYTHONDONTWRITEBYTECODE=1",
        "--", sys.executable, "-I", "-S", "-c", _PARENT_CODE,
        str(child_marker), str(ready_marker),
    ])
    return argv


def _show(systemctl: str, unit: str) -> dict[str, str]:
    properties = (
        "InvocationID", "ControlGroup", "ActiveState", "SubState",
        "Result", "ExecMainCode", "ExecMainStatus",
    )
    argv = [systemctl, "--user", "show", "--no-pager"]
    argv.extend(f"--property={name}" for name in properties)
    argv.append(unit)
    try:
        result = subprocess.run(argv, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", timeout=3, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if result.returncode != 0:
        return {}
    parsed: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            parsed[key] = value
    return parsed


def _valid_cgroup_path(value: str) -> bool:
    uid = os.getuid()
    prefix = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/"
    if type(value) is not str or not value.startswith(prefix) or value.endswith("/"):
        return False
    parts = Path(value.lstrip("/")).parts
    return bool(parts) and all(part not in ("", ".", "..") for part in parts)


def _read_json_file(path: Path) -> dict[str, Any]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError("marker is not a regular file")
        raw = source.read(MAX_RECORD_BYTES + 1)
    if len(raw) > MAX_RECORD_BYTES:
        raise ValueError("oversized marker")
    value = json.loads(raw)
    if type(value) is not dict or _canonical(value) != raw:
        raise ValueError("noncanonical marker")
    return value


def _wait_ready(systemctl: str, unit: str, ready_marker: Path,
                deadline: float) -> tuple[dict[str, Any], dict[str, str]]:
    last: dict[str, str] = {}
    while time.monotonic() < deadline:
        try:
            ready = _read_json_file(ready_marker)
        except (OSError, ValueError, json.JSONDecodeError):
            ready = None
        last = _show(systemctl, unit)
        if (type(ready) is dict and _valid_cgroup_path(last.get("ControlGroup", ""))
                and len(last.get("InvocationID", "")) == 32
                and last.get("ActiveState") == "active"
                and last.get("SubState") == "running"):
            return ready, last
        if last.get("ActiveState") == "failed":
            break
        time.sleep(.01)
    raise TimeoutError(f"systemd fixture did not become observable: {last}")


def _wait_terminal(systemctl: str, unit: str,
                   deadline: float) -> dict[str, str]:
    last: dict[str, str] = {}
    while time.monotonic() < deadline:
        last = _show(systemctl, unit)
        if last.get("ActiveState") in ("failed", "inactive"):
            return last
        time.sleep(.02)
    raise TimeoutError(f"systemd fixture did not reach terminal state: {last}")


def _proc_start_ticks(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        fields = raw[raw.rfind(")") + 2:].split()
        return int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _identity_alive(identity: dict[str, Any]) -> bool:
    pid, ticks = identity.get("pid"), identity.get("start_ticks")
    if type(pid) is not int or type(ticks) is not int or pid <= 0:
        return True
    return _proc_start_ticks(pid) == ticks


def _cgroup_empty_or_removed(cgroup_path: str,
                             cgroup_root: Path = Path("/sys/fs/cgroup")) -> bool:
    if not _valid_cgroup_path(cgroup_path):
        return False
    target = cgroup_root.joinpath(*Path(cgroup_path.lstrip("/")).parts)
    try:
        current = target.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if not stat.S_ISDIR(current.st_mode):
        return False

    def visit(directory: Path) -> bool:
        try:
            if directory.is_symlink():
                return False
            procs = (directory / "cgroup.procs").read_text(encoding="ascii")
            events = (directory / "cgroup.events").read_text(encoding="ascii")
            populated = next((line.split()[1] for line in events.splitlines()
                              if line.startswith("populated ")), None)
            if procs.strip() or populated != "0":
                return False
            with os.scandir(directory) as entries:
                children = [Path(entry.path) for entry in entries
                            if entry.is_dir(follow_symlinks=False)]
            return all(visit(child) for child in children)
        except FileNotFoundError:
            return True
        except OSError:
            return False

    return visit(target)


def _wait_release(cgroup_path: str, identities: list[dict[str, Any]],
                  deadline: float) -> tuple[bool, bool, bool]:
    cgroup_empty = False
    identities_absent = False
    while time.monotonic() < deadline:
        cgroup_empty = _cgroup_empty_or_removed(cgroup_path)
        identities_absent = not any(_identity_alive(item) for item in identities)
        if cgroup_empty and identities_absent:
            return True, cgroup_empty, identities_absent
        time.sleep(.02)
    return False, cgroup_empty, identities_absent


def _write_external_marker(path: Path, value: dict[str, Any]) -> None:
    raw = _canonical(value)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                 os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    _sync_dir(path.parent)


def _run_fixture(root: Path, *, pause_after_running_marker: Path | None = None
                 ) -> dict[str, Any]:
    """Internal entry supports one crash-injection pause used only by tests."""
    check = preflight()
    if check["status"] != "READY":
        raise RuntimeError(f"host preflight blocked: {check['problems']}")
    systemd_run = _which_required("systemd-run")
    systemctl = _which_required("systemctl")
    root = Path(root)
    if root.exists() or root.is_symlink() or not root.parent.is_dir():
        raise FileExistsError("evidence root must be a new path under an existing directory")
    root.mkdir(mode=0o700, exist_ok=False)
    _sync_dir(root.parent)
    lock_fd = _lock(root)
    try:
        origin = _boottime_ns()
        unit = _unit_name()
        markers = root / "markers"
        markers.mkdir(mode=0o700)
        _sync_dir(root)
        manifest = {
            "kind": KIND, "slot_id": SLOT_ID, "runtime_ms": RUNTIME_MS,
            "startup_ms": STARTUP_MS, "stop_ms": STOP_MS,
            "purpose": "fixed_cpu_process_tree_timeout_only",
            "science_executable": False, "gpu_executed": False,
            "training_executed": False, "protected_data_opened": False,
        }
        head = _write_new(root, "manifest.json", manifest)
        start_ms = _elapsed_ms(origin)
        head = _write_new(root, "0.start.json", {
            "slot_id": SLOT_ID, "unit": unit, "start_ms": start_ms,
            "previous_sha256": head,
        })
        child_marker, ready_marker = markers / "child.json", markers / "ready.json"
        argv = _systemd_argv(unit, child_marker, ready_marker,
                             systemd_run=systemd_run)
        launched = subprocess.run(argv, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=10, check=False)
        if launched.returncode != 0:
            # Durable START with no terminal is deliberately left blocked.
            raise RuntimeError("systemd-run failed after durable START")
        ready, active = _wait_ready(systemctl, unit, ready_marker,
                                    time.monotonic() + 8)
        identities = [ready.get("parent"), ready.get("child")]
        if (any(type(item) is not dict for item in identities)
                or identities[0].get("session_id") == identities[1].get("session_id")
                or not all(_identity_alive(item) for item in identities)):
            raise RuntimeError("worker process identities/session separation invalid")
        running = {
            "slot_id": SLOT_ID, "unit": unit,
            "invocation_id": active["InvocationID"],
            "cgroup_path": active["ControlGroup"],
            "processes": identities, "active_state_at_observation": active["ActiveState"],
            "observed_ms": _elapsed_ms(origin), "previous_sha256": head,
        }
        head = _write_new(root, "0.running.json", running)
        if pause_after_running_marker is not None:
            _write_external_marker(pause_after_running_marker, running)
            while True:
                time.sleep(60)

        final = _wait_terminal(systemctl, unit, time.monotonic() + 10)
        released, cgroup_empty, identities_absent = _wait_release(
            running["cgroup_path"], identities,
            time.monotonic() + OBSERVE_MS / 1000,
        )
        state = "TIMEOUT" if final.get("Result") == "timeout" else "FAILED"
        expected_kill = (
            final.get("ExecMainCode") == "2"
            and final.get("ExecMainStatus") == str(signal.SIGKILL)
        )
        qualification_pass = (
            state == "TIMEOUT" and expected_kill and released
            and final.get("ActiveState") == "failed"
        )
        if qualification_pass:
            reason = "TIMEOUT_TREE_RELEASE_PASS"
        elif not released:
            reason = "UNKNOWN_RELEASE"
        else:
            reason = "FAILED"
        terminal = {
            "slot_id": SLOT_ID, "state": state,
            "systemd_result": final.get("Result"),
            "exec_main_code": final.get("ExecMainCode"),
            "exec_main_status": final.get("ExecMainStatus"),
            "active_state": final.get("ActiveState"),
            "sub_state": final.get("SubState"),
            "tree_release_verified": released,
            "cgroup_empty_or_removed": cgroup_empty,
            "process_identities_absent": identities_absent,
            "gpu_release_verified": False,
            "external_custody_verified": False,
            "science_executable": False,
            "observed_ms": _elapsed_ms(origin),
            "previous_sha256": head,
        }
        head = _write_new(root, "0.terminal.json", terminal)
        close = {
            "reason": reason, "close_ms": _elapsed_ms(origin),
            "previous_sha256": head,
        }
        _write_new(root, "close.json", close)
        # The journal is already closed. Reset only this failed fixture unit.
        subprocess.run([systemctl, "--user", "reset-failed", unit],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=5, check=False)
    finally:
        os.close(lock_fd)
    return inspect_fixture(root)


def run_fixture(root: Path) -> dict[str, Any]:
    """Run exactly one fixed CPU parent/child timeout qualification."""
    return _run_fixture(root)


def _scan(root: Path) -> dict[str, Any]:
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError("evidence root must be a real directory")
    names = {item.name for item in root.iterdir()}
    allowed = {"session.lock", "manifest.json", "0.start.json",
               "0.running.json", "0.terminal.json", "close.json", "markers"}
    if names - allowed or not {"session.lock", "manifest.json", "markers"} <= names:
        raise ValueError("unexpected or missing journal inventory")
    marker_info = (root / "markers").lstat()
    if not stat.S_ISDIR(marker_info.st_mode):
        raise ValueError("markers must be a real directory")
    manifest, manifest_sha = _read_record(root, "manifest.json")
    expected_manifest = {
        "kind": KIND, "slot_id": SLOT_ID, "runtime_ms": RUNTIME_MS,
        "startup_ms": STARTUP_MS, "stop_ms": STOP_MS,
        "purpose": "fixed_cpu_process_tree_timeout_only",
        "science_executable": False, "gpu_executed": False,
        "training_executed": False, "protected_data_opened": False,
    }
    if manifest != expected_manifest:
        raise ValueError("manifest mismatch")
    if "0.start.json" not in names:
        if names & {"0.running.json", "0.terminal.json", "close.json"}:
            raise ValueError("journal records without START")
        return {"kind": KIND, "status": "UNCLOSED_BLOCKED",
                "retry_allowed": False, "science_executable": False}
    start, start_sha = _read_record(root, "0.start.json")
    if (start.get("slot_id") != SLOT_ID or type(start.get("start_ms")) is not int
            or start["start_ms"] < 0 or not _valid_unit_name(start.get("unit"))
            or start.get("previous_sha256") != manifest_sha):
        raise ValueError("invalid START")
    if "0.running.json" not in names:
        if names & {"0.terminal.json", "close.json"}:
            raise ValueError("terminal/close without running record")
        return {"kind": KIND, "status": "UNCLOSED_BLOCKED",
                "dangling_start": True, "unit": start["unit"],
                "retry_allowed": False, "science_executable": False}
    running, running_sha = _read_record(root, "0.running.json")
    if (running.get("slot_id") != SLOT_ID or running.get("unit") != start["unit"]
            or running.get("previous_sha256") != start_sha
            or not _valid_cgroup_path(running.get("cgroup_path", ""))
            or not running["cgroup_path"].endswith("/" + running["unit"])
            or type(running.get("invocation_id")) is not str
            or len(running.get("invocation_id", "")) != 32
            or any(c not in "0123456789abcdef" for c in running["invocation_id"])
            or type(running.get("observed_ms")) is not int
            or running["observed_ms"] < start["start_ms"]
            or running.get("active_state_at_observation") != "active"
            or type(running.get("processes")) is not list
            or len(running["processes"]) != 2
            or any(type(x) is not dict or type(x.get("pid")) is not int
                   or type(x.get("start_ticks")) is not int or x["start_ticks"] <= 0
                   or type(x.get("session_id")) is not int or x["session_id"] < 0
                   or x["pid"] <= 0 for x in running["processes"])
            or running["processes"][0]["session_id"] == running["processes"][1]["session_id"]):
        raise ValueError("invalid running record")
    if "0.terminal.json" not in names:
        if "close.json" in names:
            raise ValueError("close without terminal")
        return {"kind": KIND, "status": "UNCLOSED_BLOCKED",
                "dangling_start": True, "unit": running["unit"],
                "retry_allowed": False, "science_executable": False}
    terminal, terminal_sha = _read_record(root, "0.terminal.json")
    if (terminal.get("slot_id") != SLOT_ID
            or terminal.get("previous_sha256") != running_sha
            or terminal.get("state") not in ("TIMEOUT", "FAILED")
            or type(terminal.get("tree_release_verified")) is not bool
            or type(terminal.get("cgroup_empty_or_removed")) is not bool
            or type(terminal.get("process_identities_absent")) is not bool
            or type(terminal.get("observed_ms")) is not int
            or terminal["observed_ms"] < running["observed_ms"]
            or terminal.get("gpu_release_verified") is not False
            or terminal.get("science_executable") is not False):
        raise ValueError("invalid terminal record")
    if "close.json" not in names:
        return {"kind": KIND, "status": "UNCLOSED_BLOCKED",
                "dangling_start": False, "retry_allowed": False,
                "science_executable": False}
    close, close_sha = _read_record(root, "close.json")
    reason = close.get("reason")
    if (close.get("previous_sha256") != terminal_sha
            or reason not in ("TIMEOUT_TREE_RELEASE_PASS", "FAILED", "UNKNOWN_RELEASE")
            or type(close.get("close_ms")) is not int
            or close["close_ms"] < terminal["observed_ms"]):
        raise ValueError("invalid close")
    if (reason == "TIMEOUT_TREE_RELEASE_PASS"
            and not (terminal["state"] == "TIMEOUT"
                     and terminal["systemd_result"] == "timeout"
                     and terminal["exec_main_code"] == "2"
                     and terminal["exec_main_status"] == str(signal.SIGKILL)
                     and terminal["tree_release_verified"]
                     and terminal["cgroup_empty_or_removed"]
                     and terminal["process_identities_absent"])):
        raise ValueError("false timeout tree-release PASS")
    if reason == "UNKNOWN_RELEASE" and terminal["tree_release_verified"]:
        raise ValueError("unknown release conflicts with verified release")
    if reason == "FAILED" and not terminal["tree_release_verified"]:
        raise ValueError("unverified release must be UNKNOWN_RELEASE")
    marker_names = {p.name for p in (root / "markers").iterdir()}
    if marker_names != {"child.json", "ready.json"}:
        raise ValueError("marker inventory mismatch")
    child, _ = _read_record(root / "markers", "child.json")
    ready, _ = _read_record(root / "markers", "ready.json")
    if (ready.get("parent") != running["processes"][0]
            or ready.get("child") != running["processes"][1]
            or child != running["processes"][1]):
        raise ValueError("process marker identity mismatch")
    return {
        "kind": KIND, "status": reason,
        "qualification_pass": reason == "TIMEOUT_TREE_RELEASE_PASS",
        "unit": running["unit"], "invocation_id": running["invocation_id"],
        "cgroup_path": running["cgroup_path"],
        "process_tree_release_verified": terminal["tree_release_verified"],
        "cgroup_empty_or_removed": terminal["cgroup_empty_or_removed"],
        "process_identities_absent": terminal["process_identities_absent"],
        "gpu_release_verified": False, "external_custody_verified": False,
        "retry_allowed": False, "science_executable": False,
        "training_executed": False, "gpu_executed": False,
        "protected_data_opened": False, "close_sha256": close_sha,
    }


def inspect_fixture(root: Path) -> dict[str, Any]:
    """Read-only journal inspection. Never repairs, signals or resumes."""
    root = Path(root)
    try:
        if not (root / "session.lock").is_file():
            raise ValueError("missing session lock")
        fd = _lock(root)
        try:
            return _scan(root)
        finally:
            os.close(fd)
    except BlockingIOError:
        return {"kind": KIND, "status": "BUSY_BLOCKED",
                "retry_allowed": False, "science_executable": False}
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return {"kind": KIND, "status": "CORRUPT_BLOCKED",
                "retry_allowed": False, "science_executable": False}


def _cleanup_unit(unit: str) -> None:
    """Test helper: stop/reset only the validated fixture unit."""
    if not _valid_unit_name(unit):
        return
    systemctl = shutil.which("systemctl")
    if not systemctl:
        return
    subprocess.run([systemctl, "--user", "stop", unit],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=5, check=False)
    subprocess.run([systemctl, "--user", "reset-failed", unit],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=5, check=False)
