"""One explicitly authorized generated engineering service. Never dispatch science."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from synaploom.research import m13b_d1a_cpu_supervisor_journal as io
from synaploom.research import m13b_d1a_systemd_cpu_supervisor as host
from synaploom.research.m13b_d1a_generated_probe import _generated_payload
from synaploom.research.m13b_d1a_runner_control_cpu import ARMS, TIMEOUT_MS, digest
from synaploom.research.m13b_d1a_supervisor_contract import systemd_service_properties

CASES = ("allocate", "stop", "crash", *ARMS)
ROOT = Path.home() / ".local/state/synaploom/m13b-d1a/engineering"
SCRIPT = Path(__file__).resolve()


def _gpu_pids():
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], text=True, timeout=3)
    return {int(line) for line in raw.splitlines() if line.strip()}


def _allocate():
    import torch
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3060"):
        raise RuntimeError("unexpected device")
    torch.use_deterministic_algorithms(True)
    x = torch.ones((128, 128), device="cuda:0")
    if not bool(((x @ x) == 128).all()):
        raise RuntimeError("device arithmetic failed")
    torch.cuda.synchronize()


def _worker(root, case, child=False):
    import torch
    if not os.environ.get("INVOCATION_ID") or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("isolated service required")
    _allocate()
    if child:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        io._write_new(root, "child", {"pid": os.getpid()})
        time.sleep(30)
        return
    if case in ("stop", "crash"):
        subprocess.Popen([sys.executable, "-I", str(SCRIPT), "--child", case, root.name],
                         start_new_session=True)
    io._write_new(root, "ready", {"pid": os.getpid(), "torch": str(torch.__version__),
                                  "cuda": torch.version.cuda})
    if case in ("stop", "crash"):
        while not (root / "observed").exists():
            time.sleep(.05)
        if case == "crash":
            os._exit(73)
        time.sleep(30)
        return
    if case == "allocate":
        time.sleep(2)
        return
    start = host._boottime_ns()
    evidence = _generated_payload(case, device="cuda:0")
    torch.cuda.synchronize()
    elapsed = host._elapsed_ms(start)
    # No score or outcome hash on stdout, stderr or in service properties.
    commitment = io._write_new(root, "private", evidence)
    io._write_new(root, "worker", {"private_sha256": commitment,
                                    "core_ms": elapsed,
                                    "peak_allocated": torch.cuda.max_memory_allocated(),
                                    "peak_reserved": torch.cuda.max_memory_reserved()})


def _properties(case):
    if case not in CASES:
        raise ValueError("unsupported generated probe")
    props = systemd_service_properties(
        case if case in ARMS else ARMS[1], startup_ms=5000,
        stop_ms=host.STOP_MS, cleanup_commit_margin_ms=10_000)
    if case not in ARMS:
        props["RuntimeMaxSec"] = "20000ms"
    return props


def _launch(root, case, unit):
    args = ["systemd-run", "--user", "--quiet", "--wait", "--unit=" + unit]
    args.extend(f"--property={k}={v}" for k, v in _properties(case).items())
    args.extend("--setenv=" + value for value in (
        "CUDA_VISIBLE_DEVICES=0", "CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "OMP_NUM_THREADS=4", "MKL_NUM_THREADS=4", "OPENBLAS_NUM_THREADS=1"))
    return subprocess.Popen([*args, "--", sys.executable, "-I", str(SCRIPT),
                             "--worker", case, root.name], stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _markers(root, expected):
    names = ["ready", "child"] if expected == 2 else ["ready"]
    if not all((root / name).is_file() for name in names):
        return set()
    return {io._read(root, name)[0]["pid"] for name in names}


def _public_metrics(worker, actual):
    keys = {"core_ms", "peak_allocated", "peak_reserved"}
    if (set(worker) != keys | {"private_sha256"} or worker["private_sha256"] != actual
            or any(type(worker[k]) is not int or worker[k] < 0 for k in keys)):
        raise RuntimeError("private evidence mismatch")
    return {key: worker[key] for key in keys}


def _exit_matches(case, code, state):
    if case == "stop":
        # The parent obeys SIGTERM. Its separate-session child deliberately
        # ignores it, so systemd must exhaust the stop grace period.
        return (code == 1 and state.get("Result") == "timeout"
                and state.get("ExecMainCode") == "2" and state.get("ExecMainStatus") == "15")
    if case == "crash":
        return (code == 73 and state.get("Result") == "exit-code"
                and state.get("ExecMainCode") == "1" and state.get("ExecMainStatus") == "73")
    return code == 0


def _observe(root, unit, case, proc, origin):
    expected = 2 if case in ("stop", "crash") else 1
    deadline = TIMEOUT_MS.get(case, 25_000)
    while host._elapsed_ms(origin) < deadline and proc.poll() is None:
        state = host._show("systemctl", unit)
        group = state.get("ControlGroup", "")
        if host._valid_cgroup_path(group) and group.endswith("/" + unit):
            members = Path("/sys/fs/cgroup", group.lstrip("/"), "cgroup.procs")
            pids = {int(x) for x in members.read_text().split()}
            if len(pids) == expected and pids == _markers(root, expected) == _gpu_pids():
                identities = [{"pid": p, "start_ticks": host._proc_start_ticks(p)}
                              for p in sorted(pids)]
                if all(i["start_ticks"] for i in identities):
                    break
        time.sleep(.1)
    else:
        raise RuntimeError("live CUDA ownership unverified")
    io._write_new(root, "observed", {"group": group, "identities": identities,
                                    "elapsed_ms": host._elapsed_ms(origin)})
    if case == "stop":
        subprocess.run(["systemctl", "--user", "stop", unit], check=True, timeout=5)
    code = proc.wait(timeout=max(.01, (deadline - host._elapsed_ms(origin)) / 1000))
    end = host._elapsed_ms(origin)
    released, _, _ = host._wait_release(group, identities, time.monotonic() + 5)
    while _gpu_pids() and host._elapsed_ms(origin) < deadline + 7000:
        time.sleep(.1)
    if not released or _gpu_pids():
        raise RuntimeError("release unverified")
    terminal = host._show("systemctl", unit) if case in ("stop", "crash") else {}
    io._write_new(root, "release", {"elapsed_ms": host._elapsed_ms(origin),
                                    "exit": code, "terminal": terminal})
    if end > deadline or not _exit_matches(case, code, terminal):
        raise RuntimeError("worker failed or late")
    metrics = {}
    if case in ARMS:
        worker, _ = io._read(root, "worker")
        _, actual = io._read(root, "private")
        metrics = _public_metrics(worker, actual)
    return {"case": case, "worker_end_ms": end, "observed_processes": expected,
            "process_tree_released": True, "science_executable": False, **metrics}


def probe(case):
    props = _properties(case)
    if host.preflight()["status"] != "READY" or _gpu_pids():
        raise RuntimeError("engineering device unavailable")
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if ROOT.resolve().is_relative_to(SCRIPT.parents[2]) or ROOT.stat().st_mode & 0o077:
        raise RuntimeError("private external engineering root required")
    with io._lock(ROOT):
        token = uuid.uuid4().hex
        root = ROOT / token
        root.mkdir(mode=0o700)
        io._sync_dir(ROOT)
        unit = "synaploom-generated-" + token + ".service"
        origin = host._boottime_ns()
        io._write_new(root, "start", {"case": case, "unit": unit, "origin": origin,
                                      "properties_sha256": digest(props)})
        proc = None
        try:
            proc = _launch(root, case, unit)
            report = _observe(root, unit, case, proc, origin)
        except BaseException:
            released = False
            try:
                subprocess.run(["systemctl", "--user", "stop", unit], timeout=8,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if proc is not None:
                    proc.wait(timeout=8)
                if (root / "observed").is_file():
                    record, _ = io._read(root, "observed")
                    empty, _, _ = host._wait_release(record["group"], record["identities"],
                                                     time.monotonic() + 5)
                    released = empty and not _gpu_pids()
            finally:
                io._write_new(root, "blocked", {"elapsed_ms": host._elapsed_ms(origin),
                                               "release_observed": released})
            raise
        io._write_new(root, "close", report)
        elapsed = host._elapsed_ms(origin)
        if elapsed > TIMEOUT_MS.get(case, 25_000) + 10_000:
            raise RuntimeError("engineering cleanup reservation exceeded")
        return {**report, "occupied_ms": elapsed, "session": token}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--confirm-generated-gpu", choices=CASES)
    for flag in ("--worker", "--child"):
        commands.add_argument(flag, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.confirm_generated_gpu:
        print(probe(args.confirm_generated_gpu))
    else:
        case, token = args.worker or args.child
        if (case not in CASES or uuid.UUID(token).hex != token
                or not (ROOT / token / "start").is_file()):
            parser.error("invalid engineering session")
        _worker(ROOT / token, case, child=bool(args.child))


if __name__ == "__main__":
    main()
