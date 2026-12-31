"""Isolated generated engineering services. Never dispatch science."""
import argparse
from contextlib import nullcontext
from synaploom.research.m13b_d1a_monitor import Monitor
import importlib.util
import os
import pwd
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from synaploom.research import m13b_d1a_cpu_supervisor_journal as io
from synaploom.research import m13b_d1a_actual_cpu_training_path as path
from synaploom.research import m13b_d1a_local_journal as journal
from synaploom.research import m13b_d1a_systemd_cpu_supervisor as host
from synaploom.research.m13b_d1a_generated_probe import _generated_payload, _generated_pins
from synaploom.research.m13b_d1a_runner_control_cpu import ARMS, TIMEOUT_MS, digest
from synaploom.research.m13b_d1a_supervisor_contract import systemd_service_properties

CASES = ("allocate", "stop", "crash", *ARMS)
ROOT = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".local/state/synaploom/m13b-d1a/engineering"
SCRIPT = Path(__file__).resolve()


GUARD = SCRIPT.with_name("m13b_d1a_watchdog.py")
_spec = importlib.util.spec_from_file_location("d1a_guard", GUARD)
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)

MARGIN_MS = 10_000
WRITE_RESERVE_MS = 2_000


def _worker_limit(origin, case):
    return origin + TIMEOUT_MS.get(case, 25_000) * 1_000_000


def _cleanup_limit(origin, case):
    return _worker_limit(origin, case) + (MARGIN_MS - WRITE_RESERVE_MS) * 1_000_000


def _remaining(limit_ns, cap):
    left = (limit_ns - host._boottime_ns()) / 1e9
    if left <= 0:
        raise TimeoutError("engineering wait budget exhausted")
    return min(left, cap)


def _gpu_pids(timeout=3):
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], text=True, timeout=timeout)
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


def _check_window(root, start, case):
    origin = start["origin"]
    if type(origin) is not int or origin < 0:
        raise ValueError("invalid service origin")
    limit = _worker_limit(origin, case)
    if (root / "blocked").exists() or not origin <= host._boottime_ns() < limit:
        raise TimeoutError("service outside occupied window")
    return limit


def _namespace(device):
    return {"cpu": "guarded-cpu-v1", "cuda:0": "guarded-cuda-v1"}[device]


def _device_uuid(device, timeout=3):
    if device == "cpu":
        return None
    raw = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=uuid",
                                  "--format=csv,noheader"], text=True, timeout=timeout).strip()
    if not raw.startswith("GPU-") or str(uuid.UUID(raw[4:])) != raw[4:]:
        raise ValueError("unknown device identity")
    return raw


STUDY = "d1a-o0-study-v1"


QUALIFICATION = "role-bound-pair-v1"


def _runtime_pins():
    from synaploom.research.m13b_d1a_runtime import runtime, import_paths
    import_paths(path.source_inventory())
    values = runtime()
    # Visibility and deterministic execution are verified separately in the worker.
    for name in ("cuda_visibility_disabled", "cuda_initialized", "deterministic_algorithms",
                 "deterministic_warn_only", "cpu_threads"):
        values.pop(name)
    driver = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=driver_version",
                                     "--format=csv,noheader"], timeout=2, text=True).strip()
    if not driver or not values["torch_cuda_build"]:
        raise ValueError("missing CUDA runtime")
    return dict(runtime_sha256=digest(values), driver=driver,
                lock_sha256=host._sha((SCRIPT.parents[2] / "uv.lock").read_bytes()),
                torch=values["torch"], cuda=values["torch_cuda_build"])


# Same cu126 installation. torch.__config__.show() depends on device visibility.
# Pin both complete inventories. Never learn either value during a study.
REVIEWED_WITNESS = "2d5f66da611a2375bbe074fa29bd2219f6181bd1c20cb8238a5b2e9a56d92b23"
SUPERVISOR_RUNTIME = "29d76926dc7f1f048ee84dc61f7c988244f9b8a5128fcc8d50aaaf4da8c26508"
WORKER_RUNTIME = "4bfb3de35858c3b4583153298060c26c1cde274a6008ff33f761656d90d5f28f"


def _role_pins():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    actual = _runtime_pins()
    if visible == "" and actual["runtime_sha256"] == SUPERVISOR_RUNTIME:
        return dict(actual, worker_sha256=WORKER_RUNTIME)
    if visible == "0" and actual["runtime_sha256"] == WORKER_RUNTIME:
        return dict(actual, runtime_sha256=SUPERVISOR_RUNTIME, worker_sha256=WORKER_RUNTIME)
    raise ValueError("unqualified runtime or visibility")


def _study_plan():
    # The detached final admission must be provided by the frozen supervisor.
    # No CLI switch, environment variable or writable manifest can grant it.
    from synaploom.research.m13b_d1a_supervisor_contract import run_supervised_science
    return _bind_study(run_supervised_science())


def _bind_study(frozen):
    from synaploom.research import m13b_d1a_supervisor_contract as contract
    from synaploom.research import m13b_d1a_fullwidth_worker as worker
    from synaploom.research.m13b_d1a_local_outcomes import validate_pins
    slots = contract.bind_registry(frozen["registry"], population=frozen["population"],
                                   expected_registry_sha256=frozen["registry_sha256"])
    pins = frozen["pins"]
    validate_pins(pins)
    if (frozen["runtime"] != _role_pins()
            or frozen["device_uuid"] != _device_uuid("cuda:0")
            or frozen["launcher_sha256"] != host._sha(SCRIPT.read_bytes())
            or frozen["guard_sha256"] != host._sha(GUARD.read_bytes())
            or pins["source_inventory_sha256"] != path._digest(path.source_inventory())
            or pins["original_row_manifest_sha256"] != REVIEWED_WITNESS
            or pins["admitted_row_manifest_sha256"] != worker.REVIEWED_ROW_CANDIDATE
            or pins["feature_sha256"] != worker.H1A2_FEATURE_SHA256
            or pins["fixed_mask_sha256"] != worker.REVIEWED_MASK_CANDIDATE
            or frozen["cleanup_commit_margin_ms"] != MARGIN_MS
            or frozen["close_reserve_ms"] != journal.GENERATED_CLOSE_MS):
        raise ValueError("frozen study identity mismatch")
    return slots, dict(kind=STUDY, device="cuda:0", pins=pins, runtime=frozen["runtime"],
                       slots_sha256=digest(slots), registry_sha256=frozen["registry_sha256"],
                       admission_sha256=digest(frozen), slot_hashes=[digest(x) for x in slots],
                       **{k: frozen[k] for k in ("device_uuid", "launcher_sha256", "guard_sha256",
                                                 "cleanup_commit_margin_ms", "close_reserve_ms")})


def _check_dispatch(root, start):
    device = start["device"]
    namespace = start["namespace"]
    frozen = _study_plan() if namespace == STUDY else None
    if namespace != (STUDY if frozen else _namespace(device)) and not (
            namespace == QUALIFICATION and device == "cuda:0"):
        raise ValueError("unknown custody namespace")
    session = ROOT / namespace
    claim, commitment = journal._read(session, "claim")
    manifest, _ = journal._read(session / "journal", "manifest")
    index = start["index"]
    slot, head = journal._read(session / "journal", f"{index:03}.start")
    dispatch, binding = journal._read(session, f"{index:03}.dispatch")
    if ((namespace == QUALIFICATION and manifest["kind"] != QUALIFICATION)
            or manifest["pins"]["source_inventory_sha256"] != path._digest(path.source_inventory())
            or dispatch != {"service": root.name, "claim_sha256": commitment, "journal_start": head}
            or binding != start["dispatch_sha256"] or start["journal_start"] != head
            or claim["boot"] != start["boot"] or claim["manifest_sha256"] != digest(manifest)
            or start["unit"] != "synaploom-generated-" + root.name + ".service"
            or start["deadline"] != _worker_limit(start["origin"], start["case"])
            or manifest["device"] != device or manifest["device_uuid"] != _device_uuid(device)
            or manifest["launcher_sha256"] != host._sha(SCRIPT.read_bytes())
            or manifest["guard_sha256"] != host._sha(GUARD.read_bytes())
            or type(index) is not int or index < 0
            or digest(slot["slot"]) != manifest["slot_hashes"][index]
            or slot["slot"]["arm"] != start["case"]
            or (frozen is None and slot["slot"]["seed"] != path.SEED)
            or (frozen is not None and (frozen[1] != manifest or frozen[0][index] != slot["slot"]))
            or start["properties_sha256"] != digest(_properties(start["case"]))):
        raise ValueError("dispatch binding mismatch")
    return slot["slot"], manifest


def _check_go(root, start):
    go, _ = io._read(root, "go")
    observed, commitment = journal._read(root, "observed")
    actual, reservation = journal._read(root, "start")
    pid = os.getpid()
    if (go != {"observed_sha256": commitment} or actual != start
            or observed["reservation_sha256"] != reservation
            or observed["invocation"] != os.environ["INVOCATION_ID"]
            or observed["identities"] != [{"pid": pid, "start_ticks": guard.ticks(pid)}]
            or observed["group"].rsplit("/", 1)[-1] != start["unit"]):
        raise ValueError("invalid dispatch permission")
    # Sync the directory ourselves even if publication raced its final sync.
    io._sync_dir(root)


def _publish_go(root, observed):
    io._write_new(root, "pending-go", {"observed_sha256": observed})
    os.link(root / "pending-go", root / "go")
    (root / "pending-go").unlink()
    io._sync_dir(root)


def _worker(root, case, child=False):
    import torch
    start, _ = io._read(root, "start")
    limit = _check_window(root, start, case)
    if case in ARMS:
        guard.admit(start)
    if ({"namespace", "dispatch_sha256", "index", "journal_start"} & start.keys()) and "device" not in start:
        raise ValueError("missing bound device")
    device = start.get("device", "cuda:0")
    visible = "" if device == "cpu" else "0"
    if (not os.environ.get("INVOCATION_ID") or os.environ.get("CUDA_VISIBLE_DEVICES") != visible
            or case != start["case"] or device not in ("cpu", "cuda:0")):
        raise RuntimeError("isolated service required")
    if "device" in start:
        bound = _check_dispatch(root, start)
        guard.admit(start)
        _check_window(root, start, case)
    if device == "cpu":
        if case not in ARMS or child:
            raise RuntimeError("invalid CPU service")
        torch.use_deterministic_algorithms(True)
    else:
        _allocate()
    if start.get("namespace") in (STUDY, QUALIFICATION):
        if (bound[1]["runtime"] != _role_pins() or not torch.are_deterministic_algorithms_enabled()
                or torch.is_deterministic_algorithms_warn_only_enabled()
                or torch.get_num_threads() != 4
                or os.getenv("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"):
            raise RuntimeError("worker runtime mismatch")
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
            time.sleep(_remaining(limit, .05))
        if case == "crash":
            os._exit(73)
        time.sleep(30)
        return
    if case == "allocate":
        time.sleep(2)
        return
    if "device" in start:
        # The parent must durably bind the live process before model execution.
        while not (root / "go").exists():
            time.sleep(_remaining(limit, .02))
    guard.admit(start)
    _check_window(root, start, case)
    if "device" in start:
        _check_go(root, start)
        bound = _check_dispatch(root, start)
        guard.admit(start)
        _check_window(root, start, case)
    begin = host._boottime_ns()
    profile = {}
    if start.get("namespace") == STUDY:
        from synaploom.research.m13b_d1a_fullwidth_worker import _compose_admitted_trajectory
        slot, manifest = bound
        pins = manifest["pins"]
        source = path.source_inventory()
        if path._digest(source) != pins["source_inventory_sha256"]:
            raise ValueError("source changed before worker")
        # Match the isolated admission collector before the weights-only read.
        torch.serialization.clear_safe_globals()
        evidence = _compose_admitted_trajectory(
            arm=case, seed=slot["seed"], device=device, profile=profile,
            feature_path=SCRIPT.parents[2] / "data/features/cifar100_resnet18_imagenet1k_v1.pt",
            source_pin=source, row_pin=pins["admitted_row_manifest_sha256"],
            witness_pin=pins["original_row_manifest_sha256"],
            mask_pin=pins["fixed_mask_sha256"])
    else:
        evidence = _generated_payload(case, device=device, profile=profile)
    if device == "cuda:0":
        torch.cuda.synchronize()
    elapsed = host._elapsed_ms(begin)
    # No score or outcome hash on stdout, stderr or in service properties.
    commitment = io._write_new(root, "private", evidence)
    io._write_new(root, "worker", {"private_sha256": commitment, **profile,
                                    "core_ms": elapsed,
                                    "peak_allocated": torch.cuda.max_memory_allocated() if visible else 0,
                                    "peak_reserved": torch.cuda.max_memory_reserved() if visible else 0})


def _properties(case):
    if case not in CASES:
        raise ValueError("unsupported generated probe")
    props = systemd_service_properties(
        case if case in ARMS else ARMS[1], startup_ms=5000,
        stop_ms=host.STOP_MS, cleanup_commit_margin_ms=MARGIN_MS)
    if case not in ARMS:
        props["RuntimeMaxSec"] = "20000ms"
    return props


def _launch(root, case, unit, device="cuda:0"):
    args = ["systemd-run", "--user", "--quiet", "--wait", "--unit=" + unit]
    args.extend(f"--property={k}={v}" for k, v in _properties(case).items())
    args.extend("--setenv=" + value for value in (
        "CUDA_VISIBLE_DEVICES=" + ("0" if device == "cuda:0" else ""), "CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "OMP_NUM_THREADS=4", "MKL_NUM_THREADS=4", "OPENBLAS_NUM_THREADS=1"))
    command = ([str(GUARD), str(root), case] if case in ARMS else
               [str(SCRIPT), "--worker", case, root.name])
    return subprocess.Popen([*args, "--", sys.executable, "-I", *command], stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _markers(root, expected):
    names = ["ready", "child"] if expected == 2 else ["ready"]
    if not all((root / name).is_file() for name in names):
        return set()
    return {io._read(root, name)[0]["pid"] for name in names}


def _public_metrics(worker, actual):
    phases = {"train_window_ns", "eval_window_ns", "batch_check_ns", "post_step_check_ns",
              "count_check_ns"}
    keys = {"core_ms", "peak_allocated", "peak_reserved", "momentum_bytes"} | phases
    if (set(worker) != keys | {"private_sha256"} or worker["private_sha256"] != actual
            or any(type(worker[k]) is not int or worker[k] < 0 for k in keys)
            or not worker["momentum_bytes"]
            or sum(worker[k] for k in phases) > worker["core_ms"] * 1_000_000):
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


def _observe(root, unit, case, proc, origin, *, reservation_hash, writer=None, device="cuda:0"):
    expected = 2 if case in ("stop", "crash") else 1
    limit_ns = _worker_limit(origin, case)
    cleanup_ns = _cleanup_limit(origin, case)
    gpu = device == "cuda:0"
    monitor = getattr(writer, "monitor", None)
    while host._boottime_ns() < limit_ns and proc.poll() is None:
        if monitor:
            monitor.check()
        state = host._show("systemctl", unit)
        group = state.get("ControlGroup", "")
        if host._valid_cgroup_path(group) and group.endswith("/" + unit):
            members = Path("/sys/fs/cgroup", group.lstrip("/"), "cgroup.procs")
            pids = {int(x) for x in members.read_text().split()}
            if case in ARMS:
                if not (root / "ready").exists():
                    time.sleep(.02)
                    continue
                guardian = int((root / "guard").read_text())
                if guardian not in pids:
                    time.sleep(.02)
                    continue
                pids.remove(guardian)
            active = _gpu_pids(_remaining(limit_ns, 3)) if gpu else set()
            if active - pids:
                raise RuntimeError("foreign compute at admission")
            if (len(pids) == expected and pids == _markers(root, expected)
                    and (not gpu or pids == active)):
                identities = [{"pid": p, "start_ticks": host._proc_start_ticks(p)}
                              for p in sorted(pids)]
                if all(i["start_ticks"] for i in identities):
                    break
        time.sleep(.1)
    else:
        raise RuntimeError("live service ownership unverified")
    ready_ms = host._elapsed_ms(origin)
    if journal._read(root, "start")[1] != reservation_hash:
        raise ValueError("reservation changed before admission")
    if monitor and "runtime" in writer.manifest:
        ready, _ = journal._read(root, "ready")
        pins = writer.manifest["runtime"]
        if ready != dict(pid=identities[0]["pid"], torch=pins["torch"], cuda=pins["cuda"]):
            raise RuntimeError("unexpected worker build")
    invocation = state.get("InvocationID")
    if not invocation or uuid.UUID(invocation).hex != invocation:
        raise ValueError("unknown unit invocation")
    observed = io._write_new(root, "observed", {"invocation": invocation,
                                               "reservation_sha256": reservation_hash,
                                               "group": group, "identities": identities,
                                              "elapsed_ms": ready_ms})
    if writer is not None:
        if monitor:
            monitor.bind(unit, "{pid}/{start_ticks}".format(**identities[0]))
            monitor.sample()
        writer.running(**identities[0])
        if host._boottime_ns() >= limit_ns:
            raise RuntimeError("late process admission")
        _publish_go(root, observed)
    if case == "stop":
        subprocess.run(["systemctl", "--user", "stop", unit], check=True, timeout=5)
    # Recheck BOOTTIME during waits, including after workstation suspend.
    while proc.poll() is None:
        if monitor:
            monitor.check()
        left = (limit_ns - host._boottime_ns()) / 1e9
        if left <= 0:
            raise RuntimeError("worker deadline")
        try:
            proc.wait(timeout=min(.25, left))
        except subprocess.TimeoutExpired:
            continue
    code = proc.returncode
    exit_ns = writer.observe_exit() if writer is not None else host._boottime_ns()
    end = (exit_ns - origin + 999_999) // 1_000_000
    release_limit = min(cleanup_ns, exit_ns + 7_000_000_000)
    released, _, _ = host._wait_release(
        group, identities, time.monotonic() + _remaining(release_limit, 5))
    if not released:
        raise RuntimeError("release unverified")
    if gpu and _gpu_pids(_remaining(release_limit, 3)):
        raise RuntimeError("compute context after service exit")
    if monitor:
        monitor.bind(None)
        monitor.sample()
    if (writer is not None and gpu
            and _device_uuid(device, _remaining(release_limit, 3)) != writer.manifest["device_uuid"]):
        raise RuntimeError("device changed during service")
    if host._boottime_ns() >= release_limit:
        raise TimeoutError("late release observation")
    terminal = host._show("systemctl", unit) if case in ("stop", "crash") else {}
    release_ms = host._elapsed_ms(origin)
    release = io._write_new(root, "release", {"elapsed_ms": release_ms,
                                             "observed_sha256": observed,
                                             "exit": code, "terminal": terminal})
    if end > TIMEOUT_MS.get(case, 25_000) or not _exit_matches(case, code, terminal):
        raise RuntimeError("worker failed or late")
    metrics = {}
    if case in ARMS:
        metrics = _seal(root, writer, release)
    return {"case": case, "ready_ms": ready_ms, "release_ms": release_ms,
            "worker_end_ms": end, "observed_processes": expected,
            "process_tree_released": True, "science_executable": False, **metrics}


def _seal(root, writer, release):
    """Keep the worker envelope inside the private boundary."""
    try:
        return _seal_private(root, writer, release)
    except Exception:
        pass
    raise RuntimeError("private evidence validation failed")


def _seal_private(root, writer, release):
    worker, _ = journal._read(root, "worker")
    payload, actual = journal._read(root, "private")
    metrics = _public_metrics(worker, actual)
    if writer is not None:
        writer.finish("COMPLETE", payload=payload, release=release)
    return metrics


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
        reservation_hash = io._write_new(root, "start", {"case": case, "unit": unit, **guard.reservation(origin, TIMEOUT_MS.get(case, 25000)),
                                      "properties_sha256": digest(props)})
        proc = None
        try:
            proc = _launch(root, case, unit)
            report = _observe(root, unit, case, proc, origin, reservation_hash=reservation_hash)
        except BaseException:
            released = _stop_and_check(root, unit, proc, "cuda:0", _cleanup_limit(origin, case))
            io._write_new(root, "blocked", {"elapsed_ms": host._elapsed_ms(origin),
                                            "release_observed": released})
            raise
        io._write_new(root, "close", report)
        elapsed = host._elapsed_ms(origin)
        if elapsed > TIMEOUT_MS.get(case, 25_000) + MARGIN_MS:
            raise RuntimeError("engineering cleanup reservation exceeded")
        return {**report, "occupied_ms": elapsed, "session": token}


def _session_plan(device):
    if device not in ("cpu", "cuda:0") or path.SEED != 13:
        raise ValueError("fixed engineering configuration required")
    arms = ARMS if device == "cpu" else ARMS + ARMS[::-1]
    slots = [{"slot_id": f"engineering-{i}", "arm": arm, "seed": path.SEED}
             for i, arm in enumerate(arms)]
    _, manifest, _ = path._stream(full_width=True)
    pins = _generated_pins(path.source_inventory(), manifest)
    return slots, {"kind": "D1A_ENGINEERING_SESSION_V1", "device": device,
                   "slot_hashes": [digest(slot) for slot in slots], "registry_sha256": digest(slots),
                   "device_uuid": _device_uuid(device), "pins": pins,
                   "launcher_sha256": host._sha(SCRIPT.read_bytes()),
                   "guard_sha256": host._sha(GUARD.read_bytes()),
                   "close_reserve_ms": journal.GENERATED_CLOSE_MS,
                   "cleanup_commit_margin_ms": MARGIN_MS, "science_executable": False}


def _request_abort(root, unit, limit_ns):
    """Only the local watchdog can act on this private, one-use service path."""
    _remaining(limit_ns, 1)
    start, reservation = journal._read(root, "start")
    if (start["unit"] != unit or start["case"] not in ARMS
            or unit != "synaploom-generated-" + root.name + ".service"):
        return False
    io._write_new(root, "abort", {"reservation_sha256": reservation})
    return True


def _stop_and_check(root, unit, proc, device, limit_ns, expected_uuid=None):
    """Share a single wait budget and retain time for the terminal record."""
    limit_ns = min(limit_ns, host._boottime_ns() + (MARGIN_MS - WRITE_RESERVE_MS) * 1_000_000)
    if proc is None:
        return False
    stopped = False
    try:
        stopped = _request_abort(root, unit, limit_ns)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        pass
    try:
        proc.wait(timeout=_remaining(limit_ns, 2))
    except (OSError, subprocess.SubprocessError):
        stopped = False
    try:
        obs, _ = journal._read(root, "observed")
        empty, _, _ = host._wait_release(
            obs["group"], obs["identities"], time.monotonic() + _remaining(limit_ns, 2))
        free = device == "cpu" or not _gpu_pids(_remaining(limit_ns, 3))
        if expected_uuid and _device_uuid(device, _remaining(limit_ns, 3)) != expected_uuid:
            return False
        return stopped and empty and free and host._boottime_ns() < limit_ns
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError):
        return False


def _service(writer, device):
    token = uuid.uuid4().hex
    root = ROOT / token
    root.mkdir(mode=0o700)
    io._sync_dir(ROOT)
    unit = "synaploom-generated-" + token + ".service"
    if device == "cuda:0" and _gpu_pids():
        raise RuntimeError("device busy")
    if writer.monitor:
        writer.monitor.sample()
    slot = writer.start()
    arm = slot["arm"]
    origin = writer.origin + writer.start_ns
    proc = None
    launching = False
    try:
        binding = {"service": token, "claim_sha256": writer.claim, "journal_start": writer.head}
        dispatch = io._write_new(writer.root.parent, f"{writer.index:03}.dispatch", binding)
        reservation_hash = io._write_new(root, "start", {"unit": unit, "case": arm, "device": device,
                                      "dispatch_sha256": dispatch, "index": writer.index,
                                      "namespace": writer.root.parent.name,
                                      **guard.reservation(origin, TIMEOUT_MS[arm]), "journal_start": writer.head,
                                      "properties_sha256": digest(_properties(arm))})
        start, saved = journal._read(root, "start")
        if saved != reservation_hash:
            raise ValueError("reservation drift")
        bound = _check_dispatch(root, start)
        guard.admit(start)
        if writer.monitor:
            writer.monitor.check()
            writer.monitor.bind(unit)
        launching = True
        proc = _launch(root, arm, unit, device)
        metrics = _observe(root, unit, arm, proc, origin, reservation_hash=reservation_hash, writer=writer, device=device)
    except BaseException:
        released = _stop_and_check(root, unit, proc, device, _cleanup_limit(origin, arm), writer.manifest["device_uuid"])
        status = ("NOT_LAUNCHED" if not launching else
                  "FAILED" if released else "UNKNOWN_RELEASE")
        failure = io._write_new(root, "blocked", {"release_observed": released,
                                "elapsed_ms": host._elapsed_ms(origin), "unit": unit,
                                "status": status, "journal_start": binding["journal_start"]})
        if writer.phase == "STARTED":
            io._write_new(writer.root.parent, f"{writer.index:03}.interrupted",
                          dict(status=status, failure_sha256=failure, service=token,
                               journal_start=binding["journal_start"]))
        if writer.phase in ("RUNNING", "EXITED"):
            writer.finish("FAILED" if released else "UNKNOWN_RELEASE",
                          release=failure if released else None)
        raise
    return {**metrics, "service": token, "through_commit_ms": host._elapsed_ms(origin)}


def _check_session(root, writer, receipt, metrics, *, collect=False):
    """Compare only after durable closure. No analysis or result display."""
    if receipt["status"] != "COMPLETE" or receipt["not_started"]:
        raise ValueError("incomplete engineering session")
    saved, _ = journal._read(root.parent, "receipt")
    records, private_files = journal._read_control(root, receipt, writer.slots, writer.manifest)
    if (digest(saved) != digest(receipt) or digest(records) != digest(writer.records)
            or len(private_files) != len(writer.slots)):
        raise ValueError("invalid engineering closure")
    claim, commitment = journal._read(root.parent, "claim")
    if (commitment != writer.claim or claim["manifest_sha256"] != digest(writer.manifest)
            or claim["origin_ns"] != writer.origin or (not collect and claim["boot"] != guard.boot())):
        raise ValueError("invalid session claim")
    if writer.manifest["kind"] == STUDY:
        admission = journal.contract.run_supervised_science()
        journal.contract.verify_closed(
            admission["registry"], population=admission["population"],
            expected_registry_sha256=admission["registry_sha256"], records=records,
            cleanup_commit_margin_ms=MARGIN_MS, close_reserve_ms=journal.GENERATED_CLOSE_MS,
            close_ms=receipt["close_ms"], close_reason=receipt["status"],
            expected_closure_sha256=receipt["closure_sha256"])
    results = []
    batch = None
    prior = {}
    for i, ((name, running, slot, expected), service) in enumerate(zip(private_files, metrics, strict=True)):
        saved_service, _ = journal._read(root.parent, f"{i:03}.metrics")
        if digest(saved_service) != digest(service):
            raise ValueError("service record changed")
        directory = ROOT / service["service"]
        release, release_hash = journal._read(directory, "release")
        observed, observed_hash = journal._read(directory, "observed")
        start, reservation_hash = journal._read(directory, "start")
        _, start_hash = journal._read(root, f"{i:03}.start")
        go, _ = journal._read(directory, "go")
        mapping, dispatch = journal._read(root.parent, f"{i:03}.dispatch")
        if (start["namespace"] != root.parent.name or start["index"] != i or mapping != {"service": directory.name, "claim_sha256": commitment,
                        "journal_start": start_hash}
                or start["dispatch_sha256"] != dispatch or start["boot"] != claim["boot"]
                or start["unit"] != "synaploom-generated-" + directory.name + ".service"
                or observed["reservation_sha256"] != reservation_hash
                or start["deadline"] != _worker_limit(start["origin"], slot["arm"])
                or go != {"observed_sha256": observed_hash} or start["journal_start"] != start_hash
                or start["properties_sha256"] != digest(_properties(slot["arm"]))
                or start["device"] != writer.manifest["device"] or slot["arm"] != start["case"]
                or start["unit"] != observed["group"].rsplit("/", 1)[-1]):
            raise ValueError("invalid service binding")
        link, _ = journal._read(root, f"{i:03}.release")
        if (link["observation_sha256"] != release_hash or release["observed_sha256"] != observed_hash
                or observed["identities"] != [link["process"]] or release["exit"] != 0):
            raise ValueError("invalid process release")
        private, private_hash = journal._read(root, name)
        if private_hash != expected or private["slot"] != slot or private["prior"] != running:
            raise ValueError("invalid private evidence")
        payload = private["payload"]
        journal.validate_payload(slot, writer.manifest["pins"], payload)
        if i % 2 == 0:
            batch = payload["batch_evidence_chain_sha256"]
        fingerprint = digest(payload)
        if (batch != payload["batch_evidence_chain_sha256"]
                or prior.setdefault((slot["seed"], slot["arm"]), fingerprint) != fingerprint):
            raise ValueError("generated repeat or exposure mismatch")
        if collect:
            results.append(payload)
    return results if collect else None


def _require_supervisor():
    import torch
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise ValueError("supervisor requires hidden CUDA")


def _session(device, *, study=False, terminal_pair=False):
    if terminal_pair:
        _require_supervisor()
    if terminal_pair and (study or device != "cuda:0"):
        raise ValueError("generated CUDA pair only")
    origin = host._boottime_ns()
    bound_study = _study_plan() if study else None
    if study:
        _require_supervisor()
    if study and device != "cuda:0":
        raise ValueError("wrong study device")
    if host.preflight()["status"] != "READY":
        raise RuntimeError("service manager unavailable")
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    journal._private(ROOT)
    with io._lock(ROOT):
        slots, manifest = bound_study if study else _session_plan(device)
        token = STUDY if study else _namespace(device)
        if terminal_pair:
            token = QUALIFICATION
            slots = slots[:2]
            manifest.update(kind=token, runtime=_role_pins(), registry_sha256=digest(slots),
                            slot_hashes=[digest(slot) for slot in slots])
        root, commitment = journal._claim_once(ROOT, token, origin, manifest)
        monitor = None
        try:
            with (Monitor(root, manifest["device_uuid"]) if device == "cuda:0" else nullcontext()) as monitor:
                metrics = []
                with journal._new_writer(root / "journal", origin, slots, manifest) as writer:
                    writer.monitor = monitor
                    writer.claim = commitment
                    writer.close_reserve_ms = manifest["close_reserve_ms"]
                    try:
                        for slot in slots:
                            if (journal._read(root, "claim")[1] != commitment
                                    or digest(writer.manifest) != digest(journal._read(writer.root, "manifest")[0])
                                    or digest(slots) != manifest.get("slots_sha256", manifest["registry_sha256"])
                                    or host._sha(SCRIPT.read_bytes()) != manifest["launcher_sha256"]
                                    or host._sha(GUARD.read_bytes()) != manifest["guard_sha256"]):
                                raise ValueError("admission drift")
                            result = _service(writer, device)
                            io._write_new(root, f"{len(metrics):03}.metrics", result)
                            metrics.append(result)
                        receipt = writer.close()
                        io._write_new(root, "receipt", receipt)
                        _check_session(writer.root, writer, receipt, metrics)
                    except BaseException:
                        if writer.phase in ("READY", "STOPPED"):
                            io._write_new(root, "receipt", writer.close())
                        io._write_new(root, "blocked", {"elapsed_ms": host._elapsed_ms(origin)})
                        raise
                report = {"session": token, "device": device, "services": metrics,
                          "closure_ms": receipt["close_ms"], "science_executable": False}
                if host._elapsed_ms(origin) > journal.LIMIT_MS:
                    raise TimeoutError("late closure")
                # Keep the durable index bounded even for 720 service reports.
                verified = io._write_new(root, "verified", {
                    "receipt_sha256": digest(receipt), "service_count": len(metrics),
                    "metrics_sha256": digest(metrics), "claim_sha256": commitment})
                elapsed = host._elapsed_ms(origin)
                if elapsed > journal.LIMIT_MS:
                    raise TimeoutError("late verification")
                io._write_new(root, "accounted", {"verified_sha256": verified, "claim_sha256": commitment,
                                                 "through_verification_ms": elapsed})
            if monitor:
                io._write_new(root, "monitor-end", {
                    "telemetry_sha256": monitor.verify_log(), "samples": monitor.samples,
                    "accounted_sha256": journal._read(root, "accounted")[1],
                    "through_shutdown_ms": host._elapsed_ms(origin)})
            occupied = host._elapsed_ms(origin)
            if monitor:
                io._write_new(ROOT, token + ".terminal", {
                    "claim_sha256": commitment,
                    "monitor_end_sha256": journal._read(root, "monitor-end")[1],
                    "through_publication_ms": occupied, "science_executable": False})
                occupied = host._elapsed_ms(origin)
            if occupied > journal.LIMIT_MS:
                raise TimeoutError("late accounting")
            if monitor:
                detached = dict(session=token, occupied_ms=occupied, analysis_authorized=False,
                                terminal_sha256=journal._read(ROOT, token + ".terminal")[1])
                observation = _publish_return(root, detached, manifest, metrics, receipt, origin)
                occupied = observation["occupied_ms"]
                if study:
                    return observation
                report["detached"] = observation
        except BaseException:
            observed = host._elapsed_ms(origin)
            io._write_new(root, "deviation", {
                "observed_ms": observed, "overrun": observed > journal.LIMIT_MS,
                "fault": getattr(monitor, "fault", None) or "execution_or_monitor_failure",
                "retry_allowed": False, "analysis_authorized": False,
                "claim_sha256": commitment})
            raise
        return {**report, "occupied_ms": occupied}


def _publish_return(root, detached, manifest, metrics, receipt, origin):
    """Only the live caller can retain the post-sync observation."""
    import secrets
    # A crash leaves the commitment but no reusable completion witness.
    witness = secrets.token_hex(32)
    detached = dict(detached, witness_sha256=digest(witness))
    checksum = io._write_new(root.parent, root.name + ".return", detached)
    _verify_terminal(root, detached, manifest, metrics, receipt)
    elapsed = host._elapsed_ms(origin)
    if not detached["occupied_ms"] <= elapsed <= journal.LIMIT_MS:
        raise TimeoutError("late return or verification")
    return dict(return_sha256=checksum, witness=witness, occupied_ms=elapsed, analysis_authorized=False)


def _observed_return(root, observation):
    detached, checksum = journal._read(root.parent, root.name + ".return")
    elapsed = observation.get("occupied_ms")
    if (type(elapsed) is not int or not detached["occupied_ms"] <= elapsed <= journal.LIMIT_MS
            or type(observation.get("witness")) is not str
            or digest(observation["witness"]) != detached.get("witness_sha256")
            or observation.get("return_sha256") != checksum
            or observation.get("analysis_authorized") is not False):
        raise ValueError("missing post-sync observation")
    return detached


def _verify_terminal(root, detached, manifest, metrics, receipt):
    """No private reads. Require the externally retained post-fsync observation."""
    from hashlib import file_digest
    import json
    from synaploom.research.m13b_d1a_monitor import violation

    if (root / "deviation").exists() or (root / "blocked").exists():
        raise ValueError("unresolved session")
    if digest(journal._read(root.parent, root.name + ".return")[0]) != digest(detached):
        raise ValueError("detached return mismatch")
    terminal, terminal_hash = journal._read(root.parent, root.name + ".terminal")
    tail, tail_hash = journal._read(root, "monitor-end")
    accounting, accounting_hash = journal._read(root, "accounted")
    verified, verified_hash = journal._read(root, "verified")
    claim, commitment = journal._read(root, "claim")
    expected = dict(receipt_sha256=digest(receipt), service_count=len(metrics),
                    metrics_sha256=digest(metrics), claim_sha256=commitment)
    if (detached["session"] != root.name or detached["terminal_sha256"] != terminal_hash
            or detached["analysis_authorized"] is not False
            or terminal["claim_sha256"] != commitment or terminal["monitor_end_sha256"] != tail_hash
            or tail["accounted_sha256"] != accounting_hash
            or accounting["claim_sha256"] != commitment or accounting["verified_sha256"] != verified_hash
            or digest(expected) != digest(verified) or claim["manifest_sha256"] != digest(manifest)
            or receipt["status"] != "COMPLETE" or receipt["not_started"] != 0
            or len(metrics) != len(manifest["slot_hashes"])):
        raise ValueError("terminal evidence mismatch")
    times = [receipt["close_ms"], accounting["through_verification_ms"],
             tail["through_shutdown_ms"], terminal["through_publication_ms"], detached["occupied_ms"]]
    if (any(type(t) is not int or t < 0 for t in times)
            or times != sorted(times) or times[-1] > journal.LIMIT_MS):
        raise ValueError("invalid terminal time")
    owners = {}
    windows = {}
    for service in metrics:
        token = service["service"]
        if uuid.UUID(token).hex != token:
            raise ValueError("invalid service")
        observed, _ = journal._read(root.parent / token, "observed")
        owner, = observed["identities"]
        name = "synaploom-generated-" + token + ".service"
        owners[name] = owner["pid"]
        start, _ = journal._read(root.parent / token, "start")
        origin = start["origin"]
        windows[name] = (origin, origin + (observed["elapsed_ms"] - 1) * 1_000_000,
                         origin + service["worker_end_ms"] * 1_000_000,
                         origin + service["release_ms"] * 1_000_000)
    if len(owners) != len(metrics):
        raise ValueError("duplicate service")
    telemetry = root / "telemetry"
    if telemetry.is_symlink() or not telemetry.is_file():
        raise ValueError("missing inventory")
    with telemetry.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != tail["telemetry_sha256"]:
            raise ValueError("inventory digest mismatch")
        stream.seek(0)
        base = None
        seen = set()
        sequence = []
        previous = None
        last_compute = {}
        busy = count = 0
        stamp = claim["origin_ns"]
        for line in stream:
            row = json.loads(line)
            unit = row["unit"]
            if unit is not None and unit not in owners:
                raise ValueError("unknown service")
            if unit is not None:
                start, ready, exit_by, released = windows[unit]
                if not start <= row["boottime_ns"] <= released:
                    raise ValueError("service telemetry out of window")
                if row["compute"]:
                    last_compute[unit] = row["boottime_ns"]
            if unit != previous:
                if previous is not None:
                    _, ready, exit_by, released = windows[previous]
                    last = last_compute.get(previous, -1)
                    if (not ready <= last <= exit_by or exit_by - last > 3_000_000_000
                            or row["boottime_ns"] > released):
                        raise ValueError("unobserved exit or release")
                if unit is not None:
                    if previous is not None:
                        raise ValueError("missing service release interval")
                    sequence.append(unit)
                previous = unit
            allowed = {owners[unit]} if unit else set()
            busy = busy + 1 if not unit and row["util"] > 40 else 0
            gap = row["boottime_ns"] - stamp
            if (row["fault"] is not None or row["uuid"] != manifest["device_uuid"]
                    or gap < 0 or (count and gap != row["gap_ns"])
                    or (not count and unit is not None)
                    or violation(base or row, row, allowed, busy, not count)):
                raise ValueError("invalid monitor sample")
            base = base or row
            stamp = row["boottime_ns"]
            if row["compute"]:
                seen.add(unit)
            count += 1
        if (count != tail["samples"] or not count or unit is not None
                or seen != set(owners) or sequence != list(owners)
                or not 0 <= times[2]*1_000_000 + claim["origin_ns"] - stamp <= 3_000_000_000):
            raise ValueError("incomplete monitor coverage")
    return commitment


def _analyze_closed_study(detached):
    """Explicit private analysis. The unfrozen supervisor refuses before any I/O."""
    from types import SimpleNamespace
    slots, manifest = _study_plan()
    _require_supervisor()
    root = ROOT / STUDY
    journal._private(ROOT)
    with io._lock(ROOT, create=False):
        journal._private(root)
        directory = root / "journal"
        with journal._existing(directory):
            receipt, _ = journal._read(root, "receipt")
            metrics = [journal._read(root, f"{i:03}.metrics")[0] for i in range(len(slots))]
            detached = _observed_return(root, detached)
            commitment = _verify_terminal(root, detached, manifest, metrics, receipt)
            records, _ = journal._read_control(directory, receipt, slots, manifest)
            claim, _ = journal._read(root, "claim")
            observer = SimpleNamespace(slots=slots, manifest=manifest, records=records,
                                       claim=commitment, origin=claim["origin_ns"])
            payloads = _check_session(directory, observer, receipt, metrics, collect=True)
            return journal._paired_report(slots, payloads)


def _private_study_and_analysis():
    """One trusted process retains the completion witness. No CLI or logging."""
    try:
        observation = _session("cuda:0", study=True)
        return _analyze_closed_study(observation)
    except Exception:
        pass
    # Do not expose private exception chains or recreate a lost witness.
    raise RuntimeError("SCIENCE_GPU_NO_GO: private handoff blocked")


def interruption_inventory(device, *, study=False):
    """Read only control records. Never reopen a consumed namespace or infer release."""
    root = ROOT / (STUDY if study else _namespace(device))
    journal._private(ROOT)
    with io._lock(ROOT, create=False):
        journal._private(root)
        blocked = dict(status="BLOCKED", retry_allowed=False, release_verified=False,
                       withheld_ms=journal.LIMIT_MS, science_executable=False)
        try:
            claim, commitment = journal._read(root, "claim")
            directory = root / "journal"
            journal._private(directory)
            manifest, _ = journal._read(directory, "manifest")
            slots = manifest.get("slot_hashes")
            if slots is None:  # Existing generated pair from the initial integration.
                if digest(manifest["slots"]) != manifest["registry_sha256"]:
                    return blocked
                slots = [digest(slot) for slot in manifest["slots"]]
            if (claim["manifest_sha256"] != digest(manifest) or manifest["device"] != device
                    or not slots):
                return blocked
            starts = sorted(directory.glob("*.start"))
            prefixes = {f"{i:03}" for i in range(len(starts))}
            if any(f.stem not in prefixes for f in directory.iterdir()
                   if f.name not in {"manifest", "session.lock", "close"}):
                return blocked
            if any(f.stem not in prefixes for f in root.iterdir()
                   if f.suffix in {".dispatch", ".metrics", ".interrupted"}):
                return blocked
            if (directory / "close").exists():
                close, _ = journal._read(directory, "close")
                if close["started"] != len(starts):
                    return blocked
            if len(starts) > len(slots):
                return blocked
            for i, file in enumerate(starts):
                record, head = journal._read(directory, file.name)
                if file.name != f"{i:03}.start" or digest(record["slot"]) != slots[i]:
                    return blocked
                if (root / f"{i:03}.dispatch").exists():
                    link, _ = journal._read(root, f"{i:03}.dispatch")
                    if link["claim_sha256"] != commitment or link["journal_start"] != head:
                        return blocked
                if (root / f"{i:03}.interrupted").exists():
                    interruption, _ = journal._read(root, f"{i:03}.interrupted")
                    token = interruption["service"]
                    if (type(token) is not str or uuid.UUID(token).hex != token
                            or i != len(starts)-1 or interruption["journal_start"] != head):
                        return blocked
                    failure, checksum = journal._read(ROOT / token, "blocked")
                    if (checksum != interruption["failure_sha256"] or failure["journal_start"] != head
                            or failure["unit"] != "synaploom-generated-" + token + ".service"
                            or failure["status"] != interruption["status"]
                            or failure["status"] not in ("FAILED", "NOT_LAUNCHED", "UNKNOWN_RELEASE")
                            or ((root / f"{i:03}.dispatch").exists() and link["service"] != token)):
                        return blocked
            return dict(blocked, started=len(starts), not_started=len(slots)-len(starts))
        except (OSError, KeyError, TypeError, ValueError):
            return blocked


def session(device):
    """One bounded generated session. No private error frames or partial reports."""
    try:
        return _session(device)
    except Exception:
        pass
    raise RuntimeError("generated session blocked, preserve evidence and check release")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--confirm-terminal-pair", action="store_true")
    commands.add_argument("--confirm-generated-gpu", choices=CASES)
    commands.add_argument("--confirm-generated-session", choices=("cpu", "cuda:0"))
    for flag in ("--worker", "--child"):
        commands.add_argument(flag, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.confirm_terminal_pair:
        print(_session("cuda:0", terminal_pair=True))
    elif args.confirm_generated_session:
        print(session(args.confirm_generated_session))
    elif args.confirm_generated_gpu:
        print(probe(args.confirm_generated_gpu))
    else:
        case, token = args.worker or args.child
        if (case not in CASES or uuid.UUID(token).hex != token
                or not (ROOT / token / "start").is_file()):
            parser.error("invalid engineering session")
        _worker(ROOT / token, case, child=bool(args.child))


if __name__ == "__main__":
    main()
