"""Run independent, UID-contained supervisors inside one reserved dstack GPU."""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from gradlab.direct_r2_access import MODE as DIRECT_R2, activate
from gradlab.dstack_backend import ALLOCATION_ENV, MEMBER_SECRET_PREFIX, SharedTraining
from gradlab.run_contracts import DSTACK_STOP_DURATION_SECONDS
from gradlab.training_vault import MODE, install_placeholders


_FIRST_WORKER_UID = 51000
_WORKSPACE = Path("/workspace")
_IMAGE_ENV = (
    "PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL",
    "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
    "GRADLAB_SOURCE_SHA", "GRADLAB_RUNTIME_INPUT_SHA256", "GRADLAB_PROJECT_ROOT",
    "GRADLAB_ORCHESTRATOR", "GRADLAB_ROM_CACHE_READ_ONLY",
)


def _prctl(option: int, value: int) -> None:
    result = ctypes.CDLL(None, use_errno=True).prctl(option, value, 0, 0, 0)
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _process_uid(pid: int, cgroup: str) -> int | None:
    process = Path("/proc") / str(pid)
    try:
        if (process / "cgroup").read_text() != cgroup:
            return None
        status = (process / "status").read_text(errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return None
    return next(
        (int(line.split()[1]) for line in status.splitlines() if line.startswith("Uid:")), None
    )


def _owned_pids(uid: int) -> list[int]:
    found = []
    cgroup = Path("/proc/self/cgroup").read_text()
    for process in Path("/proc").iterdir():
        if process.name.isdecimal() and _process_uid(int(process.name), cgroup) == uid:
            found.append(int(process.name))
    return found


def _check_fit(policy: SharedTraining, slots: int, members: int, root: Path) -> None:
    free_ram_mib = next(
        int(line.split()[1]) // 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    cgroup = Path("/sys/fs/cgroup")
    memory_max = cgroup / "memory.max"
    if memory_max.is_file() and (limit := memory_max.read_text().strip()) != "max":
        available = int(limit) - int((cgroup / "memory.current").read_text())
        free_ram_mib = min(free_ram_mib, available // 1024**2)
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    ).stdout.splitlines()
    if len(output) != 1:
        raise RuntimeError("Shared training requires exactly one visible NVIDIA GPU")
    values = (
        ("RAM", policy.member_ram_mib * slots, free_ram_mib),
        ("VRAM", policy.member_vram_mib * slots, int(output[0])),
        ("scratch disk", policy.member_disk_mib * members, shutil.disk_usage(root).free // 1024**2),
    )
    for name, reserved, free in values:
        if reserved >= free:
            raise RuntimeError(f"Shared training does not fit available {name}")


def _signal_member(uid: int, signum: int) -> None:
    cgroup = Path("/proc/self/cgroup").read_text()
    for pid in _owned_pids(uid):
        with contextlib.suppress(ProcessLookupError):
            descriptor = os.pidfd_open(pid)
            try:
                # The pidfd pins the process identity after the second ownership check.
                if _process_uid(pid, cgroup) == uid:
                    signal.pidfd_send_signal(descriptor, signum)
            finally:
                os.close(descriptor)


def _reap_member(uid: int, *, grace_seconds: float) -> None:
    deadline = time.monotonic() + grace_seconds
    while pids := _owned_pids(uid):
        for pid in pids:
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
        if not _owned_pids(uid):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Shared training worker UID {uid} did not quiesce")
        _signal_member(uid, signal.SIGKILL)
        time.sleep(0.1)


def _allocate_workspace(root: Path, uid: int) -> Path:
    workspace = root / str(uid)
    workspace.mkdir(mode=0o700)
    os.chown(workspace, uid, uid)
    return workspace


def _spawn(
    member: dict, uid: int, cores: list[int], root: Path, capability: str
) -> subprocess.Popen:
    workspace = _allocate_workspace(root, uid)
    env = {name: os.environ[name] for name in _IMAGE_ENV if name in os.environ}
    env.update(member["environment"])
    env.update({name: os.environ[name] for name in member["service_environment"]})
    if env.get(MODE) == DIRECT_R2:
        env.pop(MODE)
        activate(capability, run_id=member["run_id"],
                 attempt_id=env["GRADLAB_DIRECT_R2_ATTEMPT_ID"], environment=env)
        env["GRADLAB_DIRECT_R2_RUN_ID"] = member["run_id"]
    else:
        install_placeholders(env)
        env.update({"HTTP_PROXY": capability, "HTTPS_PROXY": capability})
    env.update({
        "HOME": str(workspace), "TMPDIR": str(workspace),
        "USER": f"gradlab-{uid}", "LOGNAME": f"gradlab-{uid}",
        "GRADLAB_RUN_WORK_ROOT": str(workspace),
        "GRADLAB_SHARED_MANIFEST_SHA256": member["manifest_sha256"],
        "MPLCONFIGDIR": str(workspace / "matplotlib"),
        "WANDB_DIR": str(workspace), "WANDB_CACHE_DIR": str(workspace / "wandb-cache"),
        "WANDB_CONFIG_DIR": str(workspace / "wandb-config"),
        "WANDB_DATA_DIR": str(workspace / "wandb-data"),
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
        **{name: str(len(cores)) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    })
    log_path = root / f"{uid}.log"
    log_path.touch(mode=0o600, exist_ok=False)
    command = [
        sys.executable, "-m", "gradlab.shared_training_runner", "--member",
        ",".join(map(str, cores)), member["manifest_uri"],
    ]
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            command, env=env, user=uid, group=uid, extra_groups=(), umask=0o077,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return proc


def supervise_members(members, *, slots, spawn, reap, pause, should_stop, stop) -> list[int]:
    """Run a frozen FIFO. Only a fully reaped supervisor frees its CPU slot."""
    if not 1 <= slots <= len(members):
        raise ValueError("Invalid shared slot count")
    running = {}
    codes = [1] * len(members)
    pending = iter(enumerate(members))

    def fill(slot):
        if should_stop():
            return
        item = next(pending, None)
        if item is not None:
            index, member = item
            running[slot] = (index, spawn(index, member, slot))

    try:
        for slot in range(slots):
            fill(slot)
        while running and not should_stop():
            for slot, (index, process) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                reap(index)
                codes[index] = code
                del running[slot]
                fill(slot)
            if running:
                pause()
        return codes
    finally:
        if running:
            try:
                stop([process for _, process in running.values()])
            finally:
                errors = []
                for index, process in running.values():
                    try:
                        reap(index, process)
                    except Exception as error:
                        errors.append(error)
                if errors:
                    raise ExceptionGroup("Shared training cleanup did not quiesce", errors)


def _run_allocation() -> int:
    if sys.platform != "linux" or os.geteuid() != 0:
        raise RuntimeError("Shared training requires the reviewed root Linux dstack entrypoint")
    if os.environ.get("GRADLAB_ORCHESTRATOR") != "dstack":
        raise RuntimeError("Shared training requires a dstack task")
    document = json.loads(os.environ.pop(ALLOCATION_ENV))
    if document.get("version") != 1:
        raise ValueError("Unsupported shared training task")
    members = document["members"]
    policy = SharedTraining.from_document(document["policy"])
    available_cpus = sorted(os.sched_getaffinity(0))
    if len(available_cpus) < document["cpu_limit"]:
        raise RuntimeError("Shared training received less CPU capacity than the allocation")
    cpus = available_cpus[:document["cpu_limit"]]
    slots = policy.slot_count(len(members), len(cpus))
    uids = [_FIRST_WORKER_UID + index for index in range(len(members))]
    if any(_owned_pids(uid) for uid in uids):
        raise RuntimeError("Shared training requires unused worker UIDs")
    _prctl(4, 0)  # PR_SET_DUMPABLE
    _prctl(36, 1)  # PR_SET_CHILD_SUBREAPER
    interrupted = False

    def request_shutdown(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)
    capabilities = [
        os.environ.pop(f"{MEMBER_SECRET_PREFIX}{index}") for index in range(len(members))
    ]
    if len(set(capabilities)) != len(members) or any(not value for value in capabilities):
        raise ValueError("Shared training requires a distinct worker capability for each Attempt")
    _WORKSPACE.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="gradlab-allocation-", dir=_WORKSPACE))
    root.chmod(0o711)
    shutdown_deadline = 0.0
    log_offsets = [0] * len(members)

    def spawn(index, member, slot):
        print(f"shared training starting {member['run_id']} slot={slot}", flush=True)
        return _spawn(member, uids[index], cpus[slot::slots], root, capabilities[index])

    def publish_progress():
        for index, uid in enumerate(uids):
            log = root / f"{uid}.log"
            if not log.is_file():
                continue
            with log.open(errors="replace") as stream:
                stream.seek(log_offsets[index])
                for line in stream:
                    print(f"[{members[index]['run_id']}] {line}", end="", flush=True)
                log_offsets[index] = stream.tell()

    def stop(processes):
        nonlocal shutdown_deadline
        shutdown_deadline = time.monotonic() + DSTACK_STOP_DURATION_SECONDS - 45
        for process in processes:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()

    def reap(index, process=None):
        uid = uids[index]
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=max(0, shutdown_deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                process.wait(timeout=10)
        _reap_member(uid, grace_seconds=10)
        print(f"shared training reaped {members[index]['run_id']}", flush=True)

    def pause():
        publish_progress()
        time.sleep(0.25)

    try:
        _check_fit(policy, slots, len(members), root)
        codes = supervise_members(
            members, slots=slots, spawn=spawn, reap=reap, pause=pause,
            should_stop=lambda: interrupted, stop=stop,
        )
        publish_progress()
        print(f"shared training outcomes: {dict(zip((m['run_id'] for m in members), codes))}",
              flush=True)
        return int(interrupted or any(codes))
    finally:
        if not any(_owned_pids(uid) for uid in uids):
            shutil.rmtree(root)


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--member":
        if os.geteuid() < _FIRST_WORKER_UID:
            raise RuntimeError("Shared member must run under its assigned unprivileged UID")
        os.sched_setaffinity(0, {int(cpu) for cpu in sys.argv[2].split(",")})
        _prctl(4, 0)  # A same-UID learner must not read its supervisor's environment.
        _prctl(38, 1)  # PR_SET_NO_NEW_PRIVS
        from gradlab.run_supervisor import main as supervisor_main

        return supervisor_main(["--manifest-uri", sys.argv[3]])
    if len(sys.argv) != 1:
        raise ValueError("Invalid shared training entrypoint")
    return _run_allocation()


if __name__ == "__main__":
    raise SystemExit(main())
