import io
import json
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from gradlab import experiment_batch as batch
from gradlab.job_queue import JobStore, JobSubject, SubjectUpdate


RUN = "gradlab-" + "a" * 32
SHA = "b" * 40


def setup_job(tmp_path, *, count=2, after_run=None, shared=False, slots=None, direct_r2=False,
              direct_observation=False):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "gradlab"\n')
    (tmp_path / "src/gradlab").mkdir(parents=True)
    recipe = "experiments/goals/Mario/Level1-1/recipes/ppo.yaml"
    path = tmp_path / recipe
    path.parent.mkdir(parents=True)
    path.write_text("{}\n")
    payload = {
        "repo_root": str(tmp_path),
        "queue_root": str(tmp_path / "queue"),
        "source_sha": SHA,
        "batch_id": "bounded-test",
        "target": "local-test",
        "deadline": time.time() + 10000,
        "after_run": after_run,
        "intents": [
            {
                "key": f"intent-{i}",
                "recipe": recipe,
                "seed": i,
                "max_duration_seconds": 14400,
                "overrides": [],
                "description": "fresh test",
            }
            for i in range(count)
        ],
    }
    if shared:
        payload["shared_training"] = {
            "max_concurrent_runs": slots if slots is not None else count, "member_ram_mib": 8192,
            "member_vram_mib": 3072, "member_disk_mib": 2048,
        }
    if direct_r2:
        payload["worker_access"] = "direct-r2"
    if direct_observation:
        payload["status_access"] = "direct-r2"
    store = JobStore(payload["queue_root"])
    admitted = store.enqueue(
        job_type=batch.TYPE,
        handler_version=batch.VERSION,
        payload=payload,
        idempotency_key=payload["batch_id"],
        subjects=[JobSubject("experiment-intent", x["key"]) for x in payload["intents"]],
    )
    job = store.claim_next()
    assert job["job_id"] == admitted.job["job_id"]
    return store, job


def test_enqueue_rejects_reserved_seed_before_opening_queue(tmp_path, monkeypatch):
    _, job = setup_job(tmp_path, shared=True, direct_r2=True)
    payload = job["payload"]
    payload["intents"][1]["seed"] = 41002
    queue = tmp_path / "never-created"
    payload["queue_root"] = str(queue)
    source = tmp_path / "invalid.json"
    source.write_text(json.dumps(payload))
    monkeypatch.setattr(sys, "argv", ["experiment_batch", "enqueue", "--file", str(source)])
    with pytest.raises(ValueError, match=r"intent-1\.seed.*training seed range"):
        batch.main()
    assert not queue.exists()


def git_ready(monkeypatch):
    monkeypatch.setattr(
        batch.subprocess, "check_output", lambda argv, **kw: SHA if argv[1] == "rev-parse" else ""
    )


def state(store, job, value, detail=None):
    store.checkpoint(
        job["job_id"],
        kind="test-state",
        subjects=(SubjectUpdate("experiment-intent", "intent-0", value, detail),),
    )


def startup_proof(store, job):
    work = store.work_root / job["job_id"]
    work.mkdir(parents=True, exist_ok=True)
    (work / "startup-verified.json").write_text(
        json.dumps(
            {
                "run_id": RUN,
                "image_digest": "image-sha",
                "gpu_assigned": True,
                "cuda_tensor_verified": True,
                "learner_cuda_verified": True,
            }
        )
    )


def test_shared_allocation_claim_prevents_duplicate_apply(tmp_path, monkeypatch):
    store, job = setup_job(tmp_path, shared=True)
    task = batch.allocation_id(job["payload"]["batch_id"])
    git_ready(monkeypatch)
    run_ids = (RUN, "gradlab-" + "c" * 32)
    store.checkpoint(
        job["job_id"], kind="test-staged",
        subjects=tuple(
            SubjectUpdate(
                "experiment-intent", f"intent-{index}", "running",
                {"run_id": run_id, "attempt_id": f"attempt-{index}",
                 "dstack": {"task": task, "status": "staged"}},
            )
            for index, run_id in enumerate(run_ids)
        ),
    )
    calls = []

    def apply(_payload, arguments, _path):
        assert [row["state"] for row in store.subjects(job["job_id"])] == [
            "submission_uncertain", "submission_uncertain"
        ]
        calls.append(arguments)
        raise RuntimeError("lost apply acknowledgement")

    monkeypatch.setattr(batch, "_call", apply)
    with pytest.raises(RuntimeError, match="lost apply"):
        batch.ExperimentBatch().advance(job)
    assert batch.ExperimentBatch().advance(job).state == "blocked"
    store.finish(job["job_id"], batch.HandlerResult(state="failed"))
    store.retry(job["job_id"])
    job = store.claim_next()
    assert batch.ExperimentBatch().advance(job).state == "blocked"
    assert calls == [["experiment", "submit-shared", "--allocation", task,
                      "--run", run_ids[0], "--run", run_ids[1]]]


@pytest.mark.parametrize("direct_r2,count,slots", [(False, 2, 2), (True, 2, 2), (True, 4, 3)])
def test_claimed_shared_batch_stages_each_member_before_applying(tmp_path, monkeypatch, direct_r2, count, slots):
    store, job = setup_job(tmp_path, shared=True, direct_r2=direct_r2, count=count, slots=slots)
    task = batch.allocation_id(job["payload"]["batch_id"])
    git_ready(monkeypatch)
    run_ids = [f"gradlab-{i:032x}" for i in range(count)]
    calls = []

    def command(_payload, arguments, _path):
        calls.append(arguments[1])
        if arguments[1] == "launch":
            policy = json.loads(arguments[arguments.index("--stage-shared-allocation") + 2])
            assert policy["max_concurrent_runs"] == slots
            if direct_r2:
                assert arguments[arguments.index("--worker-access") + 1] == "direct-r2"
            else:
                assert "--worker-access" not in arguments
            key = arguments[arguments.index("--submission-key") + 1]
            return {"run_id": run_ids[int(key[-1])], "attempt_id": f"attempt-{key[-1]}",
                    "dstack": {"task": task, "status": "staged"}}
        expected = ["experiment", "submit-shared", "--allocation", task]
        for run in run_ids:
            expected.extend(["--run", run])
        assert arguments == expected
        return {"allocation": task, "runs": list(run_ids), "status": "submitted"}

    monkeypatch.setattr(batch, "_call", command)
    assert [row["state"] for row in store.subjects(job["job_id"])] == ["running"] * count
    for advance in range(count + 1):
        result = batch.ExperimentBatch().advance(job)
        store.finish(job["job_id"], replace(result, available_at=time.time() - 1))
        if advance < count:
            job = store.claim_next()
    assert calls == ["launch"] * count + ["submit-shared"]
    assert [row["state"] for row in store.subjects(job["job_id"])] == ["submitted"] * count


def submitted_shared_batch(store, job, *, fail_old_observers=False, observation=None):
    task = batch.allocation_id(job["payload"]["batch_id"])
    run_ids = (RUN, "gradlab-" + "c" * 32)
    work = store.work_root / job["job_id"]
    work.mkdir(parents=True)
    receipt = {"allocation": task, "runs": list(run_ids)}
    binding = {"task": task, "status": "staged"}
    if observation is not None:
        receipt["observation"] = observation
        binding.update({key: observation[key] for key in ("coordinator_id", "project")})
    batch._write(work / "allocation-submission.json", {"returncode": 0, "records": [receipt]})
    store.checkpoint(job["job_id"], kind="test-submitted", subjects=tuple(
        SubjectUpdate("experiment-intent", f"intent-{index}", "submitted", {
            "run_id": run_id, "attempt_id": f"attempt-{index:016x}", "dstack": binding,
        })
        for index, run_id in enumerate(run_ids)
    ))
    if fail_old_observers:
        for run in run_ids:
            batch._write(work / (run + ".observer-error.json"), {
                "returncode": 1, "terminal_snapshot_received": False,
            })
        store.finish(job["job_id"], batch.HandlerResult(state="failed"))
        store.retry(job["job_id"])
    return task, run_ids


@pytest.mark.parametrize("direct_r2", [False, True])
def test_shared_observation_recovers_existing_batch_and_keeps_cancellation_local(
    tmp_path, monkeypatch, direct_r2,
):
    now = [time.time()]
    monkeypatch.setattr(batch.time, "time", lambda: now[0])
    store, job = setup_job(tmp_path, shared=True, direct_r2=direct_r2)
    task, run_ids = submitted_shared_batch(store, job, fail_old_observers=True)
    job = store.claim_next()
    calls = []
    retired = []

    def observe(_payload, arguments, _path):
        run = arguments[3]
        if arguments[1] == "retire-direct-r2":
            assert direct_r2 and calls.count(run) == 2
            retired.append(run)
            return {"run_id": run, "retired": True}
        assert arguments == ["experiment", "status", "--run", run, "--json"]
        index = run_ids.index(run)
        calls.append(run)
        if calls.count(run) == 1 and index == 0:
            raise RuntimeError("Experiment command failed")
        released = calls.count(run) > 1
        outcome = "canceled" if index == 0 else "complete_local"
        return {
            "run_id": run, "attempt_id": f"attempt-{index:016x}", "shared_allocation": task,
            "dstack": {"task": task, "status": "done" if released else "running",
                       "terminal": released},
            "completed": released,
            "attempt_terminal": {"state": outcome, "drain": {"complete": True},
                                 "run_id": run, "attempt_id": f"attempt-{index:016x}"},
        }

    monkeypatch.setattr(batch, "_call", observe)
    for _ in range(4):
        result = batch.ExperimentBatch().advance(job)
        assert result.state == "retry_wait"
        store.finish(job["job_id"], result)
        now[0] = result.available_at
        job = store.claim_next()
    result = batch.ExperimentBatch().advance(job)
    assert result.state == "succeeded"
    assert set(retired) == (set(run_ids) if direct_r2 else set())
    store.finish(job["job_id"], result)
    assert calls == [*run_ids, *run_ids]
    assert [row["state"] for row in store.subjects(job["job_id"])] == ["canceled", "succeeded"]


def test_shared_status_recovers_after_repeated_disconnects(tmp_path, monkeypatch):
    now = [time.time()]
    monkeypatch.setattr(batch.time, "time", lambda: now[0])
    store, job = setup_job(tmp_path, shared=True)
    task, run_ids = submitted_shared_batch(store, job)
    counts = dict.fromkeys(run_ids, 0)

    def call(_payload, arguments, _path):
        run = arguments[3]
        assert arguments == ["experiment", "status", "--run", run, "--json"]
        counts[run] += 1
        attempt = f"attempt-{run_ids.index(run):016x}"
        if run == run_ids[0] and counts[run] <= 12:
            raise RuntimeError("Temporary status failure")
        return {
            "run_id": run, "attempt_id": attempt, "shared_allocation": task,
            "dstack": {"task": task, "status": "done", "terminal": True},
            "completed": True,
            "attempt_terminal": {"run_id": run, "attempt_id": attempt,
                                 "state": "succeeded", "drain": {"complete": True}},
        }

    monkeypatch.setattr(batch, "_call", call)
    for _ in range(40):
        result = batch.ExperimentBatch().advance(job)
        store.finish(job["job_id"], result)
        if result.state == "succeeded":
            break
        assert result.state == "retry_wait" and now[0] < result.available_at <= now[0] + 300
        assert all(row["state"] == "submitted" for row in store.subjects(job["job_id"]))
        now[0] = result.available_at
        job = store.claim_next()
    assert result.state == "succeeded"
    assert counts == {run_ids[0]: 13, run_ids[1]: 1}


def test_cli_records_accept_multiline_json_and_admission_events():
    rows = batch._rows(
        'provider notice\n{"event":"bound"}\n' + json.dumps({"status": "ready"}, indent=2)
    )
    assert rows == [{"event": "bound"}, {"status": "ready"}]


@pytest.mark.parametrize("hours,restart", [(1, False), (6, False), (1, True)])
def test_direct_observer_mints_per_attempt_and_probes_once_per_allocation(
    tmp_path, monkeypatch, hours, restart,
):
    from gradlab import batch_observation
    from gradlab.clock import utc_timestamp
    from gradlab.direct_r2_access import observer_keys
    from botocore.exceptions import ClientError

    now = [time.time()]
    monkeypatch.setattr(batch.time, "time", lambda: now[0])
    store, job = setup_job(tmp_path, shared=True, direct_r2=True, direct_observation=True)
    completion = now[0] + hours * 3600
    route = {"coordinator_id": "b3", "project": "test", "not_after": int(completion) + 600}
    task, run_ids = submitted_shared_batch(store, job, observation=route)
    attempts = {run: f"attempt-{index:016x}" for index, run in enumerate(run_ids)}
    minted, calls = [], []

    class ReadClient:
        def __init__(self, grant):
            self.run, self.attempt = grant["run_id"], grant["attempt_id"]

        def close(self):
            pass

        def get_object(self, *, Bucket, Key):
            lease, terminal = observer_keys(self.run, self.attempt)
            assert Bucket == "test-control" and Key in {f"data/{lease}", f"data/{terminal}"}
            finished = now[0] >= completion or (self.run == run_ids[0] and now[0] >= completion - 180)
            is_lease = Key == f"data/{lease}"
            if finished == is_lease:
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return {"Body": io.BytesIO(json.dumps({
                "schema_version": 1, "run_id": self.run, "attempt_id": self.attempt,
                "expires_at": utc_timestamp(now[0] + 60),
            }).encode())}

    def mint(run, attempt, ttl):
        assert attempts[run] == attempt and 0 < ttl <= hours * 3600 + 600
        minted.append(run)
        return {"run_id": run, "attempt_id": attempt, "credentials": {"observer": "synthetic-grant"},
                "bucket_uri": "s3://test-control/data", "expires_at": utc_timestamp(now[0] + ttl)}

    def call(_payload, arguments, _path, *, allocation_read=False):
        calls.append(arguments)
        if allocation_read:
            assert arguments == ["--allocation", task, "--coordinator", "b3", "--project", "test"]
            return {"task": task, "coordinator_id": "b3", "project": "test",
                    "terminal": now[0] >= completion}
        assert now[0] >= completion
        run = arguments[3]
        if arguments[1] == "retire-direct-r2":
            assert arguments[4:] == ["--attempt", attempts[run]]
            return {"run_id": run, "retired": True}
        assert arguments == ["experiment", "status", "--run", run, "--json"]
        return {"run_id": run, "attempt_id": attempts[run], "shared_allocation": task,
                "dstack": {"task": task, "status": "done", "terminal": True}, "completed": True,
                "attempt_terminal": {"run_id": run, "attempt_id": attempts[run],
                                     "state": "canceled" if run == run_ids[0] else "complete_local",
                                     "drain": {"complete": True}}}

    monkeypatch.setattr(batch_observation, "issue_observer", mint)
    monkeypatch.setattr(batch_observation, "_client", ReadClient)
    monkeypatch.setattr(batch, "_call", call)
    for step in range(hours * 120 + 8):
        if restart and step == 20:
            batch_observation.forget(job["payload"]["queue_root"], job["job_id"])
        result = batch.ExperimentBatch().advance(job)
        store.finish(job["job_id"], result)
        if result.state != "retry_wait":
            break
        if now[0] < completion:
            assert all(row["state"] == "submitted" for row in store.subjects(job["job_id"]))
        now[0] = result.available_at
        job = store.claim_next()
    assert result.state == "succeeded"
    assert minted == list(run_ids) * (2 if restart else 1)
    assert [arguments[0] for arguments in calls] == ["--allocation"] * 2 + ["experiment"] * 4
    assert [row["state"] for row in store.subjects(job["job_id"])] == ["canceled", "succeeded"]
    assert not batch_observation._READERS
    assert b"synthetic-grant" not in store.path.read_bytes()


def test_direct_observer_recovers_after_grant_window_without_resubmitting(tmp_path, monkeypatch):
    now = [time.time()]
    monkeypatch.setattr(batch.time, "time", lambda: now[0])
    store, job = setup_job(tmp_path, shared=True, direct_r2=True, direct_observation=True)
    route = {"coordinator_id": "b3", "project": "test", "not_after": int(now[0]) + 120}
    task, run_ids = submitted_shared_batch(store, job, observation=route)
    attempts = {run: f"attempt-{index:016x}" for index, run in enumerate(run_ids)}
    probe_times, retired = [], []
    recovery_at = now[0] + 1500

    def observe(*args):
        assert now[0] < route["not_after"]
        return "terminal-receipt" if args[2] == run_ids[0] else "unavailable"

    def call(_payload, arguments, _path, *, allocation_read=False):
        if allocation_read:
            assert arguments == ["--allocation", task, "--coordinator", "b3", "--project", "test"]
            probe_times.append(now[0])
            if now[0] < recovery_at:
                raise RuntimeError("Coordinator temporarily unavailable")
            return {"task": task, "coordinator_id": "b3", "project": "test", "terminal": True}
        run = arguments[3]
        attempt = attempts[run]
        assert now[0] >= recovery_at
        if arguments[1] == "retire-direct-r2":
            assert arguments[4:] == ["--attempt", attempt]
            retired.append(run)
            return {"run_id": run, "retired": True}
        assert arguments == ["experiment", "status", "--run", run, "--json"]
        return {"run_id": run, "attempt_id": attempt, "shared_allocation": task, "completed": True,
                "dstack": {"task": task, "status": "done", "terminal": True},
                "attempt_terminal": {"run_id": run, "attempt_id": attempt,
                                     "state": "succeeded", "drain": {"complete": True}}}

    monkeypatch.setattr(batch.batch_observation, "observe", observe)
    monkeypatch.setattr(batch, "_call", call)
    for _ in range(50):
        result = batch.ExperimentBatch().advance(job)
        store.finish(job["job_id"], result)
        subjects = store.subjects(job["job_id"])
        assert [row["detail"]["run_id"] for row in subjects] == list(run_ids)
        assert subjects[0]["detail"]["direct_observation"] == "terminal-receipt"
        if result.state == "succeeded":
            break
        assert result.state == "retry_wait"
        assert all(row["state"] == "submitted" for row in subjects)
        if now[0] < recovery_at:
            assert not any(row["detail"].get("allocation_released") for row in subjects)
            assert not retired
        now[0] = result.available_at
        job = store.claim_next()
    assert result.state == "succeeded"
    assert len(probe_times) > 3
    assert 30 <= min(b - a for a, b in zip(probe_times, probe_times[1:]))
    assert max(b - a for a, b in zip(probe_times, probe_times[1:])) <= 300
    assert retired == list(run_ids)


def test_follow_lock_allows_only_one_real_observer_process(tmp_path, monkeypatch):
    started = threading.Event()
    original = subprocess.Popen
    children = []
    status = json.dumps({"run_id": RUN, "dstack": {"status": "done"}, "completed": True}, indent=2)
    monkeypatch.setattr(
        batch,
        "_command",
        lambda *a, **kw: [
            sys.executable,
            "-u",
            "-c",
            "import time; print(" + repr(status) + ",flush=True); time.sleep(0.3)",
        ],
    )

    def popen(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        started.set()
        return child

    monkeypatch.setattr(batch.subprocess, "Popen", popen)
    first = threading.Thread(target=batch._follow, args=(str(tmp_path), RUN, tmp_path))
    first.start()
    assert started.wait(5)
    assert batch._follow(str(tmp_path), RUN, tmp_path) == 0
    first.join(5)
    assert not first.is_alive()
    assert len(children) == 1
    assert json.loads((tmp_path / (RUN + ".json")).read_text()) == json.loads(status)


def test_successful_process_without_terminal_snapshot_stops_instead_of_auth_loop(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        batch,
        "_command",
        lambda *a, **kw: [sys.executable, "-c", "print('[oversized command output withheld]')"],
    )
    assert batch._follow(str(tmp_path), RUN, tmp_path) == 1
    with pytest.raises(RuntimeError, match="recovery review"):
        batch._observer({"repo_root": str(tmp_path)}, RUN, tmp_path)


def test_failed_real_observer_requires_review_before_reconnect(tmp_path, monkeypatch):
    monkeypatch.setattr(
        batch, "_command", lambda *a, **kw: [sys.executable, "-c", "raise SystemExit(3)"]
    )
    assert batch._follow(str(tmp_path), RUN, tmp_path) == 3
    with pytest.raises(RuntimeError, match="recovery review"):
        batch._observer({"repo_root": str(tmp_path)}, RUN, tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("deadline", float("inf")),
        ("deadline", float("nan")),
        ("deadline", True),
        ("source_sha", "latest"),
    ],
)
def test_rejects_nonfinite_or_unfrozen_batches(tmp_path, field, value):
    _, job = setup_job(tmp_path)
    with pytest.raises(ValueError):
        batch.ExperimentBatch.validate_payload({**job["payload"], field: value})


def test_waiting_for_predecessor_creates_no_admission_session(tmp_path, monkeypatch):
    _, job = setup_job(tmp_path, after_run=RUN)
    monkeypatch.setattr(batch, "_observer", lambda *a: {"completed": False})
    monkeypatch.setattr(batch, "_call", lambda *a: pytest.fail("No service command while waiting"))
    assert batch.ExperimentBatch().advance(job).state == "retry_wait"


def test_one_dispatch_persists_uncertainty_before_child_start(tmp_path, monkeypatch):
    store, job = setup_job(tmp_path)
    git_ready(monkeypatch)
    commands = []

    def call(payload, arguments, output):
        commands.append(arguments)
        if arguments[1] == "operator-preflight":
            return {"status": "ready"}
        assert store.subjects(job["job_id"])[0]["state"] == "submission_uncertain"
        assert store.subjects(job["job_id"])[1]["state"] == "running"
        assert not (store.subjects(job["job_id"])[1].get("detail") or {}).get("run_id")
        return {"run_id": RUN, "image_digest": "image-sha"}

    monkeypatch.setattr(batch, "_call", call)
    result = batch.ExperimentBatch().advance(job)
    assert result.subjects[0].state == "submitted"
    assert [argv[1] for argv in commands] == ["operator-preflight", "launch"]
    assert commands[1][commands[1].index("--max-duration") + 1] == "14400"
    assert "--existing-runtime-only" in commands[1]


def test_lost_acknowledgement_never_resubmits(tmp_path, monkeypatch):
    store, job = setup_job(tmp_path)
    state(store, job, "submission_uncertain", {"submission_key": "intent-0"})
    monkeypatch.setattr(
        batch, "_call", lambda *a: pytest.fail("Must reconcile instead of resubmitting")
    )
    assert batch.ExperimentBatch().advance(job).state == "blocked"


@pytest.mark.parametrize("failure_state", ["blocked", "failed"])
def test_generic_job_retry_cannot_erase_uncertain_admission(tmp_path, monkeypatch, failure_state):
    store, job = setup_job(tmp_path)
    state(
        store,
        job,
        "submission_uncertain",
        {"submission_key": "intent-0", "admission_started": True},
    )
    store.finish(job["job_id"], batch.HandlerResult(state=failure_state))
    store.retry(job["job_id"])
    recovered = store.claim_next()
    monkeypatch.setattr(
        batch, "_call", lambda *a: pytest.fail("Retry must not duplicate uncertain admission")
    )
    assert batch.ExperimentBatch().advance(recovered).state == "blocked"


def test_generic_job_retry_retains_an_admitted_run(tmp_path, monkeypatch):
    store, job = setup_job(tmp_path)
    state(store, job, "submitted", {"run_id": RUN, "image_digest": "image-sha"})
    store.finish(job["job_id"], batch.HandlerResult(state="blocked"))
    store.retry(job["job_id"])
    recovered = store.claim_next()
    monkeypatch.setattr(batch, "_observer", lambda *a: {"completed": False})
    monkeypatch.setattr(
        batch, "_call", lambda *a: pytest.fail("Observe the admitted Run instead of new launch")
    )
    assert batch.ExperimentBatch().advance(recovered).state == "retry_wait"


@pytest.mark.parametrize("invalid", [None, "goal", "cutoff", "stale", "matches", "partial"])
def test_reviewed_absence_recovers_only_matching_complete_post_failure_evidence(
    tmp_path, monkeypatch, invalid
):
    store, job = setup_job(tmp_path)
    state(store, job, "submission_uncertain", {"admission_started": True})
    store.finish(job["job_id"], batch.HandlerResult(state="failed"))
    store.retry(job["job_id"])
    recovered = store.claim_next()
    work = store.work_root / job["job_id"]
    work.mkdir(parents=True, exist_ok=True)
    failed = work / "intent-0-admission.json"
    failed.write_text('{"returncode":1,"records":[]}')
    proof = {
        "reviewed": True,
        "status": "not_admitted",
        "complete_search": True,
        "submission_key": "intent-0",
        "goal_slug": "Mario/Level1-1",
        "matches": [],
        "unresolved_candidates": [],
        "observed_at": time.time() + 1,
        "created_since": datetime.fromtimestamp(job["created_at"] - 60, UTC).isoformat(),
    }
    if invalid == "goal":
        proof["goal_slug"] = "Mario/Level1-2"
    elif invalid == "cutoff":
        proof["created_since"] = datetime.fromtimestamp(job["created_at"] + 60, UTC).isoformat()
    elif invalid == "stale":
        proof["observed_at"] = failed.stat().st_mtime - 1
    elif invalid == "matches":
        proof["matches"] = [{"run_id": RUN}]
    elif invalid == "partial":
        proof["complete_search"] = False
    (work / "intent-0-reviewed-absence.json").write_text(json.dumps(proof))
    monkeypatch.setattr(batch, "_call", lambda *a: pytest.fail("No admission during review"))
    result = batch.ExperimentBatch().advance(recovered)
    assert result.state == ("blocked" if invalid else "retry_wait")
    detail = store.subjects(job["job_id"])[0]["detail"]
    assert detail["admission_started"] is bool(invalid)
    if not invalid:
        assert len(list(work.glob("intent-0-failed-before-reconciliation-*.json"))) == 1
        assert not failed.exists()


def test_source_drift_never_approves_or_admits(tmp_path, monkeypatch):
    _, job = setup_job(tmp_path)
    monkeypatch.setattr(batch.subprocess, "check_output", lambda *a, **kw: "changed")
    monkeypatch.setattr(batch, "_call", lambda *a: pytest.fail("No access under source drift"))
    assert batch.ExperimentBatch().advance(job).state == "blocked"


@pytest.mark.parametrize("finished", [False, True])
def test_no_next_admission_without_terminal_and_first_gpu_verification(
    tmp_path, monkeypatch, finished
):
    store, job = setup_job(tmp_path)
    state(store, job, "submitted", {"run_id": RUN, "image_digest": "image-sha"})
    monkeypatch.setattr(
        batch,
        "_observer",
        lambda *a: {
            "completed": finished,
            "attempt_terminal": {"state": "succeeded", "drain": {"complete": True}},
        },
    )
    monkeypatch.setattr(batch, "_call", lambda *a: pytest.fail("First worker not verified"))
    assert batch.ExperimentBatch().advance(job).state == ("blocked" if finished else "retry_wait")


def test_complete_gpu_verified_run_still_requires_delivery_drain(tmp_path, monkeypatch):
    store, job = setup_job(tmp_path)
    state(store, job, "submitted", {"run_id": RUN, "image_digest": "image-sha"})
    startup_proof(store, job)
    monkeypatch.setattr(
        batch,
        "_observer",
        lambda *a: {
            "completed": True,
            "attempt_terminal": {"state": "succeeded", "drain": {"complete": False}},
        },
    )
    assert batch.ExperimentBatch().advance(job).state == "blocked"


def test_operational_failure_stops_batch_instead_of_spending_more_slots(tmp_path, monkeypatch):
    store, job = setup_job(tmp_path)
    state(store, job, "submitted", {"run_id": RUN, "image_digest": "image-sha"})
    startup_proof(store, job)
    monkeypatch.setattr(
        batch,
        "_observer",
        lambda *a: {"completed": True, "attempt_terminal": {"state": "resumable_failure"}},
    )
    result = batch.ExperimentBatch().advance(job)
    assert result.state == "blocked"
    assert result.subjects[0].state == "failed"


@pytest.mark.parametrize("terminal_state", ["succeeded", "stopped"])
def test_first_terminal_run_records_evidence_before_advancing(
    tmp_path, monkeypatch, terminal_state
):
    store, job = setup_job(tmp_path)
    state(store, job, "submitted", {"run_id": RUN, "image_digest": "image-sha"})
    startup_proof(store, job)
    monkeypatch.setattr(
        batch,
        "_observer",
        lambda *a: {
            "completed": True,
            "attempt_terminal": {
                "state": terminal_state,
                "final_step": 1000,
                "drain": {"complete": True},
            },
        },
    )
    monkeypatch.setattr(
        batch, "_call", lambda *a: pytest.fail("Do not admit next Run in same advance")
    )
    result = batch.ExperimentBatch().advance(job)
    assert result.state == "retry_wait"
    assert result.subjects[0].state == "succeeded"
    assert result.subjects[0].detail["attempt_terminal"]["final_step"] == 1000


def test_dispatch_uses_the_normal_cli_and_needs_no_personal_runner(tmp_path):
    assert batch._command({"repo_root": str(tmp_path)}, ["experiment", "status"]) == [
        sys.executable, "-m", "gradlab.main", "experiment", "status"
    ]
    assert batch._command({"repo_root": str(tmp_path)}, ["--run", RUN], follow=True) == [
        sys.executable, "-m", "gradlab.main", "experiment", "follow", "--run", RUN
    ]


def test_checkout_validation_does_not_require_launcher_metadata(tmp_path):
    _, job = setup_job(tmp_path)
    assert not (tmp_path / ".runbox.yaml").exists()
    assert batch.ExperimentBatch.validate_payload(job["payload"])["repo_root"] == str(tmp_path)


def test_supplied_command_executors_are_explicit_argv_and_do_not_fall_back(tmp_path, monkeypatch):
    monkeypatch.setenv("GRADLAB_EXPERIMENT_COMMAND", json.dumps([sys.executable, "-B"]))
    monkeypatch.setenv("GRADLAB_FOLLOW_COMMAND", json.dumps([sys.executable, "-u"]))
    assert batch._command({}, ["experiment", "status"]) == [sys.executable, "-B", "experiment", "status"]
    assert batch._command({}, ["--run", RUN], follow=True) == [sys.executable, "-u", "--run", RUN]
    for value in ["not json", "[]", '["relative"]', json.dumps([sys.executable, "bad\nargument"]),
                  json.dumps([sys.executable, "x" * 4097]), json.dumps([sys.executable] * 33)]:
        monkeypatch.setenv("GRADLAB_EXPERIMENT_COMMAND", value)
        with pytest.raises(ValueError):
            batch._command({}, ["experiment", "status"])


def test_real_command_receives_supplied_environment_without_secret_bootstrap(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPLIED_OPERATOR_FIXTURE", "present")
    script = "import os,json; print(json.dumps({'supplied':os.environ.get('SUPPLIED_OPERATOR_FIXTURE')=='present'}))"
    monkeypatch.setenv("GRADLAB_EXPERIMENT_COMMAND", json.dumps([sys.executable, "-c", script]))
    assert batch._call({"repo_root": str(tmp_path)}, [], tmp_path / "receipt.json") == {"supplied": True}
