"""Deferred experiment admission in the existing durable job queue.

Commands inherit the operator's supplied environment. Queue payloads and
observer snapshots contain metadata, never session capabilities.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from gradlab import batch_observation
from gradlab.clock import parse_utc_datetime
from gradlab.dstack_backend import SharedTraining, allocation_id
from gradlab.seeds import validate_training_seed

from gradlab.job_queue import (
    HandlerResult,
    JobStore,
    JobSubject,
    SubjectUpdate,
    ensure_flusher,
    register_handler,
)

TYPE = "experiment-batch"
VERSION = 1
RUN = re.compile(r"gradlab-[0-9a-f]{32}\Z")
ALLOCATION_PROBE_COMMAND = "GRADLAB_ALLOCATION_STATUS_COMMAND"
DIRECT_POLL_SECONDS = 30
SHARED_OBSERVATION_MAX_BACKOFF = 300


def _observation_backoff(failures: int) -> int:
    return min(SHARED_OBSERVATION_MAX_BACKOFF, DIRECT_POLL_SECONDS * max(1, failures))


def _write(path: Path, value: dict) -> None:
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, sort_keys=True) + "\n")
    pending.replace(path)


def _rows(text: str) -> list[dict]:
    result = []
    decoder = json.JSONDecoder()
    while text.strip():
        text = text.lstrip()
        try:
            item, end = decoder.raw_decode(text)
        except ValueError:
            _, _, text = text.partition("\n")
            continue
        if isinstance(item, dict):
            result.append(item)
        text = text[end:]
    return result


def _shared_member_staged(receipt: dict, allocation: str) -> bool:
    dstack = receipt.get("dstack") or {}
    return (
        RUN.fullmatch(str(receipt.get("run_id") or "")) is not None
        and isinstance(receipt.get("attempt_id"), str)
        and bool(receipt["attempt_id"])
        and dstack.get("task") == allocation
        and dstack.get("status") == "staged"
    )


def _duration_arguments(intent: dict) -> list[str]:
    duration = intent.get("max_duration_seconds")
    return ["--max-duration", str(duration)] if duration is not None else []


def _command(payload: dict, arguments: list[str], *, follow: bool = False,
             allocation_read: bool = False) -> list[str]:
    # A caller may explicitly supply a nonsecret argv executor. Never discover
    # launchers from checkout metadata or place capabilities in this vector.
    field = ALLOCATION_PROBE_COMMAND if allocation_read else (
        "GRADLAB_FOLLOW_COMMAND" if follow else "GRADLAB_EXPERIMENT_COMMAND"
    )
    if field in os.environ:
        raw = os.environ[field]
        if len(raw.encode()) > 65536:
            raise ValueError("Invalid supplied experiment command")
        prefix = json.loads(raw)
        if (
            not isinstance(prefix, list)
            or not 1 <= len(prefix) <= 32
            or any(not isinstance(value, str) or len(value.encode()) > 4096
                   or re.search(r"[\x00-\x1f\x7f-\x9f]", value) for value in prefix)
            or not Path(prefix[0]).is_absolute()
        ):
            raise ValueError("Invalid supplied experiment command")
        return [*prefix, *arguments]
    if allocation_read:
        raise ValueError("Direct observation requires an explicit reviewed allocation status command")
    prefix = ["experiment", "follow"] if follow else []
    return [sys.executable, "-m", "gradlab.main", *prefix, *arguments]


def _call(payload: dict, arguments: list[str], output: Path, *, allocation_read: bool = False) -> dict:
    try:
        result = subprocess.run(
            _command(payload, arguments, allocation_read=True) if allocation_read
            else _command(payload, arguments),
            cwd=payload["repo_root"],
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.SubprocessError:
        raise RuntimeError(
            "Experiment command interrupted; inspect durable admission before recovery"
        ) from None
    rows = _rows(result.stdout)
    # Do not retain provider diagnostics or credential-bearing URLs.
    _write(output, {"returncode": result.returncode, "records": rows})
    if result.returncode:
        raise RuntimeError("Experiment command failed; private provider output withheld")
    return next((r for r in reversed(rows) if "event" not in r), {})


def _observer(payload: dict, run: str, work: Path) -> dict | None:
    snapshot, lock = work / (run + ".json"), work / (run + ".lock")
    if (work / (run + ".observer-error.json")).exists():
        raise RuntimeError("Run observer exited unsuccessfully; access/recovery review required")
    start = False
    with lock.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            terminal = json.loads(snapshot.read_text()) if snapshot.exists() else {}
            if terminal.get("completed"):
                return terminal
            start = True
    if start:
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "gradlab.experiment_batch",
                "_follow",
                "--repo",
                payload["repo_root"],
                "--run",
                run,
                "--work",
                str(work),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            cwd=payload["repo_root"],
        )
    return json.loads(snapshot.read_text()) if snapshot.exists() else None


def _follow(root: str, run: str, work: Path) -> int:
    if not RUN.fullmatch(run):
        raise ValueError("Invalid Run identity")
    with (work / (run + ".lock")).open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        try:
            child = subprocess.Popen(
                _command({"repo_root": root}, ["--run", run, "--pretty"], follow=True),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                cwd=root,
            )
        except OSError, RuntimeError:
            _write(work / (run + ".observer-error.json"), {"startup_failed": True})
            return 1
        try:
            pending = []
            latest = None
            for line in child.stdout:
                if pending:
                    pending.append(line)
                    if line.rstrip("\r\n") != "}":
                        continue
                    text = "".join(pending)
                    pending = []
                elif line.strip() == "{":
                    pending = [line]
                    continue
                else:
                    text = line
                for row in _rows(text):
                    if row.get("run_id") == run and "dstack" in row:
                        _write(work / (run + ".json"), row)
                        latest = row
            code = child.wait()
            if code or not latest or not latest.get("completed"):
                _write(
                    work / (run + ".observer-error.json"),
                    {
                        "returncode": code,
                        "terminal_snapshot_received": bool(latest and latest.get("completed")),
                    },
                )
                return code or 1
            return 0
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=30)


class ExperimentBatch:
    job_type, version = TYPE, VERSION

    @classmethod
    def validate_payload(cls, value):
        p = dict(value)
        root = Path(str(p.get("repo_root", ""))).resolve()
        if not (root / "pyproject.toml").is_file() or not (root / "src/gradlab").is_dir():
            raise ValueError("Batch requires an existing GradLab checkout")
        if not re.fullmatch("[0-9a-f]{40}", str(p.get("source_sha", ""))):
            raise ValueError("Batch requires an immutable source SHA")
        if not re.fullmatch(r"[a-z0-9-]{1,120}", str(p.get("batch_id", ""))):
            raise ValueError("Batch requires a stable identity")
        if not Path(str(p.get("queue_root", ""))).is_absolute():
            raise ValueError("Batch requires the durable queue root")
        intents = p.get("intents")
        if not isinstance(intents, list) or not 1 <= len(intents) <= 31:
            raise ValueError("Batch requires 1..31 finite intents")
        if "shared_training" in p:
            policy = SharedTraining.from_document(p["shared_training"])
            if len(intents) < 2 or policy.max_concurrent_runs < 2:
                raise ValueError("Shared training requires at least two intents and two slots")
        worker_access = p.get("worker_access", "agent-vault")
        if worker_access not in {"agent-vault", "direct-r2"} or (
            worker_access == "direct-r2" and "shared_training" not in p
        ):
            raise ValueError("Direct R2 worker access requires a shared batch")
        status_access = p.get("status_access", "agent-vault")
        if status_access not in {"agent-vault", "direct-r2"} or (
            status_access == "direct-r2" and worker_access != "direct-r2"
        ):
            raise ValueError("Direct status access requires direct R2 worker access")
        keys = set()
        for intent in intents:
            if not isinstance(intent, dict) or not re.fullmatch(
                r"[a-z0-9-]{1,120}", str(intent.get("key", ""))
            ):
                raise ValueError("Invalid batch intent")
            if intent["key"] in keys:
                raise ValueError("Duplicate batch intent")
            keys.add(intent["key"])
            recipe = Path(str(intent.get("recipe", "")))
            if (
                recipe.is_absolute()
                or ".." in recipe.parts
                or not str(recipe).startswith("experiments/goals/")
            ):
                raise ValueError("Invalid batch recipe")
            if not (root / recipe).is_file() or recipe.suffix != ".yaml":
                raise ValueError("Batch recipe is missing")
            duration = intent.get("max_duration_seconds")
            if duration is not None and (type(duration) is not int or duration < 1):
                raise ValueError("An explicit batch duration must be a positive integer")
            if worker_access == "direct-r2":
                from gradlab.direct_r2_access import check_duration

                check_duration(duration)
                if intent.get("checkpoint_eval_backend", "none") != "none":
                    raise ValueError("Direct R2 batches require disabled checkpoint evaluation")
            if type(intent.get("seed")) is not int:
                raise ValueError("Batch requires an explicit seed")
            if not isinstance(intent.get("description"), str) or not intent["description"].strip():
                raise ValueError("Batch requires each Run's purpose")
            if not isinstance(intent.get("overrides", []), list) or any(
                not isinstance(v, str) for v in intent.get("overrides", [])
            ):
                raise ValueError("Invalid recipe overrides")
            if "shared_training" in p and intent.get("checkpoint_eval_backend", "none") not in {
                "none", "training-container"
            }:
                raise ValueError("Shared Checkpoint evaluation must use the training container or none")
        if p.get("after_run") and not RUN.fullmatch(str(p["after_run"])):
            raise ValueError("Invalid predecessor Run")
        if (
            type(p.get("deadline")) not in (int, float)
            or not math.isfinite(p["deadline"])
            or p["deadline"] <= 0
        ):
            raise ValueError("Batch requires a finite admission deadline")
        if not re.fullmatch(r"[a-z0-9-]+", str(p.get("target", ""))):
            raise ValueError("Batch requires an explicit local target")
        p["repo_root"] = str(root)
        return p

    def advance(self, job):
        p = self.validate_payload(job["payload"])
        store = JobStore(p["queue_root"])
        work = store.work_root / job["job_id"]
        work.mkdir(mode=0o700, parents=True, exist_ok=True)
        subjects = {
            s["subject_id"]: s
            for s in store.subjects(job["job_id"])
            if s["subject_type"] == "experiment-intent"
        }
        wait = HandlerResult(state="retry_wait", available_at=time.time() + 30)
        if job.get("cancel_requested"):
            batch_observation.forget(p["queue_root"], job["job_id"])
            return HandlerResult(
                state="canceled",
                message="Future admissions canceled; admitted Runs retain their finite bounds",
            )
        if "shared_training" in p:
            return self._advance_shared(p, job, store, work, subjects, wait)
        if time.time() >= p["deadline"]:
            return HandlerResult(state="blocked", message="Batch admission deadline expired")
        if p.get("after_run"):
            previous = _observer(p, p["after_run"], work)
            if not previous or not previous.get("completed"):
                return wait
        for index, intent in enumerate(p["intents"]):
            subject = subjects[intent["key"]]
            detail = subject.get("detail") or {}
            if detail.get("admission_started") and not detail.get("run_id"):
                proof_path = work / (intent["key"] + "-reviewed-absence.json")
                failed_path = work / (intent["key"] + "-admission.json")
                proof = json.loads(proof_path.read_text()) if proof_path.exists() else {}
                failed = json.loads(failed_path.read_text()) if failed_path.exists() else {}
                if (
                    proof.get("reviewed") is True
                    and proof.get("status") == "not_admitted"
                    and proof.get("complete_search") is True
                    and proof.get("submission_key") == intent["key"]
                    and proof.get("goal_slug")
                    == str(Path(intent["recipe"]).parent.parent).removeprefix("experiments/goals/")
                    and proof.get("matches") == []
                    and proof.get("unresolved_candidates") == []
                    and type(proof.get("observed_at")) in (int, float)
                    and math.isfinite(proof["observed_at"])
                    and failed.get("returncode", 0) != 0
                    and proof["observed_at"] >= failed_path.stat().st_mtime
                    and parse_utc_datetime(proof["created_since"]).timestamp() <= job["created_at"]
                ):
                    digest = hashlib.sha256(proof_path.read_bytes()).hexdigest()
                    failed_path.rename(
                        work / (intent["key"] + "-failed-before-reconciliation-" + digest + ".json")
                    )
                    store.checkpoint(
                        job["job_id"],
                        kind="admission-absence-reviewed",
                        subjects=(
                            SubjectUpdate(
                                "experiment-intent",
                                intent["key"],
                                "running",
                                {"admission_started": False, "reviewed_absence_sha256": digest},
                            ),
                        ),
                    )
                    return wait
                return HandlerResult(
                    state="blocked",
                    message="Admission acknowledgement is uncertain; reconcile immutable manifests before recovery",
                )
            if subject["state"] in {"succeeded", "failed"}:
                continue
            if detail.get("run_id"):
                status = _observer(p, detail["run_id"], work)
                if not status or not status.get("completed"):
                    return wait
                terminal = status.get("attempt_terminal") or {}
                if index == 0:
                    ack = work / "startup-verified.json"
                    proof = json.loads(ack.read_text()) if ack.exists() else {}
                    if (
                        proof.get("run_id") != detail["run_id"]
                        or proof.get("image_digest") != detail.get("image_digest")
                        or any(
                            proof.get(k) is not True
                            for k in (
                                "gpu_assigned",
                                "cuda_tensor_verified",
                                "learner_cuda_verified",
                            )
                        )
                    ):
                        return HandlerResult(
                            state="blocked",
                            message="First worker needs reviewed GPU/CUDA/learner startup verification before further admission",
                        )
                state = (
                    "succeeded" if terminal.get("state") in {"succeeded", "stopped"} else "failed"
                )
                if terminal.get("state") == "resumable_failure":
                    return HandlerResult(
                        state="blocked",
                        message="Operational Run failure requires review before more admissions",
                        subjects=(
                            SubjectUpdate(
                                "experiment-intent",
                                intent["key"],
                                "failed",
                                {**detail, "attempt_terminal": terminal},
                            ),
                        ),
                    )
                if state == "succeeded" and not (terminal.get("drain") or {}).get("complete"):
                    return HandlerResult(
                        state="blocked",
                        message="Successful Run is missing complete delivery/drain evidence",
                    )
                return HandlerResult(
                    state="retry_wait",
                    available_at=time.time() + 30,
                    subjects=(
                        SubjectUpdate(
                            "experiment-intent",
                            intent["key"],
                            state,
                            {**detail, "attempt_terminal": terminal},
                        ),
                    ),
                )
            if subject["state"] == "submission_uncertain" or detail.get("admission_started"):
                return HandlerResult(
                    state="blocked",
                    message="Admission acknowledgement is uncertain; reconcile immutable manifests before recovery",
                )
            if time.time() >= p["deadline"]:
                return HandlerResult(state="blocked", message="Batch admission deadline expired")
            sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=p["repo_root"], text=True
            ).strip()
            dirty = subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=p["repo_root"], text=True
            ).strip()
            if sha != p["source_sha"] or dirty:
                return HandlerResult(
                    state="blocked",
                    message="Batch source changed or is dirty; no automatic approval or admission",
                )
            common = [
                "--recipe-file",
                intent["recipe"],
                "--target",
                p["target"],
                "--checkpoint-eval-backend",
                "none",
            ]
            for override in intent.get("overrides", []):
                common += ["--set", override]
            ready = _call(
                p,
                ["experiment", "operator-preflight", *common, "--json"],
                work / (intent["key"] + "-preflight.json"),
            )
            if ready.get("status") != "ready":
                return HandlerResult(state="blocked", message="Experiment preflight is not ready")
            # Persist before the child can perform admission. A crash in this
            # interval always requires reconciliation, never duplicate launch.
            canceled = store.checkpoint(
                job["job_id"],
                kind="admission-starting",
                subjects=(
                    SubjectUpdate(
                        "experiment-intent",
                        intent["key"],
                        "submission_uncertain",
                        {"submission_key": intent["key"], "admission_started": True},
                    ),
                ),
            )
            if canceled:
                return HandlerResult(state="canceled", message="Canceled before admission")
            receipt = _call(
                p,
                [
                    "experiment",
                    "launch",
                    *common,
                    "--seed",
                    str(intent["seed"]),
                    "--compute",
                    "local",
                    *_duration_arguments(intent),
                    "--existing-runtime-only",
                    "--submission-key",
                    intent["key"],
                    "--run-description",
                    intent["description"],
                    "--json",
                ],
                work / (intent["key"] + "-admission.json"),
            )
            run = receipt.get("run_id", "")
            if not RUN.fullmatch(run):
                return HandlerResult(
                    state="blocked",
                    message="Admission receipt missing; reconcile immutable manifests",
                )
            return HandlerResult(
                state="retry_wait",
                available_at=time.time() + 1,
                subjects=(SubjectUpdate("experiment-intent", intent["key"], "submitted", receipt),),
            )
        # Intent identity reservations remain permanent. The fleet reservation
        # is released only after every admitted Run has terminal evidence.
        with store.connection() as connection:
            connection.execute(
                "UPDATE job_subjects SET exclusive_key = NULL WHERE job_id = ? AND exclusive_key = ?",
                (job["job_id"], "experiment-batch:" + p["target"]),
            )
        return HandlerResult(
            state="succeeded",
            message="All bounded batch intents reached terminal evidence; scientific qualification remains separate",
        )


    def _advance_shared(self, p, job, store, work, subjects, wait):
        task = allocation_id(p["batch_id"])
        intents = p["intents"]
        rows = [subjects[intent["key"]] for intent in intents]
        details = [subject.get("detail") or {} for subject in rows]
        submission_path = work / "allocation-submission.json"
        if submission_path.is_file():
            saved_apply = json.loads(submission_path.read_text())
            receipt = next(
                (record for record in reversed(saved_apply["records"]) if "event" not in record),
                {},
            )
            if (
                saved_apply["returncode"] == 0
                and all(_shared_member_staged(detail, task) for detail in details)
                and receipt.get("allocation") == task
                and receipt.get("runs") == [detail["run_id"] for detail in details]
            ):
                if p.get("status_access") == "direct-r2" and not details[0].get("allocation_released"):
                    return self._observe_shared_direct(p, job, work, rows, task, receipt)
                return self._observe_shared(p, job, store, work, rows, task)
        if submission_path.exists() or any(
            detail.get("shared_submission_started")
            or subject["state"] in {"submission_uncertain", "submitted"}
            for subject, detail in zip(rows, details)
        ):
            return HandlerResult(
                state="blocked",
                message="Shared admission acknowledgement is uncertain; reconcile the allocation and member manifests",
            )
        if time.time() >= p["deadline"]:
            return HandlerResult(state="blocked", message="Shared allocation admission deadline expired")
        if p.get("after_run"):
            previous = _observer(p, p["after_run"], work)
            if not previous or not previous.get("completed"):
                return wait
        if p.get("status_access") == "direct-r2":
            from gradlab.direct_r2_access import issuer_command

            try:
                issuer_command()
                _command(p, [], allocation_read=True)
                if "GRADLAB_EXPERIMENT_COMMAND" not in os.environ:
                    raise ValueError("An explicit operator command is required")
                _command(p, [])
            except (RuntimeError, ValueError):
                return HandlerResult(
                    state="blocked", message="Configure the reviewed direct R2 observation commands",
                )
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=p["repo_root"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=p["repo_root"], text=True).strip()
        if sha != p["source_sha"] or dirty:
            return HandlerResult(state="blocked", message="Shared allocation source changed or is dirty")

        for intent, subject in zip(intents, rows):
            saved = subject.get("detail") or {}
            if _shared_member_staged(saved, task):
                continue
            if saved:
                return HandlerResult(state="blocked", message="Unrecognized shared member staging evidence")
            detail = {"submission_key": intent["key"], "shared_allocation": task}
            canceled = store.checkpoint(
                job["job_id"], kind="shared-member-staging",
                subjects=(SubjectUpdate("experiment-intent", intent["key"], "submission_uncertain", detail),),
            )
            if canceled:
                return HandlerResult(state="canceled", message="Canceled before shared staging")
            options = []
            for override in intent.get("overrides", []):
                options += ["--set", override]
            if p.get("worker_access") == "direct-r2":
                options += ["--worker-access", "direct-r2"]
            receipt = _call(
                p,
                ["experiment", "launch", "--recipe-file", intent["recipe"], "--target", p["target"],
                 "--compute", "local", "--checkpoint-eval-backend", intent.get("checkpoint_eval_backend", "none"),
                 "--seed", str(intent["seed"]), *_duration_arguments(intent),
                 "--existing-runtime-only", "--submission-key", intent["key"],
                 "--run-description", intent["description"],
                 "--stage-shared-allocation", task, json.dumps(p["shared_training"], separators=(",", ":")),
                 "--json", *options],
                work / (intent["key"] + "-admission.json"),
            )
            if not _shared_member_staged(receipt, task):
                return HandlerResult(state="blocked", message="Shared member manifest receipt is missing")
            return HandlerResult(
                state="retry_wait", available_at=time.time() + 1,
                subjects=(SubjectUpdate("experiment-intent", intent["key"], "running", receipt),),
            )

        details = [{**detail, "shared_submission_started": True} for detail in details]
        canceled = store.checkpoint(
            job["job_id"], kind="shared-allocation-submitting",
            subjects=tuple(
                SubjectUpdate("experiment-intent", intent["key"], "submission_uncertain", detail)
                for intent, detail in zip(intents, details)
            ),
        )
        if canceled:
            return HandlerResult(state="canceled", message="Canceled before shared submission")
        arguments = ["experiment", "submit-shared", "--allocation", task]
        for detail in details:
            arguments += ["--run", detail["run_id"]]
        receipt = _call(p, arguments, work / "allocation-submission.json")
        if receipt.get("allocation") != task or receipt.get("runs") != [detail["run_id"] for detail in details]:
            return HandlerResult(state="blocked", message="Shared task admission receipt is missing")
        return HandlerResult(
            state="retry_wait", available_at=time.time() + 1,
            subjects=tuple(
                SubjectUpdate("experiment-intent", intent["key"], "submitted", detail)
                for intent, detail in zip(intents, details)
            ),
        )

    def _observe_shared_direct(self, p, job, work, rows, task, receipt):
        route = receipt.get("observation")
        details = [dict(row["detail"]) for row in rows]
        now = time.time()
        if (not isinstance(route, dict) or type(route.get("not_after")) is not int
                or not all(isinstance(route.get(key), str) and route[key]
                           for key in ("coordinator_id", "project"))
                or any(detail["dstack"].get(key) != route[key] for detail in details
                       for key in ("coordinator_id", "project"))):
            batch_observation.forget(p["queue_root"], job["job_id"])
            return HandlerResult(state="blocked", message="The admitted allocation lacks a verified observation route")

        probe = dict(details[0].get("allocation_probe") or {})
        observation_expired = now >= route["not_after"]
        if observation_expired:
            batch_observation.forget(p["queue_root"], job["job_id"])
        changed = False
        for detail in details:
            previous = detail.get("direct_observation")
            if observation_expired or previous == "terminal-receipt":
                continue
            if detail.get("observation_retry_at", 0) > now:
                continue
            observed = batch_observation.observe(p["queue_root"], job["job_id"], detail["run_id"],
                                                 detail["attempt_id"], route["not_after"])
            failures = detail.get("direct_observation_failures", 0) + 1 if observed == "unavailable" else 0
            detail.update(direct_observation=observed, observed_at=now,
                          direct_observation_failures=failures,
                          observation_retry_at=now + _observation_backoff(failures))
            changed |= previous != observed and observed != "live"

        live = any(detail.get("direct_observation") == "live" for detail in details)
        retry_probe = observation_expired or bool(probe.get("failures")) or not live
        if (changed or retry_probe or probe.get("pending", False)) and now >= probe.get("next_at", 0):
            arguments = ["--allocation", task, "--coordinator", route["coordinator_id"],
                         "--project", route["project"]]
            try:
                status = _call(p, arguments, work / "allocation-status.json", allocation_read=True)
            except (OSError, RuntimeError, ValueError):
                status = {}
            verified = (status.get("task") == task and status.get("coordinator_id") == route["coordinator_id"]
                        and status.get("project") == route["project"] and type(status.get("terminal")) is bool)
            failures = 0 if verified else probe.get("failures", 0) + 1
            delay = _observation_backoff(failures) if failures else (300 if not live else 60)
            probe = {"next_at": now + delay, "failures": failures}
            if verified and status["terminal"]:
                details[0]["allocation_released"] = True
                batch_observation.forget(p["queue_root"], job["job_id"])
        elif changed:
            probe["pending"] = True
        details[0]["allocation_probe"] = probe
        released = details[0].get("allocation_released", False)
        updates = tuple(SubjectUpdate("experiment-intent", row["subject_id"], "submitted", detail)
                        for row, detail in zip(rows, details))
        unavailable = probe.get("failures") or any(d.get("direct_observation") == "unavailable" for d in details)
        next_poll = max(now + DIRECT_POLL_SECONDS, probe["next_at"]) if observation_expired else now + DIRECT_POLL_SECONDS
        return HandlerResult(state="retry_wait", available_at=now if released else next_poll,
                             message=("Shared allocation observation unavailable; retrying automatically"
                                      if not released and unavailable else None),
                             subjects=updates)

    def _observe_shared(self, p, job, store, work, rows, task):
        # Serialize short status sessions through the queue worker. Concurrent
        # followers can contend for the same managed transport, and one lost
        # connection must not determine a member's outcome.
        pending = [row for row in rows if not row["detail"].get("attempt_terminal")]
        if pending:
            now = time.time()
            eligible = [row for row in pending if row["detail"].get("status_retry_at", 0) <= now]
            if not eligible:
                return HandlerResult(state="retry_wait", available_at=min(
                    row["detail"]["status_retry_at"] for row in pending
                ), message="Shared member status unavailable; retrying automatically")
            subject = min(eligible, key=lambda row: row["detail"].get("observed_at", 0))
            detail = dict(subject["detail"])
            run = detail["run_id"]
            prior_failures = detail.pop("observation_failures", 0)
            detail.pop("status_retry_at", None)
            try:
                status = _call(
                    p, ["experiment", "status", "--run", run, "--json"],
                    work / (run + ".shared-status.json"),
                )
            except (OSError, RuntimeError):
                status = {}
            detail["observed_at"] = time.time()
            dstack = status.get("dstack") or {}
            terminal = status.get("attempt_terminal") or {}
            completed = status.get("completed") is True
            observed = (
                status.get("run_id") == run
                and status.get("attempt_id") == detail["attempt_id"]
                and status.get("shared_allocation") == task
                and dstack.get("task") == task
                and dstack.get("status") not in {None, "unreachable", "not-found"}
                and isinstance(status.get("completed"), bool)
                and (not completed or (
                    dstack.get("terminal") is True
                    and terminal.get("run_id") == run
                    and terminal.get("attempt_id") == detail["attempt_id"]
                ))
            )
            if (observed and p.get("worker_access") == "direct-r2"
                    and not detail.get("worker_credentials_retired") and dstack.get("terminal") is True):
                arguments = ["experiment", "retire-direct-r2", "--run", run]
                if p.get("status_access") == "direct-r2":
                    arguments += ["--attempt", detail["attempt_id"]]
                try:
                    result = _call(p, arguments, work / (run + ".worker-retirement.json"))
                except (OSError, RuntimeError):
                    result = {}
                observed = result.get("run_id") == run and result.get("retired") is True
                if observed:
                    detail["worker_credentials_retired"] = True
            failures = 0 if observed else prior_failures + 1
            if failures:
                detail["observation_failures"] = failures
                detail["status_retry_at"] = time.time() + _observation_backoff(failures)
            elif completed:
                detail["attempt_terminal"] = terminal
            update = SubjectUpdate("experiment-intent", subject["subject_id"], "submitted", detail)
            return HandlerResult(
                state="retry_wait",
                message="Shared member status unavailable; retrying automatically" if failures else None,
                available_at=time.time() + (
                    1 if detail.get("attempt_terminal") else max(1, 30 / len(pending))
                ),
                subjects=(update,),
            )

        updates = []
        for row in rows:
            detail = row["detail"]
            terminal = detail["attempt_terminal"]
            outcome = "failed"
            if (terminal.get("drain") or {}).get("complete"):
                if terminal.get("state") in {"succeeded", "stopped", "complete_local"}:
                    outcome = "succeeded"
                elif terminal.get("state") == "canceled":
                    outcome = "canceled"
            updates.append(SubjectUpdate("experiment-intent", row["subject_id"], outcome, detail))
        with store.connection() as connection:
            connection.execute(
                "UPDATE job_subjects SET exclusive_key = NULL WHERE job_id = ? AND exclusive_key = ?",
                (job["job_id"], "experiment-batch:" + p["target"]),
            )
        return HandlerResult(
            state="failed" if any(update.state == "failed" for update in updates) else "succeeded",
            message="Shared dstack task released; each Run has its own terminal outcome",
            subjects=tuple(updates),
        )


def register_job_handler():
    register_handler(TYPE, VERSION, ExperimentBatch, replace=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["enqueue", "_follow"])
    parser.add_argument("--file", type=Path)
    parser.add_argument("--repo")
    parser.add_argument("--run")
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if args.action == "_follow":
        return _follow(args.repo, args.run, args.work)
    payload = ExperimentBatch.validate_payload(json.loads(args.file.read_text()))
    # Check new admissions only. Existing jobs still need observation and retirement.
    for intent in payload["intents"]:
        validate_training_seed(intent["seed"], label=f"{intent['key']}.seed")
    store = JobStore(payload["queue_root"])
    queued = store.enqueue(
        job_type=TYPE,
        handler_version=VERSION,
        payload=payload,
        idempotency_key=payload["batch_id"],
        subjects=[
            JobSubject(
                "compute-batch",
                payload["target"],
                exclusive_key="experiment-batch:" + payload["target"],
            )
        ]
        + [
            JobSubject(
                "experiment-intent",
                item["key"],
                exclusive_key="experiment-intent:" + item["key"],
            )
            for item in payload["intents"]
        ],
    )
    worker = ensure_flusher(store, job_types=[TYPE])
    print(
        json.dumps(
            {"job_id": queued.job["job_id"], "created": queued.created, "worker": worker.to_dict()}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
