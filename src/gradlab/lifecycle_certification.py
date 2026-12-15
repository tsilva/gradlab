from __future__ import annotations

import hashlib
import io
import json
import shutil
import socket
import tempfile
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from gradlab.clock import format_utc_datetime
from gradlab.early_stop import (
    MetricEarlyStopStateMachine,
    MetricSample,
    validate_metric_early_stop_decision,
)
from gradlab.eval_backend import EvalHandle, EvalPoll
from gradlab.job_queue import (
    HandlerResult,
    JobStore,
    JobSubject,
    SubjectUpdate,
    lock_is_held,
    register_handler,
    run_flusher,
)
from gradlab.manual_evaluation import ManualEvaluationSupervisor
from gradlab.metric_names import (
    LEADER_CHECKPOINT_ARTIFACT_REF,
    LEADER_CHECKPOINT_EVALUATION_SOURCE,
    LEADER_CHECKPOINT_PROJECTION_TIMESTAMP,
    LEADER_CHECKPOINT_STEP,
    METRICS_SCHEMA_VERSION,
    ORCHESTRATION_EVENT_SEQUENCE,
    ORCHESTRATION_RUN_TERMINAL_REASON,
    ORCHESTRATION_RUN_TERMINAL_STATE,
    leader_metric_for_rank_metric,
)
from gradlab.modal_eval_protocol import execution_key
from gradlab.policy_bundle import (
    build_recipe_document,
    canonical_json_bytes as _canonical_bytes,
    canonical_json_sha256,
    evaluation_contract,
    model_document_path,
    recipe_document_path,
    write_canonical_json,
)
from gradlab.r2_store import (
    BucketConfig,
    ConditionalWriteConflict,
    RunStorageConfig,
)
from gradlab.recipe_documents import compose_resolved_train_documents
from gradlab.ranking import require_objective_rank
from gradlab.run_authority import LEASE_TTL_SECONDS, LeaseUnavailable, RunAuthority
from gradlab.run_contracts import (
    EarlyStopReceipt,
    PromotionReceipt,
    RunManifest,
    TerminalReceipt,
    default_liveness_policy,
)
from gradlab.supervisor_lifecycle import (
    LearnerFailure,
    LearnerTeardownTimeout,
)
from gradlab.run_supervisor import (
    IncompleteEvaluationEvidence,
    METRIC_JOURNAL_RETENTION_DAYS,
    RunSupervisor,
    _terminal_outcome,
)
from gradlab.supervisor_runtime import LifecycleObserver, SupervisorRuntime
from gradlab.training_lifecycle import LEARNER_STATE_FORMAT_VERSION
from gradlab.wandb_publisher import WandbProjector


CERTIFICATION_SCHEMA_VERSION = 1
SOURCE_SHA = "a" * 40
BUILD_SOURCE_SHA = "f" * 40
RUNTIME_INPUT_SHA256 = "e" * 64
IMAGE_REF = "docker:registry.example/gradlab-certification@sha256:" + "b" * 64
GOAL_PATH = Path("experiments/goals/SuperMarioBros-Nes-v0/Level2-3/_goal.yaml")
RECIPE_PATH = GOAL_PATH.parent / "recipes" / "ppo.yaml"
DEFAULT_SCENARIOS = (
    "full-lifecycle",
    "mlflow-full-lifecycle",
    "local-only-full-lifecycle",
    "parallel-run-isolation",
    "mlflow-parallel-run-isolation",
    "shared-allocation-cancellation",
    "same-run-lease-fencing",
    "wandb-retry-deduplication",
    "wandb-visibility-gating",
    "mlflow-retry-deduplication",
    "mlflow-visibility-gating",
    "checkpoint-upload-retry",
    "blocking-publication-lease-renewal",
    "state-archive-lease-fencing",
    "eval-result-reconciliation",
    "modal-ambiguous-submit",
    "cancellation-terminalization",
    "scratch-preservation-stop",
    "drain-only-recovery",
    "terminal-receipt-gating",
    "verifier-tamper-detection",
    "early-stop-outcomes",
    "failed-result-live-process",
    "completed-result-exits-during-iteration",
    "completed-result-hung-process",
    "local-background-jobs",
    "checkpoint-monitoring",
    "delivery-scheduling",
    "delivery-drain-progress",
)


class DeterministicClock:
    """A manually advanced clock shared by every simulated boundary."""

    def __init__(self) -> None:
        self._wall = datetime(2026, 1, 1, tzinfo=UTC).timestamp()
        self._monotonic = 0.0
        self.maintenance: list[Callable[[], None]] = []
        self._in_maintenance = False

    def time(self) -> float:
        return self._wall

    def monotonic(self) -> float:
        return self._monotonic

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)

    def advance(self, seconds: float) -> None:
        increment = float(seconds)
        if increment < 0:
            raise ValueError("deterministic clock cannot move backwards")
        remaining = increment
        while remaining > 0:
            step = min(remaining, 1.0) if self.maintenance else remaining
            self._wall += step
            self._monotonic += step
            remaining -= step
            if not self._in_maintenance:
                self._in_maintenance = True
                try:
                    for callback in tuple(self.maintenance):
                        callback()
                finally:
                    self._in_maintenance = False

    def utc_datetime(self) -> datetime:
        return datetime.fromtimestamp(self._wall, UTC)

    def utc_now(self) -> str:
        return format_utc_datetime(self.utc_datetime())


class RecordingObserver(LifecycleObserver):
    def __init__(self, *, evidence_path: Path | None = None) -> None:
        self.events: list[dict[str, Any]] = []
        self.evidence_path = evidence_path

    def emit(self, kind: str, payload: Mapping[str, Any]) -> None:
        self.events.append(
            {
                "sequence": len(self.events) + 1,
                "kind": str(kind),
                **dict(payload),
            }
        )
        if self.evidence_path is not None:
            self.evidence_path.parent.mkdir(parents=True, exist_ok=True)
            self.evidence_path.write_bytes(_canonical_bytes({"events": self.events}))


class ScriptedEvalBackend:
    def __init__(self, *, ambiguous_submits: int = 0) -> None:
        self.ambiguous_submits = int(ambiguous_submits)
        self.submissions: list[dict[str, Any]] = []
        self.canceled: list[str] = []

    def submit(self, intent: dict[str, Any]) -> EvalHandle:
        self.submissions.append(dict(intent))
        if self.ambiguous_submits > 0:
            self.ambiguous_submits -= 1
            raise RuntimeError("simulated ambiguous Modal spawn")
        return EvalHandle(provider="modal", call_id=f"modal-call-{len(self.submissions):03d}")

    def poll(self, handle: EvalHandle) -> EvalPoll:
        return EvalPoll(status="running", provider_result={"call_id": handle.call_id})

    def cancel(self, handle: EvalHandle) -> None:
        self.canceled.append(handle.call_id)


class CertificationJobHandler:
    job_type = "certification-job"
    version = 1

    @classmethod
    def validate_payload(cls, payload: Mapping[str, Any]) -> dict[str, Any]:
        value = str(payload.get("value") or "")
        if not value:
            raise ValueError("certification job requires a value")
        return {"value": value}

    def advance(self, job: Mapping[str, Any]) -> HandlerResult:
        return HandlerResult(
            state="succeeded",
            subjects=(
                SubjectUpdate(
                    subject_type="certification",
                    subject_id=str(job["payload"]["value"]),
                    state="succeeded",
                    detail={"attempts": int(job["attempts"])},
                ),
            ),
        )


@dataclass
class ScriptedLearnerProcess:
    pid: int
    returncode: int = 0
    alive: bool = True
    ignore_term: bool = False
    graceful_signals: int = 0
    term_signals: int = 0
    kill_signals: int = 0

    def poll(self) -> int | None:
        return None if self.alive else self.returncode

    def wait(self) -> int:
        return self.returncode

    def send_signal(self, signal_number: int) -> None:
        del signal_number
        self.graceful_signals += 1

    def terminate(self) -> None:
        self.term_signals += 1
        if not self.ignore_term:
            self.alive = False

    def kill(self) -> None:
        self.kill_signals += 1
        self.alive = False


class CertificationRuntime(SupervisorRuntime):

    """Scriptable stand-in for process, W&B, signals, and host state."""

    def hardware_metrics(self) -> dict[str, float]:
        return {"system/cpu_utilization_percentage": 25.0}

    def __init__(
        self,
        *,
        clock: DeterministicClock,
        writer_id: str,
        publish_failures: int = 0,
        evidence_path: Path | None = None,
    ) -> None:
        super().__init__(clock=clock)
        self.writer_id = writer_id
        self.publish_failures = int(publish_failures)
        self.evidence_path = evidence_path
        self.wandb_events: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}
        self.closed = False
        self.stop_requests = 0
        self.learner_starts = 0

    def runtime_contract(self, *, runtime_image_ref: str) -> dict[str, Any]:
        if runtime_image_ref != IMAGE_REF:
            raise ValueError("certification runtime received an unexpected image")
        return {
            "runtime_build_source_sha": BUILD_SOURCE_SHA,
            "runtime_input_sha256": RUNTIME_INPUT_SHA256,
        }

    def holder_id(self) -> str:
        return self.writer_id

    def require_cuda(self) -> None:
        """The deterministic fixture simulates its allocated GPU."""

    @contextmanager
    def maintain_lease(self, renew: Callable[[], None]) -> Iterator[None]:
        self.clock.maintenance.append(renew)
        try:
            yield
        finally:
            self.clock.maintenance.remove(renew)

    def disk_usage(self, path: Path) -> Any:
        del path
        return SimpleNamespace(total=100, used=10, free=90)

    def publish_frames(
        self,
        store,
        projector: WandbProjector,
        *,
        limit: int,
        event_seq_offset: int = 0,
        heartbeat: Callable[[], None] | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> int:
        del projector
        published = 0
        for row in store.pending_metric_frames(limit=limit):
            if should_continue is not None and not should_continue():
                break
            if heartbeat is not None:
                heartbeat()
            frame_id = int(row["id"])
            if not store.claim_metric_frame(frame_id):
                continue
            if self.publish_failures > 0:
                self.publish_failures -= 1
                store.mark_metric_frame_failed(frame_id, "simulated selected-service outage")
                continue
            payload = json.loads(str(row["payload_json"]))
            event_seq = frame_id + int(event_seq_offset)
            event = {
                "event_seq": event_seq,
                "event_id": str(row["event_id"]),
                "kind": str(row["kind"]),
                "source": str(row["source"]),
                "step": int(row["step"] or 0),
                "writer_id": self.writer_id,
                "payload": payload,
            }
            if event["kind"] == "history":
                event["payload"][ORCHESTRATION_EVENT_SEQUENCE] = event_seq
                if event["source"].startswith("eval"):
                    event["payload"]["eval/step"] = event["step"]
                elif not event["source"].startswith("orchestration"):
                    event["payload"]["train/step"] = event["step"]
            self.wandb_events.append(event)
            if self.evidence_path is not None:
                self.evidence_path.parent.mkdir(parents=True, exist_ok=True)
                self.evidence_path.write_bytes(_canonical_bytes({"events": self.wandb_events}))
            self.summary[ORCHESTRATION_EVENT_SEQUENCE] = event_seq
            store.mark_metric_frame_published(frame_id, step=row["step"])
            published += 1
        return published

    def resume_wandb(
        self,
        train_config: Mapping[str, Any],
        *,
        allow_create: bool,
        update_finish_state: bool = True,
    ) -> WandbProjector:
        del train_config, allow_create, update_finish_state
        return WandbProjector(object())

    def publish_promotion(
        self,
        projector: WandbProjector,
        *,
        checkpoint_step: int,
        checkpoint_url: str,
        metrics: Mapping[str, Any],
        updated_at: str,
        selection_rank: Sequence[str],
        evaluation_source: str,
        metrics_schema_version: int = METRICS_SCHEMA_VERSION,
    ) -> None:
        del projector
        projection: dict[str, Any] = {
            LEADER_CHECKPOINT_STEP: int(checkpoint_step),
            LEADER_CHECKPOINT_ARTIFACT_REF: str(checkpoint_url),
            LEADER_CHECKPOINT_EVALUATION_SOURCE: str(evaluation_source),
            LEADER_CHECKPOINT_PROJECTION_TIMESTAMP: str(updated_at),
        }
        for criterion in require_objective_rank(
            selection_rank,
            metrics_schema_version=metrics_schema_version,
        ):
            leader_name = leader_metric_for_rank_metric(
                criterion.metric,
                schema_version=metrics_schema_version,
            )
            if leader_name != LEADER_CHECKPOINT_STEP:
                projection[leader_name] = float(metrics[criterion.metric])
        self.summary.update(projection)

    def remote_summary(self, run_path: str) -> dict[str, Any]:
        if not run_path:
            raise ValueError("certification W&B path is empty")
        return dict(self.summary)

    def close_wandb(
        self,
        projector: WandbProjector,
        *,
        timeout_seconds: float,
    ) -> None:
        del projector, timeout_seconds
        self.closed = True

    def publish_terminal(
        self,
        train_config: Mapping[str, Any],
        receipt: TerminalReceipt,
        *,
        timeout_seconds: float,
    ) -> None:
        del train_config, timeout_seconds
        self.summary.update(
            {
                ORCHESTRATION_RUN_TERMINAL_STATE: receipt.state,
                ORCHESTRATION_RUN_TERMINAL_REASON: receipt.stop_reason,
            }
        )

    def request_learner_stop(self, learner) -> None:
        self.stop_requests += 1
        learner.send_signal(0)

    def learner_group_alive(self, learner) -> bool:
        return bool(learner.alive)

    def terminate_learner_group(self, learner) -> None:
        learner.terminate()

    def kill_learner_group(self, learner) -> None:
        learner.kill()

    def start_learner(self, command, *, log_path: Path, environment):
        del command, log_path, environment
        self.learner_starts += 1
        raise AssertionError("Tier 1 must not start a real learner process")

    def install_cancel_handlers(self, callback):
        del callback
        return None

    def restore_cancel_handlers(self, token) -> None:
        del token


@dataclass
class ScenarioRecorder:
    name: str
    invariants: list[dict[str, Any]]

    def require(
        self,
        invariant: str,
        condition: bool,
        *,
        evidence: Mapping[str, Any] | None = None,
    ) -> None:
        row = {
            "name": invariant,
            "status": "passed" if condition else "failed",
            "evidence": dict(evidence or {}),
        }
        self.invariants.append(row)
        if not condition:
            raise AssertionError(f"{self.name}: {invariant}: {row['evidence']}")


@dataclass
class PreparedSupervisor:
    supervisor: RunSupervisor
    runtime: CertificationRuntime
    backend: ScriptedEvalBackend
    observer: RecordingObserver


def stage_certification_source(destination: Path) -> None:
    """Stage a PPO fixture with identical training and evaluation resets."""
    family = GOAL_PATH.parent.parent
    inputs = (
        Path("experiments/modal_eval.yaml"),
        GOAL_PATH,
        family / "_goal-common.yaml",
        family / "_goal-family-common.yaml",
        family / "_reward-shapes-common.yaml",
    )
    for path in inputs:
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    presets = Path("experiments/recipes/_presets")
    (destination / presets).mkdir(parents=True, exist_ok=True)
    for name in ("mario-campaign-ppo", "mario-single-ppo", "mario-single-on-policy",
                 "mario-training-clear-80"):
        path = presets / f"{name}.yaml"
        shutil.copyfile(path, destination / path)
    recipe = destination / RECIPE_PATH
    recipe.parent.mkdir(parents=True, exist_ok=True)
    recipe.write_text(
        "defaults:\n- ../../../../recipes/_presets/mario-campaign-ppo@_global_\n"
        "- _self_\nrecipe_id: ppo\n",
        encoding="utf-8",
    )


class CertificationFixture:
    def __init__(self, root: Path, *, clock: DeterministicClock | None = None,
                 tracking_backend: str = "wandb",
                 tracking_delivery: str = "online") -> None:
        self.root = root
        self.repo_root = root / "source"
        stage_certification_source(self.repo_root)
        self.tracking_backend = tracking_backend
        self.tracking_delivery = tracking_delivery
        self.clock = clock or DeterministicClock()
        self.storage = RunStorageConfig(
            control=BucketConfig(uri=f"file://{root / 'control'}"),
            evaluation=BucketConfig(uri=f"file://{root / 'eval'}"),
            models=BucketConfig(
                uri=f"file://{root / 'models'}",
                public_base_url=f"file://{root / 'models'}",
            ),
        )
        self.authority = RunAuthority(self.storage, clock=self.clock)
        self.asset = {
            "schema_version": 2,
            "game": "SuperMarioBros-Nes-v0",
            "filename": "certification.nes",
            "size_bytes": 1,
            "sha256": "c" * 64,
            "object_uri": self.authority.evaluation.uri("assets/certification.nes"),
            "provider_rom_identity": "d" * 40,
            "provider_rom_identity_algorithm": "sha1-provider-body-v1",
        }
        resolved_documents = compose_resolved_train_documents(
            self.repo_root / GOAL_PATH,
            self.repo_root / RECIPE_PATH,
            source_sha=SOURCE_SHA,
        )
        document = resolved_documents.effective
        contract_document = dict(document)
        config = dict(contract_document["train_config"])
        config["tracking"] = {
            "backend": tracking_backend,
            "delivery": tracking_delivery,
            "sources": {"backend": "certification", "delivery": "certification"},
        }
        config["rom_asset_manifest"] = self.asset
        config["checkpoint_eval_backend"] = "modal"
        contract_document["train_config"] = config
        self.composed = contract_document
        self.recipe_document = build_recipe_document(
            contract_document,
            repo_root=self.repo_root,
            source_commit=SOURCE_SHA,
            run_description="deterministic Tier 1 lifecycle certification",
            seed=123,
            runtime_image_ref=IMAGE_REF,
            base_materialized_recipe={
                **resolved_documents.base,
                "train_config": {
                    **resolved_documents.base["train_config"],
                    "tracking": config["tracking"],
                    "rom_asset_manifest": self.asset,
                    "checkpoint_eval_backend": "modal",
                },
            },
            canonical_goal=resolved_documents.canonical_goal,
        )
        self.authority.put_recipe_document(self.recipe_document)

    def manifest(
        self,
        *,
        run_number: int,
        attempt_number: int = 1,
        recovery_mode: str = "resume-training",
    ) -> RunManifest:
        run_id = f"gradlab-{run_number:032x}"
        attempt_id = f"attempt-{attempt_number:016x}"
        compute = {
            "request": {
                "kind": "local",
                "target": "simulated-local-gpu",
                "max_price": None,
                "max_cost_usd": None,
                "allow_on_demand": False,
                "max_duration_seconds": 3600,
            },
            "selected": {
                "kind": "local",
                "target": "simulated-local-gpu",
                "max_price": None,
                "max_cost_usd": None,
                "allow_on_demand": False,
                "max_duration_seconds": 3600,
            },
            "dstack_coordinator_id": "simulated",
            "dstack_project": "main",
            "coordinator_binding_basis": (
                "launch-selection" if attempt_number == 1 else "retry-preserved"
            ),
            "dstack_task": run_id,
            "runtime_workflow_run_id": "tier1",
            "runtime_input_sha256": RUNTIME_INPUT_SHA256,
            "runtime_build_source_sha": BUILD_SOURCE_SHA,
            "recovery_mode": recovery_mode,
        }
        return RunManifest(
            run_id=run_id,
            attempt_id=attempt_id,
            created_at=self.clock.utc_now(),
            source_sha=SOURCE_SHA,
            image_digest=IMAGE_REF,
            goal_slug="SuperMarioBros-Nes-v0/Level2-3",
            goal_sha256=str(self.composed["train_config"]["effective_goal_contract_sha256"]),
            recipe_slug=RECIPE_PATH.stem,
            recipe_sha256=canonical_json_sha256(self.recipe_document),
            recipe_overrides=(),
            environment_sha256=str(self.composed["environment_hash"]).removeprefix("sha256:"),
            seed=123,
            run_description="deterministic Tier 1 lifecycle certification",
            compute=compute,
            wandb={
                "run_id": run_id,
                "entity": "certification",
                "project": "SuperMarioBros-Nes-v0",
                "url": (f"https://wandb.invalid/certification/SuperMarioBros-Nes-v0/runs/{run_id}"),
            } if self.tracking_backend == "wandb" and self.tracking_delivery == "online" else {},
            tracking=self.composed["train_config"]["tracking"],
            modal={
                "enabled": True,
                "environment_name": "certification",
                "app_name": f"gradlab-eval-v3-{SOURCE_SHA[:12]}",
                "function_name": "evaluate_checkpoint",
                "deployment_source_sha": SOURCE_SHA,
                "rom_asset_manifest": self.asset,
            },
            storage=self.storage.manifest_locations(),
            goal_variant=self.composed["goal_variant"],
            liveness=default_liveness_policy(),
        )

    def prepare(
        self,
        *,
        run_number: int,
        attempt_number: int = 1,
        recovery_mode: str = "resume-training",
        backend: ScriptedEvalBackend | None = None,
        publish_failures: int = 0,
    ) -> PreparedSupervisor:
        manifest = self.manifest(
            run_number=run_number,
            attempt_number=attempt_number,
            recovery_mode=recovery_mode,
        )
        if attempt_number == 1:
            self.authority.create_manifest(manifest)
        else:
            self.authority.create_attempt_manifest(manifest)
        evidence_root = self.root / "evidence" / f"{manifest.run_id}-{manifest.attempt_id}"
        runtime = CertificationRuntime(
            clock=self.clock,
            writer_id=f"writer-{run_number}-{attempt_number}",
            publish_failures=publish_failures,
            evidence_path=evidence_root / "wandb-events.json",
        )
        selected_backend = backend or ScriptedEvalBackend()
        observer = RecordingObserver(evidence_path=evidence_root / "transcript.json")
        supervisor = RunSupervisor(
            manifest_uri=self.authority.control.uri(
                (
                    f"runs/{manifest.run_id}/manifest.json"
                    if attempt_number == 1
                    else (f"runs/{manifest.run_id}/attempts/{manifest.attempt_id}/manifest.json")
                )
            ),
            storage=self.storage,
            eval_backend=selected_backend,
            repo_root=self.repo_root,
            work_root=self.root / f"work-{run_number}-{attempt_number}",
            runtime=runtime,
            authority=self.authority,
            observer=observer,
        )
        supervisor.recipe_document = self.recipe_document
        supervisor.train_config = dict(self.composed["train_config"])
        supervisor.eval_contract = evaluation_contract(self.recipe_document)
        supervisor.store.init()
        supervisor.projector = (
            WandbProjector(object()) if self.tracking_delivery == "online" else None
        )
        supervisor.wandb_run_path = (
            f"certification/SuperMarioBros-Nes-v0/{manifest.run_id}"
            if self.tracking_backend == "wandb" and self.tracking_delivery == "online"
            else f"mlflow:{manifest.run_id}"
            if self.tracking_delivery == "online"
            else ""
        )
        supervisor.lease = self.authority.acquire_lease(
            run_id=manifest.run_id,
            attempt_id=manifest.attempt_id,
            holder_id=runtime.writer_id,
        )
        supervisor.last_lease_renewal = self.clock.monotonic()
        supervisor._emit("writer_lease_acquired", holder_id=runtime.writer_id)
        return PreparedSupervisor(supervisor, runtime, selected_backend, observer)

    def record_checkpoint(
        self,
        prepared: PreparedSupervisor,
        *,
        step: int,
        kind: str,
    ) -> int:
        supervisor = prepared.supervisor
        directory = self.root / "checkpoint-source" / supervisor.manifest.run_id / str(step)
        directory.mkdir(parents=True, exist_ok=True)
        model_path = directory / "model.zip"
        model_path.write_bytes(f"checkpoint:{supervisor.manifest.run_id}:{step}".encode())
        write_canonical_json(
            model_document_path(model_path),
            {
                "schema_version": 1,
                "run_id": supervisor.manifest.run_id,
                "step": step,
            },
        )
        write_canonical_json(recipe_document_path(model_path), self.recipe_document)
        return supervisor.store.record_checkpoint(
            run_name=supervisor.manifest.run_id,
            kind=kind,
            step=step,
            path=model_path,
            eval_required=True,
        )


def _accepted_or_rejected_raw(
    row: Mapping[str, Any],
    *,
    accepted: bool,
    evaluation_store: Any | None = None,
) -> dict[str, Any]:
    intent = dict(row["intent"])
    contract = dict(intent["execution_contract"])
    entries = list(contract["manifest"]["episodes"])
    selected = entries if accepted else entries[:1]
    episodes = [
        {
            "episode_id": str(entry["episode_id"]),
            "seed_lane": int(entry["lane"]),
            "seed_episode_ordinal": int(entry["lane_episode_ordinal"]),
            "seed": int(entry["seed"]),
            "seed_protocol": str(contract["seed_protocol"]),
            "start_state": str(entry.get("start_state") or ""),
            "outcome": "success" if accepted else "failure",
            "level_complete": bool(accepted),
            "return": 1.0 if accepted else 0.0,
            "steps": 100,
        }
        for entry in selected
    ]
    attempt = int(row["attempt"])
    asset = contract.get("asset")
    result = {
        "schema_version": int(contract["schema_version"]),
        "attempt_id": f"{intent['idempotency_key'][:20]}-a{attempt}",
        "execution_key": execution_key(contract),
        "checkpoint_sha256": str(contract["checkpoint_sha256"]),
        "recipe_sha256": str(contract["recipe_sha256"]),
        "recipe_format_version": int(contract["recipe_format_version"]),
        "evaluation_contract_sha256": str(contract["evaluation_contract_sha256"]),
        "contract_schema_version": int(contract["schema_version"]),
        "runtime_image_ref": str(contract["runtime_image_ref"]),
        "rom_sha256": (str(asset.get("sha256") or "") if isinstance(asset, Mapping) else ""),
        "seed_protocol": str(contract["seed_protocol"]),
        "n_envs": int(contract["n_envs"]),
        "episodes": int(contract["episodes"]),
        "status": "succeeded",
        "verdict": "accepted" if accepted else "rejected",
        "episode_results": episodes,
        "duration_seconds": 1.0,
        "evaluation_evidence": {},
    }
    if contract.get("record_episode") is True:
        if evaluation_store is None:
            raise ValueError("simulated episode video requires its evaluation store")
        # Tier 1 simulates media identity and delivery, not native RGB encoding.
        body = b"simulated-native-rgb-video"
        key = (
            str(intent["result_key"]).rsplit("/", 1)[0]
            + f"/video/{intent['idempotency_key'][:20]}-a{attempt}.mp4"
        )
        evaluation_store.put_bytes(key, body, content_type="video/mp4")
        result["video"] = {
            "episode_id": str(entries[0]["episode_id"]),
            "object_uri": evaluation_store.uri(key),
            "content_type": "video/mp4",
            "source": "native_rgb",
            "bytes": len(body),
            "frames": 2,
            "sha256": hashlib.sha256(body).hexdigest(),
        }
    return result


def _write_raw_result(
    prepared: PreparedSupervisor,
    *,
    accepted: bool,
    position: int = 0,
) -> dict[str, Any]:
    rows = prepared.supervisor.store.evals(statuses=("submitted",))
    row = rows[position]
    raw = _accepted_or_rejected_raw(
        row, accepted=accepted, evaluation_store=prepared.supervisor.authority.evaluation
    )
    prepared.supervisor.authority.evaluation.put_json(
        str(row["intent"]["result_key"]),
        raw,
        create_only=True,
    )
    return row


def _trace_positions(
    events: Sequence[Mapping[str, Any]],
    *,
    checkpoint_id: str,
) -> dict[str, int]:
    selected: dict[str, int] = {}
    for event in events:
        if str(event.get("checkpoint_id") or "") != checkpoint_id:
            continue
        kind = str(event["kind"])
        if kind in {
            "checkpoint_published",
            "eval_intent_persisted",
            "eval_submitted",
            "eval_terminal",
        }:
            selected[kind] = int(event["sequence"])
    return selected


class LifecycleVerifier:
    """Independent reader of raw storage, metric, and transcript evidence."""

    def verify_success(
        self,
        *,
        prepared: PreparedSupervisor,
        receipt: TerminalReceipt,
    ) -> list[dict[str, Any]]:
        supervisor = prepared.supervisor
        authority = supervisor.authority
        run_id = supervisor.manifest.run_id
        checks: list[dict[str, Any]] = []

        def check(name: str, condition: bool, evidence: Mapping[str, Any]) -> None:
            if not condition:
                raise AssertionError(f"independent verifier: {name}: {dict(evidence)}")
            checks.append({"name": name, "status": "passed", "evidence": dict(evidence)})

        RunManifest.from_dict(authority.control.get_json(f"runs/{run_id}/manifest.json"))
        check("manifest-valid", True, {"run_id": run_id})

        index = authority.models.get_json(f"runs/{run_id}/index.json")
        checkpoint_rows = [dict(row) for row in index["checkpoints"]]
        for checkpoint in checkpoint_rows:
            prefix = f"runs/{run_id}/checkpoints/{int(checkpoint['step'])}-{checkpoint['sha256']}"
            payload = authority.models.get_bytes(f"{prefix}/model.zip")
            check(
                f"checkpoint-hash-{checkpoint['step']}",
                hashlib.sha256(payload).hexdigest() == str(checkpoint["sha256"]),
                {"checkpoint_id": checkpoint["checkpoint_id"]},
            )
            stored = authority.models.get_json(f"{prefix}/manifest.json")
            check(
                f"checkpoint-manifest-{checkpoint['step']}",
                stored == checkpoint,
                {"checkpoint_id": checkpoint["checkpoint_id"]},
            )

        eval_rows = supervisor.store.evals()
        checkpoint_ids = {str(row["checkpoint_id"]) for row in checkpoint_rows}
        eval_checkpoint_ids = {str(row["checkpoint_id"]) for row in eval_rows}
        unevaluated = [
            row for row in checkpoint_rows if str(row["checkpoint_id"]) not in eval_checkpoint_ids
        ]
        check(
            "post-acceptance-checkpoints-remain-unevaluated",
            eval_checkpoint_ids < checkpoint_ids
            and all(
                int(row["step"]) > max(int(eval_row["checkpoint_step"]) for eval_row in eval_rows)
                for row in unevaluated
            )
            and any(str(row["purpose"]) == "periodic" for row in unevaluated)
            and any(str(row["purpose"]) == "final" for row in unevaluated),
            {
                "checkpoints": len(checkpoint_rows),
                "evals": len(eval_rows),
                "unevaluated": [str(row["checkpoint_id"]) for row in unevaluated],
            },
        )
        check(
            "all-evals-terminal",
            all(
                str(row["status"]) in {"accepted", "rejected", "failed", "expired", "canceled"}
                for row in eval_rows
            ),
            {"statuses": [row["status"] for row in eval_rows]},
        )
        for row in eval_rows:
            key = str(row["idempotency_key"])
            check(
                f"eval-intent-{row['checkpoint_step']}",
                authority.evaluation.get_json_optional(f"runs/{run_id}/evals/{key}/intent.json")
                is not None,
                {"idempotency_key": key},
            )
            check(
                f"eval-result-{row['checkpoint_step']}",
                authority.evaluation.get_json_optional(
                    f"runs/{run_id}/evals/{key}/verified-result.json"
                )
                is not None,
                {"idempotency_key": key},
            )

        frames = prepared.runtime.wandb_events
        selected_backend = (receipt.tracking or {}).get("backend", "wandb")
        selected_delivery = (receipt.tracking or {}).get("delivery", "online")
        event_ids = [str(row["event_id"]) for row in frames]
        writers = {str(row["writer_id"]) for row in frames}
        if selected_delivery == "online":
            check(
                f"single-{selected_backend}-writer",
                writers == {prepared.runtime.writer_id},
                {"writers": sorted(writers)},
            )
            check(
                f"{selected_backend}-event-id-deduplication",
                len(event_ids) == len(set(event_ids)),
                {"events": len(event_ids), "unique": len(set(event_ids))},
            )
            check(
                "training-and-eval-metrics-share-run",
                any(str(row["source"]).startswith("learner") for row in frames)
                and any(str(row["source"]).startswith("eval") for row in frames),
                {"sources": sorted({str(row["source"]) for row in frames})},
            )
        else:
            check(
                "local-only-makes-no-service-writes",
                not frames and receipt.service_high_water_mark == 0,
                {"remote_events": len(frames)},
            )
        max_event_seq = max((int(row["event_seq"]) for row in frames), default=0)
        receipt_high_water = (
            receipt.service_high_water_mark
            if receipt.tracking is not None else receipt.wandb_high_water_mark
        )
        remote_high_water = (
            receipt.drain.get("service_remote_high_water_mark")
            if receipt.tracking is not None
            else receipt.drain.get("wandb_remote_high_water_mark")
        )
        if selected_delivery == "online":
            check(
                "delivery-high-water",
                max_event_seq
                == int(receipt_high_water or 0)
                == int(receipt.drain["metric_segment_high_water"])
                and int(remote_high_water or 0) >= max_event_seq,
                {"high_water": max_event_seq},
            )
        else:
            check(
                "local-journal-high-water",
                receipt.drain["metric_segment_high_water"] > 0
                and receipt.drain["journal_archive"]["retention"] == "durable",
                {"high_water": receipt.drain["metric_segment_high_water"]},
            )

        promotion = authority.control.get_json(f"runs/{run_id}/promotion.json")
        accepted = [row for row in eval_rows if str(row["status"]) == "accepted"]
        lowest = min(accepted, key=lambda row: int(row["checkpoint_step"]))
        check(
            "lowest-step-accepted-promotion",
            str(promotion["checkpoint_id"]) == str(lowest["checkpoint_id"]),
            {
                "promoted_step": int(promotion["checkpoint_step"]),
                "lowest_accepted_step": int(lowest["checkpoint_step"]),
            },
        )
        terminal = authority.control.get_json(f"runs/{run_id}/terminal.json")
        check(
            "scientific-terminal-receipt",
            terminal == receipt.to_dict()
            and terminal["state"] == (
                "complete_local" if selected_delivery == "local_only" else "succeeded"
            )
            and terminal["stop_reason"] == "eval_acceptance",
            {"state": terminal["state"], "stop_reason": terminal["stop_reason"]},
        )

        periodic_id = str(min(checkpoint_rows, key=lambda row: int(row["step"]))["checkpoint_id"])
        positions = _trace_positions(
            prepared.observer.events,
            checkpoint_id=periodic_id,
        )
        ordered = [
            positions.get(name, -1)
            for name in (
                "checkpoint_published",
                "eval_intent_persisted",
                "eval_submitted",
                "eval_terminal",
            )
        ]
        check(
            "checkpoint-to-eval-causality",
            ordered == sorted(ordered) and all(position > 0 for position in ordered),
            {"event_sequences": ordered},
        )
        stop_events = [
            row for row in prepared.observer.events if row["kind"] == "learner_stop_requested"
        ]
        check(
            "eval-driven-stop",
            len(stop_events) == 1
            and stop_events[0]["reason"] == "eval_acceptance"
            and receipt.final_step < 50_000_000,
            {
                "stop_events": len(stop_events),
                "final_step": receipt.final_step,
            },
        )
        return checks


def _finalize_success(prepared: PreparedSupervisor) -> TerminalReceipt:
    supervisor = prepared.supervisor
    selected_backend = (supervisor.manifest.tracking or {}).get("backend", "wandb")
    selected_delivery = (supervisor.manifest.tracking or {}).get("delivery", "online")
    supervisor._seal_metrics(supervisor.clock.monotonic(), force=True)
    while supervisor._publish_wandb():
        pass
    promotion = supervisor._create_promotion()
    if promotion is None:
        raise AssertionError("successful certification has no accepted checkpoint")
    supervisor._publish_promotion(promotion)
    wandb_high_water = (
        supervisor._finish_wandb() if selected_delivery == "online" else 0
    )
    if selected_delivery == "online":
        supervisor._wait_for_remote_delivery(wandb_high_water)
        supervisor._wait_for_remote_promotion(promotion)
    journal = (
        supervisor.authority.retain_metric_journals(run_id=supervisor.manifest.run_id)
        if selected_backend == "mlflow" or selected_delivery == "local_only"
        else supervisor.authority.archive_metric_journals(run_id=supervisor.manifest.run_id)
    )
    checkpoints, evals = supervisor._terminal_inventory()
    receipt = TerminalReceipt(
        run_id=supervisor.manifest.run_id,
        attempt_id=supervisor.manifest.attempt_id,
        state="complete_local" if selected_delivery == "local_only" else "succeeded",
        acceptance_required=True,
        stop_reason=supervisor.stop_reason,
        final_step=max(int(row["step"]) for row in checkpoints),
        checkpoint_inventory=checkpoints,
        eval_inventory=evals,
        wandb_high_water_mark=wandb_high_water if selected_backend == "wandb" else 0,
        tracking=(
            supervisor.manifest.tracking
            if selected_backend == "mlflow" or selected_delivery == "local_only"
            else None
        ),
        service_high_water_mark=(
            wandb_high_water
            if selected_backend == "mlflow" or selected_delivery == "local_only"
            else None
        ),
        drain={
            "complete": True,
            "metric_segment_high_water": supervisor.store.metric_segment_high_water(),
            "eval_terminal_count": supervisor.store.terminal_eval_count(),
            "journal_archive": journal,
            "journal_expires_at": (
                (
                    supervisor.clock.utc_datetime() + timedelta(days=METRIC_JOURNAL_RETENTION_DAYS)
                ).isoformat().replace("+00:00", "Z")
                if selected_backend == "wandb" and selected_delivery == "online" else None
            ),
            "wandb_remote_high_water_mark": int(
                prepared.runtime.summary.get(ORCHESTRATION_EVENT_SEQUENCE) or 0
            ) if selected_backend == "wandb" and selected_delivery == "online" else 0,
            "service_remote_high_water_mark": int(
                prepared.runtime.summary.get(ORCHESTRATION_EVENT_SEQUENCE) or 0
            ) if selected_backend == "mlflow" and selected_delivery == "online" else 0,
            "publication_capacity_ratio": None,
            "failure": None,
        },
        completed_at=supervisor.clock.utc_now(),
    )
    supervisor.authority.create_attempt_terminal(receipt)
    supervisor.authority.create_terminal(receipt)
    supervisor._emit(
        "attempt_terminal_created",
        state=receipt.state,
        stop_reason=receipt.stop_reason,
        final_step=receipt.final_step,
    )
    return receipt


def _scenario_full_lifecycle(
    root: Path, *, tracking_backend: str = "wandb", tracking_delivery: str = "online"
) -> dict[str, Any]:
    recorder = ScenarioRecorder(f"{tracking_backend}-{tracking_delivery}-full-lifecycle", [])
    fixture = CertificationFixture(
        root, tracking_backend=tracking_backend, tracking_delivery=tracking_delivery
    )
    prepared = fixture.prepare(run_number=1)
    supervisor = prepared.supervisor
    supervisor.store.append_metrics(
        {"train/return/mean": 1.0},
        step=250_000,
        source="learner",
    )
    fixture.record_checkpoint(prepared, step=250_000, kind="checkpoint")
    fixture.clock.advance(5)
    supervisor.active_iteration()
    first_eval = supervisor.store.evals()[0]
    fixture.record_checkpoint(prepared, step=255_000, kind="checkpoint")
    fixture.clock.advance(5)
    supervisor.active_iteration()
    recorder.require(
        "second-eval-launched-before-acceptance",
        len(supervisor.store.evals(statuses=("submitted",))) == 2,
        evidence={"submitted": len(supervisor.store.evals(statuses=("submitted",)))},
    )
    _write_raw_result(prepared, accepted=True)
    fixture.clock.advance(2)
    supervisor.active_iteration()
    recorder.require(
        "accepted-eval-requested-stop",
        supervisor.stop_reason == "eval_acceptance",
        evidence={"stop_reason": supervisor.stop_reason},
    )

    fixture.record_checkpoint(prepared, step=258_000, kind="checkpoint")
    fixture.record_checkpoint(prepared, step=260_000, kind="final")
    fixture.clock.advance(5)
    supervisor.active_iteration()
    recorder.require(
        "post-acceptance-checkpoints-published-without-automatic-eval",
        len(supervisor.store.checkpoint_publications()) == 4
        and len(supervisor.store.evals()) == 2
        and all(
            int(row["checkpoint_step"]) not in {258_000, 260_000}
            for row in supervisor.store.evals()
        ),
        evidence={
            "checkpoints": len(supervisor.store.checkpoint_publications()),
            "evals": len(supervisor.store.evals()),
        },
    )
    _write_raw_result(prepared, accepted=False)
    fixture.clock.advance(2)
    supervisor.active_iteration()
    receipt = _finalize_success(prepared)
    if tracking_backend == "mlflow":
        recorder.require(
            "selected-service-receipt-retains-journal",
            receipt.tracking is not None
            and receipt.tracking["backend"] == "mlflow"
            and receipt.wandb_high_water_mark == 0
            and receipt.service_high_water_mark == receipt.drain["metric_segment_high_water"]
            and receipt.drain["journal_archive"]["retention"] == "durable",
            evidence={
                "service_high_water": receipt.service_high_water_mark,
                "journal_count": receipt.drain["journal_archive"]["segment_count"],
            },
        )
    if tracking_delivery == "local_only":
        recorder.require(
            "complete-local-keeps-scientific-promotion-and-durable-journal",
            receipt.state == "complete_local"
            and receipt.service_high_water_mark == 0
            and receipt.drain["journal_archive"]["retention"] == "durable",
            evidence={"state": receipt.state},
        )
    verifier_checks = LifecycleVerifier().verify_success(
        prepared=prepared,
        receipt=receipt,
    )
    recorder.require(
        "all-one-hundred-episodes-accepted",
        len(first_eval["intent"]["execution_contract"]["manifest"]["episodes"]) == 100,
        evidence={"episodes": 100},
    )
    recorder.require(
        "already-submitted-rejection-does-not-displace-earlier-acceptance",
        prepared.supervisor.store.evals()[-1]["status"] == "rejected"
        and receipt.state == (
            "complete_local" if tracking_delivery == "local_only" else "succeeded"
        ),
        evidence={
            "final_status": prepared.supervisor.store.evals()[-1]["status"],
            "terminal_state": receipt.state,
        },
    )
    _write_evidence(root, prepared)
    return {
        "invariants": recorder.invariants + verifier_checks,
        "evidence": {
            "run_id": supervisor.manifest.run_id,
            "checkpoint_count": len(supervisor.store.checkpoint_publications()),
            "eval_statuses": [row["status"] for row in supervisor.store.evals()],
            "wandb_event_count": len(prepared.runtime.wandb_events),
            "tracking_backend": tracking_backend,
            "tracking_delivery": tracking_delivery,
            "terminal_state": receipt.state,
            "stop_reason": receipt.stop_reason,
            "final_step": receipt.final_step,
        },
    }


def _scenario_mlflow_full_lifecycle(root: Path) -> dict[str, Any]:
    return _scenario_full_lifecycle(root, tracking_backend="mlflow")


def _scenario_local_only_full_lifecycle(root: Path) -> dict[str, Any]:
    return _scenario_full_lifecycle(root, tracking_delivery="local_only")


def _scenario_parallel_run_isolation(
    root: Path, *, tracking_backend: str = "wandb"
) -> dict[str, Any]:
    recorder = ScenarioRecorder(f"{tracking_backend}-parallel-run-isolation", [])
    fixture = CertificationFixture(root, tracking_backend=tracking_backend)
    first = fixture.prepare(run_number=11)
    second = fixture.prepare(run_number=12)
    for index, prepared in enumerate((first, second), start=1):
        prepared.supervisor.store.append_metrics(
            {"train/return/mean": float(index)},
            step=100 * index,
            source="learner",
        )
        fixture.record_checkpoint(prepared, step=100 * index, kind="checkpoint")
    fixture.clock.advance(5)
    first.supervisor.active_iteration()
    second.supervisor.active_iteration()
    recorder.require(
        "independent-run-leases-coexist",
        first.supervisor.lease is not None
        and second.supervisor.lease is not None
        and first.supervisor.lease.run_id != second.supervisor.lease.run_id,
        evidence={
            "run_ids": [
                first.supervisor.manifest.run_id,
                second.supervisor.manifest.run_id,
            ]
        },
    )
    first_keys = list(
        fixture.authority.control.iter_keys(f"runs/{first.supervisor.manifest.run_id}")
    )
    second_keys = list(
        fixture.authority.control.iter_keys(f"runs/{second.supervisor.manifest.run_id}")
    )
    recorder.require(
        "parallel-storage-prefixes-isolated",
        first_keys and second_keys and not set(first_keys).intersection(second_keys),
        evidence={"first_keys": len(first_keys), "second_keys": len(second_keys)},
    )
    recorder.require(
        f"parallel-{tracking_backend}-writers-isolated",
        {row["writer_id"] for row in first.runtime.wandb_events} == {first.runtime.writer_id}
        and {row["writer_id"] for row in second.runtime.wandb_events} == {second.runtime.writer_id},
        evidence={"writers": [first.runtime.writer_id, second.runtime.writer_id]},
    )
    recorder.require(
        "parallel-modal-dispatches-isolated",
        len(first.backend.submissions) == 1
        and len(second.backend.submissions) == 1
        and first.backend.submissions[0]["result_uri"]
        != second.backend.submissions[0]["result_uri"],
        evidence={
            "submission_counts": [
                len(first.backend.submissions),
                len(second.backend.submissions),
            ]
        },
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {
            "interleaving": [
                first.supervisor.manifest.run_id,
                second.supervisor.manifest.run_id,
            ]
        },
    }


def _scenario_shared_allocation_cancellation(root: Path) -> dict[str, Any]:
    from gradlab.shared_training_runner import supervise_members

    recorder = ScenarioRecorder("shared-allocation-cancellation", [])
    fixture = CertificationFixture(root, tracking_backend="mlflow")
    first, second = [fixture.prepare(run_number=index) for index in (151, 152)]
    for prepared in (first, second):
        fixture.record_checkpoint(prepared, step=250_000, kind="checkpoint")
        prepared.supervisor.active_iteration()

    def cancel_first():
        supervisor = first.supervisor
        fixture.authority.request_cancel(
            run_id=supervisor.manifest.run_id, attempt_id=supervisor.manifest.attempt_id
        )
        supervisor.active_iteration()
        fixture.record_checkpoint(first, step=251_000, kind="interrupted")
        _, complete = supervisor.drain_iteration()
        checkpoints, evaluations = supervisor._terminal_inventory()
        service_high_water = supervisor._finish_wandb()
        supervisor._wait_for_remote_delivery(service_high_water)
        supervisor.authority.create_attempt_terminal(TerminalReceipt(
            run_id=supervisor.manifest.run_id,
            attempt_id=supervisor.manifest.attempt_id,
            state="canceled",
            stop_reason="canceled",
            acceptance_required=True,
            final_step=251_000,
            checkpoint_inventory=checkpoints,
            eval_inventory=evaluations,
            wandb_high_water_mark=0,
            tracking=supervisor.manifest.tracking,
            service_high_water_mark=service_high_water,
            drain={
                "complete": complete,
                "metric_segment_high_water": supervisor.store.metric_segment_high_water(),
                "journal_archive": supervisor.authority.retain_metric_journals(
                    run_id=supervisor.manifest.run_id
                ),
                "service_remote_high_water_mark": supervisor.delivery_schedule.remote_high_water,
            },
            completed_at=fixture.clock.utc_now(),
        ))
        recorder.require(
            "canceled-member-drains-while-sibling-lives",
            complete and supervisor.cancel_requested and not second.supervisor.cancel_requested
            and len(supervisor.store.checkpoint_publications()) == 2
            and len(first.backend.canceled) == 1,
        )
        recorder.require(
            "canceled-member-receipt-is-independent",
            fixture.authority.semantic_state(supervisor.manifest.run_id)["attempt_terminals"][0]["state"]
            == "canceled"
            and not fixture.authority.semantic_state(second.supervisor.manifest.run_id)["attempt_terminals"],
        )
        return 0

    def finish_second():
        supervisor = second.supervisor
        fixture.clock.advance(5)
        supervisor.store.append_metrics({"train/return/mean": 2.0}, step=255_000, source="learner")
        fixture.record_checkpoint(second, step=255_000, kind="checkpoint")
        supervisor.active_iteration()
        _write_raw_result(second, accepted=True)
        fixture.clock.advance(2)
        supervisor.active_iteration()
        fixture.record_checkpoint(second, step=258_000, kind="checkpoint")
        fixture.record_checkpoint(second, step=260_000, kind="final")
        fixture.clock.advance(5)
        supervisor.active_iteration()
        _write_raw_result(second, accepted=False)
        fixture.clock.advance(2)
        supervisor.active_iteration()
        receipt = _finalize_success(second)
        recorder.require(
            "sibling-evaluates-publishes-and-finalizes",
            receipt.state == "succeeded"
            and receipt.drain["complete"]
            and len(receipt.checkpoint_inventory) == 4,
        )
        recorder.invariants.extend(LifecycleVerifier().verify_success(prepared=second, receipt=receipt))
        return 0

    class Process:
        def __init__(self, ticks):
            self.ticks = iter(ticks)

        def poll(self):
            return next(self.ticks)()

    process = (Process([cancel_first]), Process([lambda: None, finish_second]))
    reaped = []
    stopped = []
    exit_codes = supervise_members(
        (first, second),
        slots=2,
        spawn=lambda index, member, slot: process[index],
        reap=lambda index, _process=None: reaped.append(index),
        pause=lambda: fixture.clock.advance(1),
        should_stop=lambda: False,
        stop=lambda processes: stopped.extend(processes),
    )
    recorder.require(
        "allocation-waits-for-both-members",
        exit_codes == [0, 0] and reaped == [0, 1] and not stopped,
        evidence={"order": reaped},
    )
    for index, prepared in enumerate((first, second)):
        _write_evidence(root / f"member-{index}", prepared)
    return {"invariants": recorder.invariants, "evidence": {"reaped": reaped}}


def _scenario_mlflow_parallel_run_isolation(root: Path) -> dict[str, Any]:
    return _scenario_parallel_run_isolation(root, tracking_backend="mlflow")


def _scenario_same_run_lease_fencing(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("same-run-lease-fencing", [])
    fixture = CertificationFixture(root)
    manifest = fixture.manifest(run_number=21)
    fixture.authority.create_manifest(manifest)
    first = fixture.authority.acquire_lease(
        run_id=manifest.run_id,
        attempt_id=manifest.attempt_id,
        holder_id="writer-a",
    )
    blocked = False
    try:
        fixture.authority.acquire_lease(
            run_id=manifest.run_id,
            attempt_id=manifest.attempt_id,
            holder_id="writer-b",
        )
    except LeaseUnavailable:
        blocked = True
    recorder.require(
        "competing-supervisor-blocked",
        blocked,
        evidence={"active_holder": first.holder_id},
    )
    fixture.clock.advance(LEASE_TTL_SECONDS + 1)
    takeover = fixture.authority.acquire_lease(
        run_id=manifest.run_id,
        attempt_id="attempt-0000000000000002",
        holder_id="writer-b",
    )
    recorder.require(
        "takeover-only-after-expiry",
        takeover.holder_id == "writer-b" and takeover.generation == first.generation + 1,
        evidence={"generation": takeover.generation},
    )
    stale_renewal_blocked = False
    try:
        fixture.authority.renew_lease(first)
    except LeaseUnavailable:
        stale_renewal_blocked = True
    recorder.require(
        "stale-writer-cannot-renew",
        stale_renewal_blocked,
        evidence={"stale_holder": first.holder_id},
    )
    return {"invariants": recorder.invariants, "evidence": {"run_id": manifest.run_id}}


def _scenario_wandb_retry_deduplication(
    root: Path, *, tracking_backend: str = "wandb"
) -> dict[str, Any]:
    recorder = ScenarioRecorder(f"{tracking_backend}-retry-deduplication", [])
    fixture = CertificationFixture(root, tracking_backend=tracking_backend)
    prepared = fixture.prepare(run_number=31, publish_failures=1)
    supervisor = prepared.supervisor
    supervisor.store.append_metrics(
        {"train/return/mean": 3.0},
        step=300,
        source="learner",
    )
    fixture.clock.advance(5)
    supervisor.active_iteration()
    pending = supervisor.store.pending_metric_frames()
    recorder.require(
        f"{tracking_backend}-failure-remains-retryable",
        len(pending) == 1 and int(pending[0]["attempts"]) == 1,
        evidence={"pending": len(pending)},
    )
    fixture.clock.advance(2)
    supervisor.active_iteration()
    with supervisor.store.connection() as connection:
        attempts = int(
            connection.execute("SELECT attempts FROM metric_frames ORDER BY id LIMIT 1").fetchone()[
                0
            ]
        )
    recorder.require(
        f"{tracking_backend}-retry-publishes-once",
        attempts == 2
        and len(prepared.runtime.wandb_events) == 1
        and supervisor.store.metric_outbox_stats()["frames"] == 0,
        evidence={
            "attempts": attempts,
            "remote_events": len(prepared.runtime.wandb_events),
        },
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {"event_id": prepared.runtime.wandb_events[0]["event_id"]},
    }


def _scenario_mlflow_retry_deduplication(root: Path) -> dict[str, Any]:
    return _scenario_wandb_retry_deduplication(root, tracking_backend="mlflow")


def _scenario_wandb_visibility_gating(
    root: Path, *, tracking_backend: str = "wandb"
) -> dict[str, Any]:
    recorder = ScenarioRecorder(f"{tracking_backend}-visibility-gating", [])
    fixture = CertificationFixture(root, tracking_backend=tracking_backend)
    prepared = fixture.prepare(run_number=36)
    supervisor = prepared.supervisor
    supervisor.store.append_metrics(
        {"train/return/mean": 3.6},
        step=360,
        source="learner",
    )
    fixture.clock.advance(5)
    supervisor.active_iteration()
    high_water = supervisor._finish_wandb()
    prepared.runtime.summary[ORCHESTRATION_EVENT_SEQUENCE] = 0
    timed_out = False
    try:
        supervisor._wait_for_remote_delivery(high_water)
    except TimeoutError:
        timed_out = True
    recorder.require(
        "local-sdk-delivery-is-not-remote-visibility",
        high_water == 1 and timed_out,
        evidence={
            "local_high_water": high_water,
            "remote_high_water": supervisor.delivery_schedule.remote_high_water,
        },
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {"virtual_timeout_seconds": 300},
    }


def _scenario_mlflow_visibility_gating(root: Path) -> dict[str, Any]:
    return _scenario_wandb_visibility_gating(root, tracking_backend="mlflow")


def _scenario_checkpoint_upload_retry(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("checkpoint-upload-retry", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=37)
    supervisor = prepared.supervisor
    checkpoint_ledger_id = fixture.record_checkpoint(
        prepared,
        step=370,
        kind="checkpoint",
    )
    fixture.clock.advance(5)
    with patch.object(
        supervisor.authority,
        "publish_checkpoint",
        side_effect=RuntimeError("simulated interrupted checkpoint upload"),
    ):
        supervisor.active_iteration()
    failed = supervisor.store.checkpoints()[0]
    recorder.require(
        "interrupted-upload-does-not-create-eval-intent",
        failed["upload_status"] == "failed_retryable"
        and not supervisor.store.evals()
        and supervisor.store.checkpoint_publication(checkpoint_ledger_id) is None,
        evidence={"upload_status": failed["upload_status"]},
    )
    supervisor.active_iteration()
    published = supervisor.store.checkpoint_publication(checkpoint_ledger_id)
    recorder.require(
        "verified-retry-unlocks-eval-dispatch",
        published is not None
        and supervisor.store.checkpoints()[0]["upload_status"] == "uploaded"
        and len(supervisor.store.evals()) == 1
        and len(prepared.backend.submissions) == 1,
        evidence={
            "checkpoint_id": (published or {}).get("checkpoint_id"),
            "submissions": len(prepared.backend.submissions),
        },
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {"checkpoint_ledger_id": checkpoint_ledger_id},
    }


def _scenario_blocking_publication_lease_renewal(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("blocking-publication-lease-renewal", [])
    for mode in ("slow-upload", "lost-during-upload", "renewal-outage", "expired"):
        fixture = CertificationFixture(root / mode)
        prepared = fixture.prepare(run_number=39)
        supervisor = prepared.supervisor
        fixture.record_checkpoint(prepared, step=390, kind="checkpoint")
        fixture.record_checkpoint(prepared, step=391, kind="checkpoint")
        authority = supervisor.authority
        original_put = authority.models.put_file
        original_renew = authority.renew_lease
        stalled = False

        def put_file(key: str, *args: Any, **kwargs: Any) -> Any:
            nonlocal stalled
            if key.endswith("model.zip") and not stalled:
                stalled = True
                # A single SDK call blocks beyond the original lease lifetime.
                fixture.clock.advance(LEASE_TTL_SECONDS + 30)
            return original_put(key, *args, **kwargs)

        def renew(*args: Any, **kwargs: Any) -> Any:
            if mode == "lost-during-upload":
                raise LeaseUnavailable("simulated writer CAS takeover")
            if mode == "renewal-outage":
                raise TimeoutError("simulated lease storage outage")
            return original_renew(*args, **kwargs)

        if mode == "expired":
            fixture.clock.advance(LEASE_TTL_SECONDS + 1)
        failure = None
        with (
            patch.object(authority.models, "put_file", side_effect=put_file),
            patch.object(authority, "renew_lease", side_effect=renew),
            prepared.runtime.maintain_lease(
                lambda: supervisor._renew_lease(fixture.clock.monotonic(), background=True)
            ),
        ):
            try:
                supervisor.active_iteration()
            except LeaseUnavailable as exc:
                failure = str(exc)
        index = authority.models.get_json_optional(f"runs/{supervisor.manifest.run_id}/index.json")
        publications = supervisor.store.checkpoint_publications()
        if mode == "slow-upload":
            recorder.require(
                "blocked-upload-retains-writer-and-publishes-all-checkpoints",
                failure is None
                and not supervisor.lease_lost
                and len(publications) == 2
                and len((index or {}).get("checkpoints", [])) == 2
                and supervisor.lease.generation >= 7,
                evidence={
                    "published": len(publications),
                    "lease_generation": supervisor.lease.generation,
                },
            )
        else:
            keys = list(
                authority.models.iter_keys(f"runs/{supervisor.manifest.run_id}/checkpoints/")
            )
            fenced = supervisor.lease_lost and not publications and index is None
            if mode == "expired":
                fenced = fenced and not keys and supervisor.lease_misses == 1
            else:
                fenced = (
                    fenced
                    and failure is not None
                    and not any(key.endswith("manifest.json") for key in keys)
                )
            recorder.require(
                f"{mode}-fences-publication",
                fenced,
                evidence={
                    "failure": failure,
                    "published": len(publications),
                    "misses": supervisor.lease_misses,
                },
            )
    return {
        "invariants": recorder.invariants,
        "evidence": {"blocked_seconds": LEASE_TTL_SECONDS + 30},
    }


def _scenario_state_archive_lease_fencing(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("state-archive-lease-fencing", [])
    modes = ("expired", "stalled-upload", "slow-upload", "slow-list", "background-prune")
    for mode in modes:
        fixture = CertificationFixture(root / mode)
        prepared = fixture.prepare(run_number=38)
        supervisor = prepared.supervisor
        supervisor.train_config["state_archive"] = {"persistence": "durable"}
        archive_root = supervisor.run_dir / "state-archive"
        archive_root.mkdir(parents=True)
        files = []
        for index in range(12):
            payload = f"provider-state-{index}".encode()
            path = f"state-{index:02d}"
            (archive_root / path).write_bytes(payload)
            files.append(
                {
                    "path": path,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "size_bytes": len(payload),
                }
            )
        write_canonical_json(
            archive_root / "closure.json",
            {
                "semantic_id": "state-archive-v1",
                "schema_version": 1,
                "status": "closed",
                "step": 64,
                "files": files,
                "inventory_sha256": canonical_json_sha256(files),
                "archive": {"semantic_id": "state-archive-v1", "entry_count": 12, "blob_count": 12},
            },
        )
        authority = supervisor.authority
        prefix = f"runs/{supervisor.manifest.run_id}/state-archive/"
        original_put = authority.control.put_bytes
        original_iter = authority.control.iter_keys

        def slow_put(key: str, *args: Any, **kwargs: Any) -> Any:
            result = original_put(key, *args, **kwargs)
            if mode == "slow-upload" and key.startswith(prefix + "objects/"):
                fixture.clock.advance(8)
            elif mode == "stalled-upload" and key.startswith(prefix + "objects/"):
                fixture.clock.advance(LEASE_TTL_SECONDS + 1)
            return result

        def slow_iter(*args: Any, **kwargs: Any) -> Iterator[str]:
            for key in original_iter(*args, **kwargs):
                if mode in {"slow-list", "background-prune"} and key.startswith(prefix):
                    fixture.clock.advance(8)
                yield key

        if mode == "expired":
            fixture.clock.advance(LEASE_TTL_SECONDS + 1)
        failure = None
        with (
            patch.object(authority.control, "put_bytes", side_effect=slow_put),
            patch.object(authority.control, "iter_keys", side_effect=slow_iter),
            prepared.runtime.maintain_lease(
                lambda: supervisor._renew_lease(fixture.clock.monotonic(), background=True)
            )
            if mode == "background-prune"
            else nullcontext(),
        ):
            try:
                supervisor._publish_state_archive(require_closed=True)
                assert supervisor.lease is not None
                supervisor.lease = authority.renew_lease(supervisor.lease)
            except LeaseUnavailable as exc:
                failure = str(exc)
        if mode == "expired":
            recorder.require(
                "expired-writer-publishes-no-archive-bytes",
                failure is not None and not list(authority.control.iter_keys(prefix)),
                evidence={"failure": failure},
            )
        elif mode == "stalled-upload":
            recorder.require(
                "expired-during-upload-does-not-publish-generation-or-pointer",
                failure is not None
                and authority.state_archive_closure(run_id=supervisor.manifest.run_id) is None
                and not list(authority.control.iter_keys(prefix + "generations/")),
                evidence={"failure": failure},
            )
        else:
            recorder.require(
                f"{mode}-retains-writer-lease-beyond-original-ttl",
                failure is None and fixture.clock.monotonic() > LEASE_TTL_SECONDS,
                evidence={"failure": failure, "elapsed": fixture.clock.monotonic()},
            )
            restored_root = fixture.root / "restored"
            publication = authority.restore_state_archive(
                run_id=supervisor.manifest.run_id, destination=restored_root
            )
            recorder.require(
                f"{mode}-complete-archive-restores",
                publication is not None
                and all(
                    (restored_root / item["path"]).read_bytes()
                    == (archive_root / item["path"]).read_bytes()
                    for item in files
                ),
                evidence={"file_count": (publication or {}).get("file_count")},
            )
    return {"invariants": recorder.invariants, "evidence": {"modes": len(modes)}}


def _scenario_eval_result_reconciliation(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("eval-result-reconciliation", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=39)
    supervisor = prepared.supervisor
    fixture.record_checkpoint(prepared, step=390, kind="checkpoint")
    fixture.clock.advance(5)
    supervisor.active_iteration()
    recorder.require(
        "first-eval-submitted",
        len(prepared.backend.submissions) == 1,
        evidence={"submissions": len(prepared.backend.submissions)},
    )

    fixture.record_checkpoint(prepared, step=395, kind="final")
    _write_raw_result(prepared, accepted=True)
    fixture.clock.advance(5)
    supervisor.active_iteration()
    statuses = [str(row["status"]) for row in supervisor.store.evals()]
    recorder.require(
        "durable-acceptance-reconciled-before-next-submit",
        len(prepared.backend.submissions) == 1
        and statuses == ["accepted", "deferred"]
        and supervisor.automatic_evaluation.closed
        and supervisor.store.all_evals_settled(),
        evidence={
            "submissions": len(prepared.backend.submissions),
            "statuses": statuses,
            "admission_closed": supervisor.automatic_evaluation.closed,
        },
    )
    checkpoints, evals = supervisor._terminal_inventory()
    recorder.require(
        "deferred-intent-is-durable-terminal-inventory-evidence",
        len(checkpoints) == 2
        and [str(row["status"]) for row in evals] == ["accepted", "deferred"]
        and evals[1]["result_sha256"] is None,
        evidence={
            "checkpoint_count": len(checkpoints),
            "eval_inventory": evals,
        },
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {
            "submissions": len(prepared.backend.submissions),
            "statuses": statuses,
        },
    }


def _scenario_modal_ambiguous_submit(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("modal-ambiguous-submit", [])
    fixture = CertificationFixture(root)
    backend = ScriptedEvalBackend(ambiguous_submits=1)
    prepared = fixture.prepare(run_number=41, backend=backend)
    fixture.record_checkpoint(prepared, step=400, kind="checkpoint")
    fixture.clock.advance(5)
    prepared.supervisor.active_iteration()
    row = prepared.supervisor.store.evals()[0]
    prepared.supervisor.active_iteration()
    recorder.require(
        "ambiguous-submit-not-immediately-repeated",
        len(backend.submissions) == 1
        and row["status"] == "submitted"
        and row["modal_call_id"] == "",
        evidence={"submissions": len(backend.submissions), "attempt": row["attempt"]},
    )
    with prepared.supervisor.store.connection() as connection:
        connection.execute(
            "UPDATE eval_dispatches SET attempt_expires_at = ?",
            (fixture.clock.time() + 1,),
        )
    fixture.clock.advance(2)
    prepared.supervisor.active_iteration()
    prepared.supervisor.active_iteration()
    retried = prepared.supervisor.store.evals()[0]
    recorder.require(
        "ambiguous-submit-retries-after-expiry",
        len(backend.submissions) == 2
        and int(retried["attempt"]) == 2
        and bool(retried["modal_call_id"]),
        evidence={
            "submissions": len(backend.submissions),
            "attempt": retried["attempt"],
        },
    )
    return {"invariants": recorder.invariants, "evidence": {"call_id": retried["modal_call_id"]}}


def _scenario_cancellation_terminalization(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("cancellation-terminalization", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=51)
    fixture.record_checkpoint(prepared, step=500, kind="checkpoint")
    fixture.clock.advance(5)
    prepared.supervisor.active_iteration()
    request = fixture.authority.request_cancel(
        run_id=prepared.supervisor.manifest.run_id,
        attempt_id=prepared.supervisor.manifest.attempt_id,
    )
    prepared.supervisor.active_iteration()
    fixture.record_checkpoint(prepared, step=550, kind="final")
    _activity, converged = prepared.supervisor.drain_iteration()
    row = prepared.supervisor.store.evals()[0]
    recorder.require(
        "durable-cancel-stops-admission-and-terminalizes-eval",
        prepared.supervisor.cancel_requested
        and prepared.supervisor.stop_reason == "canceled"
        and row["status"] == "canceled"
        and len(prepared.backend.canceled) == 1
        and prepared.supervisor.store.all_evals_terminal(),
        evidence={
            "requested_at": request["requested_at"],
            "status": row["status"],
            "canceled_calls": prepared.backend.canceled,
        },
    )
    checkpoints, evals = prepared.supervisor._terminal_inventory()
    state, stop_reason = _terminal_outcome(
        cancel_requested=prepared.supervisor.cancel_requested,
        failure=None,
        evaluation_required=True,
        promotion=None,
        early_stop=None,
    )
    receipt = TerminalReceipt(
        run_id=prepared.supervisor.manifest.run_id,
        attempt_id=prepared.supervisor.manifest.attempt_id,
        state=state,  # type: ignore[arg-type]
        acceptance_required=True,
        stop_reason=stop_reason,
        final_step=550,
        checkpoint_inventory=checkpoints,
        eval_inventory=evals,
        wandb_high_water_mark=prepared.supervisor._wandb_high_water(),
        drain={
            "complete": converged,
            "metric_segment_high_water": prepared.supervisor.store.metric_segment_high_water(),
            "wandb_remote_high_water_mark": prepared.supervisor.delivery_schedule.remote_high_water,
        },
        completed_at=fixture.clock.utc_now(),
    )
    fixture.authority.create_attempt_terminal(receipt)
    terminal = fixture.authority.semantic_state(receipt.run_id)["attempt_terminals"][0]
    recorder.require(
        "cancel-publishes-final-checkpoint-and-authoritative-attempt-terminal",
        converged
        and any(row["purpose"] == "final" and int(row["step"]) == 550 for row in checkpoints)
        and terminal["state"] == "canceled"
        and terminal["drain"]["complete"] is True,
        evidence={
            "checkpoint_count": len(checkpoints),
            "final_step": terminal["final_step"],
            "terminal_state": terminal["state"],
        },
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {
            "eval_status": row["status"],
            "final_step": terminal["final_step"],
            "terminal_state": terminal["state"],
        },
    }


def _scenario_scratch_preservation_stop(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("scratch-preservation-stop", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=56)
    supervisor = prepared.supervisor
    supervisor.store.append_metrics(
        {"train/return/mean": 5.6},
        step=560,
        source="learner",
    )
    scratch_usage = {"used": 95}
    prepared.runtime.disk_usage = lambda _path: SimpleNamespace(
        total=100,
        used=scratch_usage["used"],
        free=100 - scratch_usage["used"],
    )
    fixture.clock.advance(5)
    boundary_continued = True
    try:
        supervisor.active_iteration()
    except RuntimeError:
        boundary_continued = False
    scratch_usage["used"] = 96
    fixture.clock.advance(5)
    stopped = False
    try:
        supervisor.active_iteration()
    except RuntimeError as exc:
        stopped = "evidence loss" in str(exc)
    recorder.require(
        "scratch-pressure-stops-only-above-95-percent",
        boundary_continued
        and stopped
        and supervisor.stop_reason == "scratch_storage_above_95_percent"
        and supervisor.store.metric_segment_high_water() == 1,
        evidence={
            "boundary_continued": boundary_continued,
            "stop_reason": supervisor.stop_reason,
            "r2_high_water": supervisor.store.metric_segment_high_water(),
        },
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {"continued_fraction": 0.95, "stopped_fraction": 0.96},
    }


def _scenario_drain_only_recovery(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("drain-only-recovery", [])
    fixture = CertificationFixture(root)
    first = fixture.prepare(run_number=61)
    first.supervisor.store.append_metrics(
        {"train/return/mean": 6.0},
        step=600,
        source="learner",
    )
    fixture.record_checkpoint(first, step=600, kind="checkpoint")
    fixture.clock.advance(5)
    first.supervisor.active_iteration()
    _write_raw_result(first, accepted=True)
    first.supervisor._seal_metrics(first.supervisor.clock.monotonic(), force=True)
    first.supervisor._publish_wandb()
    first.supervisor.lease = None
    fixture.clock.advance(LEASE_TTL_SECONDS + 1)

    recovered = fixture.prepare(
        run_number=61,
        attempt_number=2,
        recovery_mode="drain-only",
    )
    recovered.supervisor._recover_durable_state()
    recovered_rows = recovered.supervisor.store.evals()
    recorder.require(
        "drain-only-recovers-checkpoint-and-eval",
        len(recovered.supervisor.store.checkpoint_publications()) == 1
        and len(recovered_rows) == 1
        and recovered_rows[0]["status"] == "accepted",
        evidence={
            "checkpoints": len(recovered.supervisor.store.checkpoint_publications()),
            "eval_status": recovered_rows[0]["status"],
        },
    )
    recorder.require(
        "drain-only-never-starts-learner",
        recovered.runtime.learner_starts == 0,
        evidence={"learner_starts": recovered.runtime.learner_starts},
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {"recovered_attempt": recovered.supervisor.manifest.attempt_id},
    }


def _scenario_terminal_receipt_gating(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("terminal-receipt-gating", [])
    fixture = CertificationFixture(root)
    manifest = fixture.manifest(run_number=66)
    fixture.authority.create_manifest(manifest)
    receipt = TerminalReceipt(
        run_id=manifest.run_id,
        attempt_id=manifest.attempt_id,
        state="succeeded",
        acceptance_required=True,
        stop_reason="dstack_process_exited_zero",
        final_step=0,
        checkpoint_inventory=(),
        eval_inventory=(),
        wandb_high_water_mark=1,
        drain={
            "complete": True,
            "metric_segment_high_water": 1,
            "wandb_remote_high_water_mark": 1,
            "journal_archive": {
                "prefix": f"expiring-metric-journals/{manifest.run_id}/",
                "segment_count": 1,
                "keys": ["simulated.jsonl"],
            },
            "journal_expires_at": fixture.clock.utc_now(),
            "publication_capacity_ratio": None,
        },
        completed_at=fixture.clock.utc_now(),
    )
    fixture.authority.create_attempt_terminal(receipt)
    rejected = False
    try:
        fixture.authority.create_terminal(receipt)
    except ValueError:
        rejected = True
    recorder.require(
        "process-success-cannot-create-scientific-success",
        rejected
        and fixture.authority.control.get_json_optional(f"runs/{manifest.run_id}/terminal.json")
        is None
        and fixture.authority.control.get_json_optional(
            f"runs/{manifest.run_id}/attempts/{manifest.attempt_id}/terminal.json"
        )
        is not None,
        evidence={"canonical_terminal_created": False},
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {"attempt_terminal_preserved": True},
    }


def _scenario_verifier_tamper_detection(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("verifier-tamper-detection", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=71)
    fixture.record_checkpoint(prepared, step=700, kind="checkpoint")
    fixture.clock.advance(5)
    prepared.supervisor.active_iteration()
    checkpoint = prepared.supervisor.store.checkpoint_publications()[0]
    key = (
        f"runs/{prepared.supervisor.manifest.run_id}/checkpoints/"
        f"{checkpoint['step']}-{checkpoint['sha256']}/model.zip"
    )
    original = prepared.supervisor.authority.models.get_bytes(key)
    object_path = Path(prepared.supervisor.authority.models.uri(key).removeprefix("file://"))
    object_path.write_bytes(b"tampered")
    detected = (
        hashlib.sha256(prepared.supervisor.authority.models.get_bytes(key)).hexdigest()
        != checkpoint["sha256"]
    )
    recorder.require(
        "checkpoint-corruption-detected",
        detected,
        evidence={"checkpoint_id": checkpoint["checkpoint_id"]},
    )
    object_path.write_bytes(original)

    etag = prepared.supervisor.authority.control.put_json(
        "cas/state.json",
        {"value": 1},
        create_only=True,
    )
    prepared.supervisor.authority.control.put_json(
        "cas/state.json",
        {"value": 2},
        create_only=False,
        if_match=etag,
    )
    conflict = False
    try:
        prepared.supervisor.authority.control.put_json(
            "cas/state.json",
            {"value": 3},
            create_only=False,
            if_match=etag,
        )
    except ConditionalWriteConflict:
        conflict = True
    recorder.require(
        "stale-etag-write-rejected",
        conflict,
        evidence={"initial_etag": etag},
    )
    return {"invariants": recorder.invariants, "evidence": {"tamper_repaired": True}}


def _scenario_early_stop_outcomes(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("early-stop-outcomes", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=76)
    manifest = prepared.supervisor.manifest

    def success_receipt_for(run_manifest: RunManifest) -> EarlyStopReceipt:
        receipt = EarlyStopReceipt(
            run_id=run_manifest.run_id,
            attempt_id=run_manifest.attempt_id,
            condition_id="target_reached",
            matched_condition_ids=("target_reached",),
            outcome="success",
            trigger="threshold",
            metric="train/success/min",
            metric_step=10,
            value=0.95,
            best_value=0.95,
            elapsed_steps=0,
            patience_progress=1.0,
            condition={
                "metric": "train/success/min",
                "trigger": "threshold",
                "operator": ">=",
                "threshold": 0.95,
                "start_after_steps": 0,
                "patience_steps": 0,
                "outcome": "success",
                "action": "stop",
            },
            early_stop_config_sha256="1" * 64,
            decision_sha256="2" * 64,
            recorded_at=fixture.clock.utc_now(),
        )
        receipt.validate()
        return receipt

    success_receipt = success_receipt_for(manifest)
    config = {
        "conditions": {
            "return_plateau": {
                "metric": "train/return/mean",
                "trigger": "no_improvement",
                "direction": "maximize",
                "min_delta": 0.01,
                "delta_mode": "relative",
                "start_after_steps": 0,
                "patience_steps": 10,
                "outcome": "neutral",
                "action": "stop",
            }
        }
    }
    machine = MetricEarlyStopStateMachine(config)
    metric = "train/return/mean"
    machine.update({metric: MetricSample(value=100.0, step=0)})
    update = machine.update({metric: MetricSample(value=100.0, step=10)})
    decision = validate_metric_early_stop_decision(update.stop_decision, config)
    neutral_receipt = EarlyStopReceipt(
        run_id=manifest.run_id,
        attempt_id=manifest.attempt_id,
        condition_id=str(decision["condition_id"]),
        matched_condition_ids=tuple(decision["matched_condition_ids"]),
        outcome="neutral",
        trigger="no_improvement",
        metric=metric,
        metric_step=int(decision["metric_step"]),
        value=float(decision["value"]),
        best_value=float(decision["best_value"]),
        elapsed_steps=int(decision["elapsed_steps"]),
        patience_progress=float(decision["patience_progress"]),
        condition=dict(decision["condition"]),
        early_stop_config_sha256=str(decision["early_stop_config_sha256"]),
        decision_sha256=canonical_json_sha256(decision),
        recorded_at=fixture.clock.utc_now(),
    )
    fixture.authority.create_early_stop(neutral_receipt)
    fixture.record_checkpoint(prepared, step=10, kind="final")
    fixture.clock.advance(5)
    prepared.supervisor.active_iteration()
    _write_raw_result(prepared, accepted=False)
    fixture.clock.advance(2)
    prepared.supervisor.active_iteration()
    prepared.supervisor._validate_no_acceptance_evidence()
    state, reason = _terminal_outcome(
        cancel_requested=False,
        failure=None,
        evaluation_required=True,
        promotion=None,
        early_stop=neutral_receipt,
    )
    recorder.require(
        "plateau-is-neutral-stop-after-valid-rejection",
        state == "stopped" and reason == "early_stop_neutral:return_plateau",
        evidence={
            "state": state,
            "reason": reason,
            "eval_statuses": [row["status"] for row in prepared.supervisor.store.evals()],
        },
    )
    rejected_state, rejected_reason = _terminal_outcome(
        cancel_requested=False,
        failure=None,
        evaluation_required=True,
        promotion=None,
        early_stop=success_receipt,
    )
    recorder.require(
        "training-target-with-complete-rejection-is-scientific-failure",
        rejected_state == "failed"
        and rejected_reason == "early_stop_success_without_acceptance:target_reached",
        evidence={"state": rejected_state, "reason": rejected_reason},
    )

    incomplete = fixture.prepare(run_number=77)
    incomplete_neutral_receipt = EarlyStopReceipt(
        **{
            **neutral_receipt.to_dict(),
            "run_id": incomplete.supervisor.manifest.run_id,
            "attempt_id": incomplete.supervisor.manifest.attempt_id,
            "recorded_at": fixture.clock.utc_now(),
        }
    )
    fixture.record_checkpoint(incomplete, step=10, kind="final")
    fixture.clock.advance(5)
    incomplete.supervisor.active_iteration()
    incomplete.supervisor._mark_expired(
        incomplete.supervisor.store.evals(statuses=("submitted",))[0],
        error="simulated evaluation infrastructure failure",
    )
    incomplete_failure: BaseException | None = None
    try:
        incomplete.supervisor._validate_no_acceptance_evidence()
    except IncompleteEvaluationEvidence as exc:
        incomplete_failure = exc
    incomplete_state, incomplete_reason = _terminal_outcome(
        cancel_requested=False,
        failure=incomplete_failure,
        evaluation_required=True,
        promotion=None,
        early_stop=incomplete_neutral_receipt,
    )
    recorder.require(
        "plateau-with-incomplete-eval-evidence-is-resumable",
        isinstance(incomplete_failure, IncompleteEvaluationEvidence)
        and incomplete_state == "resumable_failure"
        and incomplete_reason == "evaluation_evidence_incomplete",
        evidence={
            "state": incomplete_state,
            "reason": incomplete_reason,
            "eval_statuses": [row["status"] for row in incomplete.supervisor.store.evals()],
        },
    )

    success_state, success_reason = _terminal_outcome(
        cancel_requested=False,
        failure=None,
        evaluation_required=False,
        promotion=None,
        early_stop=success_receipt,
    )
    recorder.require(
        "training-only-target-stop-succeeds-attempt",
        success_state == "succeeded" and success_reason == "early_stop_success:target_reached",
        evidence={"state": success_state, "reason": success_reason},
    )

    plateau_state, plateau_reason = _terminal_outcome(
        cancel_requested=False,
        failure=None,
        evaluation_required=False,
        promotion=None,
        early_stop=neutral_receipt,
    )
    recorder.require(
        "training-only-plateau-stops-neutrally",
        plateau_state == "stopped" and plateau_reason == "early_stop_neutral:return_plateau",
        evidence={"state": plateau_state, "reason": plateau_reason},
    )

    promotion = PromotionReceipt(
        run_id=manifest.run_id,
        checkpoint_id="checkpoint-accepted",
        checkpoint_step=5,
        eval_idempotency_key="3" * 64,
        eval_result_sha256="4" * 64,
        accepted_episode_count=100,
        promoted_at=fixture.clock.utc_now(),
    )
    promoted_state, promoted_reason = _terminal_outcome(
        cancel_requested=False,
        failure=None,
        evaluation_required=True,
        promotion=promotion,
        early_stop=neutral_receipt,
    )
    recorder.require(
        "evaluation-promotion-overrides-neutral-plateau",
        promoted_state == "succeeded" and promoted_reason == "completed_after_eval_acceptance",
        evidence={"state": promoted_state, "reason": promoted_reason},
    )

    tampered = neutral_receipt.to_dict()
    tampered["decision_sha256"] = "corrupted"
    corruption_rejected = False
    try:
        EarlyStopReceipt.from_dict(tampered)
    except ValueError:
        corruption_rejected = True
    recorder.require(
        "early-stop-receipt-corruption-rejected",
        corruption_rejected,
        evidence={"decision_sha256": tampered["decision_sha256"]},
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {
            "neutral_condition_id": neutral_receipt.condition_id,
            "success_condition_id": success_receipt.condition_id,
            "metric_step": neutral_receipt.metric_step,
        },
    }


def _scripted_learner_result(
    prepared: PreparedSupervisor,
    *,
    process: ScriptedLearnerProcess,
    status: str,
) -> dict[str, Any]:
    failed = status == "failed"
    return {
        "document_type": "gradlab.training-result",
        "format_version": LEARNER_STATE_FORMAT_VERSION,
        "run_id": prepared.supervisor.manifest.run_id,
        "attempt_id": prepared.supervisor.manifest.attempt_id,
        "learner_pid": process.pid,
        "training_backend_id": "sb3.ppo",
        "status": status,
        "terminal_reason": "failed" if failed else "resource_exhaustion",
        "execution_mode": "supervised",
        "execution_policy": {},
        "first_completion_step": None,
        "final_step": 0,
        "requested_limit": 1,
        "execution_limit": 1,
        "error_type": "RuntimeError" if failed else None,
        "error_message": "scripted learner failure" if failed else None,
        "model_kind": None if failed else "final",
        "model": None if failed else "final_model.zip",
        "terminal_at": prepared.supervisor.clock.utc_now(),
    }


def _prepare_scripted_learner(
    prepared: PreparedSupervisor,
    *,
    process: ScriptedLearnerProcess,
    status: str,
) -> None:
    supervisor = prepared.supervisor
    supervisor.run_dir.mkdir(parents=True, exist_ok=True)
    supervisor.train_config = {"training_backend": {"id": "sb3.ppo"}}
    supervisor.learner = process
    supervisor.learner_state.pid = process.pid
    supervisor.learner_state.started_at = supervisor.clock.monotonic()
    write_canonical_json(
        supervisor.run_dir / "training-result.json",
        _scripted_learner_result(prepared, process=process, status=status),
    )


def _scenario_failed_result_live_process(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("failed-result-live-process", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=79)
    process = ScriptedLearnerProcess(pid=79_001)
    _prepare_scripted_learner(prepared, process=process, status="failed")
    supervisor = prepared.supervisor
    detected_at = supervisor.clock.monotonic()
    failure: LearnerFailure | None = None
    try:
        supervisor._observe_live_learner_state(detected_at)
    except LearnerFailure as exc:
        failure = exc
    recorder.require(
        "failed-result-is-authoritative-within-one-poll",
        failure is not None
        and supervisor.learner_state.result_observed_at == detected_at
        and supervisor.learner_state.final_step == 0,
        evidence={
            "poll_interval_seconds": supervisor.manifest.liveness["poll_interval_seconds"],
            "detected_at": detected_at,
        },
    )
    assert failure is not None
    supervisor.stop_reason = failure.stop_reason
    supervisor.cancel_requested = True
    supervisor._request_learner_stop("supervisor_failure")
    teardown_failure = supervisor._teardown_learner_group(primary_failure=failure)
    supervisor._failure_drain(failure)
    state, reason = _terminal_outcome(
        cancel_requested=supervisor.cancel_requested,
        failure=failure,
        evaluation_required=True,
        promotion=None,
        early_stop=None,
    )
    recorder.require(
        "learner-failure-dominates-cancel-and-reaps-group",
        teardown_failure is None
        and not process.alive
        and process.term_signals == 1
        and state == "resumable_failure"
        and reason == "learner_failure"
        and supervisor.stop_reason == "learner_failure"
        and supervisor.store.all_evals_settled(),
        evidence={
            "state": state,
            "stop_reason": supervisor.stop_reason,
            "teardown": supervisor.learner_state.teardown_evidence,
        },
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {
            "final_step": supervisor.learner_state.final_step,
            "teardown_phase": supervisor.learner_state.teardown_evidence["completed_phase"],
        },
    }


def _scenario_completed_result_hung_process(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("completed-result-hung-process", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=80)
    process = ScriptedLearnerProcess(pid=80_001, ignore_term=True)
    _prepare_scripted_learner(prepared, process=process, status="completed")
    supervisor = prepared.supervisor
    supervisor._observe_live_learner_state(supervisor.clock.monotonic())
    fixture.clock.advance(float(supervisor.manifest.liveness["result_exit_grace_seconds"]))
    failure: LearnerTeardownTimeout | None = None
    try:
        supervisor._observe_live_learner_state(supervisor.clock.monotonic())
    except LearnerTeardownTimeout as exc:
        failure = exc
    assert failure is not None
    supervisor.stop_reason = failure.stop_reason
    supervisor._request_learner_stop("supervisor_failure")
    teardown_failure = supervisor._teardown_learner_group(primary_failure=failure)
    recorder.require(
        "hung-completed-result-escalates-through-kill",
        teardown_failure is None
        and not process.alive
        and process.term_signals == 1
        and process.kill_signals == 1
        and supervisor.learner_state.teardown_evidence["completed_phase"] == "kill"
        and supervisor.stop_reason == "teardown_timeout",
        evidence={
            "virtual_time_seconds": fixture.clock.monotonic(),
            "teardown": supervisor.learner_state.teardown_evidence,
        },
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {
            "virtual_time_seconds": fixture.clock.monotonic(),
            "teardown_phase": supervisor.learner_state.teardown_evidence["completed_phase"],
        },
    }


def _scenario_completed_result_exits_during_iteration(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("completed-result-exits-during-iteration", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=81)
    process = ScriptedLearnerProcess(pid=81_001)
    _prepare_scripted_learner(prepared, process=process, status="completed")
    supervisor = prepared.supervisor
    supervisor._observe_live_learner_state(supervisor.clock.monotonic())
    fixture.clock.advance(float(supervisor.manifest.liveness["result_exit_grace_seconds"]) + 3.2)
    process.alive = False

    still_running = supervisor._observe_learner_after_active_iteration()
    recorder.require(
        "completed-result-repoll-observes-exit-before-timeout",
        not still_running
        and process.graceful_signals == 0
        and process.term_signals == 0
        and process.kill_signals == 0,
        evidence={
            "virtual_time_seconds": fixture.clock.monotonic(),
            "returncode": process.poll(),
        },
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {
            "virtual_time_seconds": fixture.clock.monotonic(),
            "returncode": process.poll(),
        },
    }


def _scenario_local_background_jobs(root: Path) -> dict[str, Any]:
    recorder = ScenarioRecorder("local-background-jobs", [])
    clock = DeterministicClock()
    register_handler(
        CertificationJobHandler.job_type,
        CertificationJobHandler.version,
        CertificationJobHandler,
        replace=True,
    )
    job_store = JobStore(root / "jobs", clock=clock)
    admitted = job_store.enqueue(
        job_type=CertificationJobHandler.job_type,
        handler_version=CertificationJobHandler.version,
        payload={"value": "checkpoint-a"},
        idempotency_key="certification-request",
        subjects=[
            JobSubject(
                subject_type="certification",
                subject_id="checkpoint-a",
                exclusive_key="certification:checkpoint-a",
            )
        ],
    )
    repeated = job_store.enqueue(
        job_type=CertificationJobHandler.job_type,
        handler_version=CertificationJobHandler.version,
        payload={"value": "checkpoint-a"},
        idempotency_key="certification-request",
        subjects=[
            JobSubject(
                subject_type="certification",
                subject_id="checkpoint-a",
                exclusive_key="certification:checkpoint-a",
            )
        ],
    )
    claimed = job_store.claim_next()
    recorder.require(
        "queue-admission-is-durable-and-idempotent",
        admitted.created
        and not repeated.created
        and admitted.job is not None
        and repeated.job is not None
        and admitted.job["job_id"] == repeated.job["job_id"]
        and claimed is not None
        and claimed["state"] == "running",
        evidence={
            "created_once": admitted.created and not repeated.created,
        },
    )

    # Leaving the claimed row running simulates abrupt worker death. The next
    # leader must recover it before invoking the handler.
    run_flusher(job_store, idle_seconds=0, clock=clock)
    recovered = job_store.job(str(admitted.job["job_id"]))
    subject = job_store.subjects(str(admitted.job["job_id"]))[0]
    recorder.require(
        "worker-restart-recovers-running-job",
        recovered is not None
        and recovered["state"] == "succeeded"
        and subject["state"] == "succeeded"
        and int(subject["detail"]["attempts"]) == 2,
        evidence={
            "job_state": None if recovered is None else recovered["state"],
            "attempts": None if recovered is None else recovered["attempts"],
        },
    )
    recorder.require(
        "idle-worker-releases-stable-leadership-lock",
        not lock_is_held(job_store) and job_store.lock_path.is_file(),
        evidence={"lock_path": "jobs/flusher.lock"},
    )

    fixture = CertificationFixture(root / "evaluation", clock=clock)
    prepared = fixture.prepare(run_number=81)
    supervisor = prepared.supervisor
    supervisor.store.append_metrics(
        {"train/return/mean": 1.0},
        step=250_000,
        source="learner",
    )
    fixture.record_checkpoint(prepared, step=250_000, kind="checkpoint")
    clock.advance(5)
    supervisor.active_iteration()
    _write_raw_result(prepared, accepted=True)
    clock.advance(2)
    supervisor.active_iteration()
    fixture.record_checkpoint(prepared, step=260_000, kind="final")
    clock.advance(5)
    supervisor.active_iteration()
    training_terminal = _finalize_success(prepared)
    final_checkpoint = next(
        row for row in supervisor.store.checkpoint_publications() if int(row["step"]) == 260_000
    )

    manual_backend = ScriptedEvalBackend()
    manual_runtime = CertificationRuntime(
        clock=clock,
        writer_id="manual-eval-writer-81",
        evidence_path=root / "evaluation" / "evidence" / "manual-wandb-events.json",
    )
    manual_runtime.summary[ORCHESTRATION_EVENT_SEQUENCE] = training_terminal.wandb_high_water_mark

    def manual_supervisor() -> ManualEvaluationSupervisor:
        return ManualEvaluationSupervisor(
            authority=fixture.authority,
            repo_root=Path.cwd(),
            clock=clock,
            backend_factory=lambda _manifest: manual_backend,
            holder_id="manual-eval-job-certification",
            work_root=root / "evaluation" / "manual-work",
            runtime=manual_runtime,
        )

    lease_wait = manual_supervisor().advance_batch(
        job_id="job-" + "8" * 32,
        run_id=supervisor.manifest.run_id,
        checkpoint_ids=[str(final_checkpoint["checkpoint_id"])],
        cancel_requested=False,
    )
    recorder.require(
        "post-training-eval-is-fenced-by-existing-writer",
        lease_wait.state == "retry_wait"
        and lease_wait.subjects[0].state == "waiting_for_run_lease"
        and len(manual_backend.submissions) == 0,
        evidence={
            "job_state": lease_wait.state,
            "subject_state": lease_wait.subjects[0].state,
        },
    )

    supervisor.lease = None
    clock.advance(LEASE_TTL_SECONDS + 1)
    submitted = manual_supervisor().advance_batch(
        job_id="job-" + "8" * 32,
        run_id=supervisor.manifest.run_id,
        checkpoint_ids=[str(final_checkpoint["checkpoint_id"])],
        cancel_requested=False,
    )
    recorder.require(
        "manual-eval-dispatch-requires-terminal-and-exclusive-lease",
        submitted.state == "retry_wait"
        and submitted.subjects[0].state == "submitted"
        and len(manual_backend.submissions) == 1,
        evidence={
            "subject_state": submitted.subjects[0].state,
            "submissions": len(manual_backend.submissions),
        },
    )

    recovery = manual_supervisor()
    context = recovery._contexts(
        supervisor.manifest.run_id,
        [str(final_checkpoint["checkpoint_id"])],
    )[0]
    fixture.authority.evaluation.put_json(
        context.intent.result_key,
        _accepted_or_rejected_raw(
            {"intent": context.intent.to_dict(), "attempt": 1},
            accepted=True,
            evaluation_store=fixture.authority.evaluation,
        ),
        create_only=True,
    )
    clock.advance(2)
    completed = recovery.advance_batch(
        job_id="job-" + "8" * 32,
        run_id=supervisor.manifest.run_id,
        checkpoint_ids=[str(final_checkpoint["checkpoint_id"])],
        cancel_requested=False,
    )
    manual_receipt = fixture.authority.control.get_json_optional(
        (f"runs/{supervisor.manifest.run_id}/manual-evals/jobs/job-{'8' * 32}/terminal.json")
    )
    promotion = fixture.authority.control.get_json(
        f"runs/{supervisor.manifest.run_id}/promotion.json"
    )
    recorder.require(
        "manual-eval-recovers-projects-and-terminalizes",
        completed.state == "succeeded"
        and completed.subjects[0].state == "accepted"
        and manual_receipt is not None
        and int(manual_receipt["wandb_high_water_mark"]) > training_terminal.wandb_high_water_mark
        and len(manual_backend.submissions) == 1,
        evidence={
            "state": completed.state,
            "subject_state": completed.subjects[0].state,
            "message": completed.subjects[0].detail,
            "wandb_high_water": (
                None if manual_receipt is None else manual_receipt["wandb_high_water_mark"]
            ),
        },
    )
    recorder.require(
        "manual-batch-preserves-global-lowest-step-promotion",
        int(promotion["checkpoint_step"]) == 250_000,
        evidence={"checkpoint_step": promotion["checkpoint_step"]},
    )
    return {
        "invariants": recorder.invariants,
        "evidence": {
            "job_state": recovered["state"],
            "run_id": supervisor.manifest.run_id,
            "manual_wandb_events": len(manual_runtime.wandb_events),
        },
    }




def _scenario_checkpoint_monitoring(root: Path) -> dict[str, Any]:
    """Script only the CPU boundary; admission, R2 and retry state are real."""
    from gradlab.eval_backend import EvalHandle, EvalPoll
    from gradlab.monitor_config import MonitoringConfig
    from dataclasses import asdict

    recorder = ScenarioRecorder("checkpoint-monitoring", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=91)
    supervisor = prepared.supervisor
    supervisor.evaluation_required = False
    supervisor.automatic_evaluation.closed = True
    supervisor.train_config["checkpoint_monitoring"] = {
        **asdict(MonitoringConfig()), "enabled": True, "episodes": 2,
        "task_cpus": 3, "memory_bytes": 6 * 1024**3 + 64 * 1024**2, "spool_bytes": 4 * 512 * 1024**2,
    }

    class ScriptedCPU:
        def __init__(self):
            self.calls = []
            self.canceled = set()
            self.failed = False

        def submit(self, intent):
            self.calls.append(intent)
            return EvalHandle("cpu", str(len(self.calls)))

        def poll(self, handle):
            if self.failed:
                return EvalPoll("failed", error="scripted CPU failure")
            return EvalPoll("running")

        def cancel(self, handle):
            self.canceled.add(handle.call_id)

    backend = ScriptedCPU()
    supervisor.monitor_backend = backend
    for step, kind in ((100, "periodic"), (200, "periodic"), (300, "final")):
        fixture.record_checkpoint(prepared, step=step, kind=kind)
    supervisor.active_iteration()
    recorder.require("monitoring-independent-of-acceptance", len(backend.calls) == 1
                     and not supervisor.store.evals() and not supervisor.stop_reason,
                     evidence={"submissions": len(backend.calls)})
    supervisor.drain_iteration()
    recorder.require("finalization-expands-without-dropping-checkpoints", len(backend.calls) == 3,
                     evidence={"steps": [i["checkpoint"]["step"] for i in backend.calls]})
    backend.failed = True
    supervisor.monitoring.advance()
    recorder.require("monitoring-retries-only-once", len(backend.calls) == 4
                     and backend.calls[-1]["execution_attempt"] == 2,
                     evidence={"submissions": len(backend.calls)})
    try:
        supervisor.monitoring.advance(final=True)
    except RuntimeError as exc:
        recorder.require("incomplete-monitoring-fails-finalization", "incomplete" in str(exc),
                         evidence={"error": str(exc)})
    else:
        raise AssertionError("exhausted monitoring retry was treated as complete")
    fixture.clock.maintenance.append(supervisor._lease_heartbeat)
    fixture.clock.advance(3601)
    fixture.clock.maintenance.remove(supervisor._lease_heartbeat)
    try:
        supervisor.monitoring.advance(final=True)
    except RuntimeError:
        pass
    receipt = supervisor.monitoring.receipt
    recorder.require("deadline-quiesces-all-workers", receipt["workers_quiescent"]
                     and not receipt["complete"]
                     and all(i["status"] == "failed" for i in receipt["inventory"]),
                     evidence={"inventory": receipt["inventory"]})
    return {"invariants": recorder.invariants, "evidence": {"submissions": len(backend.calls)}}


def _scenario_delivery_scheduling(root: Path) -> dict[str, Any]:
    """384 real checkpoint publications, slow storage and continuous 7 Hz ingress."""
    from dataclasses import asdict
    from gradlab.eval_backend import EvalPoll
    from gradlab.monitor_config import MonitoringConfig

    recorder = ScenarioRecorder("delivery-scheduling", [])
    fixture = CertificationFixture(root)
    prepared = fixture.prepare(run_number=92)
    owner = prepared.supervisor
    owner.evaluation_required = False
    owner.automatic_evaluation.closed = True
    # Persist evidence once at the end; avoid quadratic fixture transcript I/O.
    prepared.runtime.evidence_path = prepared.observer.evidence_path = None
    for index in range(384):
        fixture.record_checkpoint(prepared, step=(index + 1) * 8192, kind="periodic")
    owner._publish_checkpoints()
    owner.train_config["checkpoint_monitoring"] = asdict(MonitoringConfig(enabled=True))

    class CPU:
        def submit(self, intent):
            return EvalHandle("cpu", intent["evaluation_id"])

        def poll(self, handle):
            return EvalPoll("running")

        def cancel(self, handle):
            pass

    owner.monitor_backend = CPU()
    reads = produced = peak = 0
    oldest = 0.0
    origin = fixture.clock.monotonic()
    get = owner.authority.control.get_json_optional
    acknowledge = owner.store.mark_metric_frame_published

    def ingress(seconds):
        nonlocal produced, peak, oldest
        fixture.clock.advance(seconds)
        target = int((fixture.clock.monotonic() - origin) * 7)
        while produced < target:
            produced += 1
            owner.store.append_metrics({"train/return/mean": float(produced)},
                                       step=produced, source="learner")
        peak = max(peak, owner.store.metric_outbox_stats()["frames"])
        oldest = max(oldest, owner._oldest_unpublished_age())

    def slow_read(key):
        nonlocal reads
        if "/monitoring/" in key:
            reads += 1
            ingress(0.125)
        return get(key)

    def delivered(*args, **kwargs):
        acknowledge(*args, **kwargs)
        ingress(0.02)

    with (
        patch.object(owner.authority.control, "get_json_optional", side_effect=slow_read),
        patch.object(owner.store, "mark_metric_frame_published", side_effect=delivered),
    ):
        owner.active_iteration()
        recovery_reads = reads
        for _ in range(36):
            ingress(5)
            owner.active_iteration()
        recorder.require("settled-queue-metadata-is-not-refetched", reads == recovery_reads == 768,
                         evidence={"reads": reads, "checkpoints": 384})
        recorder.require("slow-storage-does-not-starve-sole-writer",
                         peak <= 50 and oldest < 8 and fixture.clock.monotonic() - origin > 300,
                         evidence={"peak_pending": peak, "oldest_seconds": oldest})
    while owner.store.metric_outbox_stats()["frames"]:
        owner._service_delivery(force=True)
    owner._seal_metrics(fixture.clock.monotonic(), force=True)
    events = prepared.runtime.wandb_events
    sequences = [e["event_seq"] for e in events]
    recorder.require("continuous-ingress-drains-without-loss-or-reordering",
                     len([e for e in events if e["source"] == "learner"]) == produced
                     and sequences == sorted(set(sequences))
                     and len({e["writer_id"] for e in events}) == 1
                     and owner.store.metric_segment_high_water() == owner._wandb_high_water(),
                     evidence={"produced": produced, "published": len(events)})
    _write_evidence(root, prepared)
    return {"invariants": recorder.invariants,
            "evidence": {"seconds": fixture.clock.monotonic() - origin,
                         "phase_timings": owner.phase_timings}}


def _scenario_delivery_drain_progress(root: Path) -> dict[str, Any]:
    """Exercise the real drain with progressing, stalled and recording-bound work."""
    recorder = ScenarioRecorder("delivery-drain-progress", [])
    for mode in ("progress", "stalled", "monitoring", "verified", "deadline"):
        fixture = CertificationFixture(root / mode)
        prepared = fixture.prepare(run_number=93)
        owner = prepared.supervisor
        owner.evaluation_required = False
        # A bounded CPU boundary remains running for 350 simulated seconds.
        started = fixture.clock.monotonic()
        if mode in {"monitoring", "verified"}:
            class Monitoring:
                receipt = {"inventory": [{"status": "running" if mode == "monitoring" else "verified"}]}

                def advance(self, **kwargs):
                    if mode == "verified":
                        return False
                    complete = fixture.clock.monotonic() - started >= 350
                    self.receipt = {"inventory": [{"status": "complete" if complete else "running"}]}
                    return complete

            owner.train_config["checkpoint_monitoring"] = {"enabled": True}
            owner.monitoring = Monitoring()
        for step in range(4):
            owner.store.append_metrics({"train/return/mean": float(step)},
                                       step=step, source="learner")
        publish = prepared.runtime.publish_frames

        def slow_publish(store, projector, **kwargs):
            elapsed = fixture.clock.monotonic() - started
            if mode in {"progress", "deadline"}:
                if not store.metric_outbox_stats()["frames"]:
                    return 0
                fixture.clock.advance(100)
                kwargs["limit"] = 1
                # A single blocking call may exceed the one-second batch budget.
                kwargs["should_continue"] = None
                return publish(store, projector, **kwargs)
            if mode in {"stalled", "verified"} or elapsed < 350:
                fixture.clock.advance(10)
                return 0
            return publish(store, projector, **kwargs)

        if mode == "deadline":
            # The declared cap is authoritative even with continuous ACKs.
            owner.manifest.compute["selected"]["max_duration_seconds"] = 250
        error = None
        with (
            patch.object(prepared.runtime, "publish_frames", side_effect=slow_publish),
            prepared.runtime.maintain_lease(
                lambda: owner._renew_lease(fixture.clock.monotonic(), background=True)
            ),
        ):
            try:
                owner._drain()
            except TimeoutError as exc:
                error = str(exc)
        elapsed = fixture.clock.monotonic() - started
        if mode in {"progress", "monitoring"}:
            recorder.require(f"{mode}-can-outlast-five-minutes", error is None and elapsed >= 350
                             and owner.store.metric_outbox_stats()["frames"] == 0,
                             evidence={"seconds": elapsed, "error": error})
        else:
            expected = "whole-task" if mode == "deadline" else "no checkpoint or local W&B progress"
            recorder.require(f"{mode}-remains-bounded", error is not None and expected in error,
                             evidence={"seconds": elapsed, "error": error})
        _write_evidence(root / mode, prepared)
    return {"invariants": recorder.invariants, "evidence": {}}


SCENARIOS: dict[str, Callable[[Path], dict[str, Any]]] = {
    "full-lifecycle": _scenario_full_lifecycle,
    "mlflow-full-lifecycle": _scenario_mlflow_full_lifecycle,
    "local-only-full-lifecycle": _scenario_local_only_full_lifecycle,
    "parallel-run-isolation": _scenario_parallel_run_isolation,
    "mlflow-parallel-run-isolation": _scenario_mlflow_parallel_run_isolation,
    "shared-allocation-cancellation": _scenario_shared_allocation_cancellation,
    "same-run-lease-fencing": _scenario_same_run_lease_fencing,
    "wandb-retry-deduplication": _scenario_wandb_retry_deduplication,
    "wandb-visibility-gating": _scenario_wandb_visibility_gating,
    "mlflow-retry-deduplication": _scenario_mlflow_retry_deduplication,
    "mlflow-visibility-gating": _scenario_mlflow_visibility_gating,
    "checkpoint-upload-retry": _scenario_checkpoint_upload_retry,
    "blocking-publication-lease-renewal": _scenario_blocking_publication_lease_renewal,
    "state-archive-lease-fencing": _scenario_state_archive_lease_fencing,
    "eval-result-reconciliation": _scenario_eval_result_reconciliation,
    "modal-ambiguous-submit": _scenario_modal_ambiguous_submit,
    "cancellation-terminalization": _scenario_cancellation_terminalization,
    "scratch-preservation-stop": _scenario_scratch_preservation_stop,
    "drain-only-recovery": _scenario_drain_only_recovery,
    "terminal-receipt-gating": _scenario_terminal_receipt_gating,
    "verifier-tamper-detection": _scenario_verifier_tamper_detection,
    "early-stop-outcomes": _scenario_early_stop_outcomes,
    "failed-result-live-process": _scenario_failed_result_live_process,
    "completed-result-exits-during-iteration": (_scenario_completed_result_exits_during_iteration),
    "completed-result-hung-process": _scenario_completed_result_hung_process,
    "local-background-jobs": _scenario_local_background_jobs,
    "checkpoint-monitoring": _scenario_checkpoint_monitoring,
    "delivery-scheduling": _scenario_delivery_scheduling,
    "delivery-drain-progress": _scenario_delivery_drain_progress,
}


def _write_evidence(root: Path, prepared: PreparedSupervisor) -> None:
    (root / "evidence").mkdir(parents=True, exist_ok=True)
    (root / "evidence" / "transcript.json").write_bytes(
        _canonical_bytes({"events": prepared.observer.events})
    )
    (root / "evidence" / "wandb-events.json").write_bytes(
        _canonical_bytes({"events": prepared.runtime.wandb_events})
    )


@contextmanager
def _network_disabled() -> Iterator[None]:
    def denied(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Tier 1 certification attempted network access")

    with (
        patch.object(socket.socket, "connect", denied),
        patch.object(socket, "create_connection", denied),
    ):
        yield


def run_simulated_certification(
    *,
    scenarios: Sequence[str] | None = None,
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    selected = tuple(scenarios or DEFAULT_SCENARIOS)
    unknown = sorted(set(selected) - set(SCENARIOS))
    if unknown:
        raise ValueError(f"unknown Tier 1 scenario(s): {', '.join(unknown)}")
    owned_temporary: tempfile.TemporaryDirectory[str] | None = None
    if artifact_root is None:
        owned_temporary = tempfile.TemporaryDirectory(prefix="gradlab-tier1-")
        root = Path(owned_temporary.name)
    else:
        root = artifact_root.resolve()
        root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    try:
        with _network_disabled():
            for name in selected:
                scenario_root = root / name
                scenario_root.mkdir(parents=True, exist_ok=True)
                scenario_output = io.StringIO()
                try:
                    with redirect_stdout(scenario_output):
                        result = SCENARIOS[name](scenario_root)
                except BaseException as exc:
                    (scenario_root / "failure.txt").write_text(
                        traceback.format_exc(),
                        encoding="utf-8",
                    )
                    result = {
                        "invariants": [],
                        "evidence": {},
                        "failure": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                        },
                    }
                (scenario_root / "scenario.log").write_text(
                    scenario_output.getvalue(),
                    encoding="utf-8",
                )
                results.append(
                    {
                        "name": name,
                        "status": "failed" if result.get("failure") else "passed",
                        **result,
                    }
                )
        report: dict[str, Any] = {
            "schema_version": CERTIFICATION_SCHEMA_VERSION,
            "tier": "simulated",
            "network_access": "denied",
            "credential_requirement": "none",
            "status": ("passed" if all(row["status"] == "passed" for row in results) else "failed"),
            "scenarios": results,
        }
        report["report_sha256"] = canonical_json_sha256(report)
        (root / "report.json").write_bytes(_canonical_bytes(report))
        (root / "replay.json").write_bytes(
            _canonical_bytes(
                {
                    "schema_version": CERTIFICATION_SCHEMA_VERSION,
                    "tier": "simulated",
                    "scenarios": list(selected),
                    "expected_report_sha256": report["report_sha256"],
                }
            )
        )
        return report
    finally:
        if owned_temporary is not None:
            owned_temporary.cleanup()


def replay_simulated_certification(
    replay_path: Path,
    *,
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    document = json.loads(replay_path.read_text(encoding="utf-8"))
    if int(document.get("schema_version") or 0) != CERTIFICATION_SCHEMA_VERSION:
        raise ValueError("unsupported certification replay schema")
    if str(document.get("tier") or "") != "simulated":
        raise ValueError("replay is not a simulated Tier 1 certification")
    scenarios = document.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("replay must contain at least one scenario")
    return run_simulated_certification(
        scenarios=[str(name) for name in scenarios],
        artifact_root=artifact_root,
    )


def preserve_failure_bundle(
    source: Path,
    destination: Path,
) -> Path:
    if destination.exists():
        raise FileExistsError(f"failure bundle destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    return destination
