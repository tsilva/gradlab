from __future__ import annotations

import math
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal, Self

from gradlab.clock import utc_now as utc_now
from gradlab.json_utils import canonical_json_sha256 as document_sha256


SCHEMA_VERSION = 2
RUN_MANIFEST_SCHEMA_VERSION = 6
COORDINATOR_BINDING_SCHEMA_VERSION = 1
CANCEL_REQUEST_SCHEMA_VERSION = 1
DSTACK_STOP_DURATION_SECONDS = 10 * 60
DEFAULT_LIVENESS_POLICY: dict[str, float] = {
    "startup_timeout_seconds": 600.0,
    "result_exit_grace_seconds": 5.0,
    "terminate_grace_seconds": 10.0,
    "kill_grace_seconds": 5.0,
    "failure_drain_timeout_seconds": 300.0,
    "poll_interval_seconds": 0.25,
}
RUN_ID_PATTERN = re.compile(r"^gradlab-[0-9a-f]{32}$")
ATTEMPT_ID_PATTERN = re.compile(r"^attempt-[0-9a-f]{16}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
EVAL_RESULT_TERMINAL_STATUSES = frozenset({"accepted", "rejected", "failed", "expired", "canceled"})
EVAL_INVENTORY_SETTLED_STATUSES = frozenset({*EVAL_RESULT_TERMINAL_STATUSES, "deferred"})


def new_run_id() -> str:
    return f"gradlab-{secrets.token_hex(16)}"


def new_attempt_id() -> str:
    return f"attempt-{secrets.token_hex(8)}"


def _require_text(value: object, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{label} must not be empty")
    return text


def _require_sha256(value: object, label: str) -> str:
    digest = _require_text(value, label).lower()
    if SHA256_PATTERN.fullmatch(digest) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return digest


def _require_run_id(value: object) -> str:
    run_id = _require_text(value, "run_id")
    if RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ValueError("run_id must match gradlab-<32 lowercase hex>")
    return run_id


def _require_attempt_id(value: object) -> str:
    attempt_id = _require_text(value, "attempt_id")
    if ATTEMPT_ID_PATTERN.fullmatch(attempt_id) is None:
        raise ValueError("attempt_id must match attempt-<16 lowercase hex>")
    return attempt_id


def _require_current_schema(value: object, *, expected: int, label: str) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{label} schema_version must be {expected}")
    try:
        version = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} schema_version must be {expected}") from exc
    if version != expected:
        raise ValueError(f"unsupported {label} schema: {version}")


class _CurrentContract:
    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Parse a persisted contract without filling omitted current fields."""

        if not isinstance(document, Mapping):
            raise ValueError(f"{cls.__name__} document must be an object")
        if "schema_version" not in document:
            raise ValueError(f"{cls.__name__} document requires schema_version")
        try:
            value = cls(**dict(document))
        except TypeError as exc:
            raise ValueError(f"invalid {cls.__name__} document: {exc}") from exc
        value.validate()
        return value


def checkpoint_id(*, step: int, sha256: str) -> str:
    if int(step) < 0:
        raise ValueError("checkpoint step must be non-negative")
    digest = _require_sha256(sha256, "checkpoint sha256")
    return f"checkpoint-{int(step)}-{digest[:16]}"


def default_liveness_policy() -> dict[str, float]:
    return dict(DEFAULT_LIVENESS_POLICY)


def validate_liveness_policy(
    value: object,
    *,
    max_duration_seconds: int | None,
) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError("liveness must be a mapping")
    expected = set(DEFAULT_LIVENESS_POLICY)
    observed = {str(key) for key in value}
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(f"liveness keys mismatch: missing={missing}, extra={extra}")
    normalized: dict[str, float] = {}
    for key in sorted(expected):
        raw = value[key]
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise ValueError(f"liveness.{key} must be a number")
        number = float(raw)
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"liveness.{key} must be finite and positive")
        normalized[key] = number
    if max_duration_seconds is not None and normalized["startup_timeout_seconds"] >= max_duration_seconds:
        raise ValueError("liveness startup timeout must be below the selected max duration")
    teardown_and_drain = (
        normalized["result_exit_grace_seconds"]
        + normalized["terminate_grace_seconds"]
        + normalized["kill_grace_seconds"]
        + normalized["failure_drain_timeout_seconds"]
    )
    if teardown_and_drain >= DSTACK_STOP_DURATION_SECONDS:
        raise ValueError("liveness teardown and failure drain must fit inside dstack stop_duration")
    return normalized


@dataclass(frozen=True)
class CoordinatorBinding(_CurrentContract):
    run_id: str
    attempt_id: str
    coordinator_id: str
    project: str
    target: str | None
    manifest_sha256: str
    basis: str
    bound_at: str
    schema_version: int = COORDINATOR_BINDING_SCHEMA_VERSION

    def validate(self) -> None:
        _require_current_schema(
            self.schema_version,
            expected=COORDINATOR_BINDING_SCHEMA_VERSION,
            label="coordinator binding",
        )
        _require_run_id(self.run_id)
        _require_attempt_id(self.attempt_id)
        for label, value in (
            ("coordinator_id", self.coordinator_id),
            ("project", self.project),
            ("basis", self.basis),
            ("bound_at", self.bound_at),
        ):
            text = _require_text(value, label)
            if any(character in text for character in "\r\n\0"):
                raise ValueError(f"{label} must be single-line text")
        if self.target is not None:
            target = _require_text(self.target, "target")
            if any(character in target for character in "\r\n\0"):
                raise ValueError("target must be single-line text")
        _require_sha256(self.manifest_sha256, "manifest_sha256")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class RunManifest(_CurrentContract):
    run_id: str
    attempt_id: str
    created_at: str
    source_sha: str
    image_digest: str
    goal_slug: str
    goal_sha256: str
    recipe_slug: str
    recipe_sha256: str
    recipe_overrides: Sequence[str]
    environment_sha256: str
    seed: int
    run_description: str
    compute: Mapping[str, Any]
    wandb: Mapping[str, Any]
    modal: Mapping[str, Any]
    storage: Mapping[str, Any]
    goal_variant: Mapping[str, Any] | None = None
    liveness: Mapping[str, Any] | None = None
    tracking: Mapping[str, Any] | None = None
    schema_version: int = RUN_MANIFEST_SCHEMA_VERSION

    def validate(self) -> None:
        _require_current_schema(
            self.schema_version,
            expected=RUN_MANIFEST_SCHEMA_VERSION,
            label="run manifest",
        )
        _require_run_id(self.run_id)
        _require_attempt_id(self.attempt_id)
        _require_text(self.created_at, "created_at")
        source_sha = _require_text(self.source_sha, "source_sha")
        if re.fullmatch(r"[0-9a-f]{40}", source_sha) is None:
            raise ValueError("source_sha must be a full lowercase Git SHA")
        local_process = (
            isinstance(self.compute, Mapping)
            and self.compute.get("execution_backend") == "local-process"
        )
        image = _require_text(self.image_digest, "image_digest")
        if local_process:
            runtime = self.compute.get("runtime")
            if not isinstance(runtime, Mapping) or not runtime.get("packages"):
                raise ValueError("local-process compute requires recorded runtime packages")
            if image != f"local:sha256:{document_sha256(runtime)}":
                raise ValueError("local-process runtime digest mismatch")
        elif re.fullmatch(r"docker:[^\s]+@sha256:[0-9a-f]{64}", image) is None:
            raise ValueError("image_digest must be a docker: immutable image reference")
        source_overlay = self.compute.get("source_overlay") if local_process else None
        if source_overlay is not None:
            from gradlab.source_overlay import validate_source_overlay

            if not isinstance(source_overlay, dict):
                raise ValueError("source overlay must be an object")
            validate_source_overlay(source_overlay, base_commit=source_sha)
        _require_text(self.goal_slug, "goal_slug")
        _require_sha256(self.goal_sha256, "goal_sha256")
        _require_text(self.recipe_slug, "recipe_slug")
        _require_sha256(self.recipe_sha256, "recipe_sha256")
        if isinstance(self.recipe_overrides, str | bytes) or not isinstance(
            self.recipe_overrides, Sequence
        ):
            raise ValueError("recipe_overrides must be a sequence")
        if any(not str(value).strip() for value in self.recipe_overrides):
            raise ValueError("recipe_overrides must contain non-empty strings")
        _require_sha256(self.environment_sha256, "environment_sha256")
        if isinstance(self.seed, bool) or int(self.seed) < 0:
            raise ValueError("seed must be a non-negative integer")
        _require_text(self.run_description, "run_description")
        if self.goal_variant is None:
            raise ValueError("run manifest requires goal_variant")
        if self.goal_variant is not None:
            from gradlab.goal_variants import validate_goal_variant_descriptor

            descriptor = validate_goal_variant_descriptor(self.goal_variant)
            if descriptor["goal_slug"] != self.goal_slug:
                raise ValueError("goal_variant.goal_slug must equal goal_slug")
            if descriptor["effective_goal_contract_sha256"] != self.goal_sha256:
                raise ValueError("goal_variant effective contract hash must equal goal_sha256")
        for label, value in (
            ("compute", self.compute),
            ("wandb", self.wandb),
            ("modal", self.modal),
            ("storage", self.storage),
        ):
            if not isinstance(value, Mapping):
                raise ValueError(f"{label} must be a mapping")
        if not local_process and self.compute.get("source_overlay") is not None:
            raise ValueError("source overlays require a local-process run")
        from gradlab.tracking_config import validate_tracking

        selected_tracking = validate_tracking(
            (
                {key: self.tracking[key] for key in ("backend", "delivery") if key in self.tracking}
                if self.tracking is not None
                else {"backend": "wandb", "delivery": "online"}
            ),
            label="run manifest tracking",
        )
        if set(selected_tracking) != {"backend", "delivery"}:
            raise ValueError("run manifest must freeze tracking backend and delivery")
        if self.tracking is not None:
            auth_mode = self.tracking.get("auth_mode")
            if auth_mode is not None and (
                selected_tracking != {"backend": "mlflow", "delivery": "online"}
                or auth_mode not in ("basic", "network")
            ):
                raise ValueError("run manifest tracking auth_mode is invalid")
            private_tls_ca = self.tracking.get("private_tls_ca", False)
            if not isinstance(private_tls_ca, bool) or (
                private_tls_ca
                and selected_tracking != {"backend": "mlflow", "delivery": "online"}
            ):
                raise ValueError("run manifest tracking private_tls_ca is invalid")
            sources = self.tracking.get("sources")
            if not isinstance(sources, Mapping) or set(sources) != {"backend", "delivery"}:
                raise ValueError("run manifest tracking sources are incomplete")
            profile = self.tracking.get("operator_profile")
            if profile is not None and (
                not isinstance(profile, str)
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", profile) is None
            ):
                raise ValueError("run manifest tracking operator_profile is invalid")
        request = self.compute.get("request")
        selected = self.compute.get("selected")
        if not isinstance(request, Mapping) or not isinstance(selected, Mapping):
            raise ValueError("compute must contain request and selected mappings")
        for label, value in (("request", request), ("selected", selected)):
            if str(value.get("kind") or "") not in {
                "auto",
                "local",
                "spot",
                "on-demand",
            }:
                raise ValueError(f"compute.{label}.kind is invalid")
            if local_process:
                steps = value.get("max_steps")
                if (
                    value.get("kind") != "local"
                    or isinstance(steps, bool)
                    or not isinstance(steps, int)
                    or steps <= 0
                ):
                    raise ValueError(
                        f"local-process compute.{label} requires local kind and positive max_steps"
                    )
                continue
            duration = value.get("max_duration_seconds")
            if (
                "max_duration_seconds" in value
                and duration is None
                and (value["kind"] == "local" or (label == "request" and value["kind"] == "auto"))
            ):
                continue
            if isinstance(duration, bool) or not isinstance(duration, int) or duration <= 0:
                raise ValueError(f"compute.{label}.max_duration_seconds must be positive")
        resume_checkpoint = self.compute.get("resume_checkpoint")
        if resume_checkpoint is not None:
            CheckpointManifest.from_dict(resume_checkpoint)
        if local_process:
            if self.liveness is not None or self.modal.get("enabled") is not False:
                raise ValueError(
                    "local-process runs cannot declare remote liveness or Modal evaluation"
                )
        else:
            if selected["max_duration_seconds"] is None and self.compute.get("agent_vault") is not None:
                raise ValueError("A fixed worker session requires a finite task duration")
            validate_liveness_policy(
                self.liveness,
                max_duration_seconds=selected["max_duration_seconds"],
            )
            _require_text(self.compute.get("dstack_task"), "compute.dstack_task")
            _require_text(
                self.compute.get("runtime_workflow_run_id"),
                "compute.runtime_workflow_run_id",
            )
            _require_sha256(
                self.compute.get("runtime_input_sha256"),
                "compute.runtime_input_sha256",
            )
            runtime_build_source_sha = _require_text(
                self.compute.get("runtime_build_source_sha"),
                "compute.runtime_build_source_sha",
            )
            if re.fullmatch(r"[0-9a-f]{40,64}", runtime_build_source_sha) is None:
                raise ValueError(
                    "compute.runtime_build_source_sha must be a full lowercase Git SHA"
                )
        if selected_tracking == {"backend": "wandb", "delivery": "online"}:
            if str(self.wandb.get("run_id") or "") != self.run_id:
                raise ValueError("wandb.run_id must equal run_id")
            _require_text(self.wandb.get("entity"), "wandb.entity")
            _require_text(self.wandb.get("project"), "wandb.project")
            _require_text(self.wandb.get("url"), "wandb.url")
            for field in ("display_name", "group"):
                if field in self.wandb:
                    _require_text(self.wandb.get(field), f"wandb.{field}")
        elif self.wandb:
            raise ValueError("non-W&B online Runs must not declare a W&B service binding")
        modal_enabled = self.modal.get("enabled")
        if not isinstance(modal_enabled, bool):
            raise ValueError("modal.enabled must be a boolean")
        evaluation_backend = run_checkpoint_eval_backend(self)
        if evaluation_backend == "modal" and not modal_enabled:
            raise ValueError("Modal checkpoint evaluation requires modal.enabled")
        if evaluation_backend != "modal" and modal_enabled:
            raise ValueError("modal.enabled requires the Modal checkpoint evaluation backend")
        if local_process and evaluation_backend != "none":
            raise ValueError("local-process runs cannot enable checkpoint evaluation")
        if modal_enabled:
            _require_text(self.modal.get("environment_name"), "modal.environment_name")
            _require_text(self.modal.get("app_name"), "modal.app_name")
            _require_text(self.modal.get("function_name"), "modal.function_name")
            if str(self.modal.get("deployment_source_sha") or "") != source_sha:
                raise ValueError("modal.deployment_source_sha must equal source_sha")
        rom_asset = self.modal.get("rom_asset_manifest")
        if rom_asset is not None and not isinstance(rom_asset, Mapping):
            raise ValueError("modal.rom_asset_manifest must be a mapping or null")
        vizdoom_iwad = self.modal.get("vizdoom_iwad_binding")
        if vizdoom_iwad is not None:
            if not isinstance(vizdoom_iwad, Mapping):
                raise ValueError("modal.vizdoom_iwad_binding must be a mapping or null")
            from gradlab.vizdoom_assets import validate_vizdoom_iwad_binding

            validate_vizdoom_iwad_binding(vizdoom_iwad)
            if rom_asset is not None:
                raise ValueError("run manifest cannot combine ROM and ViZDoom IWAD asset bindings")
        locations = [
            _require_text(self.storage.get(name), f"storage.{name}")
            for name in ("control", "evaluation", "models")
        ]
        if len(set(locations)) != len(locations):
            raise ValueError("control, evaluation, and model storage must be distinct")
        _require_text(
            self.storage.get("public_models_base_url"),
            "storage.public_models_base_url",
        )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


def run_checkpoint_eval_backend(manifest: RunManifest) -> str:
    """Resolve the frozen backend, including manifests created before this field existed."""

    value = manifest.compute.get("checkpoint_eval_backend")
    if value is None:
        return "modal" if manifest.modal.get("enabled") is True else "none"
    if not isinstance(value, str) or value not in {"modal", "training-container", "none"}:
        raise ValueError("compute.checkpoint_eval_backend is invalid")
    return value


@dataclass(frozen=True)
class CancelRequest(_CurrentContract):
    run_id: str
    attempt_id: str
    requested_at: str
    schema_version: int = CANCEL_REQUEST_SCHEMA_VERSION

    def validate(self) -> None:
        _require_current_schema(
            self.schema_version,
            expected=CANCEL_REQUEST_SCHEMA_VERSION,
            label="cancel request",
        )
        _require_run_id(self.run_id)
        _require_attempt_id(self.attempt_id)
        _require_text(self.requested_at, "requested_at")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class CheckpointManifest(_CurrentContract):
    run_id: str
    checkpoint_id: str
    step: int
    purpose: Literal["periodic", "final"]
    sha256: str
    size_bytes: int
    public_url: str
    model_document_url: str
    model_document_sha256: str
    recipe_document_url: str
    recipe_document_sha256: str
    goal_sha256: str
    recipe_sha256: str
    environment_sha256: str
    evaluation_contract_sha256: str
    recovery_sidecar_key: str
    created_at: str
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        _require_current_schema(
            self.schema_version,
            expected=SCHEMA_VERSION,
            label="checkpoint manifest",
        )
        _require_run_id(self.run_id)
        digest = _require_sha256(self.sha256, "sha256")
        if self.checkpoint_id != checkpoint_id(step=self.step, sha256=digest):
            raise ValueError("checkpoint_id does not match step and hash")
        if int(self.step) < 0:
            raise ValueError("step must be non-negative")
        if self.purpose not in {"periodic", "final"}:
            raise ValueError("purpose must be periodic or final")
        if int(self.size_bytes) <= 0:
            raise ValueError("size_bytes must be positive")
        _require_text(self.public_url, "public_url")
        _require_text(self.model_document_url, "model_document_url")
        _require_sha256(self.model_document_sha256, "model_document_sha256")
        _require_text(self.recipe_document_url, "recipe_document_url")
        _require_sha256(self.recipe_document_sha256, "recipe_document_sha256")
        _require_sha256(self.goal_sha256, "goal_sha256")
        _require_sha256(self.recipe_sha256, "recipe_sha256")
        _require_sha256(self.environment_sha256, "environment_sha256")
        _require_sha256(
            self.evaluation_contract_sha256,
            "evaluation_contract_sha256",
        )
        _require_text(self.recovery_sidecar_key, "recovery_sidecar_key")
        _require_text(self.created_at, "created_at")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class EvalIntent(_CurrentContract):
    run_id: str
    checkpoint_id: str
    idempotency_key: str
    checkpoint_sha256: str
    goal_sha256: str
    recipe_sha256: str
    environment_sha256: str
    evaluation_contract_sha256: str
    episode_manifest_sha256: str
    protocol: str
    execution_contract: Mapping[str, Any]
    result_key: str
    timeout_seconds: int
    created_at: str
    expires_at: str
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        _require_current_schema(
            self.schema_version,
            expected=SCHEMA_VERSION,
            label="evaluation intent",
        )
        _require_run_id(self.run_id)
        _require_text(self.checkpoint_id, "checkpoint_id")
        _require_sha256(self.idempotency_key, "idempotency_key")
        for label, value in (
            ("checkpoint_sha256", self.checkpoint_sha256),
            ("goal_sha256", self.goal_sha256),
            ("recipe_sha256", self.recipe_sha256),
            ("environment_sha256", self.environment_sha256),
            ("evaluation_contract_sha256", self.evaluation_contract_sha256),
            ("episode_manifest_sha256", self.episode_manifest_sha256),
        ):
            _require_sha256(value, label)
        _require_text(self.protocol, "protocol")
        if not isinstance(self.execution_contract, Mapping):
            raise ValueError("execution_contract must be a mapping")
        _require_text(self.result_key, "result_key")
        if int(self.timeout_seconds) <= 0:
            raise ValueError("timeout_seconds must be positive")
        _require_text(self.created_at, "created_at")
        _require_text(self.expires_at, "expires_at")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


def eval_idempotency_key(
    *,
    run_id: str,
    checkpoint_sha256: str,
    evaluation_contract_sha256: str,
    episode_manifest_sha256: str,
    protocol: str,
) -> str:
    return document_sha256(
        {
            "run_id": _require_run_id(run_id),
            "checkpoint_sha256": _require_sha256(
                checkpoint_sha256,
                "checkpoint_sha256",
            ),
            "evaluation_contract_sha256": _require_sha256(
                evaluation_contract_sha256,
                "evaluation_contract_sha256",
            ),
            "episode_manifest_sha256": _require_sha256(
                episode_manifest_sha256,
                "episode_manifest_sha256",
            ),
            "protocol": _require_text(protocol, "protocol"),
        }
    )


@dataclass(frozen=True)
class EvalResult(_CurrentContract):
    run_id: str
    checkpoint_id: str
    idempotency_key: str
    modal_call_id: str
    status: Literal["accepted", "rejected", "failed", "expired", "canceled"]
    episode_results: Sequence[Mapping[str, Any]]
    aggregates: Mapping[str, Any]
    timings: Mapping[str, Any]
    evidence_sha256: Sequence[str]
    completed_at: str
    error: str | None = None
    video: Mapping[str, Any] | None = None
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        _require_current_schema(
            self.schema_version,
            expected=SCHEMA_VERSION,
            label="evaluation result",
        )
        _require_run_id(self.run_id)
        _require_text(self.checkpoint_id, "checkpoint_id")
        _require_sha256(self.idempotency_key, "idempotency_key")
        _require_text(self.modal_call_id, "modal_call_id")
        if self.status not in {"accepted", "rejected", "failed", "expired", "canceled"}:
            raise ValueError(f"invalid terminal eval status: {self.status}")
        if self.status == "accepted" and not self.episode_results:
            raise ValueError("accepted evaluation must contain episode results")
        for index, digest in enumerate(self.evidence_sha256):
            _require_sha256(digest, f"evidence_sha256[{index}]")
        if self.video is not None and not isinstance(self.video, Mapping):
            raise ValueError("evaluation video must be an object or null")
        _require_text(self.completed_at, "completed_at")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        document = asdict(self)
        if self.video is None:
            document.pop("video")
        return document


@dataclass(frozen=True)
class PromotionReceipt(_CurrentContract):
    run_id: str
    checkpoint_id: str
    checkpoint_step: int
    eval_idempotency_key: str
    eval_result_sha256: str
    accepted_episode_count: int
    promoted_at: str
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        _require_current_schema(
            self.schema_version,
            expected=SCHEMA_VERSION,
            label="promotion receipt",
        )
        _require_run_id(self.run_id)
        _require_text(self.checkpoint_id, "checkpoint_id")
        if int(self.checkpoint_step) < 0:
            raise ValueError("checkpoint_step must be non-negative")
        _require_sha256(self.eval_idempotency_key, "eval_idempotency_key")
        _require_sha256(self.eval_result_sha256, "eval_result_sha256")
        if int(self.accepted_episode_count) <= 0:
            raise ValueError("promotion requires accepted episodes")
        _require_text(self.promoted_at, "promoted_at")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class EarlyStopReceipt(_CurrentContract):
    run_id: str
    attempt_id: str
    condition_id: str
    matched_condition_ids: Sequence[str]
    outcome: Literal["success", "failure", "neutral"]
    trigger: Literal["threshold", "no_improvement"]
    metric: str
    metric_step: int
    value: float
    best_value: float
    elapsed_steps: int
    patience_progress: float
    condition: Mapping[str, Any]
    early_stop_config_sha256: str
    decision_sha256: str
    recorded_at: str
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        _require_current_schema(
            self.schema_version,
            expected=SCHEMA_VERSION,
            label="early-stop receipt",
        )
        _require_run_id(self.run_id)
        _require_attempt_id(self.attempt_id)
        condition_id = _require_text(self.condition_id, "condition_id")
        matched = [str(item) for item in self.matched_condition_ids]
        if not matched or matched != sorted(set(matched)) or condition_id not in matched:
            raise ValueError(
                "matched_condition_ids must be sorted, unique, and contain condition_id"
            )
        if self.outcome not in {"success", "failure", "neutral"}:
            raise ValueError(f"invalid early-stop outcome: {self.outcome}")
        if self.trigger not in {"threshold", "no_improvement"}:
            raise ValueError(f"invalid early-stop trigger: {self.trigger}")
        metric = _require_text(self.metric, "metric")
        if not metric.startswith("train/"):
            raise ValueError("early-stop metric must use the train/* namespace")
        if int(self.metric_step) < 0 or int(self.elapsed_steps) < 0:
            raise ValueError("early-stop step fields must be non-negative")
        for label, value in (
            ("value", self.value),
            ("best_value", self.best_value),
            ("patience_progress", self.patience_progress),
        ):
            if not math.isfinite(float(value)):
                raise ValueError(f"{label} must be finite")
        if not math.isclose(float(self.patience_progress), 1.0):
            raise ValueError("patience_progress must be one for an early-stop receipt")
        if not isinstance(self.condition, Mapping):
            raise ValueError("condition must be an object")
        _require_sha256(self.early_stop_config_sha256, "early_stop_config_sha256")
        _require_sha256(self.decision_sha256, "decision_sha256")
        _require_text(self.recorded_at, "recorded_at")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class TerminalReceipt(_CurrentContract):
    run_id: str
    attempt_id: str
    state: Literal[
        "succeeded",
        "failed",
        "stopped",
        "canceled",
        "interrupted",
        "resumable_failure",
        "complete_local",
    ]
    acceptance_required: bool
    stop_reason: str
    final_step: int
    checkpoint_inventory: Sequence[Mapping[str, Any]]
    eval_inventory: Sequence[Mapping[str, Any]]
    wandb_high_water_mark: int
    drain: Mapping[str, Any]
    completed_at: str
    early_stop: Mapping[str, Any] | None = None
    training_success: Mapping[str, Any] | None = None
    state_archive: Mapping[str, Any] | None = None
    tracking: Mapping[str, Any] | None = None
    service_high_water_mark: int | None = None
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        if self.training_success is not None:
            from gradlab.training_success import validate_training_success_evidence

            validate_training_success_evidence(self.training_success)
        _require_current_schema(
            self.schema_version,
            expected=SCHEMA_VERSION,
            label="terminal receipt",
        )
        _require_run_id(self.run_id)
        _require_attempt_id(self.attempt_id)
        if self.state not in {
            "succeeded",
            "failed",
            "stopped",
            "canceled",
            "interrupted",
            "resumable_failure",
            "complete_local",
        }:
            raise ValueError(f"invalid terminal state: {self.state}")
        if not isinstance(self.acceptance_required, bool):
            raise ValueError("acceptance_required must be a boolean")
        _require_text(self.stop_reason, "stop_reason")
        if int(self.final_step) < 0:
            raise ValueError("final_step must be non-negative")
        if int(self.wandb_high_water_mark) < 0:
            raise ValueError("wandb_high_water_mark must be non-negative")
        if self.tracking is not None:
            from gradlab.tracking_config import validate_tracking

            validate_tracking(
                {key: self.tracking[key] for key in ("backend", "delivery")},
                label="terminal tracking",
            )
            if self.service_high_water_mark is None or self.service_high_water_mark < 0:
                raise ValueError("selected service high-water mark must be non-negative")
            if self.tracking["delivery"] == "local_only":
                if self.service_high_water_mark != 0 or self.wandb_high_water_mark != 0:
                    raise ValueError("local-only receipt cannot claim service delivery")
                if self.state == "succeeded":
                    raise ValueError("local-only completion must use complete_local state")
                if self.state == "complete_local" and (
                    self.drain.get("complete") is not True
                    or int(self.drain.get("metric_segment_high_water") or 0) < 1
                ):
                    raise ValueError("complete_local requires a complete retained journal")
            elif self.state in {"succeeded", "stopped"}:
                if int(self.service_high_water_mark) < 1:
                    raise ValueError("online completion requires service delivery")
                if int(self.drain.get("metric_segment_high_water") or 0) != int(self.service_high_water_mark):
                    raise ValueError("journal and service high-water marks do not match")
                if int(self.drain.get("service_remote_high_water_mark") or 0) < int(self.service_high_water_mark):
                    raise ValueError("selected service delivery is not remotely visible")
        if not isinstance(self.drain, Mapping):
            raise ValueError("terminal receipt drain must be an object")
        learner_log = self.drain.get("learner_log")
        if learner_log is not None:
            if not isinstance(learner_log, Mapping):
                raise ValueError("terminal receipt learner_log must be an object")
            if str(learner_log.get("path") or "") != "learner.log":
                raise ValueError("terminal receipt learner_log path must be learner.log")
            if int(learner_log.get("size_bytes") or 0) < 0:
                raise ValueError("terminal receipt learner_log size must be non-negative")
            raw_sha256 = _require_sha256(
                learner_log.get("sha256"),
                "terminal receipt learner_log sha256",
            )
            tail = learner_log.get("tail")
            if tail is not None and (not isinstance(tail, str) or len(tail) > 12_000):
                raise ValueError("terminal receipt learner_log tail is invalid")
            archive = learner_log.get("archive")
            if archive is not None:
                if not isinstance(archive, Mapping):
                    raise ValueError("terminal receipt learner_log archive must be an object")
                archive_state = str(archive.get("state") or "")
                if archive_state not in {"complete", "failed"}:
                    raise ValueError("terminal receipt learner_log archive state is invalid")
                if int(archive.get("attempts") or 0) < 1:
                    raise ValueError("terminal receipt learner_log archive attempts is invalid")
                if str(archive.get("content_encoding") or "") != "gzip":
                    raise ValueError("terminal receipt learner_log archive must use gzip")
                if archive_state == "complete":
                    expected_key = (
                        f"runs/{self.run_id}/attempts/{self.attempt_id}/evidence/"
                        f"learner-{raw_sha256}.log.gz"
                    )
                    if str(archive.get("object_key") or "") != expected_key:
                        raise ValueError("terminal receipt learner_log archive key is invalid")
                    if int(archive.get("size_bytes") or 0) <= 0:
                        raise ValueError("terminal receipt learner_log archive size is invalid")
                    _require_sha256(
                        archive.get("sha256"),
                        "terminal receipt learner_log archive sha256",
                    )
                    if archive.get("failure") is not None:
                        raise ValueError("complete learner_log archive cannot contain a failure")
                else:
                    if any(
                        archive.get(key) is not None
                        for key in ("object_key", "size_bytes", "sha256")
                    ):
                        raise ValueError("failed learner_log archive cannot claim an object")
                    if not isinstance(archive.get("failure"), Mapping):
                        raise ValueError("failed learner_log archive requires failure evidence")
        for row in self.eval_inventory:
            if not isinstance(row, Mapping):
                raise ValueError("eval inventory entries must be objects")
            status = str(row.get("status") or "")
            if status not in EVAL_INVENTORY_SETTLED_STATUSES:
                raise ValueError(f"eval inventory contains unsettled status: {status}")
            if (
                isinstance(self.drain, Mapping)
                and self.drain.get("record_checkpoint_episode") is True
                and status in {"accepted", "rejected"}
                and not isinstance(row.get("video"), Mapping)
            ):
                raise ValueError("completed checkpoint evaluation lacks its required video")
        if self.state == "canceled":
            drain = self.drain
            if not isinstance(drain, Mapping) or drain.get("complete") is not True:
                raise ValueError("canceled terminal requires a complete drain")
            checkpoints = [dict(row) for row in self.checkpoint_inventory]
            if int(self.final_step) > 0:
                finals = [row for row in checkpoints if str(row.get("purpose") or "") == "final"]
                if not finals:
                    raise ValueError(
                        "canceled terminal with training progress requires a final checkpoint"
                    )
                maximum_step = max(int(row.get("step") or 0) for row in checkpoints)
                if int(self.final_step) != maximum_step:
                    raise ValueError(
                        "canceled terminal final_step does not match checkpoint inventory"
                    )
            if int(self.wandb_high_water_mark) > 0:
                if int(drain.get("metric_segment_high_water") or 0) != int(
                    self.wandb_high_water_mark
                ):
                    raise ValueError("canceled terminal R2 and W&B high-water marks do not match")
                if int(drain.get("wandb_remote_high_water_mark") or 0) < int(
                    self.wandb_high_water_mark
                ):
                    raise ValueError("canceled terminal W&B delivery is not remotely visible")
        early_stop = (
            EarlyStopReceipt.from_dict(self.early_stop) if self.early_stop is not None else None
        )
        if self.state == "stopped":
            if early_stop is None or early_stop.outcome != "neutral":
                raise ValueError("stopped terminal requires a neutral early-stop receipt")
            if early_stop.run_id != self.run_id:
                raise ValueError("stopped terminal early-stop run_id mismatch")
            if early_stop.trigger != "no_improvement":
                raise ValueError("stopped terminal requires a no_improvement early-stop receipt")
            condition = dict(early_stop.condition)
            if (
                str(condition.get("outcome") or "") != "neutral"
                or str(condition.get("trigger") or "") != "no_improvement"
                or str(condition.get("action") or "") != "stop"
            ):
                raise ValueError("stopped terminal early-stop condition is not a neutral stop")
            expected_reason = f"early_stop_neutral:{early_stop.condition_id}"
            if self.stop_reason != expected_reason:
                raise ValueError("stopped terminal stop_reason does not match early-stop receipt")
            drain = self.drain
            if not isinstance(drain, Mapping) or drain.get("complete") is not True:
                raise ValueError("stopped terminal requires a complete drain")
            if self.tracking is None and int(self.wandb_high_water_mark) <= 0:
                raise ValueError("stopped terminal requires W&B metric delivery")
            if self.tracking is None and int(drain.get("metric_segment_high_water") or 0) != int(self.wandb_high_water_mark):
                raise ValueError("stopped terminal R2 and W&B high-water marks do not match")
            if self.tracking is None and int(drain.get("wandb_remote_high_water_mark") or 0) < int(
                self.wandb_high_water_mark
            ):
                raise ValueError("stopped terminal W&B delivery is not remotely visible")
            if self.acceptance_required:
                checkpoint_ids = [
                    str(row.get("checkpoint_id") or "")
                    for row in self.checkpoint_inventory
                    if isinstance(row, Mapping)
                ]
                eval_rows = [dict(row) for row in self.eval_inventory]
                eval_checkpoint_ids = [str(row.get("checkpoint_id") or "") for row in eval_rows]
                if (
                    not checkpoint_ids
                    or "" in checkpoint_ids
                    or len(checkpoint_ids) != len(set(checkpoint_ids))
                    or eval_checkpoint_ids != list(dict.fromkeys(eval_checkpoint_ids))
                    or set(eval_checkpoint_ids) != set(checkpoint_ids)
                    or any(str(row.get("status") or "") != "rejected" for row in eval_rows)
                ):
                    raise ValueError(
                        "evaluated stopped terminal requires one valid rejection per checkpoint"
                    )
        if self.state_archive is not None:
            if not isinstance(self.state_archive, Mapping):
                raise ValueError("state_archive terminal evidence must be an object")
            archive = self.state_archive
            if archive.get("semantic_id") != "state-archive-publication-v1":
                raise ValueError("state_archive terminal evidence semantic_id is unsupported")
            if int(archive.get("schema_version", 0)) != 1:
                raise ValueError("state_archive terminal evidence schema_version is unsupported")
            if str(archive.get("run_id") or "") != self.run_id:
                raise ValueError("state_archive terminal evidence run_id mismatch")
            _require_attempt_id(archive.get("attempt_id"))
            _require_sha256(
                archive.get("generation_sha256"),
                "state_archive generation_sha256",
            )
            _require_sha256(
                archive.get("inventory_sha256"),
                "state_archive inventory_sha256",
            )
            _require_text(
                archive.get("generation_key"),
                "state_archive generation_key",
            )
            if int(archive.get("step", -1)) < 0:
                raise ValueError("state_archive terminal evidence step must be non-negative")
            if int(archive.get("file_count", 0)) < 1:
                raise ValueError("state_archive terminal evidence must contain files")
            if int(archive.get("size_bytes", 0)) < 1:
                raise ValueError("state_archive terminal evidence must contain bytes")
            if self.state in {"succeeded", "stopped"}:
                if archive.get("status") != "closed":
                    raise ValueError("completed terminal state_archive must be closed")
                if int(archive["step"]) != int(self.final_step):
                    raise ValueError("completed terminal state_archive step must match final_step")
        _require_text(self.completed_at, "completed_at")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)
