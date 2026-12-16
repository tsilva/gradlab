from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from gradlab.cli_parser import ExactArgumentParser
from gradlab.clock import parse_utc_datetime
from gradlab.coordinator_connection import (
    CoordinatorConnectionError,
    CoordinatorConnectionReport,
    close_coordinator_connections,
    ensure_coordinator_connection,
)
from gradlab.dstack_backend import (
    TRAIN_SOURCE_DIRECTORY,
    TERMINAL_DSTACK_STATUSES,
    ComputeRequest,
    DstackBackend,
    DstackResources,
    TaskRequest,
    DstackTask,
)
from gradlab.env_registry import resolve_env_provider, supports_evaluation_video
from gradlab.file_utils import file_sha256
from gradlab.goal_variants import (
    GOAL_VARIANT_SCHEMA_VERSION,
    goal_variant_catalog_contract,
    validate_goal_variant_descriptor,
)
from gradlab.goal_catalog import GOAL_CATALOG_ROOT
from gradlab.json_utils import canonical_json_text, json_safe
from gradlab.metric_names import METRICS_SCHEMA_VERSION
from gradlab.mlflow_access import mlflow_auth_mode, mlflow_service_environment, validate_mlflow_access
from gradlab.model_sources import public_checkpoint_manifest
from gradlab.modal_eval_config import load_modal_eval_config
from gradlab.operator_credentials import (
    DstackCoordinatorProfile,
    DstackOperatorConfig,
    OperatorConfigurationError,
    OperatorEnvironmentReport,
    resolve_dstack_token,
)
from gradlab.operator_environment import load_repository_operator_environment
from gradlab.r2_store import ObjectReadInterrupted, R2Bucket, RunStorageConfig
from gradlab.policy_bundle import build_recipe_document, canonical_json_sha256
from gradlab.provider_config import provider_num_envs
from gradlab.recipe_documents import (
    compose_resolved_train_documents,
    prepare_checkpoint_eval_mode,
)
from gradlab.recipe_variants import recipe_variant_id
from gradlab.rom_assets import (
    ROM_ASSET_IDENTITY_ALGORITHM,
    ROM_ASSET_PREFIX,
    ROM_ASSET_SCHEMA_VERSION,
    discover_rom_path,
    provider_rom_identity,
    validate_rom_asset_manifest,
)
from gradlab.run_authority import Lease, RunAuthority
from gradlab.run_contracts import (
    RUN_ID_PATTERN,
    RunManifest,
    TerminalReceipt,
    default_liveness_policy,
    new_attempt_id,
    new_run_id,
    run_checkpoint_eval_backend,
    utc_now,
)
from gradlab.runtime_refs import (
    DEFAULT_IMAGE_ARTIFACT,
    DEFAULT_IMAGE_WORKFLOW,
    DEFAULT_RUNTIME_READINESS_TIMEOUT_SECONDS,
    clean_git_source_sha,
    current_git_branch,
    runtime_release_from_args,
)
from gradlab.seeds import validate_training_seed
from gradlab.tracking_config import DEFAULT_TRACKING, resolve_tracking
from gradlab.wandb_utils import (
    canonical_wandb_environment,
    wandb_entity_from_env,
)
from gradlab.wandb_publisher import WandbProjector, publish_terminal_summary
from gradlab.vizdoom_assets import (
    VIZDOOM_IWAD_OBJECT_PREFIX,
    bind_vizdoom_iwad_to_document,
    required_vizdoom_iwad_binding,
    validate_vizdoom_iwad_binding,
    verify_vizdoom_iwad_file,
)


DEFAULT_FOLLOW_TIMEOUT_SECONDS = 12 * 60 * 60
LAUNCH_FOLLOW_DRAIN_GRACE_SECONDS = 12 * 60 * 60
DEFAULT_LAUNCH_SEED = 12
DEFAULT_ROM_MOUNT = "/var/lib/gradlab/rom-cache:/rom-cache"
QUIESCENCE_SECONDS = 30.0
STORAGE_SECRET_ENV = (
    "GRADLAB_CONTROL_R2_URI",
    "GRADLAB_CONTROL_R2_ENDPOINT_URL",
    "GRADLAB_CONTROL_R2_REGION",
    "GRADLAB_CONTROL_R2_ACCESS_KEY_ID",
    "GRADLAB_CONTROL_R2_SECRET_ACCESS_KEY",
    "GRADLAB_EVAL_R2_URI",
    "GRADLAB_EVAL_R2_ENDPOINT_URL",
    "GRADLAB_EVAL_R2_REGION",
    "GRADLAB_EVAL_R2_ACCESS_KEY_ID",
    "GRADLAB_EVAL_R2_SECRET_ACCESS_KEY",
    "GRADLAB_MODELS_R2_URI",
    "GRADLAB_MODELS_R2_ENDPOINT_URL",
    "GRADLAB_MODELS_R2_REGION",
    "GRADLAB_MODELS_R2_ACCESS_KEY_ID",
    "GRADLAB_MODELS_R2_SECRET_ACCESS_KEY",
    "GRADLAB_MODELS_R2_PUBLIC_BASE_URL",
)
WANDB_SERVICE_ENV = ("WANDB_API_KEY", "WANDB_ENTITY")
MLFLOW_PRIVATE_CA_ENV = "GRADLAB_MLFLOW_TLS_CA_B64"


def _preflight_mlflow_compute_route(selected_compute: ComputeRequest) -> str:
    """Require an operator-declared private fleet route before an MLflow task starts."""
    profile = str(os.environ.get("MLFLOW_OPERATOR_PROFILE") or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", profile):
        raise OperatorConfigurationError("MLFLOW_OPERATOR_PROFILE must name one logical profile")
    fleets = {
        name.strip()
        for name in str(os.environ.get("MLFLOW_ALLOWED_FLEETS") or "").split(",")
        if name.strip()
    }
    if not fleets or selected_compute.kind != "local" or selected_compute.target not in fleets:
        raise OperatorConfigurationError(
            "selected MLflow service has no approved private route for this compute target"
        )
    return profile


def _preflight_mlflow_service_uri(uri: str) -> str:
    parsed = urlparse(str(uri).strip())
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise OperatorConfigurationError(
            "queued MLflow delivery requires a private HTTPS service URI"
        )
    return str(uri).strip()


OPERATOR_MODAL_ENV = (
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
)
RECONCILE_STOP_REASONS = (
    "learner_failure",
    "startup_timeout",
    "invalid_result",
    "exit_contract_mismatch",
    "teardown_timeout",
    "supervisor_startup_failure",
    "forced_cancel_before_drain",
)


def _git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=root,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"git {' '.join(arguments)} failed")
    return result.stdout.strip()


def repository_root() -> Path:
    return Path(_git(Path.cwd(), "rev-parse", "--show-toplevel")).resolve()


def _load_environment(root: Path) -> OperatorEnvironmentReport:
    return load_repository_operator_environment(root)


def _tracked_committed_path(root: Path, path: Path, *, label: str) -> Path:
    resolved = (root / path).resolve() if not path.is_absolute() else path.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must be inside the repository: {resolved}") from exc
    if not resolved.is_file():
        raise ValueError(f"{label} does not exist: {relative}")
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(relative)],
        cwd=root,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if tracked.returncode:
        raise ValueError(f"{label} must be checked in: {relative}")
    changed = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", str(relative)],
        cwd=root,
        check=False,
    )
    if changed.returncode:
        raise ValueError(f"{label} has uncommitted changes: {relative}")
    return resolved


def _parse_duration(value: str | int | float) -> float:
    if isinstance(value, int | float):
        result = float(value)
    else:
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", value)
        if match is None:
            raise argparse.ArgumentTypeError("duration must look like 30s, 10m, 2h, or 1d")
        scale = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[match.group(2)]
        result = float(match.group(1)) * scale
    if result <= 0:
        raise argparse.ArgumentTypeError("duration must be positive")
    return result


def _require_run_id(value: str) -> str:
    text = str(value).strip()
    if RUN_ID_PATTERN.fullmatch(text) is None:
        raise argparse.ArgumentTypeError("run id must match gradlab-<32 lowercase hex>")
    return text


def _require_sha256_arg(value: str) -> str:
    text = str(value).strip().lower()
    if re.fullmatch(r"[0-9a-f]{64}", text) is None:
        raise argparse.ArgumentTypeError("evidence hash must be 64 lowercase hexadecimal digits")
    return text


def _storage(root: Path) -> tuple[RunStorageConfig, RunAuthority]:
    _load_environment(root)
    try:
        storage = RunStorageConfig.from_env()
    except ValueError as exc:
        raise OperatorConfigurationError(str(exc)) from exc
    return storage, RunAuthority(storage)


def _required_operator_environment(
    checkpoint_eval_backend: str,
    tracking: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    selected = tracking or DEFAULT_TRACKING
    service = (
        WANDB_SERVICE_ENV
        if selected["backend"] == "wandb"
        else mlflow_service_environment(selected)
    ) if selected["delivery"] == "online" else ()
    private_ca = (
        (MLFLOW_PRIVATE_CA_ENV,)
        if selected["backend"] == "mlflow"
        and selected["delivery"] == "online"
        and selected.get("private_tls_ca") is True
        else ()
    )
    return (
        *STORAGE_SECRET_ENV,
        *service,
        *private_ca,
        *(OPERATOR_MODAL_ENV if str(checkpoint_eval_backend) == "modal" else ()),
    )


def _ensure_coordinator_connection(
    coordinator: DstackCoordinatorProfile,
) -> CoordinatorConnectionReport:
    from gradlab.training_vault import selected, validate_session

    if selected():
        validate_session()
        if coordinator.coordinator_id != os.environ.get("GRADLAB_VAULT_COORDINATOR_ID"):
            raise OperatorConfigurationError("Coordinator is outside the training Vault binding")
        return CoordinatorConnectionReport(
            mode="agent-vault", endpoint=coordinator.server_url,
            coordinator_id=coordinator.coordinator_id, owned=False,
        )
    try:
        return ensure_coordinator_connection(coordinator)
    except CoordinatorConnectionError as exc:
        raise OperatorConfigurationError(f"dstack connection failed: {exc}") from exc


def _mlflow_connection_manifest(environment_report: Any) -> dict[str, Any]:
    if getattr(environment_report, "mlflow_tunnel", None) is None:
        return {"mode": "direct"}
    from gradlab.mlflow_route import mlflow_route_report

    report = mlflow_route_report()
    return {
        "mode": report.mode,
        **({"destination": report.destination} if report.destination else {}),
    }


def _operator_preflight(
    root: Path,
    *,
    checkpoint_eval_backend: str,
    local_target: str | None = None,
    coordinator_id: str | None = None,
    tracking: Mapping[str, Any] | None = None,
) -> tuple[
    RunStorageConfig,
    RunAuthority,
    DstackBackend,
    dict[str, Any],
]:
    environment_report = _load_environment(root)
    if tracking is None:
        tracking = resolve_tracking(
            experiments_root=root / "experiments", goal_sources=(), recipe_sources=(),
        )
    required = _required_operator_environment(checkpoint_eval_backend, tracking)
    missing = [name for name in required if not str(os.environ.get(name) or "").strip()]
    if missing:
        raise OperatorConfigurationError(
            "operator environment is incomplete; missing "
            + ", ".join(sorted(missing))
            + f". Configure {environment_report.config_path} from "
            "ops/operator.example.toml or provide the values through the process environment"
        )
    truncated = [name for name in required if "…" in str(os.environ.get(name) or "")]
    if truncated:
        raise OperatorConfigurationError(
            f"{sorted(truncated)[0]} is visibly truncated; use the exact "
            "machine-readable value, not human-formatted command output"
        )
    selected_tracking = tracking
    if selected_tracking["delivery"] == "online":
        if selected_tracking["backend"] == "mlflow" and os.environ.get(MLFLOW_PRIVATE_CA_ENV):
            from gradlab.mlflow_tls import validate_private_mlflow_ca_b64

            validate_private_mlflow_ca_b64(os.environ[MLFLOW_PRIVATE_CA_ENV])
        mlflow_uri = (
            _preflight_mlflow_service_uri(os.environ["MLFLOW_TRACKING_URI"])
            if selected_tracking["backend"] == "mlflow"
            else ""
        )
        if selected_tracking["backend"] == "mlflow":
            validate_mlflow_access(mlflow_uri, selected_tracking)
        try:
            if selected_tracking["backend"] == "mlflow":
                from gradlab.training_vault import PROXY_ADDRESS, selected as vault_selected

                mlflow_tunnel = getattr(environment_report, "mlflow_tunnel", None)
                if (mlflow_tunnel is not None and mlflow_auth_mode(selected_tracking) == "network"
                        and vault_selected() and (
                            os.environ.get(PROXY_ADDRESS) == "127.0.0.1:8283"
                            or os.environ.get("GRADLAB_MLFLOW_NETWORK_PROBE") == "managed-ssh"
                        )):
                    from gradlab.mlflow_access import probe_mlflow_network_route

                    probe_mlflow_network_route(mlflow_uri, mlflow_tunnel)
                else:
                    from mlflow.tracking import MlflowClient

                    from gradlab.mlflow_tls import private_mlflow_ca_context

                    with private_mlflow_ca_context():
                        MlflowClient(tracking_uri=mlflow_uri).get_experiment_by_name("gradlab-preflight")
            else:
                import wandb

                next(iter(wandb.Api(timeout=10).projects(entity=wandb_entity_from_env(), per_page=1)), None)
        except Exception as exc:
            raise OperatorConfigurationError(
                f"selected {selected_tracking['backend']} service is unreachable or unauthenticated"
            ) from exc
    try:
        storage = RunStorageConfig.from_env()
    except ValueError as exc:
        raise OperatorConfigurationError(str(exc)) from exc
    dstack_config = environment_report.dstack
    if dstack_config is None:
        raise OperatorConfigurationError(
            f"operator config has no schema-v3 dstack profiles: {environment_report.config_path}"
        )
    if local_target is not None:
        fleet = dstack_config.fleet(local_target)
        if coordinator_id is not None and fleet.coordinator_id != coordinator_id:
            raise OperatorConfigurationError(
                "bound dstack coordinator disagrees with the configured fleet profile"
            )
        selected_coordinator_id = fleet.coordinator_id
    else:
        fleet = dstack_config.fleet()
        selected_coordinator_id = str(coordinator_id or dstack_config.default_coordinator)
    coordinator = dstack_config.coordinator(selected_coordinator_id)
    if selected_tracking["backend"] == "mlflow" and selected_tracking["delivery"] == "online":
        _preflight_mlflow_compute_route(ComputeRequest(
            kind="local", target=fleet.name, max_price=None, max_cost_usd=None,
            allow_on_demand=False, max_duration_seconds=None,
        ))
    connection = _ensure_coordinator_connection(coordinator)
    token, token_source = resolve_dstack_token(coordinator)
    dstack_backend = DstackBackend(
        project=coordinator.project,
        server_url=coordinator.server_url,
        token=token,
    )
    try:
        dstack_backend.preflight()
    except (RuntimeError, ValueError) as exc:
        raise OperatorConfigurationError(f"dstack preflight failed: {exc}") from exc
    scopes = {
        "control": storage.control,
        "evaluation": storage.evaluation,
        "models": storage.models,
    }
    for label, config in scopes.items():
        try:
            next(R2Bucket(config).iter_keys(""), None)
        except Exception as exc:
            raise OperatorConfigurationError(
                f"{label} R2 read preflight failed ({type(exc).__name__}); "
                f"verify the {label} endpoint, bucket, and credential pair"
            ) from exc
    sources = {name: environment_report.source_for(name, os.environ) for name in sorted(required)}
    configured_local_fleet = fleet.name
    local_fleet_source = "command-line" if local_target is not None else "operator-config"
    local_resources = fleet.resources
    report = {
        "status": "ready",
        "checkpoint_eval_backend": checkpoint_eval_backend,
        "operator_config": {
            "path": str(environment_report.config_path),
            "present": environment_report.config_present,
        },
        "resolved_sources": sources,
        "storage": {name: "readable" for name in scopes},
        "dstack": {
            "coordinator_id": coordinator.coordinator_id,
            "project": dstack_backend.project,
            "server_url": coordinator.server_url,
            "server": "authenticated",
            "token_source": token_source,
            "connection": connection.as_manifest(),
        },
        "compute": {
            "local_fleet": configured_local_fleet or None,
            "source": local_fleet_source,
            "resources": local_resources.as_manifest(),
            "resources_source": "operator-config",
        },
        "tracking": {
            **selected_tracking,
            **({"auth_mode": mlflow_auth_mode(selected_tracking),
                "connection": _mlflow_connection_manifest(environment_report)}
               if selected_tracking["backend"] == "mlflow" and selected_tracking["delivery"] == "online"
               else {}),
        },
        "modal": {
            "credentials": ("resolved" if checkpoint_eval_backend == "modal" else "not-required")
        },
    }
    return (
        storage,
        RunAuthority(storage),
        dstack_backend,
        report,
    )


def _stage_rom(
    authority: RunAuthority,
    *,
    env_provider: str,
    game: str,
    rom_path: Path | None,
) -> dict[str, Any] | None:
    if not resolve_env_provider(env_provider).requires_external_rom_asset:
        if rom_path is not None:
            raise ValueError(f"--rom-path is invalid for ROM-free provider {env_provider!r}")
        return None
    source = discover_rom_path(game, rom_path=rom_path)
    digest = file_sha256(source)
    key = f"{ROM_ASSET_PREFIX}/objects/sha256/{digest}/{source.name}"
    manifest = validate_rom_asset_manifest(
        {
            "schema_version": ROM_ASSET_SCHEMA_VERSION,
            "game": game,
            "filename": source.name,
            "size_bytes": source.stat().st_size,
            "sha256": digest,
            "object_uri": authority.evaluation.uri(key),
            "provider_rom_identity": provider_rom_identity(source),
            "provider_rom_identity_algorithm": ROM_ASSET_IDENTITY_ALGORITHM,
        },
        expected_game=game,
    )
    authority.evaluation.put_file(
        key,
        source,
        sha256=digest,
        content_type="application/octet-stream",
    )
    authority.evaluation.put_json(
        f"{ROM_ASSET_PREFIX}/manifests/{game}/{digest}.json",
        manifest,
        create_only=True,
    )
    return manifest


def _bind_vizdoom_iwad_for_launch(
    *,
    env_provider: str,
    rom_path: Path | None,
) -> dict[str, Any] | None:
    if env_provider not in {"env-gradoom-turbo-torch", "env-vizdoom-turbo"}:
        return None
    return required_vizdoom_iwad_binding(rom_path)


def _stage_vizdoom_iwad(
    authority: RunAuthority,
    binding: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = validate_vizdoom_iwad_binding(binding, verify_file=True)
    source = verify_vizdoom_iwad_file(Path(normalized["path"]), normalized)
    key = (
        f"{VIZDOOM_IWAD_OBJECT_PREFIX}/objects/sha256/"
        f"{normalized['sha256']}/{normalized['filename']}"
    )
    staged = {
        **normalized,
        "object_uri": authority.evaluation.uri(key),
    }
    authority.evaluation.put_file(
        key,
        source,
        sha256=str(normalized["sha256"]),
        content_type="application/octet-stream",
    )
    authority.evaluation.put_json(
        (f"{VIZDOOM_IWAD_OBJECT_PREFIX}/manifests/sha256/{normalized['sha256']}.json"),
        staged,
        create_only=True,
    )
    return validate_vizdoom_iwad_binding(staged)


def _compute(
    args: argparse.Namespace,
    *,
    default_local_fleet: str | None = None,
) -> ComputeRequest:
    target = (
        str(args.target or default_local_fleet or "").strip() or None
        if str(args.compute) in {"auto", "local"}
        else (str(args.target or "").strip() or None)
    )
    request = ComputeRequest(
        kind=args.compute,
        target=target,
        max_price=args.max_price,
        max_cost_usd=args.max_cost_usd,
        allow_on_demand=bool(args.allow_on_demand),
        max_duration_seconds=int(args.max_duration) if args.max_duration is not None else None,
    )
    request.validate()
    return request


def _require_dstack_config(report: OperatorEnvironmentReport) -> DstackOperatorConfig:
    if report.dstack is None:
        raise OperatorConfigurationError(
            f"operator config has no schema-v3 dstack profiles: {report.config_path}"
        )
    return report.dstack


def _dstack_backend_for_attempt(
    root: Path,
    authority: RunAuthority,
    attempt: Mapping[str, Any],
) -> tuple[DstackBackend, Any]:
    run_id = str(attempt.get("run_id") or "")
    attempt_id = str(attempt.get("attempt_id") or "")
    binding = authority.coordinator_binding(run_id, attempt_id)
    report = _load_environment(root)
    config = _require_dstack_config(report)
    coordinator = config.coordinator(binding.coordinator_id)
    if coordinator.project != binding.project:
        raise OperatorConfigurationError(
            "immutable coordinator binding project disagrees with operator metadata"
        )
    compute = attempt.get("compute")
    if not isinstance(compute, Mapping):
        raise RuntimeError("attempt compute contract is missing")
    manifest_coordinator = str(compute.get("dstack_coordinator_id") or "").strip()
    if manifest_coordinator and manifest_coordinator != binding.coordinator_id:
        raise RuntimeError("attempt manifest coordinator disagrees with immutable binding")
    manifest_project = str(compute.get("dstack_project") or "").strip()
    if manifest_project and manifest_project != binding.project:
        raise RuntimeError("attempt manifest project disagrees with immutable binding")
    selected = compute.get("selected")
    selected_kind = str(selected.get("kind") or "") if isinstance(selected, Mapping) else ""
    if selected_kind in {"auto", "local"}:
        if binding.target is None:
            raise RuntimeError("local attempt coordinator binding has no fleet target")
        fleet = config.fleet(binding.target)
        if fleet.coordinator_id != binding.coordinator_id:
            raise OperatorConfigurationError(
                "immutable coordinator binding disagrees with configured fleet ownership"
            )
    _ensure_coordinator_connection(coordinator)
    token, _source = resolve_dstack_token(coordinator)
    return (
        DstackBackend(
            project=coordinator.project,
            server_url=coordinator.server_url,
            token=token,
        ),
        binding,
    )


def _bound_retry_compute_request(
    compute: Mapping[str, Any],
    *,
    binding_target: str | None,
) -> dict[str, Any]:
    request = dict(compute["request"])
    if str(request.get("kind") or "") in {"auto", "local"}:
        target = str(binding_target or "").strip()
        if not target:
            raise RuntimeError("immutable coordinator binding has no local fleet for retry")
        recorded = str(request.get("target") or "").strip()
        if recorded and recorded != target:
            raise RuntimeError("retry request target disagrees with immutable coordinator binding")
        request["target"] = target
    return request


def _task_name(run_id: str, attempt_id: str, *, initial: bool) -> str:
    if initial:
        return run_id
    digest = hashlib.sha256(f"dstack-attempt-v1:{run_id}:{attempt_id}".encode()).hexdigest()
    return f"gradlab-{digest[:32]}"


def _task_request(manifest: RunManifest, *, manifest_uri: str) -> TaskRequest:
    from gradlab.direct_r2_access import CAPABILITY, MODE as DIRECT_R2, secret_ref, storage_metadata
    compute = ComputeRequest(
        **dict(manifest.compute.get("selected") or manifest.compute["request"])
    )
    local = compute.kind == "local"
    plain_env = (
        {"MODAL_ENVIRONMENT": str(manifest.modal["environment_name"])}
        if bool(manifest.modal["enabled"])
        else {}
    )
    fault_fixture = str(manifest.compute.get("supervision_fault_fixture") or "").strip()
    if fault_fixture:
        plain_env["GRADLAB_SUPERVISION_FAULT_FIXTURE"] = fault_fixture
    from gradlab.training_vault import CA_B64, CA_PIN, MODE, PROXY_ADDRESS

    bindings = {}
    extra_secrets = ()
    vault = manifest.compute.get("agent_vault")
    direct = manifest.compute.get("direct_r2")
    required = _required_operator_environment(
        run_checkpoint_eval_backend(manifest), getattr(manifest, "tracking", None),
    )
    if direct is not None:
        ref = secret_ref(manifest.attempt_id)
        if direct != {"secret_ref": ref} or vault is not None:
            raise ValueError("Invalid direct R2 Attempt")
        plain_env.update(storage_metadata(os.environ))
        plain_env.update({MODE: DIRECT_R2, "GRADLAB_DIRECT_R2_ATTEMPT_ID": manifest.attempt_id})
        if not manifest.compute.get("shared_training"):
            plain_env["GRADLAB_DIRECT_R2_RUN_ID"] = manifest.run_id
        bindings = {CAPABILITY: ref}
        required = tuple(name for name in required if name not in STORAGE_SECRET_ENV)
    elif isinstance(vault, Mapping):
        plain_env.update({
            MODE: "agent-vault", PROXY_ADDRESS: str(vault["proxy_address"]),
            CA_B64: os.environ[CA_B64], CA_PIN: os.environ[CA_PIN],
        })
        bindings = {"HTTP_PROXY": str(vault["secret_ref"]), "HTTPS_PROXY": str(vault["secret_ref"])}
        extra_secrets = ("DSTACK_TOKEN",)
    return TaskRequest(
        run_id=manifest.run_id,
        task_name=str(manifest.compute["dstack_task"]),
        image=manifest.image_digest,
        manifest_uri=manifest_uri,
        compute=compute,
        resources=DstackResources.from_manifest(manifest.compute.get("resources")),
        plain_env=plain_env,
        secret_bindings=bindings,
        shared_manifest_sha256=(
            canonical_json_sha256(manifest.to_dict()) if manifest.compute.get("shared_training") else None
        ),
        working_directory=str(manifest.compute.get("runtime_working_directory") or "/root/gradlab"),
        distillation_input_id=manifest.compute.get("distillation_input_id"),
        secret_env=(*required, *extra_secrets),
        rom_mount=(
            DEFAULT_ROM_MOUNT
            if local
            and (
                isinstance(manifest.modal.get("rom_asset_manifest"), dict)
                or isinstance(manifest.modal.get("vizdoom_iwad_binding"), dict)
            )
            else None
        ),
    )


def _wandb_identity(
    document: dict[str, Any],
    run_id: str,
    *,
    goal_slug: str,
    recipe_slug: str,
    recipe_variant: str,
    seed: int,
) -> dict[str, Any]:
    config = dict(document["train_config"])
    project, family = canonical_wandb_environment(
        config.get("env_provider"),
        config.get("game"),
    )
    relative_goal = (
        goal_slug.removeprefix(f"{project}/") if goal_slug.startswith(f"{project}/") else goal_slug
    )
    display_goal = relative_goal.replace("/", "--")
    display_name = (
        f"{display_goal}__{recipe_slug}__s{int(seed)}__{run_id.removeprefix('gradlab-')[:8]}"
    )
    campaign_id = str(document.get("campaign_id") or "").strip()
    group = (
        f"campaign::{campaign_id}"
        if campaign_id
        else f"cohort::{goal_slug}::{recipe_slug}::{recipe_variant}"
    )
    entity = wandb_entity_from_env()
    return {
        "run_id": run_id,
        "entity": entity,
        "project": project,
        "display_name": display_name,
        "group": group,
        "game_family": family,
        "url": (
            f"https://wandb.ai/{quote(entity, safe='')}/"
            f"{quote(project, safe='')}/runs/{quote(run_id, safe='')}"
        ),
    }


def _bind_launch_contract(
    document: dict[str, Any],
    *,
    asset: dict[str, Any] | None,
    vizdoom_iwad: dict[str, Any] | None = None,
    checkpoint_eval_backend: str,
) -> dict[str, Any]:
    contract_document = dict(document)
    contract_config = dict(contract_document["train_config"])
    if asset is None:
        contract_config.pop("rom_asset_manifest", None)
    else:
        contract_config["rom_asset_manifest"] = asset
    contract_config["checkpoint_eval_backend"] = checkpoint_eval_backend
    contract_document["train_config"] = contract_config
    if vizdoom_iwad is not None:
        bind_vizdoom_iwad_to_document(contract_document, vizdoom_iwad)
    return contract_document


def _manifest_rom_asset(modal: Mapping[str, Any]) -> dict[str, Any] | None:
    asset = modal.get("rom_asset_manifest")
    if asset is None:
        return None
    if not isinstance(asset, Mapping):
        raise ValueError("manifest modal ROM asset must be an object or null")
    return dict(asset)


def _manifest_vizdoom_iwad(modal: Mapping[str, Any]) -> dict[str, Any] | None:
    binding = modal.get("vizdoom_iwad_binding")
    if binding is None:
        return None
    if not isinstance(binding, Mapping):
        raise ValueError("manifest modal ViZDoom IWAD binding must be an object or null")
    return validate_vizdoom_iwad_binding(binding)


def _goal_path_for_recipe(root: Path, recipe_path: Path) -> Path:
    goals_root = (root / "experiments" / "goals").resolve()
    resolved_recipe = recipe_path.resolve()
    try:
        relative_recipe = resolved_recipe.relative_to(goals_root)
    except ValueError as exc:
        raise ValueError(
            "launchable recipe must be under experiments/goals/<goal>/recipes/"
        ) from exc
    if len(relative_recipe.parts) < 3 or relative_recipe.parts[-2] != "recipes":
        raise ValueError("launchable recipe must be under experiments/goals/<goal>/recipes/")
    return resolved_recipe.parent.parent / "_goal.yaml"


def _run_description(
    *,
    root: Path,
    goal_path: Path,
    recipe_path: Path,
    seed: int,
    requested: str | None,
) -> str:
    explicit = str(requested or "").strip()
    if explicit:
        return explicit
    goal_slug = goal_path.parent.relative_to(root / "experiments" / "goals").as_posix()
    return f"{goal_slug} {recipe_path.stem} seed {seed}"


def _finish_launch_command(
    *,
    root: Path,
    args: argparse.Namespace,
    output: Mapping[str, Any],
    human_output: str,
    follow_timeout: float,
) -> int:
    follow = bool(getattr(args, "follow", False))
    printed_output = {"event": "launch", **output} if args.json and follow else output
    print(
        json.dumps(json_safe(printed_output), sort_keys=True) if args.json else human_output,
        flush=follow,
    )
    if not follow:
        return 0
    return _follow_run(
        root,
        str(output["run_id"]),
        timeout=follow_timeout,
        poll_seconds=2.0,
        json_events=bool(args.json),
        terminal_exit_status=True,
    )


def cmd_launch(args: argparse.Namespace) -> int:
    from gradlab.dstack_backend import SharedTraining, validate_allocation_id
    from gradlab.direct_r2_access import DELIVERY_MARGIN_SECONDS, MODE as DIRECT_R2, check_duration, secret_ref
    from gradlab.training_vault import WORKER_CAPABILITY, worker_context

    allocation = getattr(args, "stage_shared_allocation", None)
    direct_r2 = getattr(args, "worker_access", None) == DIRECT_R2
    if direct_r2 and (args.compute != "local" or not args.target):
        raise ValueError("Direct R2 requires an explicit local target")
    if direct_r2 and allocation is None and os.environ.get("GRADLAB_DIRECT_R2_DEDICATED") != "1":
        raise ValueError("Dedicated direct R2 requires the approved Runvault operator")
    if direct_r2 and WORKER_CAPABILITY in os.environ:
        raise ValueError("Direct R2 requires an operator profile without delegated Vault worker sessions")
    shared_context = None
    if allocation is not None:
        allocation_id = validate_allocation_id(allocation[0])
        shared_policy = SharedTraining.from_document(json.loads(allocation[1]))
        if shared_policy.max_concurrent_runs < 2:
            raise ValueError("Shared training requires a limit of at least two Runs")
        if args.compute != "local" or not args.target or args.follow:
            raise ValueError("Shared Attempts require an explicit local target and deferred observation")
        if not direct_r2:
            shared_context = worker_context()
            if shared_context is None:
                raise OperatorConfigurationError("Shared training requires a finite brokered worker session")
    root = repository_root()
    source_sha = clean_git_source_sha(root)
    branch = current_git_branch(root)
    recipe_path = _tracked_committed_path(root, args.recipe_file, label="recipe")
    goal_path = _tracked_committed_path(
        root,
        _goal_path_for_recipe(root, recipe_path),
        label="recipe-owned goal",
    )
    requested_goal_file = getattr(args, "goal_file", None)
    if requested_goal_file is not None:
        requested_goal_path = _tracked_committed_path(
            root,
            requested_goal_file,
            label="goal",
        )
        if requested_goal_path != goal_path:
            raise ValueError(
                "--goal-file does not match the goal owned by --recipe-file: "
                f"{goal_path.relative_to(root)}"
            )
    seed = int(args.seed)
    run_description = _run_description(
        root=root,
        goal_path=goal_path,
        recipe_path=recipe_path,
        seed=seed,
        requested=args.run_description,
    )
    recipe_overrides = tuple(str(value) for value in args.recipe_overrides)
    resume_checkpoint_url = str(getattr(args, "resume_checkpoint", "") or "").strip()
    resume_checkpoint = (
        public_checkpoint_manifest(resume_checkpoint_url) if resume_checkpoint_url else None
    )
    if resume_checkpoint is not None:
        expected_manifest_url = (
            f"{resume_checkpoint.public_url.removesuffix('/model.zip')}/manifest.json"
        )
        if resume_checkpoint_url != expected_manifest_url:
            raise ValueError(
                "resume checkpoint manifest URL does not match its checkpoint public URL"
            )
    requested_checkpoint_eval_backend = args.checkpoint_eval_backend
    resolved_documents = compose_resolved_train_documents(
        goal_path,
        recipe_path,
        recipe_overrides=recipe_overrides,
        prepare_materialized=partial(
            prepare_checkpoint_eval_mode,
            checkpoint_eval_backend=requested_checkpoint_eval_backend,
        ),
        source_sha=source_sha,
    )
    document = resolved_documents.effective
    checkpoint_eval_backend = str(document["train_config"]["checkpoint_eval_backend"])
    config = dict(document["train_config"])
    validate_training_seed(seed, label="--seed", seed_span=provider_num_envs(config))
    if allocation is not None:
        if checkpoint_eval_backend == "modal":
            raise ValueError("Shared training requires local Checkpoint evaluation or none")
        if (config.get("checkpoint_monitoring") or {}).get("enabled"):
            raise ValueError("Shared training requires a separate Monitoring allocation calibration")
    if direct_r2 and (checkpoint_eval_backend != "none" or resume_checkpoint is not None):
        raise ValueError("Direct R2 requires fresh training with no checkpoint evaluation")
    env_provider = str(config["env_provider"])
    vizdoom_iwad = _bind_vizdoom_iwad_for_launch(
        env_provider=env_provider,
        rom_path=args.rom_path,
    )
    storage, authority, dstack_backend, preflight_report = _operator_preflight(
        root,
        checkpoint_eval_backend=checkpoint_eval_backend,
        local_target=(args.target if str(args.compute) in {"auto", "local"} else None),
        tracking=config["tracking"],
    )
    if direct_r2 and config["tracking"]["delivery"] == "online" and (
        config["tracking"]["backend"] != "mlflow" or mlflow_auth_mode() != "network"
    ):
        raise ValueError("Direct R2 requires network MLflow or local-only delivery")
    compute = _compute(
        args,
        default_local_fleet=str(preflight_report["compute"]["local_fleet"]),
    )
    resources = DstackResources.from_manifest(preflight_report["compute"]["resources"])
    if allocation is not None and resources.gpu != "1":
        raise ValueError("Shared training requires one GPU")
    if direct_r2 and resources.gpu != "1":
        raise ValueError("Direct R2 training requires one GPU")
    selected_compute, selected_offer = dstack_backend.select_compute(
        compute,
        resources=resources,
    )
    duration = selected_compute.bounded_duration_seconds
    if direct_r2:
        check_duration(duration)
        if allocation is None:
            check_duration(duration + DELIVERY_MARGIN_SECONDS)
    vault_context = shared_context if allocation is not None else worker_context()
    if vault_context is not None and duration is None:
        raise OperatorConfigurationError(
            "Local training has no time limit by default. This Agent Vault route has "
            "fixed worker sessions and needs an explicit --max-duration until session rotation is configured."
        )
    distillation_input_id = None
    backend = config["training_backend"]
    if backend["id"] == "gradlab.distill":
        if direct_r2:
            raise ValueError("Direct R2 training does not support distillation inputs")
        if selected_compute.kind != "local":
            raise ValueError("distillation input mounts require explicit local compute")
        dataset = backend["config"].get("dataset")
        distillation_input_id = (
            dataset["shards_sha256"] if dataset else canonical_json_sha256(backend["config"]["teachers"])
        )
    metrics_profile = (
        _preflight_mlflow_compute_route(selected_compute)
        if config["tracking"]["backend"] == "mlflow"
        and config["tracking"]["delivery"] == "online"
        else (
            "wandb-default"
            if config["tracking"]["backend"] == "wandb"
            else str(os.environ.get("MLFLOW_OPERATOR_PROFILE") or "mlflow-default").strip()
        )
    )
    release = runtime_release_from_args(
        args,
        repo_root=root,
        wait_for_modal=checkpoint_eval_backend == "modal",
    )
    if release.source_sha != source_sha:
        raise RuntimeError("runtime release source does not match committed HEAD")
    from gradlab.monitor_config import validate_monitoring_allocation
    validate_monitoring_allocation(config.get("checkpoint_monitoring"), source_sha=source_sha,
        image_digest=release.runtime_image_ref, resources=resources.as_manifest(),
        duration=duration,
        calibration_campaign=getattr(args, "monitor_calibration_id", None),
        hardware_allocation={"resources": resources.as_manifest(), "selected": selected_compute.as_manifest(), "offer": selected_offer})
    if vizdoom_iwad is not None:
        vizdoom_iwad = _stage_vizdoom_iwad(authority, vizdoom_iwad)
    asset = (
        None
        if vizdoom_iwad is not None
        else _stage_rom(
            authority,
            env_provider=env_provider,
            game=str(config["game"]),
            rom_path=args.rom_path,
        )
    )
    run_id = new_run_id()
    attempt_id = new_attempt_id()
    dstack_task = allocation_id if allocation is not None else _task_name(run_id, attempt_id, initial=True)
    goal_slug = goal_path.parent.relative_to(root / "experiments" / "goals").as_posix()
    recipe_slug = recipe_path.stem
    goal_variant = dict(document["goal_variant"])
    variant_id = recipe_variant_id(
        recipe_slug=recipe_slug,
        source_sha=source_sha,
        recipe_overrides=recipe_overrides,
    )
    wandb = (
        _wandb_identity(
            document, run_id, goal_slug=goal_slug, recipe_slug=recipe_slug,
            recipe_variant=variant_id, seed=seed,
        )
        if config["tracking"]["backend"] == "wandb"
        and config["tracking"]["delivery"] == "online"
        else {}
    )
    modal_app = str(release.modal_app_name or "").strip()
    if checkpoint_eval_backend == "modal" and not modal_app:
        raise RuntimeError("exact-source runtime has no immutable Modal deployment receipt")
    modal_config = load_modal_eval_config(root / "experiments" / "modal_eval.yaml")
    contract_document = _bind_launch_contract(
        document,
        asset=asset,
        vizdoom_iwad=vizdoom_iwad,
        checkpoint_eval_backend=checkpoint_eval_backend,
    )
    base_contract_document = _bind_launch_contract(
        resolved_documents.base,
        asset=asset,
        vizdoom_iwad=vizdoom_iwad,
        checkpoint_eval_backend=checkpoint_eval_backend,
    )
    portable_recipe = build_recipe_document(
        contract_document,
        repo_root=root,
        source_commit=source_sha,
        run_description=run_description,
        seed=seed,
        runtime_image_ref=release.runtime_image_ref,
        base_materialized_recipe=base_contract_document,
        canonical_goal=resolved_documents.canonical_goal,
    )
    recipe_sha256 = canonical_json_sha256(portable_recipe)
    authority.put_recipe_document(
        portable_recipe,
        expected_sha256=recipe_sha256,
    )
    if direct_r2:
        authority.control.put_bytes(
            authority.scoped_recipe_document_key(run_id, recipe_sha256),
            authority.control.get_bytes(authority.recipe_document_key(recipe_sha256)),
            create_only=True,
        )
    fault_fixture = str(getattr(args, "supervision_fault_fixture", "") or "").strip()
    manifest_compute = {
        "checkpoint_eval_backend": checkpoint_eval_backend,
        "record_checkpoint_episode": (
            checkpoint_eval_backend != "none"
            and supports_evaluation_video(env_provider, str(config["game"]))
        ),
        "request": compute.as_manifest(),
        "selected": selected_compute.as_manifest(),
        "selected_offer": selected_offer,
        "resources": resources.as_manifest(),
        "resources_source": str(preflight_report["compute"]["resources_source"]),
        "dstack_coordinator_id": str(preflight_report["dstack"]["coordinator_id"]),
        "dstack_project": dstack_backend.project,
        "coordinator_binding_basis": "launch-selection",
        "dstack_task": dstack_task,
        "source_branch": branch,
        "runtime_workflow_run_id": release.workflow_run_id,
        "runtime_input_sha256": release.runtime_input_sha256,
        "runtime_working_directory": TRAIN_SOURCE_DIRECTORY,
        "runtime_build_source_sha": release.runtime_build_source_sha,
        "submission_key": str(args.submission_key or ""),
    }
    if distillation_input_id is not None:
        manifest_compute["distillation_input_id"] = distillation_input_id
    if allocation is not None:
        manifest_compute["shared_training"] = shared_policy.document()
    if direct_r2:
        manifest_compute["direct_r2"] = {"secret_ref": secret_ref(attempt_id)}
    if vault_context is not None:
        expires = parse_utc_datetime(vault_context["expires_at"]).timestamp()
        if duration is None or expires <= time.time() + duration + 300:
            raise OperatorConfigurationError("The worker session cannot cover the task and delivery margin")
        manifest_compute["agent_vault"] = vault_context
        dstack_backend.environment[vault_context["secret_ref"]] = os.environ[WORKER_CAPABILITY]
        # Preserve the capability only in the coordinator's existing encrypted
        # secret store before immutable manifest admission, for resume-submit.
        dstack_backend.sync_project_secrets((vault_context["secret_ref"],))
    if resume_checkpoint is not None:
        manifest_compute["resume_checkpoint"] = resume_checkpoint.to_dict()
    liveness = default_liveness_policy()
    if fault_fixture:
        if fault_fixture not in {
            "failed-result-live-process",
            "completed-result-hung-process",
        }:
            raise ValueError(f"unsupported supervision fault fixture: {fault_fixture}")
        manifest_compute["supervision_fault_fixture"] = fault_fixture
        liveness.update(
            {
                "startup_timeout_seconds": 30.0,
                "result_exit_grace_seconds": 2.0,
                "terminate_grace_seconds": 3.0,
                "kill_grace_seconds": 2.0,
                "failure_drain_timeout_seconds": 30.0,
            }
        )
    manifest = RunManifest(
        run_id=run_id,
        attempt_id=attempt_id,
        created_at=utc_now(),
        source_sha=source_sha,
        image_digest=release.runtime_image_ref,
        goal_slug=goal_slug,
        goal_sha256=str(document["train_config"]["effective_goal_contract_sha256"]),
        recipe_slug=recipe_slug,
        recipe_sha256=recipe_sha256,
        recipe_overrides=recipe_overrides,
        environment_sha256=str(document["environment_hash"]).removeprefix("sha256:"),
        seed=seed,
        run_description=run_description,
        compute=manifest_compute,
        wandb=wandb,
        tracking={
            **config["tracking"],
            "operator_profile": metrics_profile,
            **({"auth_mode": mlflow_auth_mode()}
               if config["tracking"]["backend"] == "mlflow"
               and config["tracking"]["delivery"] == "online" else {}),
            "private_tls_ca": (
                bool(str(os.environ.get(MLFLOW_PRIVATE_CA_ENV) or "").strip())
                if config["tracking"]["backend"] == "mlflow"
                and config["tracking"]["delivery"] == "online"
                else False
            ),
        },
        modal={
            "enabled": checkpoint_eval_backend == "modal",
            "environment_name": modal_config.deployment.environment_name,
            "app_name": modal_app,
            "function_name": modal_config.deployment.function_name,
            "deployment_source_sha": source_sha,
            "rom_asset_manifest": asset,
            "vizdoom_iwad_binding": vizdoom_iwad,
        },
        storage=storage.manifest_locations(),
        goal_variant=goal_variant,
        liveness=liveness,
    )
    authority.create_manifest(manifest)
    if vault_context is not None and args.json:
        print(json.dumps({"event": "vault_session_bound", "run_id": run_id, "attempt_id": attempt_id}), flush=True)
    manifest_uri = authority.control.uri(f"runs/{run_id}/manifest.json")
    if allocation is not None:
        task = DstackTask(project=dstack_backend.project, name=dstack_task, status="staged")
    elif direct_r2:
        task = _submit_dedicated_direct_r2(manifest, manifest_uri, storage, authority, dstack_backend)
    else:
        task = dstack_backend.submit(_task_request(manifest, manifest_uri=manifest_uri))
    output = {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "dstack": {
            "coordinator_id": str(preflight_report["dstack"]["coordinator_id"]),
            "project": task.project,
            "task": task.name,
            "status": task.status,
        },
        "compute": {
            "request": compute.as_manifest(),
            "selected": selected_compute.as_manifest(),
            "offer": selected_offer,
            "resources": resources.as_manifest(),
            "resources_source": str(preflight_report["compute"]["resources_source"]),
        },
        "source_sha": source_sha,
        "image_digest": release.runtime_image_ref,
        "runtime_input_sha256": release.runtime_input_sha256,
        "runtime_build_source_sha": release.runtime_build_source_sha,
        "goal_file": goal_path.relative_to(root).as_posix(),
        "recipe_file": recipe_path.relative_to(root).as_posix(),
        "goal_sha256": manifest.goal_sha256,
        "goal_variant_id": goal_variant["variant_id"],
        "goal_variant_label": goal_variant["label"],
        "recipe_sha256": manifest.recipe_sha256,
        "recipe_overrides": list(recipe_overrides),
        "seed": seed,
        "run_description": run_description,
        "submission_key": str(args.submission_key or ""),
        "resume_checkpoint": (
            None
            if resume_checkpoint is None
            else {
                "run_id": resume_checkpoint.run_id,
                "checkpoint_id": resume_checkpoint.checkpoint_id,
                "step": resume_checkpoint.step,
                "sha256": resume_checkpoint.sha256,
                "manifest_url": resume_checkpoint_url,
            }
        ),
        "checkpoint_eval_backend": checkpoint_eval_backend,
        "tracking": config["tracking"],
        "metrics_url": wandb.get("url"),
        "wandb_url": wandb.get("url"),
        "public_run_index_url": authority.models.public_url(f"runs/{run_id}/index.json"),
    }
    return _finish_launch_command(
        root=root,
        args=args,
        output=output,
        human_output=(
            f"run={run_id} task={task.name} compute={selected_compute.kind} "
            f"image={release.runtime_image_ref} "
            f"tracking={config['tracking']['backend']}/{config['tracking']['delivery']} "
            f"tracking_sources={config['tracking']['sources']['backend']},"
            f"{config['tracking']['sources']['delivery']} "
            f"metrics={wandb.get('url') or 'local-only or pending binding'} "
            f"index={output['public_run_index_url']}"
        ),
        follow_timeout=(
            DEFAULT_FOLLOW_TIMEOUT_SECONDS
            if duration is None else float(duration) + LAUNCH_FOLLOW_DRAIN_GRACE_SECONDS
        ),
    )


def cmd_operator_preflight(args: argparse.Namespace) -> int:
    root = repository_root()
    recipe = getattr(args, "recipe_file", None)
    overrides = tuple(getattr(args, "recipe_overrides", None) or ())
    if recipe is not None:
        recipe_path = recipe if recipe.is_absolute() else root / recipe
        documents = compose_resolved_train_documents(
            _goal_path_for_recipe(root, recipe_path), recipe_path,
            recipe_overrides=overrides,
            prepare_materialized=partial(
                prepare_checkpoint_eval_mode, checkpoint_eval_backend=args.checkpoint_eval_backend,
            ),
            source_sha=_git(root, "rev-parse", "HEAD"),
        )
        config = documents.effective["train_config"]
        tracking = config["tracking"]
        checkpoint_eval_backend = config["checkpoint_eval_backend"]
    else:
        if overrides:
            raise ValueError("operator-preflight --set requires --recipe-file")
        tracking = resolve_tracking(
            experiments_root=root / "experiments", goal_sources=(), recipe_sources=(),
        )
        checkpoint_eval_backend = args.checkpoint_eval_backend or "modal"
    _storage_config, _authority, _dstack_backend, report = _operator_preflight(
        root,
        checkpoint_eval_backend=str(checkpoint_eval_backend),
        local_target=args.target,
        tracking=tracking,
    )
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(
            "Operator preflight ready: "
            f"dstack={report['dstack']['server']} "
            f"R2={','.join(report['storage'])} "
            f"Modal={report['modal']['credentials']}"
        )
    return 0


def _catalog_rebuild_contract_failures(
    source_records: list[tuple[str, RunManifest, TerminalReceipt | None]],
) -> list[dict[str, str]]:
    failures: list[dict[str, str]] = []
    variant_contracts: dict[tuple[str, str], dict[str, Any]] = {}
    for key, manifest, _terminal in source_records:
        descriptor = dict(manifest.goal_variant or {})
        identity = (manifest.goal_slug, str(descriptor.get("variant_id") or ""))
        contract = goal_variant_catalog_contract(descriptor)
        existing = variant_contracts.get(identity)
        if existing is not None and existing != contract:
            failures.append(
                {
                    "key": key,
                    "error_type": "ValueError",
                    "error": "goal variant descriptor conflicts with another current run",
                }
            )
        else:
            variant_contracts[identity] = contract
    return failures


def cmd_catalog_rebuild(args: argparse.Namespace) -> int:
    root = repository_root()
    _load_environment(root)
    storage = RunStorageConfig.from_env()
    authority = RunAuthority(storage)
    discovered = 0
    source_records: list[tuple[str, RunManifest, TerminalReceipt | None]] = []
    failed: list[dict[str, str]] = []
    for key in sorted(authority.control.iter_keys("runs/")):
        if not re.fullmatch(r"runs/gradlab-[0-9a-f]{32}/manifest\.json", key):
            continue
        discovered += 1
        try:
            state = authority.semantic_state(key.split("/")[1])
            manifest = _reconciliation_manifest(_latest_attempt(state))
            terminal_document = _latest_attempt_terminal(state)
            terminal = None
            if terminal_document is not None:
                terminal = TerminalReceipt.from_dict(terminal_document)
                if terminal.run_id != manifest.run_id or terminal.attempt_id != manifest.attempt_id:
                    raise ValueError("latest attempt terminal does not match its manifest")
            source_records.append((key, manifest, terminal))
        except Exception as exc:
            failed.append(
                {
                    "key": key,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
    failed.extend(_catalog_rebuild_contract_failures(source_records))
    cleared = {"catalog_objects": 0, "projection_receipts": 0}
    rebuilt = 0
    published: dict[str, Any] | None = None
    if not failed:
        try:
            if args.check_only:
                goals = sorted({manifest.goal_slug for _key, manifest, _terminal in source_records})
                published = {
                    "schema_version": 1,
                    "check_only": True,
                    "goals": {
                        goal_slug: authority._goal_catalog_projector()
                        .reconcile(
                            goal_slug,
                            publish=False,
                        )
                        .to_dict()
                        for goal_slug in goals
                    },
                }
            else:
                published = authority.replace_goal_variant_catalog(
                    [(manifest, terminal) for _key, manifest, terminal in source_records]
                )
        except Exception as exc:
            failed.append(
                {
                    "key": GOAL_CATALOG_ROOT,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
        if published is not None:
            rebuilt = len(source_records)
    report = {
        "schema_version": 1,
        "discovered": discovered,
        "rebuilt": rebuilt,
        "cleared": cleared,
        "published": published,
        "check_only": bool(args.check_only),
        "failed": failed,
    }
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(
            "Goal-variant catalog rebuild: "
            f"{rebuilt} current runs indexed, "
            f"{'catalog checked' if args.check_only else 'per-goal immutable generations published' if published else 'no generation published'}, "
            f"{len(failed)} current records failed"
        )
    return 1 if failed else 0


def _latest_attempt(state: dict[str, Any]) -> dict[str, Any]:
    attempts = list(state.get("attempts") or [])
    if not attempts:
        raise KeyError(f"current run has no attempt manifest: {state['run_id']}")
    return dict(attempts[-1])


def _latest_attempt_terminal(state: dict[str, Any]) -> dict[str, Any] | None:
    attempt_id = str(_latest_attempt(state).get("attempt_id") or "")
    terminals = [
        dict(row)
        for row in state.get("attempt_terminals") or []
        if str(row.get("attempt_id") or "") == attempt_id
    ]
    return terminals[-1] if terminals else None


def _reconciliation_manifest(document: Mapping[str, Any]) -> RunManifest:
    """Parse a current manifest or the deployed schema-one goal descriptor it embeds."""

    try:
        return RunManifest.from_dict(document)
    except ValueError as failure:
        raw_variant = document.get("goal_variant")
        if not isinstance(raw_variant, Mapping) or int(raw_variant.get("schema_version") or 0) != 1:
            raise failure
        upgraded_variant = {
            **dict(raw_variant),
            "schema_version": GOAL_VARIANT_SCHEMA_VERSION,
        }
        validate_goal_variant_descriptor(upgraded_variant)
        return RunManifest.from_dict(
            {
                **dict(document),
                "goal_variant": upgraded_variant,
            }
        )


def _record_pre_submit_failure(
    authority: RunAuthority,
    manifest: RunManifest,
) -> None:
    prefix = f"{authority.run_prefix(manifest.run_id)}/attempts/{manifest.attempt_id}"
    keys = sorted(authority.control.iter_keys(prefix))
    expected = [f"{prefix}/coordinator.json", f"{prefix}/manifest.json"]
    if keys != expected:
        raise RuntimeError("not-found dstack task has attempt activity beyond its manifest")
    authority.coordinator_binding(manifest.run_id, manifest.attempt_id)
    authority.create_attempt_terminal(
        TerminalReceipt(
            run_id=manifest.run_id,
            attempt_id=manifest.attempt_id,
            state="resumable_failure",
            acceptance_required=run_checkpoint_eval_backend(manifest) != "none",
            stop_reason="pre_submit_failure",
            final_step=0,
            checkpoint_inventory=(),
            eval_inventory=(),
            wandb_high_water_mark=0,
            drain={
                "complete": False,
                "phase": "pre-submit",
                "metric_segment_high_water": 0,
                "eval_terminal_count": 0,
                "journal_archive": None,
                "journal_expires_at": None,
                "wandb_remote_high_water_mark": 0,
                "publication_capacity_ratio": None,
                "failure": "dstack task was not created",
            },
            completed_at=utc_now(),
        )
    )


def _record_terminal_task_without_receipt(
    authority: RunAuthority,
    manifest: RunManifest,
    task: DstackTask,
    *,
    writer_lease: Lease,
    stop_reason: str = "supervisor_startup_failure",
    final_step: int = 0,
    checkpoint_inventory: tuple[Mapping[str, Any], ...] = (),
    evidence_sha256: tuple[str, ...] = (),
) -> TerminalReceipt:
    if not task.terminal:
        raise RuntimeError("cannot seal an orphan attempt while its dstack task is active")
    if writer_lease.run_id != manifest.run_id or writer_lease.attempt_id != manifest.attempt_id:
        raise RuntimeError("orphan-attempt reconciliation requires its exclusive writer lease")
    receipt = TerminalReceipt(
        run_id=manifest.run_id,
        attempt_id=manifest.attempt_id,
        state="resumable_failure",
        acceptance_required=run_checkpoint_eval_backend(manifest) != "none",
        stop_reason=stop_reason,
        final_step=int(final_step),
        checkpoint_inventory=tuple(dict(row) for row in checkpoint_inventory),
        eval_inventory=(),
        wandb_high_water_mark=0,
        drain={
            "complete": False,
            "phase": "startup/recovery",
            "metric_segment_high_water": 0,
            "eval_terminal_count": 0,
            "journal_archive": None,
            "journal_expires_at": None,
            "wandb_remote_high_water_mark": 0,
            "publication_capacity_ratio": None,
            "recovered_checkpoint_count": len(checkpoint_inventory),
            "failure": (
                "dstack task reached terminal status "
                f"{task.status!r} without an authoritative attempt receipt"
            ),
            "evidence_sha256": list(evidence_sha256),
            "dstack": _public_dstack_state(task),
        },
        completed_at=utc_now(),
    )
    authority.create_attempt_terminal(receipt, manifest_override=manifest)
    return receipt


def _require_retryable_attempt_terminal(
    attempt_terminal: Mapping[str, Any] | None,
) -> None:
    if attempt_terminal is None:
        return
    state = str(attempt_terminal.get("state") or "")
    stop_reason = str(attempt_terminal.get("stop_reason") or "")
    if state == "succeeded":
        raise RuntimeError("a successfully drained training-only run must not be retried")
    if state == "stopped":
        raise RuntimeError(
            "a neutral plateau stop is non-resumable; launch a new recipe/run or "
            "evaluate a published checkpoint explicitly"
        )
    if state == "failed" and stop_reason.startswith("early_stop_failure:"):
        raise RuntimeError(
            "a designed early-stop failure is non-resumable; launch a new recipe/run"
        )


def _public_dstack_state(task: DstackTask) -> dict[str, Any]:
    raw = dict(task.raw or {})
    fleet = raw.get("fleet")
    fleet_name = str(fleet.get("name") or "") if isinstance(fleet, Mapping) else ""
    return {
        "project": task.project,
        "task": task.name,
        "status": task.status,
        "terminal": task.terminal,
        "fleet": fleet_name or None,
        "submitted_at": str(raw.get("submitted_at") or "") or None,
        "termination_reason": str(raw.get("termination_reason") or "") or None,
    }


def _run_completed(
    *,
    semantic_terminal: Mapping[str, Any] | None,
    attempt_terminal: Mapping[str, Any] | None,
    dstack_terminal: bool,
) -> bool:
    if attempt_terminal is None or not dstack_terminal:
        return False
    canonical_terminal_expected = (
        str(attempt_terminal.get("state") or "") == "succeeded"
        and attempt_terminal.get("acceptance_required") is True
    )
    return semantic_terminal is not None or not canonical_terminal_expected


def _status(root: Path, run_id: str) -> dict[str, Any]:
    _storage_config, authority = _storage(root)
    semantic = authority.semantic_state(run_id)
    attempt = _latest_attempt(semantic)
    task_name = str(attempt["compute"]["dstack_task"])
    binding = authority.coordinator_binding(run_id, str(attempt["attempt_id"]))
    try:
        dstack_backend, _binding = _dstack_backend_for_attempt(root, authority, attempt)
        dstack = dstack_backend.status(task_name)
        dstack_value = _public_dstack_state(dstack)
    except KeyError:
        dstack_value = {
            "project": dstack_backend.project,
            "task": task_name,
            "status": "not-found",
            "terminal": False,
        }
    except (OperatorConfigurationError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        dstack_value = {
            "coordinator_id": binding.coordinator_id,
            "project": binding.project,
            "task": task_name,
            "status": "unreachable",
            "terminal": False,
            "error_type": type(exc).__name__,
        }
    else:
        dstack_value["coordinator_id"] = binding.coordinator_id
    attempt_terminal = _latest_attempt_terminal(semantic)
    return {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_id": attempt["attempt_id"],
        "dstack": dstack_value,
        "semantic": semantic,
        "attempt_terminal": attempt_terminal,
        "shared_allocation": task_name if attempt["compute"].get("shared_training") else None,
        "attempt_finalized": _run_completed(
            semantic_terminal=semantic.get("terminal"),
            attempt_terminal=attempt_terminal,
            dstack_terminal=True,
        ),
        "completed": _run_completed(
            semantic_terminal=semantic.get("terminal"),
            attempt_terminal=attempt_terminal,
            dstack_terminal=bool(dstack_value["terminal"]),
        ),
        "scientific_success": semantic.get("terminal") is not None,
    }


def _submission_status(
    authority: RunAuthority, *, submission_key: str, goal_slug: str, created_since: str
) -> dict[str, Any]:
    """Resolve lost admission acknowledgements from immutable manifest events."""
    from gradlab.goal_catalog import goal_catalog_event_prefix, validate_goal_catalog_event

    if not re.fullmatch(r"[a-z0-9-]{1,120}", submission_key):
        raise ValueError("submission key must be a stable lowercase identifier")
    supplied = datetime.fromisoformat(created_since.replace("Z", "+00:00"))
    if supplied.tzinfo is None or supplied.utcoffset() != timedelta(0):
        raise ValueError("created-since must be an explicit UTC timestamp")
    cutoff = parse_utc_datetime(created_since)
    if cutoff > datetime.now(UTC):
        raise ValueError("created-since cannot be in the future")
    prefix = goal_catalog_event_prefix(goal_slug)
    matches, unresolved, inspected = {}, [], 0
    for key in authority.control.iter_keys(prefix):
        inspected += 1
        if inspected > 10000:
            raise RuntimeError("submission lookup exceeded its bounded event inventory")
        if not key.rsplit("/", 1)[-1].startswith("manifest-"):
            continue
        event = validate_goal_catalog_event(authority.control.get_json(key))
        if event["goal_slug"] != goal_slug or event["phase"] != "manifest":
            raise ValueError("submission event is outside the selected goal")
        if parse_utc_datetime(event["created_at"]) < cutoff:
            continue
        document = authority.manifest(event["run_id"])
        if document is None:
            unresolved.append({"run_id": event["run_id"], "event_key": key})
            continue
        manifest = RunManifest.from_dict(document)
        if manifest.goal_slug != goal_slug:
            raise ValueError("submission manifest disagrees with selected goal")
        if manifest.compute.get("submission_key") == submission_key:
            matches[manifest.run_id] = {
                "run_id": manifest.run_id,
                "attempt_id": manifest.attempt_id,
                "source_sha": manifest.source_sha,
                "created_at": manifest.created_at,
                "manifest_key": f"runs/{manifest.run_id}/manifest.json",
                "dstack_task": manifest.compute.get("dstack_task"),
            }
    return {
        "submission_key": submission_key,
        "goal_slug": goal_slug,
        "created_since": created_since,
        "complete_search": True,
        "event_inventory_count": inspected,
        "matches": list(matches.values()),
        "unresolved_candidates": unresolved,
        "status": "found" if matches else "unresolved" if unresolved else "not_admitted",
        "mutations_performed": False,
        "observed_at": time.time(),
    }


class TrainingQualificationError(ValueError):
    """A safe domain explanation; provider diagnostics remain private."""


def _audit_error_origin(error: Exception) -> dict[str, Any] | None:
    """Identify reviewed code without exception text, paths, values or locals."""
    origin = None
    trace = error.__traceback__
    while trace is not None:
        module = trace.tb_frame.f_globals.get("__name__", "")
        function = trace.tb_frame.f_code.co_name
        if (
            isinstance(module, str)
            and module.startswith(("gradlab.", "mlflow.", "botocore.", "urllib3.", "requests."))
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,160}", module)
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,160}", function)
        ):
            origin = {"module": module, "function": function, "line": trace.tb_lineno}
        trace = trace.tb_next
    return origin


def _audit_training_run(
    authority: RunAuthority, status: Mapping[str, Any], *, mlflow_client: Any = None
) -> dict[str, Any]:
    """Verify the completed fresh canonical-start Mario training contract."""
    from types import SimpleNamespace
    from gradlab.metric_journal import JournalHistory, read_control_journal
    from gradlab.metric_names import EPISODE_METRIC_WINDOW_SIZE, ORCHESTRATION_EVENT_SEQUENCE
    from gradlab.mlflow_delivery import RUN_ID_TAG
    from gradlab.json_utils import canonical_json_sha256
    from gradlab.env_identity import environment_hash, environment_identity_from_train_config
    from gradlab.env import resolve_env_config
    from gradlab.env_config import env_config_from_mapping
    from gradlab.env_metadata import training_metadata
    from gradlab.rom_assets import portable_rom_asset_identity

    def evidence_read(stage, operation, *arguments):
        try:
            return operation(*arguments)
        except Exception as exc:
            response = getattr(exc, "response", {})
            metadata = response.get("ResponseMetadata") if isinstance(response, dict) else None
            status = metadata.get("HTTPStatusCode") if isinstance(metadata, dict) else None
            status_text = f", HTTP {status}" if type(status) is int and 400 <= status <= 599 else ""
            error = TrainingQualificationError(
                f"{stage} evidence unavailable or invalid ({type(exc).__name__}{status_text})"
            )
            error.diagnostic_origin = _audit_error_origin(exc)
            raise error from None

    if not status.get("completed") or not status.get("dstack", {}).get("terminal"):
        raise TrainingQualificationError(
            "training qualification audit requires a completed, released Run"
        )
    semantic = status["semantic"]
    manifest = RunManifest.from_dict(semantic["manifest"])
    terminal = status["attempt_terminal"]
    drain = terminal.get("drain") or {}
    if not drain.get("complete"):
        raise TrainingQualificationError("audit requires complete Run delivery")
    learning_terminal = terminal
    recovery_count = 0
    if terminal["attempt_id"] != manifest.attempt_id:
        attempts = [RunManifest.from_dict(a) for a in semantic.get("attempts", [])]
        receipts = semantic.get("attempt_terminals", [])
        ids = [a.attempt_id for a in attempts]
        receipt_ids = [t["attempt_id"] for t in receipts]
        if (
            len(ids) != len(set(ids))
            or len(receipt_ids) != len(set(receipt_ids))
            or set(ids) != set(receipt_ids)
            or manifest.attempt_id not in ids
            or terminal["attempt_id"] not in ids
        ):
            raise TrainingQualificationError("delivery recovery requires complete Attempt history")
        scientific_fields = (
            "run_id",
            "seed",
            "source_sha",
            "image_digest",
            "recipe_sha256",
            "goal_slug",
            "goal_sha256",
            "goal_variant",
            "environment_sha256",
            "tracking",
            "modal",
            "recipe_slug",
            "recipe_overrides",
            "storage",
        )
        for attempt in attempts:
            if any(getattr(attempt, key) != getattr(manifest, key) for key in scientific_fields):
                raise TrainingQualificationError(
                    "delivery recovery changed the frozen Run contract"
                )
            if (
                attempt.attempt_id == manifest.attempt_id
                and attempt.to_dict() != manifest.to_dict()
            ):
                raise TrainingQualificationError("original Attempt history disagrees with the Run")
            if attempt.attempt_id != manifest.attempt_id:
                if attempt.compute.get("recovery_mode") != "drain-only":
                    raise TrainingQualificationError("audit permits only delivery-only recovery")
                if attempt.compute.get("checkpoint_eval_backend") != manifest.compute.get(
                    "checkpoint_eval_backend"
                ):
                    raise TrainingQualificationError(
                        "delivery recovery changed the evaluation mode"
                    )
                recovery_count += 1
        learning_terminal = next(t for t in receipts if t["attempt_id"] == manifest.attempt_id)
        if (
            next(t for t in receipts if t["attempt_id"] == terminal["attempt_id"]) != terminal
            or terminal["final_step"] != learning_terminal["final_step"]
        ):
            raise TrainingQualificationError("delivery recovery changed the learning boundary")
    elif any(a["attempt_id"] != manifest.attempt_id for a in semantic.get("attempts", [])):
        raise TrainingQualificationError(
            "terminal receipt does not cover the complete Attempt history"
        )
    if (
        manifest.tracking.get("backend") != "mlflow"
        or manifest.tracking.get("delivery") != "online"
    ):
        raise TrainingQualificationError("Mario campaign audit requires online MLflow")
    recipe = authority.recipe_document(manifest.recipe_sha256)
    config = recipe["recipe"]["train_config"]
    asset = manifest.modal.get("rom_asset_manifest")
    if not isinstance(asset, Mapping):
        raise TrainingQualificationError("Mario audit requires the frozen ROM asset binding")
    declared_environment_hash = environment_hash(environment_identity_from_train_config(config))
    resolved_environment = training_metadata(
        resolve_env_config(env_config_from_mapping(config)), rom_asset_manifest=asset
    )
    if (
        recipe["provenance"]["source_commit"] != manifest.source_sha
        or recipe["provenance"]["runtime"]["image_ref"] != manifest.image_digest
        or declared_environment_hash.removeprefix("sha256:") != manifest.environment_sha256
        or recipe["recipe"]["environment"] != resolved_environment["environment"]
        or recipe["recipe"]["environment_hash"] != resolved_environment["environment_hash"]
        or portable_rom_asset_identity(recipe["provenance"]["asset"])
        != portable_rom_asset_identity(asset)
        or config["effective_goal_contract_sha256"] != manifest.goal_sha256
        or validate_goal_variant_descriptor(recipe["recipe"]["goal_variant"])
        != manifest.goal_variant
    ):
        raise TrainingQualificationError(
            "stored recipe provenance disagrees with the immutable Run"
        )
    level = manifest.goal_slug.rsplit("/", 1)[-1]
    backend = config["training_backend"]
    if level == "Level8-4":
        task = config["task"]
        if (
            task["termination"].get("success") != ["game_complete"]
            or task["signals"].get("game_mode") != "game_mode"
            or task["events"].get("game_complete") != {
                "signal": "game_mode",
                "operation": "equals",
                "value": 2,
                "when": {"signal": "level", "value": [7, 3]},
            }
        ):
            raise TrainingQualificationError(
                "Level8-4 audit requires the final-stage game completion contract"
            )
    if (
        not re.fullmatch(r"SuperMarioBros-Nes-v0/Level[1-8]-[1-4]", manifest.goal_slug)
        or config.get("state") != level
        or config.get("states")
        or config.get("state_probs")
        or config.get("seed") != manifest.seed
        or config.get("state_archive")
        or config.get("initialization")
        or config.get("resume_checkpoint")
        or manifest.compute.get("resume_checkpoint")
        or backend["id"] != "gradlab.ppo"
        or backend["config"].get("initial_policy")
        or config.get("metrics_schema_version") != METRICS_SCHEMA_VERSION
        or config.get("checkpoint_eval_backend") != "none"
        or config.get("checkpoint_monitoring", {}).get("enabled", False)
        or EPISODE_METRIC_WINDOW_SIZE != 100
    ):
        raise TrainingQualificationError(
            "audit supports only fresh single canonical-start campaign PPO"
        )
    prefix = f"runs/{manifest.run_id}/attempts/"
    inventory = []
    total_bytes = 0
    scanned = 0
    for item in authority.control.iter_objects(prefix):
        scanned += 1
        if not item["key"].startswith(prefix):
            raise TrainingQualificationError("journal inventory escaped the selected Run")
        if scanned > 50000:
            raise TrainingQualificationError(
                "journal inventory exceeds the bounded campaign audit size"
            )
        if "/metric-segments/" in item["key"] and item["key"].endswith(".jsonl"):
            inventory.append(item)
            total_bytes += item["size"]
            if (
                len(inventory) > 20000
                or not 0 < item["size"] <= 8 * 1024 * 1024
                or total_bytes > 128 * 1024 * 1024
            ):
                raise TrainingQualificationError("journal exceeds the bounded campaign audit size")
    keys = [item["key"] for item in inventory]
    archive = drain.get("journal_archive") or {}
    inventory_digest = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
    if (
        archive.get("retention") != "durable"
        or archive.get("prefix") != prefix
        or archive.get("segment_count") != len(keys)
        or archive.get("inventory_sha256") != inventory_digest
    ):
        raise TrainingQualificationError("journal inventory disagrees with the terminal receipt")
    # Leave capacity for the admitted supervisor and existing observer on the
    # shared two-slot gateway. Audit reads must not fan out against that limit.
    payloads = {key: evidence_read("R2 journal", authority.control.get_bytes, key) for key in keys}
    if any(len(payloads[x["key"]]) != x["size"] for x in inventory):
        raise TrainingQualificationError("journal object changed during audit")
    cached = SimpleNamespace(iter_keys=lambda _: iter(keys), get_bytes=payloads.__getitem__)
    events = evidence_read("journal integrity", read_control_journal, cached, manifest.run_id)
    evidence_read("journal metrics", JournalHistory, events)
    high_water = int(drain.get("metric_segment_high_water") or 0)
    if (
        not events
        or events[-1]["event_seq"] != high_water
        or int(drain.get("service_remote_high_water_mark") or 0) < high_water
    ):
        raise TrainingQualificationError("journal and remote delivery receipts are incomplete")
    binding = evidence_read(
        "MLflow binding", authority.control.get_json, f"runs/{manifest.run_id}/metrics-binding.json"
    )
    if binding.get("run_id") != manifest.run_id or binding.get("backend") != "mlflow":
        raise TrainingQualificationError("MLflow binding disagrees with Run")
    if mlflow_client is None:
        from mlflow.tracking import MlflowClient

        mlflow_client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    remote = evidence_read("MLflow Run", mlflow_client.get_run, binding["service_run_id"])
    if (
        remote.data.tags.get(RUN_ID_TAG) != manifest.run_id
        or int(remote.data.metrics.get(ORCHESTRATION_EVENT_SEQUENCE, 0)) < high_water
    ):
        raise TrainingQualificationError(
            "MLflow identity or remote delivery watermark is unverified"
        )
    points = {}
    for event in events:
        if event["kind"] == "history" and event["source"] == "train":
            if recovery_count and (
                event["event_seq"] > int(learning_terminal["drain"]["metric_segment_high_water"])
                or event["step"] > int(learning_terminal["final_step"])
            ):
                raise TrainingQualificationError("delivery recovery contains new training history")
            point = points.setdefault(int(event["step"]), {})
            point.update(event["payload"])
    observations = []
    for step, point in points.items():
        fraction = point.get("train/success/min")
        count = point.get("train/episodes/count")
        successes = point.get(f"train/success/{level}/count")
        if fraction is None:
            continue
        if (
            count is None
            or successes is None
            or count < 100
            or int(count) != count
            or not 0 <= successes <= count
            or int(successes) != successes
            or not 0 <= fraction <= 1
            or abs(round(fraction * 100) - fraction * 100) > 1e-8
        ):
            raise TrainingQualificationError(
                "mature window lacks matching genuine cumulative episode counts"
            )
        observations.append(
            {
                "metric_step": step,
                "window_episodes": 100,
                "window_clears": round(fraction * 100),
                "cumulative_target_episodes": int(count),
                "cumulative_all_episodes": int(count),
                "cumulative_clears": int(successes),
            }
        )
    by_step = {o["metric_step"]: o for o in observations}
    for checkpoint in terminal["checkpoint_inventory"]:
        if (
            checkpoint["run_id"] != manifest.run_id
            or checkpoint["recipe_sha256"] != manifest.recipe_sha256
            or checkpoint["goal_sha256"] != manifest.goal_sha256
            or checkpoint["environment_sha256"] != manifest.environment_sha256
        ):
            raise TrainingQualificationError("checkpoint identity disagrees with the frozen Run")
        if checkpoint["step"] > learning_terminal["final_step"]:
            raise TrainingQualificationError("checkpoint exceeds the original learning boundary")
    candidates = [
        (by_step[c["step"]], c)
        for c in terminal["checkpoint_inventory"]
        if c["step"] in by_step and by_step[c["step"]]["window_clears"] >= 80
    ]
    result = {
        "run_id": manifest.run_id,
        "attempt_id": manifest.attempt_id,
        "delivery_attempt_id": terminal["attempt_id"],
        "drain_recovery_attempts": recovery_count,
        "goal_slug": manifest.goal_slug,
        "seed": manifest.seed,
        "source_sha": manifest.source_sha,
        "runtime_image_ref": manifest.image_digest,
        "recipe_sha256": manifest.recipe_sha256,
        "declared_environment_sha256": manifest.environment_sha256,
        "artifact_environment_sha256": resolved_environment["environment_hash"].removeprefix(
            "sha256:"
        ),
        "environment_materialization_verified": True,
        "rom_asset_identity_verified": True,
        "initialization": "fresh canonical start",
        "uses_sil": bool(backend["config"].get("sil", {}).get("enabled", False)),
        "terminal_state": terminal["state"],
        "stop_reason": learning_terminal["stop_reason"],
        "delivery_stop_reason": terminal["stop_reason"],
        "final_step": terminal["final_step"],
        "observed_at": time.time(),
        "resolved_train_config_sha256": canonical_json_sha256(config),
        "best_observed_window_clears": max((o["window_clears"] for o in observations), default=0),
        "journal_events_verified": high_water,
        "journal_segments_verified": len(inventory),
        "mlflow_run_id": binding["service_run_id"],
        "metrics_url": binding.get("service_url"),
        "mlflow_remote_high_water": int(remote.data.metrics[ORCHESTRATION_EVENT_SEQUENCE]),
        "resource_release_verified": True,
        "drain_complete": True,
        "qualified": bool(candidates),
        "audit_complete": True,
        "acceptance_claimed": False,
        "run_mutations_performed": False,
    }
    if candidates:
        observation, checkpoint = sorted(
            candidates, key=lambda pair: (-pair[0]["window_clears"], pair[1]["step"])
        )[0]
        selected_metrics = {
            "train/success/min": observation["window_clears"] / 100,
            "train/episodes/count": observation["cumulative_all_episodes"],
            f"train/success/{level}/count": observation["cumulative_clears"],
        }
        for key, expected in selected_metrics.items():
            history = evidence_read(
                "MLflow history", mlflow_client.get_metric_history, binding["service_run_id"], key
            )
            if not any(
                row.step == observation["metric_step"] and abs(row.value - expected) < 1e-9
                for row in history
            ):
                raise TrainingQualificationError(
                    "MLflow selected observation does not match retained journal"
                )
        digest = checkpoint["sha256"]
        if (
            not re.fullmatch("[0-9a-f]{64}", digest)
            or not 0 < checkpoint["size_bytes"] <= 256 * 1024 * 1024
        ):
            raise TrainingQualificationError(
                "selected checkpoint metadata exceeds the audited model contract"
            )
        key = f"runs/{manifest.run_id}/checkpoints/{checkpoint['step']}-{digest}/model.zip"
        if checkpoint["public_url"] != authority.models.public_url(key):
            raise TrainingQualificationError(
                "selected checkpoint URL disagrees with immutable identity"
            )
        if (
            evidence_read("R2 model header", authority.models.head, key)["size"]
            != checkpoint["size_bytes"]
        ):
            raise TrainingQualificationError("remote checkpoint size disagrees with receipt")

        def read_model():
            try:
                return authority.models.get_bytes(key)
            except ObjectReadInterrupted:
                # Retry only the interrupted body, within the same audit and route.
                return authority.models.get_bytes(key)

        body = evidence_read("R2 model", read_model)
        if len(body) != checkpoint["size_bytes"] or hashlib.sha256(body).hexdigest() != digest:
            raise TrainingQualificationError("remote checkpoint bytes disagree with receipt")
        result.update(
            observation=observation,
            selected_checkpoint=checkpoint,
            remote_model_sha256_verified=True,
            remote_model_size_bytes=len(body),
            mlflow_selected_observation_verified=True,
        )
    return result


def _scheduling_status(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return only the finalization evidence consumed by the shared queue."""
    result = {key: value[key] for key in (
        "schema_version", "run_id", "attempt_id", "shared_allocation", "completed",
        "attempt_finalized", "scientific_success",
    )}
    result["dstack"] = {key: value["dstack"].get(key) for key in (
        "coordinator_id", "project", "task", "status", "terminal",
    )}
    terminal = value.get("attempt_terminal")
    result["attempt_terminal"] = None if terminal is None else {
        "run_id": terminal.get("run_id"), "attempt_id": terminal.get("attempt_id"),
        "state": terminal.get("state"),
        "drain": {"complete": (terminal.get("drain") or {}).get("complete")},
    }
    return result


def cmd_status(args: argparse.Namespace) -> int:
    exit_code = 0
    if getattr(args, "audit_training", False) and getattr(args, "submission_key", None):
        raise ValueError("audit-training requires a Run ID")
    if getattr(args, "submission_key", None):
        if not args.goal_slug or not args.created_since:
            raise ValueError("submission lookup requires --goal-slug and --created-since")
        _, authority = _storage(repository_root())
        value = _submission_status(
            authority,
            submission_key=args.submission_key,
            goal_slug=args.goal_slug,
            created_since=args.created_since,
        )
    else:
        if getattr(args, "goal_slug", None) or getattr(args, "created_since", None):
            raise ValueError("goal-slug and created-since require submission-key")
        root = repository_root()
        value = _status(root, args.run_id)
        if (os.environ.get("GRADLAB_DIRECT_R2_SCHEDULING") == "1"
                and args.json and not getattr(args, "audit_training", False)):
            # Full histories can exceed the launcher's per-line output bound.
            value = _scheduling_status(value)
        if getattr(args, "audit_training", False):
            _, authority = _storage(root)
            try:
                value = _audit_training_run(authority, value)
            except TrainingQualificationError as exc:
                value = {
                    "run_id": args.run_id,
                    "qualified": False,
                    "audit_complete": False,
                    "reason": str(exc),
                    "run_mutations_performed": False,
                }
                if getattr(exc, "diagnostic_origin", None):
                    value["diagnostic_origin"] = exc.diagnostic_origin
                exit_code = 1
            except Exception as exc:
                value = {
                    "run_id": args.run_id,
                    "qualified": False,
                    "audit_complete": False,
                    "reason": f"audit evidence unavailable or invalid ({type(exc).__name__})",
                    "run_mutations_performed": False,
                }
                origin = _audit_error_origin(exc)
                if origin:
                    value["diagnostic_origin"] = origin
                exit_code = 1
    print(
        json.dumps(
            json_safe(value),
            indent=None if args.json else 2,
            sort_keys=True,
        )
    )
    return exit_code


def _follow_fingerprint(value: Mapping[str, Any]) -> str:
    stable = dict(value)
    semantic = dict(stable.get("semantic") or {})
    semantic.pop("observed_at", None)
    stable["semantic"] = semantic
    return canonical_json_text(json_safe(stable), ensure_ascii=True)


def _poll_status(
    root: Path,
    run_id: str,
    *,
    timeout: float,
    poll_seconds: float,
) -> Iterator[tuple[dict[str, Any], bool]]:
    deadline = time.monotonic() + timeout
    while True:
        value = _status(root, run_id)
        timed_out = time.monotonic() >= deadline
        yield value, timed_out
        if timed_out:
            return
        time.sleep(poll_seconds)


def _terminal_exit_code(value: Mapping[str, Any]) -> int:
    attempt_terminal = value.get("attempt_terminal")
    if not isinstance(attempt_terminal, Mapping):
        return 1
    return 0 if str(attempt_terminal.get("state") or "") in {"succeeded", "stopped"} else 1


def _follow_run(
    root: Path,
    run_id: str,
    *,
    timeout: float,
    poll_seconds: float,
    json_events: bool = False,
    terminal_exit_status: bool = False,
    pretty: bool = False,
) -> int:
    previous = ""
    for value, timed_out in _poll_status(
        root,
        run_id,
        timeout=timeout,
        poll_seconds=poll_seconds,
    ):
        fingerprint = _follow_fingerprint(value)
        if fingerprint != previous:
            event = (
                {"event": "terminal" if value["completed"] else "status", **value}
                if json_events
                else value
            )
            encoded = (
                json.dumps(json_safe(event), indent=2, sort_keys=True, ensure_ascii=True)
                if pretty else canonical_json_text(json_safe(event), ensure_ascii=True)
            )
            print(encoded, flush=True)
            previous = fingerprint
        if value["completed"]:
            return _terminal_exit_code(value) if terminal_exit_status else 0
        if timed_out:
            if json_events:
                print(
                    canonical_json_text(
                        {
                            "schema_version": 1,
                            "event": "follow_timeout",
                            "run_id": run_id,
                            "timeout_seconds": timeout,
                        },
                        ensure_ascii=True,
                    ),
                    flush=True,
                )
            return 1
    raise AssertionError("status poller ended without completion or timeout")


def cmd_follow(args: argparse.Namespace) -> int:
    return _follow_run(
        repository_root(),
        args.run_id,
        timeout=float(args.timeout),
        poll_seconds=float(args.poll_seconds),
        **({"pretty": True} if getattr(args, "pretty", False) else {}),
    )


def cmd_wait(args: argparse.Namespace) -> int:
    root = repository_root()
    for value, timed_out in _poll_status(
        root,
        args.run_id,
        timeout=float(args.timeout),
        poll_seconds=2.0,
    ):
        reached = (
            value["completed"]
            if args.until == "terminal"
            else str(value["dstack"]["status"]).lower() in {"running", "pulling"}
        )
        if reached:
            print(json.dumps(json_safe(value), sort_keys=True))
            return 0
        if timed_out:
            print(json.dumps(json_safe(value), sort_keys=True))
            return 1
    raise AssertionError("status poller ended without completion or timeout")


def cmd_cancel(args: argparse.Namespace) -> int:
    root = repository_root()
    _storage_config, authority = _storage(root)
    state = authority.semantic_state(args.run_id)
    attempt = _latest_attempt(state)
    if _latest_attempt_terminal(state) is not None:
        raise RuntimeError("cannot cancel an attempt that already has a terminal receipt")
    task_name = str(attempt["compute"]["dstack_task"])
    if args.abort and attempt["compute"].get("shared_training"):
        raise ValueError("A shared dstack task cannot be aborted through an individual Run")
    request = authority.request_cancel(
        run_id=args.run_id,
        attempt_id=str(attempt["attempt_id"]),
    )
    if args.abort:
        backend, _binding = _dstack_backend_for_attempt(root, authority, attempt)
        backend.cancel(task_name, abort=True)
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "attempt_id": attempt["attempt_id"],
                "dstack_task": task_name,
                "cancel_requested": True,
                "cancel_requested_at": request["requested_at"],
                "abort": bool(args.abort),
                "dstack_cancel_sent": bool(args.abort),
            },
            sort_keys=True,
        )
    )
    return 0


def _project_reconciled_terminal(
    manifest: RunManifest,
    receipt: TerminalReceipt,
    *,
    authority: RunAuthority | None = None,
) -> bool:
    tracking = manifest.tracking or {"backend": "wandb", "delivery": "online"}
    if tracking["delivery"] == "local_only":
        return False
    if tracking["backend"] == "mlflow":
        from mlflow.tracking import MlflowClient
        from gradlab.mlflow_delivery import MlflowDelivery, RUN_ID_TAG
        from gradlab.mlflow_tls import private_mlflow_ca_context

        if authority is None:
            raise RuntimeError("MLflow reconciliation requires the existing Run binding")
        binding = authority.control.get_json_optional(f"runs/{manifest.run_id}/metrics-binding.json")
        uri = _preflight_mlflow_service_uri(str(os.environ.get("MLFLOW_TRACKING_URI") or ""))
        validate_mlflow_access(uri, tracking)
        if (
            not isinstance(binding, Mapping)
            or binding.get("schema_version") != 1
            or binding.get("run_id") != manifest.run_id
            or binding.get("backend") != "mlflow"
            or not re.fullmatch(r"[0-9a-f]{32}", str(binding.get("service_run_id") or ""))
            or str(binding.get("service_url") or "").split("/#/", 1)[0].rstrip("/") != uri.rstrip("/")
        ):
            raise RuntimeError("MLflow reconciliation binding is missing or differs from the frozen Run")
        with private_mlflow_ca_context():
            client = MlflowClient(tracking_uri=uri)
            bound = client.get_run(binding["service_run_id"])
            if bound.data.tags.get(RUN_ID_TAG) != manifest.run_id:
                raise RuntimeError("MLflow reconciliation Run identity differs from its binding")
            delivery = MlflowDelivery(
                client, run_id=binding["service_run_id"], gradlab_run_id=manifest.run_id,
                created_at_ms=int(parse_utc_datetime(manifest.created_at).timestamp() * 1000),
                tracking_uri=uri, experiment_id=str(bound.info.experiment_id),
            )
            delivery.publish_terminal(state=receipt.state, reason=receipt.stop_reason, timeout_seconds=300)
            delivery.finish_projection(timeout_seconds=300)
        return True
    startup_without_run = (
        receipt.stop_reason == "supervisor_startup_failure"
        and receipt.final_step == 0
        and not receipt.checkpoint_inventory
    )
    projector = WandbProjector.resume(
        {
            "wandb_run_id": manifest.run_id,
            "wandb_entity": manifest.wandb["entity"],
            "wandb_project": manifest.wandb["project"],
            "wandb_mode": "online",
            "wandb_display_name": manifest.wandb.get("display_name"),
            "wandb_group": manifest.wandb.get("group"),
            "metrics_schema_version": METRICS_SCHEMA_VERSION,
        },
        allow_create=startup_without_run,
        update_finish_state=True,
    )
    try:
        publish_terminal_summary(projector.run, receipt)
    finally:
        projector.close(
            timeout_seconds=300,
            exit_code=0 if receipt.state in {"succeeded", "stopped"} else 1,
        )
    return True


def cmd_reconcile(args: argparse.Namespace) -> int:
    root = repository_root()
    _storage_config, authority = _storage(root)
    state = authority.semantic_state(args.run_id)
    manifest = _reconciliation_manifest(_latest_attempt(state))
    backend, _binding = _dstack_backend_for_attempt(root, authority, manifest.to_dict())
    task = backend.status(str(manifest.compute["dstack_task"]))
    if not task.terminal:
        raise RuntimeError("cannot reconcile while the dstack task is active")
    lease = authority.acquire_lease(
        run_id=manifest.run_id,
        attempt_id=manifest.attempt_id,
        holder_id=f"operator-reconcile-{os.getpid()}",
    )
    created = False
    try:
        state = authority.semantic_state(args.run_id)
        existing = _latest_attempt_terminal(state)
        if existing is None:
            checkpoints = [
                dict(row)
                for row in ((state.get("public_index") or {}).get("checkpoints") or [])
                if isinstance(row, Mapping)
            ]
            final_step = max(
                (int(row.get("step") or 0) for row in checkpoints),
                default=0,
            )
            receipt = _record_terminal_task_without_receipt(
                authority,
                manifest,
                task,
                writer_lease=lease,
                stop_reason=str(args.stop_reason),
                final_step=final_step,
                checkpoint_inventory=tuple(checkpoints),
                evidence_sha256=tuple(args.evidence_sha256 or ()),
            )
            created = True
        else:
            receipt = TerminalReceipt.from_dict(existing)
            if receipt.attempt_id != manifest.attempt_id:
                raise RuntimeError("latest attempt terminal belongs to another attempt")
        service_projected = _project_reconciled_terminal(manifest, receipt, authority=authority)
    finally:
        authority.release_lease(lease)
    output = {
        "run_id": manifest.run_id,
        "attempt_id": manifest.attempt_id,
        "dstack_task": task.name,
        "dstack_status": task.status,
        "terminal_created": created,
        "state": receipt.state,
        "stop_reason": receipt.stop_reason,
        "final_step": receipt.final_step,
        "tracking_backend": (manifest.tracking or {"backend": "wandb"})["backend"],
        "service_projected": service_projected,
        "wandb_projected": service_projected and (manifest.tracking or {"backend": "wandb"})["backend"] == "wandb",
    }
    print(
        json.dumps(output, sort_keys=True)
        if args.json
        else (
            f"reconciled run={manifest.run_id} attempt={manifest.attempt_id} "
            f"state={receipt.state} reason={receipt.stop_reason}"
        )
    )
    return 0


def cmd_fault_test(args: argparse.Namespace) -> int:
    launch_args = argparse.Namespace(
        recipe_file=Path("experiments/goals/VizdoomBasic-v1/recipes/ppo.yaml"),
        seed=17,
        run_description=(
            "Non-production bounded local-fleet learner-supervision fault fixture; "
            f"mode={args.mode}."
        ),
        recipe_overrides=[],
        checkpoint_eval_backend="none",
        submission_key="supervision-fault-fixture-v1",
        compute="local",
        target=args.target,
        max_price=None,
        max_cost_usd=None,
        allow_on_demand=False,
        max_duration=120,
        rom_path=None,
        runtime_image_ref_file=args.runtime_image_ref_file,
        image_workflow=args.image_workflow,
        image_artifact=args.image_artifact,
        image_branch=args.image_branch,
        existing_runtime_only=bool(args.existing_runtime_only),
        runtime_readiness_timeout=args.runtime_readiness_timeout,
        supervision_fault_fixture=str(args.mode),
        follow=False,
        json=bool(args.json),
    )
    return cmd_launch(launch_args)


def cmd_logs(args: argparse.Namespace) -> int:
    root = repository_root()
    _storage_config, authority = _storage(root)
    attempt = _latest_attempt(authority.semantic_state(args.run_id))
    backend, _binding = _dstack_backend_for_attempt(root, authority, attempt)
    text = backend.logs(
        str(attempt["compute"]["dstack_task"]),
        since=args.since,
    )
    lines = text.splitlines()
    if attempt["compute"].get("shared_training"):
        prefix = f"[{args.run_id}] "
        lines = [line.split(prefix, 1)[1] for line in lines if prefix in line]
    if args.tail > 0:
        lines = lines[-args.tail :]
    print("\n".join(lines))
    return 0


def _manifest_only_submission(
    authority: RunAuthority,
    run_id: str,
    *,
    quiet_seconds: float = QUIESCENCE_SECONDS,
) -> RunManifest:
    state = authority.semantic_state(run_id)
    manifest_document = state.get("manifest")
    attempts = list(state.get("attempts") or [])
    if not isinstance(manifest_document, dict) or len(attempts) != 1:
        raise RuntimeError("resume-submit requires exactly one canonical and one attempt manifest")
    if dict(attempts[0]) != manifest_document:
        raise RuntimeError("canonical and attempt manifests do not match")
    if any(
        (
            state.get("terminal") is not None,
            state.get("promotion") is not None,
            state.get("public_index") is not None,
            bool(state.get("attempt_terminals")),
            int(state.get("eval_intents") or 0) > 0,
            int(state.get("eval_results") or 0) > 0,
            int(state.get("verified_eval_results") or 0) > 0,
        )
    ):
        raise RuntimeError("run has progressed beyond a manifest-only launch")
    manifest = RunManifest.from_dict(manifest_document)
    prefix = authority.run_prefix(run_id)
    allowed_control_keys = {
        f"{prefix}/manifest.json",
        f"{prefix}/attempts/{manifest.attempt_id}/manifest.json",
        authority.coordinator_binding_key(manifest.run_id, manifest.attempt_id),
    }
    control_keys = set(authority.control.iter_keys(prefix))
    if manifest.compute.get("direct_r2"):
        # A scoped worker cannot read the global recipe catalog. Launch stages
        # exactly one copy under the Run prefix before creating the manifests.
        recipe_key = authority.scoped_recipe_document_key(run_id, manifest.recipe_sha256)
        if recipe_key not in control_keys or (
            hashlib.sha256(authority.control.get_bytes(recipe_key)).hexdigest()
            != manifest.recipe_sha256
        ):
            raise RuntimeError("Missing or mismatched staged direct R2 recipe")
        allowed_control_keys.add(recipe_key)
    unexpected_control_keys = sorted(control_keys - allowed_control_keys)
    if unexpected_control_keys:
        raise RuntimeError(
            "run has control state beyond its manifests: " + ", ".join(unexpected_control_keys)
        )
    if next(authority.evaluation.iter_keys(prefix), None) is not None:
        raise RuntimeError("run has evaluation state and cannot resume submission")
    if next(authority.models.iter_keys(prefix), None) is not None:
        raise RuntimeError("run has public model state and cannot resume submission")
    created_at = parse_utc_datetime(str(manifest.created_at))
    quiet_for = (datetime.now(UTC) - created_at).total_seconds()
    if quiet_for < quiet_seconds:
        raise RuntimeError("manifest-only launch has not reached the 30-second quiescence interval")
    return manifest


def _dedicated_submission_key(manifest: RunManifest) -> str:
    return f"runs/{manifest.run_id}/attempts/{manifest.attempt_id}/direct-r2-submission.json"


def _submit_dedicated_direct_r2(
    manifest: RunManifest, manifest_uri: str, storage: RunStorageConfig,
    authority: RunAuthority, backend: DstackBackend,
) -> DstackTask:
    from gradlab.direct_r2_access import DELIVERY_MARGIN_SECONDS, check_duration, issue, secret_ref

    if (
        manifest.compute.get("shared_training")
        or backend.environment.get("GRADLAB_DIRECT_R2_SCHEDULING") != "1"
        or backend.environment.get("GRADLAB_DIRECT_R2_DEDICATED") != "1"
    ):
        raise OperatorConfigurationError("Dedicated direct R2 submission requires the approved Runvault operator")
    request = _task_request(manifest, manifest_uri=manifest_uri)
    request.validate()
    duration = request.compute.bounded_duration_seconds
    check_duration(duration)
    check_duration(duration + DELIVERY_MARGIN_SECONDS)
    grant = issue(manifest, storage, duration)
    # One claim per Attempt. A lost coordinator acknowledgement cannot cause
    # a second apply, including from concurrent resume-submit callers.
    authority.control.put_json(
        _dedicated_submission_key(manifest),
        {"task": request.task_name, "manifest_sha256": canonical_json_sha256(manifest.to_dict())},
        create_only=True,
    )
    ref = secret_ref(manifest.attempt_id)
    backend.environment[ref] = grant
    try:
        return backend.submit(request)
    finally:
        backend.environment.pop(ref, None)


def cmd_submit_shared(args: argparse.Namespace) -> int:
    from gradlab.dstack_backend import render_shared_task_config
    from gradlab.dstack_backend import SharedTraining, validate_allocation_id
    from gradlab.direct_r2_access import DELIVERY_MARGIN_SECONDS, check_duration, issue, issuer_command, secret_ref
    from gradlab.training_vault import selected

    allocation = validate_allocation_id(args.allocation)
    if not selected():
        raise OperatorConfigurationError("Shared submission requires the approved training Vault route")
    root = repository_root()
    storage, authority = _storage(root)
    run_ids = [_require_run_id(value) for value in args.run]
    if len(run_ids) < 2 or len(set(run_ids)) != len(run_ids):
        raise ValueError("Shared submission requires distinct, staged Runs")
    manifests = [
        _manifest_only_submission(authority, run_id, quiet_seconds=0) for run_id in run_ids
    ]
    first = manifests[0]
    direct_r2 = "direct_r2" in first.compute
    if direct_r2:
        issuer_command()
    policy = SharedTraining.from_document(first.compute.get("shared_training"))
    if any(
        manifest.compute.get("shared_training") != policy.document()
        or manifest.compute.get("dstack_task") != allocation
        or manifest.source_sha != first.source_sha
        or manifest.compute.get("runtime_input_sha256") != first.compute.get("runtime_input_sha256")
        or ("direct_r2" in manifest.compute) != direct_r2
        for manifest in manifests
    ):
        raise ValueError("Each Attempt must bind the same allocation, policy, source and runtime")
    backend, first_binding = _dstack_backend_for_attempt(root, authority, first.to_dict())
    requests = []
    for manifest in manifests:
        binding = authority.coordinator_binding(manifest.run_id, manifest.attempt_id)
        if (binding.coordinator_id, binding.project, binding.target) != (
            first_binding.coordinator_id, first_binding.project, first_binding.target
        ):
            raise ValueError("Shared Attempts must bind the same coordinator and local fleet")
        if (parse_utc_datetime(manifest.created_at).timestamp()
                + int(manifest.compute["selected"]["max_duration_seconds"]) <= time.time()):
            raise RuntimeError("A staged shared Attempt has exhausted its whole-task bound")
        request = _task_request(
            manifest,
            manifest_uri=authority.control.uri(f"runs/{manifest.run_id}/manifest.json"),
        )
        if direct_r2:
            check_duration(request.compute.bounded_duration_seconds)
        else:
            expires = parse_utc_datetime(str(manifest.compute["agent_vault"]["expires_at"]))
            if expires.timestamp() <= time.time() + request.compute.bounded_duration_seconds + 300:
                raise RuntimeError("A staged worker session cannot cover its finite task bound")
        requests.append(request)
    render_shared_task_config(requests, policy=policy)
    try:
        backend.status(allocation)
    except KeyError:
        pass
    else:
        raise RuntimeError("Shared dstack task already exists; follow its member Runs")

    # This create-only reservation is the one submission claim. A lost
    # acknowledgement must never permit a second apply.
    authority.control.put_json(
        f"shared-training/{allocation}.json",
        {
            "schema_version": 1,
            "allocation": allocation,
            "coordinator_id": first_binding.coordinator_id,
            "project": first_binding.project,
            "target": first_binding.target,
            "image": first.image_digest,
            "policy": policy.document(),
            "members": [
                {"run_id": manifest.run_id, "attempt_id": manifest.attempt_id,
                 "manifest_sha256": canonical_json_sha256(manifest.to_dict())}
                for manifest in manifests
            ],
        },
        create_only=True,
    )
    if direct_r2:
        task_duration = max(request.compute.bounded_duration_seconds for request in requests)
        for manifest in manifests:
            backend.environment[secret_ref(manifest.attempt_id)] = issue(manifest, storage, task_duration)
    task = backend.submit_shared(requests, policy=policy)
    receipt = {"allocation": task.name, "status": task.status, "runs": run_ids}
    if direct_r2:
        receipt["observation"] = {
            "coordinator_id": first_binding.coordinator_id,
            "project": first_binding.project,
            "not_after": int(time.time()) + task_duration + DELIVERY_MARGIN_SECONDS,
        }
    print(json.dumps(receipt))
    return 0


def cmd_retire_direct_r2(args: argparse.Namespace) -> int:
    from gradlab.direct_r2_access import secret_ref

    root = repository_root()
    _, authority = _storage(root)
    run_id = _require_run_id(args.run_id)
    state = authority.semantic_state(run_id)
    attempt = _latest_attempt(state)
    if args.attempt is not None and attempt.get("attempt_id") != args.attempt:
        raise ValueError("The latest Attempt differs from the requested cleanup scope")
    ref = secret_ref(str(attempt["attempt_id"]))
    if attempt["compute"].get("direct_r2") != {"secret_ref": ref}:
        raise ValueError("Run has no direct R2 worker credential reference")
    backend, _ = _dstack_backend_for_attempt(root, authority, attempt)
    if not backend.status(str(attempt["compute"]["dstack_task"])).terminal:
        raise ValueError("Cannot retire direct R2 credentials until the dstack task releases")
    backend.remove_direct_r2_secret(ref)
    projected = authority._schedule_goal_catalog_projection(
        str(attempt["goal_slug"]), event_id=f"direct-r2-{attempt['attempt_id']}",
    )
    print(json.dumps({"run_id": run_id, "retired": True, "catalog_projected": projected}))
    return 0


def cmd_resume_submit(args: argparse.Namespace) -> int:
    root = repository_root()
    storage, authority = _storage(root)
    manifest = _manifest_only_submission(authority, args.run_id)
    if manifest.compute.get("shared_training"):
        raise ValueError("Submit a staged shared Attempt through its allocation")
    if os.environ.get("GRADLAB_DIRECT_R2_DEDICATED") == "1" and "direct_r2" not in manifest.compute:
        raise ValueError("This operator can only resume a dedicated direct R2 submission")
    checkpoint_eval_backend = run_checkpoint_eval_backend(manifest)
    required = _required_operator_environment(checkpoint_eval_backend, manifest.tracking)
    missing = [name for name in required if not str(os.environ.get(name) or "").strip()]
    if missing:
        raise OperatorConfigurationError(
            "operator environment is incomplete; missing " + ", ".join(sorted(missing))
        )
    dstack_backend, binding = _dstack_backend_for_attempt(
        root,
        authority,
        manifest.to_dict(),
    )
    dstack_backend.preflight()
    task_name = str(manifest.compute["dstack_task"])
    try:
        existing = dstack_backend.status(task_name)
    except KeyError:
        existing = None
    if existing is not None:
        raise RuntimeError(f"dstack task already exists with status {existing.status}: {task_name}")
    manifest_uri = authority.control.uri(f"runs/{args.run_id}/manifest.json")
    if manifest.compute.get("direct_r2"):
        task = _submit_dedicated_direct_r2(manifest, manifest_uri, storage, authority, dstack_backend)
    else:
        task = dstack_backend.submit(_task_request(manifest, manifest_uri=manifest_uri))
    output = {
        "schema_version": 1,
        "run_id": manifest.run_id,
        "attempt_id": manifest.attempt_id,
        "dstack": {
            "coordinator_id": binding.coordinator_id,
            "project": task.project,
            "task": task.name,
            "status": task.status,
        },
        "compute": {
            "selected": dict(manifest.compute["selected"]),
            "offer": manifest.compute.get("selected_offer"),
        },
        "source_sha": manifest.source_sha,
        "image_digest": manifest.image_digest,
        "runtime_input_sha256": manifest.compute["runtime_input_sha256"],
        "runtime_build_source_sha": manifest.compute["runtime_build_source_sha"],
        "tracking": manifest.tracking,
        "metrics_url": manifest.wandb.get("url"),
        "wandb_url": manifest.wandb.get("url"),
        "public_run_index_url": authority.models.public_url(f"runs/{manifest.run_id}/index.json"),
        "resumed_submission": True,
    }
    print(
        json.dumps(json_safe(output), sort_keys=True)
        if args.json
        else (
            f"run={manifest.run_id} task={task.name} "
            f"compute={manifest.compute['selected']['kind']} "
            f"image={manifest.image_digest} "
            f"tracking={(manifest.tracking or {}).get('backend', 'wandb')}/"
            f"{(manifest.tracking or {}).get('delivery', 'online')} "
            f"tracking_sources={((manifest.tracking or {}).get('sources') or {}).get('backend', 'legacy')},"
            f"{((manifest.tracking or {}).get('sources') or {}).get('delivery', 'legacy')} "
            f"index={output['public_run_index_url']}"
        )
    )
    return 0


def _lease_expiry(authority: RunAuthority, run_id: str) -> datetime | None:
    value = authority.control.get_json_optional(f"runs/{run_id}/writer-lease.json")
    if value is None:
        return None
    return parse_utc_datetime(str(value["expires_at"]))


def cmd_retry(args: argparse.Namespace) -> int:
    root = repository_root()
    storage, authority = _storage(root)
    state = authority.semantic_state(args.run_id)
    if state.get("terminal") is not None:
        raise RuntimeError("a scientifically successful run must not be retried")
    previous = _latest_attempt(state)
    previous_manifest = RunManifest.from_dict(previous)
    direct_r2 = "direct_r2" in previous_manifest.compute
    dedicated = os.environ.get("GRADLAB_DIRECT_R2_DEDICATED") == "1"
    if dedicated and not direct_r2:
        raise ValueError("This operator can only retry dedicated direct R2 Attempts")
    if direct_r2 and (previous_manifest.compute.get("shared_training") or not dedicated):
        raise ValueError("Retry requires the approved dedicated direct R2 operator")
    if direct_r2 and getattr(args, "repair_runtime", False):
        raise ValueError("Direct R2 retry requires the original training image")
    attempt_terminal = _latest_attempt_terminal(state)
    dstack_backend, previous_binding = _dstack_backend_for_attempt(root, authority, previous)
    try:
        previous_task = dstack_backend.status(str(previous["compute"]["dstack_task"]))
    except KeyError:
        previous_task = None
    expiry = _lease_expiry(authority, args.run_id)
    if expiry is not None and expiry > datetime.now(UTC):
        raise RuntimeError(f"the previous writer lease has not expired: {expiry.isoformat()}")
    if previous_task is None and attempt_terminal is None:
        if direct_r2 and authority.control.get_json_optional(_dedicated_submission_key(previous_manifest)) is not None:
            raise RuntimeError("Dedicated submission acknowledgement is uncertain; reconcile the Attempt")
        if previous_manifest.compute.get("shared_training") and authority.control.get_json_optional(
            f"shared-training/{previous_manifest.compute['dstack_task']}.json"
        ) is not None:
            raise RuntimeError("Shared submission acknowledgement is uncertain; reconcile the allocation")
        created_at = parse_utc_datetime(str(previous_manifest.created_at))
        if (datetime.now(UTC) - created_at).total_seconds() < QUIESCENCE_SECONDS:
            raise RuntimeError(
                "not-found attempt has not reached the 30-second quiescence interval"
            )
        _record_pre_submit_failure(authority, previous_manifest)
        state = authority.semantic_state(args.run_id)
        attempt_terminal = _latest_attempt_terminal(state)
    if previous_task is None and (
        attempt_terminal is None
        or str(attempt_terminal.get("stop_reason") or "") != "pre_submit_failure"
    ):
        raise RuntimeError(
            "the previous dstack task is not found without typed pre-submit evidence"
        )
    if previous_task is not None and previous_task.terminal and attempt_terminal is None:
        reconcile_lease = authority.acquire_lease(
            run_id=previous_manifest.run_id,
            attempt_id=previous_manifest.attempt_id,
            holder_id=f"operator-reconcile-{os.getpid()}",
        )
        try:
            _record_terminal_task_without_receipt(
                authority,
                previous_manifest,
                previous_task,
                writer_lease=reconcile_lease,
            )
        finally:
            authority.release_lease(reconcile_lease)
        state = authority.semantic_state(args.run_id)
        attempt_terminal = _latest_attempt_terminal(state)
    _require_retryable_attempt_terminal(attempt_terminal)
    if previous_task is not None and (
        previous_task.status.lower().replace("_", "-") not in TERMINAL_DSTACK_STATUSES
    ):
        raise RuntimeError("the previous dstack attempt must be terminal before retry")
    time.sleep(QUIESCENCE_SECONDS)
    attempt_id = new_attempt_id()
    task_name = _task_name(args.run_id, attempt_id, initial=False)
    compute = dict(previous["compute"])
    compute.pop("shared_training", None)
    compute["dstack_task"] = task_name
    request_compute = _bound_retry_compute_request(
        compute,
        binding_target=previous_binding.target,
    )
    compute["request"] = request_compute
    compute["dstack_project"] = dstack_backend.project
    compute["dstack_coordinator_id"] = previous_binding.coordinator_id
    compute["coordinator_binding_basis"] = "retry-preserved"
    from gradlab.training_vault import WORKER_CAPABILITY, worker_context

    vault_context = worker_context()
    if direct_r2:
        from gradlab.direct_r2_access import check_duration, secret_ref

        check_duration(compute["selected"]["max_duration_seconds"])
        if previous_task is not None:
            dstack_backend.remove_direct_r2_secret(secret_ref(previous_manifest.attempt_id))
        compute["direct_r2"] = {"secret_ref": secret_ref(attempt_id)}
    elif vault_context is not None:
        compute["agent_vault"] = vault_context
        dstack_backend.environment[vault_context["secret_ref"]] = os.environ[WORKER_CAPABILITY]
        dstack_backend.sync_project_secrets((vault_context["secret_ref"],))
    elif "agent_vault" in compute:
        raise RuntimeError("A Vault attempt requires a fresh worker session for retry")
    selected_compute = ComputeRequest(**dict(compute["selected"]))
    selected_compute.validate()
    selected_offer = compute.get("selected_offer")
    compute["selected"] = selected_compute.as_manifest()
    compute["selected_offer"] = selected_offer
    public_checkpoints = list((state.get("public_index") or {}).get("checkpoints") or [])
    learner_finished = any(
        str(row.get("purpose") or "") == "final"
        for row in public_checkpoints
        if isinstance(row, dict)
    )
    if learner_finished:
        compute["recovery_mode"] = "drain-only"
    else:
        compute["recovery_mode"] = "resume-training"
    manifest = replace(
        RunManifest.from_dict(previous),
        attempt_id=attempt_id,
        created_at=utc_now(),
        compute=compute,
    )
    if bool(getattr(args, "repair_runtime", False)):
        checkpoint_eval_backend = run_checkpoint_eval_backend(previous_manifest)
        source_sha = clean_git_source_sha(root)
        branch = current_git_branch(root)
        release = runtime_release_from_args(
            args,
            repo_root=root,
            wait_for_modal=checkpoint_eval_backend == "modal",
        )
        if release.source_sha != source_sha:
            raise RuntimeError("repair runtime source does not match committed HEAD")
        goal_path = root / "experiments" / "goals" / manifest.goal_slug / "_goal.yaml"
        recipe_path = goal_path.parent / "recipes" / f"{manifest.recipe_slug}.yaml"
        repaired_documents = compose_resolved_train_documents(
            goal_path,
            recipe_path,
            recipe_overrides=manifest.recipe_overrides,
            prepare_materialized=partial(
                prepare_checkpoint_eval_mode,
                checkpoint_eval_backend=checkpoint_eval_backend,
            ),
            source_sha=source_sha,
        )
        document = repaired_documents.effective
        if str(document["train_config"]["effective_goal_contract_sha256"]) != manifest.goal_sha256:
            raise RuntimeError("repair runtime changed the effective goal contract")
        if str(document["environment_hash"]).removeprefix("sha256:") != manifest.environment_sha256:
            raise RuntimeError("repair runtime changed the environment contract")
        repaired_goal_variant = (
            dict(document["goal_variant"]) if manifest.goal_variant is not None else None
        )
        asset = _manifest_rom_asset(manifest.modal)
        vizdoom_iwad = _manifest_vizdoom_iwad(manifest.modal)
        contract_document = _bind_launch_contract(
            document,
            asset=asset,
            vizdoom_iwad=vizdoom_iwad,
            checkpoint_eval_backend=checkpoint_eval_backend,
        )
        base_contract_document = _bind_launch_contract(
            repaired_documents.base,
            asset=asset,
            vizdoom_iwad=vizdoom_iwad,
            checkpoint_eval_backend=checkpoint_eval_backend,
        )
        portable_recipe = build_recipe_document(
            contract_document,
            repo_root=root,
            source_commit=source_sha,
            run_description=manifest.run_description,
            seed=manifest.seed,
            runtime_image_ref=release.runtime_image_ref,
            base_materialized_recipe=base_contract_document,
            canonical_goal=repaired_documents.canonical_goal,
        )
        repaired_recipe_sha256 = canonical_json_sha256(portable_recipe)
        authority.put_recipe_document(
            portable_recipe,
            expected_sha256=repaired_recipe_sha256,
        )
        compute.update(
            {
                "source_branch": branch,
                "runtime_workflow_run_id": release.workflow_run_id,
                "runtime_input_sha256": release.runtime_input_sha256,
                "runtime_working_directory": TRAIN_SOURCE_DIRECTORY,
                "runtime_build_source_sha": release.runtime_build_source_sha,
            }
        )
        modal = {
            **manifest.modal,
            "app_name": str(release.modal_app_name or ""),
            "deployment_source_sha": source_sha,
        }
        manifest = replace(
            manifest,
            source_sha=source_sha,
            image_digest=release.runtime_image_ref,
            recipe_sha256=repaired_recipe_sha256,
            compute=compute,
            modal=modal,
            goal_variant=repaired_goal_variant,
        )
    manifest.validate()
    manifest_key = f"runs/{args.run_id}/attempts/{attempt_id}/manifest.json"
    manifest_uri = authority.control.uri(manifest_key)
    task_request = _task_request(manifest, manifest_uri=manifest_uri)
    task_request.validate()
    authority.create_attempt_manifest(manifest)
    if vault_context is not None:
        print(json.dumps({"event": "vault_session_bound", "run_id": args.run_id, "attempt_id": attempt_id}), flush=True)
    try:
        if direct_r2:
            task = _submit_dedicated_direct_r2(manifest, manifest_uri, storage, authority, dstack_backend)
        else:
            task = dstack_backend.submit(task_request)
    except Exception:
        if not direct_r2:
            try:
                dstack_backend.status(task_name)
            except KeyError:
                _record_pre_submit_failure(authority, manifest)
        raise
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "attempt_id": attempt_id,
                "retried_from_attempt_id": previous["attempt_id"],
                "dstack_task": task.name,
                "recovery_mode": compute.get("recovery_mode", "resume-training"),
            },
            sort_keys=True,
        )
    )
    return 0


def cmd_certify(args: argparse.Namespace) -> int:
    from gradlab.lifecycle_certification import (
        DEFAULT_SCENARIOS,
        SCENARIOS,
        preserve_failure_bundle,
        replay_simulated_certification,
        run_simulated_certification,
    )
    from gradlab.local_paths import default_runs_dir

    if args.list_scenarios:
        for name in SCENARIOS:
            print(name)
        return 0
    selected = tuple(args.scenario or DEFAULT_SCENARIOS)
    if args.artifacts_dir is not None:
        artifact_root = args.artifacts_dir.resolve()
        if artifact_root.exists() and any(artifact_root.iterdir()):
            raise ValueError(f"--artifacts-dir must be empty: {artifact_root}")
        artifact_root.mkdir(parents=True, exist_ok=True)
        if args.replay is not None:
            report = replay_simulated_certification(
                args.replay,
                artifact_root=artifact_root,
            )
        else:
            report = run_simulated_certification(
                scenarios=selected,
                artifact_root=artifact_root,
            )
        failure_bundle: Path | None = artifact_root if report["status"] == "failed" else None
    else:
        with tempfile.TemporaryDirectory(prefix="gradlab-tier1-cli-") as temporary:
            artifact_root = Path(temporary)
            if args.replay is not None:
                report = replay_simulated_certification(
                    args.replay,
                    artifact_root=artifact_root,
                )
            else:
                report = run_simulated_certification(
                    scenarios=selected,
                    artifact_root=artifact_root,
                )
            failure_bundle = None
            if report["status"] == "failed":
                destination = (
                    default_runs_dir()
                    / "certification"
                    / f"failure-{str(report['report_sha256'])[:16]}"
                )
                if destination.exists():
                    failure_bundle = destination
                else:
                    failure_bundle = preserve_failure_bundle(
                        artifact_root,
                        destination,
                    )
    output = {
        "report": report,
        "failure_bundle": str(failure_bundle) if failure_bundle is not None else None,
    }
    if args.json:
        print(json.dumps(output, sort_keys=True))
    else:
        print(
            f"Tier 1 lifecycle certification: {report['status']} "
            f"({len(report['scenarios'])} scenarios, "
            f"report {report['report_sha256']})"
        )
        for scenario in report["scenarios"]:
            print(f"  {scenario['status']}: {scenario['name']}")
        if failure_bundle is not None:
            print(f"Failure evidence and replay: {failure_bundle}")
    return 0 if report["status"] == "passed" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = ExactArgumentParser(
        prog="gradlab experiment",
        description="Launch and observe dstack-backed training experiments.",
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    launch = commands.add_parser(
        "launch",
        help="Launch a checked-in goal and recipe with an exact-source runtime image.",
        description=(
            "Launch one checked-in goal-owned recipe through dstack. The recipe path "
            "resolves its owning goal. The command requires a clean committed source "
            "revision and resolves its exact-source immutable runtime image before "
            "scheduling compute; it never falls back to an older image."
        ),
    )
    launch.add_argument("--recipe-file", type=Path, required=True)
    launch.add_argument(
        "--goal-file",
        type=Path,
        help=argparse.SUPPRESS,
    )
    launch.add_argument("--seed", type=int, default=DEFAULT_LAUNCH_SEED)
    launch.add_argument("--monitor-calibration-id", help=argparse.SUPPRESS)
    launch.add_argument(
        "--run-description",
        help="Optional description; defaults to '<goal> <recipe> seed <seed>'.",
    )
    launch.add_argument(
        "--set",
        dest="recipe_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Hash-bound recipe override; repeat for independent keys.",
    )
    launch.add_argument(
        "--checkpoint-eval-backend",
        choices=("modal", "training-container", "none"),
        default=None,
        help=(
            "Override the recipe's checkpoint-evaluation mode. Modal establishes "
            "acceptance; training-container evaluates in the training task; none "
            "publishes training-only evidence without promotion or goal acceptance."
        ),
    )
    launch.add_argument(
        "--submission-key",
        help="Optional research-wave identity recorded in launch output.",
    )
    launch.add_argument(
        "--resume-checkpoint",
        metavar="MANIFEST_URL",
        help=(
            "Warm-start this new run from an immutable public checkpoint manifest; "
            "the source is bound as operational provenance, not a recipe override."
        ),
    )
    launch.add_argument(
        "--compute",
        choices=("auto", "local", "spot", "on-demand"),
        default="auto",
    )
    launch.add_argument("--target")
    launch.add_argument("--max-price", type=float)
    launch.add_argument("--max-cost-usd", type=float)
    launch.add_argument("--allow-on-demand", action="store_true")
    launch.add_argument(
        "--max-duration",
        type=_parse_duration,
        help="Optional local task time limit. Paid compute keeps its time and cost limits.",
    )
    launch.add_argument(
        "--rom-path",
        type=Path,
        help="Use a verified external ROM or local-fleet ViZDoom IWAD for this run.",
    )
    launch.add_argument("--runtime-image-ref-file", type=Path)
    launch.add_argument("--image-workflow", default=DEFAULT_IMAGE_WORKFLOW)
    launch.add_argument("--image-artifact", default=DEFAULT_IMAGE_ARTIFACT)
    launch.add_argument("--image-branch")
    launch.add_argument("--existing-runtime-only", action="store_true")
    launch.add_argument(
        "--runtime-readiness-timeout",
        type=_parse_duration,
        default=DEFAULT_RUNTIME_READINESS_TIMEOUT_SECONDS,
    )
    launch.add_argument(
        "--follow",
        action="store_true",
        help=(
            "Stream authoritative run-state changes after submission and exit when the "
            "run is terminal. Interrupting the client does not cancel the run."
        ),
    )
    launch.add_argument("--json", action="store_true")
    launch.add_argument("--worker-access", choices=("agent-vault", "direct-r2"), default="agent-vault")
    launch.add_argument("--stage-shared-allocation", nargs=2, metavar=("ID", "POLICY_JSON"),
                        help=argparse.SUPPRESS)
    launch.set_defaults(func=cmd_launch)

    shared = commands.add_parser("submit-shared", help="Submit the complete staged shared allocation.")
    shared.add_argument("--allocation", required=True)
    shared.add_argument("--run", action="append", required=True)
    shared.set_defaults(func=cmd_submit_shared)
    retire = commands.add_parser("retire-direct-r2", help="Remove a terminal worker's temporary credential grant.")
    retire.add_argument("--run", dest="run_id", required=True)
    retire.add_argument("--attempt", help="Ensure the cleanup applies to the expected Attempt.")
    retire.set_defaults(func=cmd_retire_direct_r2)

    operator_preflight = commands.add_parser(
        "operator-preflight",
        help="Validate local credentials and live service access before launch.",
        description=(
            "Resolve the private operator environment, authenticate dstack, and "
            "read-check all three R2 scopes without launching or mutating a run."
        ),
    )
    operator_preflight.add_argument(
        "--checkpoint-eval-backend",
        choices=("modal", "training-container", "none"),
        default=None,
    )
    operator_preflight.add_argument("--recipe-file", type=Path)
    operator_preflight.add_argument("--set", dest="recipe_overrides", action="append", default=[])
    operator_preflight.add_argument(
        "--target",
        help="Optional local fleet to report instead of the configured default.",
    )
    operator_preflight.add_argument("--json", action="store_true")
    operator_preflight.set_defaults(func=cmd_operator_preflight)

    catalog_rebuild = commands.add_parser(
        "catalog-rebuild",
        help="Check or rebuild disposable per-goal activity catalogs from durable evidence.",
    )
    catalog_rebuild.add_argument(
        "--check-only",
        action="store_true",
        help="Validate and compare without advancing any catalog pointer.",
    )
    catalog_rebuild.add_argument("--json", action="store_true")
    catalog_rebuild.set_defaults(func=cmd_catalog_rebuild)

    status = commands.add_parser("status", help="Inspect dstack and R2 run state.")
    selector = status.add_mutually_exclusive_group(required=True)
    selector.add_argument("--run", dest="run_id", type=_require_run_id)
    selector.add_argument("--submission-key", help="Read-only lost-acknowledgement lookup")
    status.add_argument("--goal-slug", help="Exact goal for submission lookup")
    status.add_argument("--created-since", help="UTC lower bound for submission lookup")
    status.add_argument("--audit-training", action="store_true",
                        help="Verify completed fresh Mario training journal, MLflow and R2 model bytes")
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=cmd_status)

    follow = commands.add_parser("follow", help="Stream changes in semantic run state.")
    follow.add_argument("--run", dest="run_id", type=_require_run_id, required=True)
    follow.add_argument("--poll-seconds", type=float, default=2.0)
    follow.add_argument("--timeout", type=_parse_duration, default=DEFAULT_FOLLOW_TIMEOUT_SECONDS)
    follow.add_argument("--pretty", action="store_true", help="Print multiline JSON snapshots for bounded line-oriented transports.")
    follow.set_defaults(func=cmd_follow)

    wait = commands.add_parser("wait", help="Wait for one run state.")
    wait.add_argument("--run", dest="run_id", type=_require_run_id, required=True)
    wait.add_argument("--until", choices=("running", "terminal"), required=True)
    wait.add_argument("--timeout", type=_parse_duration, default=12 * 60 * 60)
    wait.set_defaults(func=cmd_wait)

    cancel = commands.add_parser(
        "cancel",
        help="Request cooperative cancellation and terminal drain for the current attempt.",
    )
    cancel.add_argument("--run", dest="run_id", type=_require_run_id, required=True)
    cancel.add_argument(
        "--abort",
        action="store_true",
        help="Also stop dstack immediately; final artifacts and drain are not guaranteed.",
    )
    cancel.set_defaults(func=cmd_cancel)

    reconcile = commands.add_parser(
        "reconcile",
        help="Seal a terminal dstack attempt that has no authoritative receipt.",
        description=(
            "Acquire the attempt writer lease, create an idempotent operational-failure "
            "receipt for a terminal dstack task, then project it to the frozen metrics service."
        ),
    )
    reconcile.add_argument("--run", dest="run_id", type=_require_run_id, required=True)
    reconcile.add_argument(
        "--stop-reason",
        choices=RECONCILE_STOP_REASONS,
        default="supervisor_startup_failure",
    )
    reconcile.add_argument(
        "--evidence-sha256",
        action="append",
        type=_require_sha256_arg,
        default=[],
        help="Bounded external failure-evidence hash; repeat to record multiple objects.",
    )
    reconcile.add_argument("--json", action="store_true")
    reconcile.set_defaults(func=cmd_reconcile)

    fault_test = commands.add_parser(
        "fault-test",
        help="Launch the bounded non-production local-fleet learner-supervision fixture.",
        description=(
            "Launch an exact-source, two-minute local-fleet task that bypasses training and "
            "intentionally exercises failed-result or hung-result process-group teardown."
        ),
    )
    fault_test.add_argument(
        "--mode",
        choices=(
            "failed-result-live-process",
            "completed-result-hung-process",
        ),
        default="failed-result-live-process",
    )
    fault_test.add_argument(
        "--target",
        help="Local dstack fleet; defaults to operator dstack.default_fleet.",
    )
    fault_test.add_argument("--runtime-image-ref-file", type=Path)
    fault_test.add_argument("--image-workflow", default=DEFAULT_IMAGE_WORKFLOW)
    fault_test.add_argument("--image-artifact", default=DEFAULT_IMAGE_ARTIFACT)
    fault_test.add_argument("--image-branch")
    fault_test.add_argument("--existing-runtime-only", action="store_true")
    fault_test.add_argument(
        "--runtime-readiness-timeout",
        type=_parse_duration,
        default=DEFAULT_RUNTIME_READINESS_TIMEOUT_SECONDS,
    )
    fault_test.add_argument("--json", action="store_true")
    fault_test.set_defaults(func=cmd_fault_test)

    retry = commands.add_parser("retry", help="Retry a terminal failed attempt.")
    retry.add_argument("--run", dest="run_id", type=_require_run_id, required=True)
    retry.add_argument(
        "--repair-runtime",
        action="store_true",
        help=(
            "Use the exact-source runtime for committed HEAD while preserving the "
            "logical run, goal, environment, seed, and recipe overrides."
        ),
    )
    retry.set_defaults(func=cmd_retry)

    resume_submit = commands.add_parser(
        "resume-submit",
        help="Submit an immutable manifest-only launch after a pre-submit failure.",
        description=(
            "Recover one launch whose immutable R2 manifest exists but whose dstack "
            "task was never created. The command fails closed if any run activity "
            "or task with the bound name exists."
        ),
    )
    resume_submit.add_argument(
        "--run",
        dest="run_id",
        type=_require_run_id,
        required=True,
    )
    resume_submit.add_argument("--json", action="store_true")
    resume_submit.set_defaults(func=cmd_resume_submit)

    logs = commands.add_parser("logs", help="Read dstack logs for the current attempt.")
    logs.add_argument("--run", dest="run_id", type=_require_run_id, required=True)
    logs.add_argument("--tail", type=int, default=100)
    logs.add_argument("--since")
    logs.set_defaults(func=cmd_logs)

    certify = commands.add_parser(
        "certify",
        help="Run the credential-free deterministic orchestration lifecycle gate.",
    )
    certify.add_argument(
        "--tier",
        choices=("simulated",),
        default="simulated",
    )
    certify.add_argument(
        "--scenario",
        action="append",
        help="Run one named scenario; repeat to select multiple scenarios.",
    )
    certify.add_argument(
        "--list",
        dest="list_scenarios",
        action="store_true",
        help="List deterministic Tier 1 scenarios and exit.",
    )
    certify.add_argument(
        "--replay",
        type=Path,
        help="Replay the exact scenario set from a preserved replay.json.",
    )
    certify.add_argument(
        "--artifacts-dir",
        type=Path,
        help="Keep raw buckets, SQLite ledgers, transcripts, report, and replay here.",
    )
    certify.add_argument("--json", action="store_true")
    certify.set_defaults(func=cmd_certify)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return int(args.func(args))
    except OperatorConfigurationError as exc:
        print(f"gradlab experiment: operator configuration error: {exc}", file=sys.stderr)
        return 2
    finally:
        close_coordinator_connections()


if __name__ == "__main__":
    raise SystemExit(main())
