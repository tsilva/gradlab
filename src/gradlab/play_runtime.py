from __future__ import annotations

import argparse
import tempfile
from collections.abc import Callable, Mapping, MutableMapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from gradlab.action_contract import assert_action_contract_compatible
from gradlab.env import (
    assert_provider_runtime_available,
    make_eval_vec_env,
    resolve_env_config,
)
from gradlab.env_metadata import env_config_from_config_dict, env_config_metadata
from gradlab.env_metadata import runtime_versions_metadata
from gradlab.env_registry import GRADOOM_PROVIDER
from gradlab.env_registry import resolve_env_provider
from gradlab.environment_fields import EnvConfig
from gradlab.model_sources import (
    ModelSourceKind,
    ResolvedModelSource,
    resolve_model_source,
)
from gradlab.policy_bundle import (
    STATE_ARCHIVE_SUMMARY_FIELDS,
    critic_value_contract,
    load_policy_bundle_from_checkpoint,
    playback_contract,
    playback_contract_audit,
)
from gradlab.play_session import (
    PLAYBACK_DEVICE,
    _PlaybackSession,
    resolved_play_launch_lines,
)
from gradlab.play_termination import (
    configured_termination_ids,
    with_enabled_termination_conditions,
)
from gradlab.play_engine import WebPlaybackRunner
from gradlab.play_capture import player_source_provenance
from gradlab.file_utils import file_sha256
from gradlab.run_contracts import checkpoint_id
from gradlab.rom_assets import (
    direct_rom_asset_manifest,
    portable_rom_asset_identity,
    rom_asset_manifest_for_game,
    validate_rom_asset_manifest,
)
from gradlab.rom_runtime import RomRuntimeBinding, bind_rom_path, ensure_local_rom_binding
from gradlab.seeds import validate_eval_seed, validate_playback_seed
from gradlab.trusted_inputs import (
    StagedModelInput,
    stage_model_input,
    verify_staged_model,
)
from gradlab.vizdoom_assets import portable_vizdoom_iwad_identity, vizdoom_iwad_binding


ProgressCallback = Callable[[str, str], None]
PlaybackContractMode = Literal["training", "evaluation", "counterfactual"]


def _with_playback_device_override(config: EnvConfig) -> dict[str, Any]:
    if config.env_provider != GRADOOM_PROVIDER.provider_id:
        return {}
    return {"device": PLAYBACK_DEVICE}


def _environment_action_note(config: EnvConfig) -> str | None:
    """Explain action effects from the active artifact, never today's goal recipe."""
    if config.env_provider != "gymnasium" or config.game not in {
        "FrozenLake-v1", "FrozenLake8x8-v1",
    }:
        return None
    # Omission preserves Gymnasium's default in historical checkpoints, just as
    # GymnasiumTurboVecEnv does when constructing their scalar environments.
    if config.env_args.get("is_slippery", True):
        return (
            "Slippery ice: a command moves in the chosen direction or either "
            "perpendicular direction with equal probability. Walls block movement."
        )
    return None


@dataclass(frozen=True)
class PlaySourceSpec:
    kind: ModelSourceKind
    value: str
    run_id: str = ""
    checkpoint_id: str = ""
    seed: int | None = None
    contract_mode: PlaybackContractMode = "training"
    reward_clip_override: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "value": self.value,
            "run_id": self.run_id,
            "checkpoint_id": self.checkpoint_id,
            "seed": self.seed,
            "contract_mode": self.contract_mode,
            "reward_clip_override": self.reward_clip_override,
        }


def resolve_playback_rom_binding(
    *,
    env_provider: str,
    game: str,
    asset: Mapping[str, Any] | None,
    rom_path: Path | None,
) -> RomRuntimeBinding | None:
    provider = resolve_env_provider(env_provider)
    if rom_path is not None:
        if not provider.requires_external_rom_asset:
            raise ValueError(
                f"--rom-path is not valid for ROM-free provider {provider.provider_id!r}"
            )
        direct_manifest = direct_rom_asset_manifest(game, rom_path)
        binding_manifest = direct_manifest
        if asset is not None:
            expected = validate_rom_asset_manifest(
                asset,
                expected_game=game,
                require_object_uri=False,
            )
            if portable_rom_asset_identity(expected) != portable_rom_asset_identity(
                direct_manifest
            ):
                raise ValueError("--rom-path does not match the ROM identity recorded by the model")
            binding_manifest = expected
        return bind_rom_path(binding_manifest, rom_path.expanduser())
    if not provider.requires_external_rom_asset:
        return None
    return (
        ensure_local_rom_binding(asset, game=game)
        if asset is not None
        else ensure_local_rom_binding(
            rom_asset_manifest_for_game(game),
            game=game,
        )
    )


def resolve_shared_playback_rom_binding(
    *,
    env_provider: str,
    game: str,
    asset: Mapping[str, Any] | None,
    rom_path: Path | None,
) -> RomRuntimeBinding | None:
    """Apply a shared player's ROM option only to ROM-backed providers."""
    provider = resolve_env_provider(env_provider)
    compatible_rom_path = rom_path if provider.requires_external_rom_asset else None
    return resolve_playback_rom_binding(
        env_provider=provider.provider_id,
        game=game,
        asset=asset,
        rom_path=compatible_rom_path,
    )


def apply_vizdoom_playback_iwad_override(
    environment: MutableMapping[str, Any],
    *,
    rom_path: Path | None,
) -> bool:
    """Bind a local IWAD and report whether it changes the recorded environment."""
    if rom_path is None or str(environment.get("env_provider") or "") != "env-vizdoom-turbo":
        return False
    env_args = environment.get("env_args")
    if not isinstance(env_args, MutableMapping):
        raise ValueError("ViZDoom playback environment has no mutable env_args")
    binding = vizdoom_iwad_binding(rom_path)
    recorded = env_args.get("rom_path")
    changed = not isinstance(recorded, Mapping) or portable_vizdoom_iwad_identity(
        recorded
    ) != portable_vizdoom_iwad_identity(binding)
    env_args["rom_path"] = binding
    return changed


def _implicit_playback_seed(
    recipe: Mapping[str, Any],
    *,
    evaluation_result_seed: int | None,
    policy_seed: int | None = None,
) -> int:
    if evaluation_result_seed is not None:
        return validate_playback_seed(
            evaluation_result_seed,
            label="evaluation result seed",
        )
    if policy_seed is not None:
        return validate_playback_seed(
            policy_seed,
            label="policy initial seed",
        )
    train_config = recipe.get("train_config")
    if not isinstance(train_config, Mapping):
        raise ValueError("policy bundle recipe has no training seed")
    return validate_playback_seed(
        train_config.get("seed"),
        label="training seed",
    )


@dataclass
class PlaybackCandidate:
    spec: PlaySourceSpec
    args: argparse.Namespace
    source: ResolvedModelSource
    config: Any
    display_config: Any
    rom_binding: Any
    staged: StagedModelInput
    source_identity: str
    artifact_ref: str | None
    termination_base_config: Any
    termination_source: str
    contract_details: dict[str, Any] = field(default_factory=dict)
    value_contract: dict[str, Any] | None = None

    def cleanup(self) -> None:
        self.staged.cleanup()


@dataclass
class ActivePlayback:
    runner: Any
    policy_env: Any
    spec: PlaySourceSpec
    source: ResolvedModelSource
    archive_resource: Any | None = None

    def close(self) -> None:
        try:
            self.runner.stop()
        finally:
            try:
                session = getattr(self.runner, "session", None)
                active_env = getattr(session, "env", self.policy_env)
                active_env.close()
            except Exception:
                pass
            if self.archive_resource is not None:
                self.archive_resource.cleanup()


class PlaybackLoader:
    """Resolve and build one playback runner without owning application state."""

    def __init__(
        self,
        args: argparse.Namespace,
        *,
        argv: list[str],
        explicit_seed: bool,
    ) -> None:
        self.base_args = deepcopy(args)
        self.argv = list(argv)
        self.explicit_seed = bool(explicit_seed)

    def _resolve_source(self, spec: PlaySourceSpec) -> ResolvedModelSource:
        source = resolve_model_source(
            spec.kind,
            spec.value,
            public_root=Path(self.base_args.public_model_root),
            hf_root=Path(self.base_args.hf_model_root),
            revision=getattr(self.base_args, "hf_revision", None),
            public_base_url=str(self.base_args.public_models_base_url),
        )
        if spec.kind == "public_run":
            manifest = source.run_config.get("checkpoint_manifest")
            if not isinstance(manifest, Mapping):
                raise ValueError("public-run playback is missing its verified checkpoint manifest")
            if spec.run_id and str(manifest.get("run_id") or "") != spec.run_id:
                raise ValueError("public-run checkpoint manifest does not match the selected run")
            if (
                spec.checkpoint_id
                and str(manifest.get("checkpoint_id") or "") != spec.checkpoint_id
            ):
                raise ValueError(
                    "public-run checkpoint manifest does not match the selected checkpoint"
                )
        return source

    def prefetch(self, spec: PlaySourceSpec) -> Path:
        """Populate the verified disk cache without constructing a policy or environment."""
        return self._resolve_source(spec).model_path

    def prepare(
        self,
        spec: PlaySourceSpec,
        progress: ProgressCallback,
    ) -> PlaybackCandidate:
        args = deepcopy(self.base_args)
        progress("resolving", "Resolving model source")
        source = self._resolve_source(spec)
        artifact_ref = source.artifact_ref
        args.model = str(source.model_path)

        progress("verifying", "Validating playback contract")
        requested_mode = str(spec.contract_mode or "training")
        if requested_mode not in {"training", "evaluation", "counterfactual"}:
            raise ValueError(f"unsupported playback contract mode {requested_mode!r}")
        base_mode = "evaluation" if requested_mode == "evaluation" else "training"
        training_contract = playback_contract(source.bundle.recipe, mode="training")
        contract = (
            training_contract
            if base_mode == "training"
            else playback_contract(source.bundle.recipe, mode=base_mode)
        )
        recipe = source.bundle.recipe.get("recipe", {})
        value_contract = critic_value_contract(source.bundle.recipe)
        contract_audit = playback_contract_audit(source.bundle.recipe)
        active_environment = deepcopy(dict(contract["environment"]))
        vizdoom_iwad_changed = apply_vizdoom_playback_iwad_override(
            active_environment,
            rom_path=getattr(args, "rom_path", None),
        )
        if requested_mode == "counterfactual":
            if spec.reward_clip_override is None:
                raise ValueError(
                    "counterfactual playback requires an explicit reward clipping override"
                )
            task = active_environment.get("task")
            if not isinstance(task, dict):
                raise ValueError("playback environment has no configurable task reward")
            reward = task.get("reward")
            if not isinstance(reward, dict):
                raise ValueError("playback environment has no configurable reward contract")
            reward["reward_clip"] = bool(spec.reward_clip_override)
        artifact_config = env_config_from_config_dict(active_environment)
        if artifact_config is None:
            raise ValueError("policy bundle recipe has no playback environment")
        artifact_config = resolve_env_config(artifact_config)
        training_config = env_config_from_config_dict(
            deepcopy(dict(training_contract["environment"]))
        )
        if training_config is None:
            raise ValueError("policy bundle recipe has no training environment")
        training_config = resolve_env_config(training_config)
        from gradlab.env_identity import policy_environment_hash

        active_hash = policy_environment_hash(env_config_metadata(artifact_config))
        training_hash = str(contract["training_policy_environment_hash"])
        evaluation_available = isinstance(recipe, Mapping) and isinstance(
            recipe.get("eval"), Mapping
        )
        evaluation_matches_training: bool | None = None
        if evaluation_available:
            evaluation_matches_training = bool(
                playback_contract(source.bundle.recipe, mode="evaluation")["matches_training"]
            )
        available_modes = ["training"]
        if evaluation_available:
            available_modes.append("evaluation")
        available_modes.append("counterfactual")
        comparison_reasons = []
        if active_hash != training_hash:
            comparison_reasons.append(
                "ViZDoom IWAD override differs from training"
                if vizdoom_iwad_changed
                else "active policy environment differs from training"
            )
        effective_mode = "counterfactual" if vizdoom_iwad_changed else requested_mode
        requested_override_paths = list(contract_audit["requested_policy_override_paths"])
        if vizdoom_iwad_changed:
            requested_override_paths.append("/env_args/rom_path")
        contract_details: dict[str, Any] = {
            "mode": effective_mode,
            "available_modes": available_modes,
            "reward_clip_override": spec.reward_clip_override,
            "policy_environment_hash": active_hash,
            "training_policy_environment_hash": training_hash,
            "matches_training": not comparison_reasons,
            "comparison_reasons": comparison_reasons,
            "evaluation_matches_training": evaluation_matches_training,
            "mismatch_paths": list(contract_audit["mismatch_paths"]),
            "requested_policy_override_paths": requested_override_paths,
            "frame_skip": {
                "training": int(training_config.frame_skip),
                "playback": int(artifact_config.frame_skip),
            },
        }
        train_config = recipe.get("train_config") if isinstance(recipe, Mapping) else None
        if effective_mode == "training" and isinstance(train_config, Mapping):
            shape = train_config.get("reward_shape")
            if isinstance(shape, str) and shape:
                contract_details["reward_shape"] = shape
        checkpoint_step = getattr(source, "checkpoint_step", None)
        if isinstance(checkpoint_step, int) and checkpoint_step > 0:
            contract_details["checkpoint_step"] = checkpoint_step
        termination_source = effective_mode
        if not self.explicit_seed:
            if not isinstance(recipe, Mapping):
                raise ValueError("policy bundle recipe is invalid")
            args.seed = _implicit_playback_seed(
                recipe,
                evaluation_result_seed=spec.seed,
            )
        if args.env_provider:
            artifact_config = resolve_env_config(
                replace(artifact_config, env_provider=str(args.env_provider))
            )
            contract_details["mode"] = "counterfactual"
            contract_details["matches_training"] = False
            contract_details["comparison_reasons"] = [
                "environment provider override differs from training"
            ]
        termination_base_config = artifact_config
        enabled_termination_ids = (
            () if args.continuous_play else configured_termination_ids(termination_base_config)
        )
        artifact_config = with_enabled_termination_conditions(
            termination_base_config,
            enabled_termination_ids,
        )
        args.seed = (
            validate_eval_seed(args.seed)
            if self.explicit_seed
            else validate_playback_seed(args.seed)
        )
        display_config = artifact_config

        progress("verifying", "Checking environment provider")
        asset_value = contract.get("asset") if contract is not None else None
        asset = asset_value if isinstance(asset_value, Mapping) else None
        rom_binding = resolve_shared_playback_rom_binding(
            env_provider=artifact_config.env_provider,
            game=artifact_config.game,
            asset=asset,
            rom_path=getattr(args, "rom_path", None),
        )
        assert_provider_runtime_available(artifact_config, rom_binding=rom_binding)

        progress("verifying", "Hashing executable model closure")
        source_identity = str(source.artifact_name or artifact_ref or source.model_path)
        staged = stage_model_input(source.model_path, source_identity=source_identity)
        contract_details["environment_action_note"] = _environment_action_note(artifact_config)
        return PlaybackCandidate(
            spec=spec,
            args=args,
            source=source,
            config=artifact_config,
            display_config=display_config,
            rom_binding=rom_binding,
            staged=staged,
            source_identity=source_identity,
            artifact_ref=artifact_ref,
            termination_base_config=termination_base_config,
            termination_source=termination_source,
            contract_details=contract_details,
            value_contract=value_contract,
        )

    def activate(
        self,
        candidate: PlaybackCandidate,
        *,
        progress: ProgressCallback,
    ) -> ActivePlayback:
        from gradlab.policy_models import load_policy_model
        from gradlab.policy_registry import resolve_policy_algorithm
        from gradlab.policy_runtime import PolicyRuntime

        args = candidate.args
        args.device = PLAYBACK_DEVICE
        progress("loading", "Loading policy runtime")
        playback_device = args.device
        algorithm_id = resolve_policy_algorithm(candidate.source.bundle.model["policy"])
        # PlaybackHost owns candidate cleanup after activation. Keep these exact
        # bytes alive until the runner has pinned its trajectory Checkpoint.
        verified = verify_staged_model(candidate.staged)
        model = load_policy_model(
            verified,
            device=playback_device,
            algorithm_id=algorithm_id,
        )
        resume_cell = str(getattr(args, "resume_cell", None) or "").strip()
        archive_resource = None
        snapshot_record: tuple[Mapping[str, Any], bytes] | None = None
        playback_archive_config: Mapping[str, Any] | None = None
        if resume_cell:
            snapshot = getattr(model, "snapshot", None)
            detector = getattr(model, "cell_detector_config", None)
            if not callable(snapshot) or not isinstance(detector, Mapping):
                raise ValueError("--resume-cell requires a cell-graph policy")
            snapshot_record = snapshot(resume_cell)
            entry_document, _payload = snapshot_record
            restore_semantics = str(entry_document.get("restore_semantics") or "continuation")
            playback_archive_config = {
                "semantic_id": "state-archive-v1",
                "persistence": "ephemeral",
                "restore_semantics": restore_semantics,
                "recorder": {
                    "mode": "backend",
                    "cell": dict(detector),
                },
                "curriculum": None,
                "export": {"snapshots": "none"},
            }
            archive_resource = tempfile.TemporaryDirectory(prefix="gradlab-play-cell-")
        # Validate the executable policy contract before creating or stepping
        # an environment. Optional telemetry can degrade later, but action
        # execution and its declared selection modes cannot.
        policy_runtime = PolicyRuntime(model, algorithm_id=algorithm_id)
        if not self.explicit_seed:
            recipe = candidate.source.bundle.recipe.get("recipe", {})
            if not isinstance(recipe, Mapping):
                raise ValueError("policy bundle recipe is invalid")
            policy_seed = getattr(model, "default_playback_seed", None)
            args.seed = _implicit_playback_seed(
                recipe,
                evaluation_result_seed=candidate.spec.seed,
                policy_seed=policy_seed,
            )
            candidate.contract_details["playback_seed_source"] = (
                "evaluation"
                if candidate.spec.seed is not None
                else "policy"
                if policy_seed is not None
                else "training"
            )
            candidate.contract_details["playback_seed"] = args.seed

        progress("loading", "Creating policy environment")

        def make_policy_env(config, seed):
            return make_eval_vec_env(
                config=config,
                n_envs=1,
                seed=seed,
                capture_step_diagnostics=True,
                rom_binding=candidate.rom_binding,
                state_archive=playback_archive_config,
                state_archive_root=(None if archive_resource is None else archive_resource.name),
                native_kwargs_overrides=_with_playback_device_override(config),
            )

        policy_env = make_policy_env(candidate.config, args.seed)
        try:
            from gradlab.policy_runtime import bind_policy_action_space

            runtime_action_contract = getattr(
                getattr(policy_env, "runtime", None),
                "action_contract",
                None,
            )
            saved_action_contract = None
            provenance = candidate.source.bundle.model.get("provenance")
            training_metadata = (
                provenance.get("training_metadata") if isinstance(provenance, Mapping) else None
            )
            if isinstance(training_metadata, Mapping) and isinstance(
                training_metadata.get("action_contract"),
                Mapping,
            ):
                saved_action_contract = training_metadata["action_contract"]
            assert_action_contract_compatible(
                saved_action_contract,
                runtime_action_contract,
            )
            bind_policy_action_space(
                model,
                policy_env.action_space,
                runtime_action_contract,
            )
            model_document = candidate.source.bundle.model
            policy_value = model_document.get("policy")
            policy = policy_value if isinstance(policy_value, Mapping) else {}
            provenance_value = model_document.get("provenance")
            provenance = provenance_value if isinstance(provenance_value, Mapping) else {}
            policy_provenance: dict[str, Any] = {
                "training_backend_id": str(policy.get("training_backend_id") or ""),
            }
            search_algorithm_id = str(provenance.get("search_algorithm_id") or "").strip()
            if search_algorithm_id:
                policy_provenance["search_algorithm_id"] = search_algorithm_id
            graph_value = provenance.get("cell_graph")
            if isinstance(graph_value, Mapping):
                policy_provenance["cell_graph"] = deepcopy(dict(graph_value))
            summary_value = provenance.get("state_archive_summary")
            if isinstance(summary_value, Mapping):
                policy_provenance["state_archive_summary"] = {
                    str(key): deepcopy(value)
                    for key, value in summary_value.items()
                    if key in STATE_ARCHIVE_SUMMARY_FIELDS
                }
            session = _PlaybackSession(
                model=model,
                env=policy_env,
                config=candidate.config,
                initial_seed=args.seed,
                policy_runtime=policy_runtime,
                policy_provenance=policy_provenance,
                env_factory=make_policy_env,
                termination_base_config=candidate.termination_base_config,
                termination_source=candidate.termination_source,
            )
            progress("loading", "Resetting policy environment")
            session.restart(args.seed)
            if snapshot_record is not None:
                entry_document, payload = snapshot_record
                progress("loading", f"Resuming cell {resume_cell}")
                session.resume_cell(
                    resume_cell,
                    entry_document=entry_document,
                    payload=payload,
                )
            config_text = "\n".join(
                resolved_play_launch_lines(
                    args,
                    argv=self.argv,
                    artifact_ref=candidate.artifact_ref,
                    policy_config=candidate.config,
                    display_config=candidate.display_config,
                )
            )
            config_text += (
                "\n"
                f"checkpoint_step={candidate.source.checkpoint_step or '-'} "
                f"environment_hash={candidate.source.run_config.get('environment_hash', '-')}"
            )
            recipe_value = candidate.source.bundle.recipe.get("recipe")
            recipe = recipe_value if isinstance(recipe_value, Mapping) else {}
            checkpoint_value = candidate.source.bundle.model.get("checkpoint")
            checkpoint = checkpoint_value if isinstance(checkpoint_value, Mapping) else {}
            checkpoint_sha256 = str(
                checkpoint.get("sha256") or file_sha256(candidate.source.bundle.checkpoint_path)
            )
            resolved_checkpoint_id = str(candidate.spec.checkpoint_id or "")
            if not resolved_checkpoint_id:
                resolved_checkpoint_id = checkpoint_id(
                    step=int(checkpoint.get("step") or candidate.source.checkpoint_step or 0),
                    sha256=checkpoint_sha256,
                )
            run_id = str(candidate.spec.run_id or "")
            checkpoint_identity = f"{run_id}:{resolved_checkpoint_id}"
            playback_value = recipe.get("playback")
            playback = playback_value if isinstance(playback_value, Mapping) else {}
            asset_value = playback.get("asset")
            asset = dict(asset_value) if isinstance(asset_value, Mapping) else None
            recipe_provenance_value = candidate.source.bundle.recipe.get("provenance")
            recipe_provenance = (
                recipe_provenance_value if isinstance(recipe_provenance_value, Mapping) else {}
            )
            recipe_runtime_value = recipe_provenance.get("runtime")
            recipe_runtime = (
                recipe_runtime_value if isinstance(recipe_runtime_value, Mapping) else {}
            )
            capture_context = {
                "source_kind": candidate.spec.kind,
                "contract_mode": str(candidate.contract_details.get("mode") or ""),
                "matches_contract": str(candidate.contract_details.get("mode") or "")
                in {"training", "evaluation"},
                "checkpoint_identity": checkpoint_identity,
                "run_id": run_id,
                "checkpoint_id": resolved_checkpoint_id,
                "checkpoint_sha256": checkpoint_sha256,
                "recipe_sha256": candidate.source.bundle.recipe_sha256,
                "goal": deepcopy(recipe.get("goal")),
                "contract": deepcopy(candidate.contract_details),
                "source": {
                    "kind": candidate.spec.kind,
                    "run_id": run_id,
                    "checkpoint_id": resolved_checkpoint_id,
                    "artifact_name": str(candidate.source.artifact_name or ""),
                    "revision": str(candidate.source.bundle.revision or ""),
                },
                "execution": {
                    "source": player_source_provenance(),
                    "qualified_environment_id": (
                        f"{candidate.config.env_provider}:{candidate.config.game}"
                    ),
                    "provider_id": str(candidate.config.env_provider),
                    "provider_version": runtime_versions_metadata().get(
                        str(candidate.config.env_provider).replace("-", "_")
                    ),
                    "environment_hash": str(
                        candidate.contract_details.get("policy_environment_hash") or ""
                    ),
                    "runtime_versions": runtime_versions_metadata(),
                    "runtime_image_digest": str(recipe_runtime.get("image_ref") or ""),
                    "asset": asset,
                    "execution_target": "local_player",
                    "device_type": str(getattr(model, "device", None) or args.device or "auto"),
                    "contract_mode": str(candidate.contract_details.get("mode") or ""),
                    "overrides": list(
                        candidate.contract_details.get("requested_policy_override_paths") or ()
                    ),
                    "seed": int(args.seed),
                },
            }
            runner = WebPlaybackRunner(
                session,
                args,
                config_text=config_text,
                contract_details=candidate.contract_details,
                value_contract=candidate.value_contract,
                capture_context=capture_context,
                trajectory_bundle=load_policy_bundle_from_checkpoint(candidate.staged.model_path),
            )
            return ActivePlayback(
                runner=runner,
                policy_env=policy_env,
                spec=candidate.spec,
                source=candidate.source,
                archive_resource=archive_resource,
            )
        except Exception:
            policy_env.close()
            if archive_resource is not None:
                archive_resource.cleanup()
            raise


__all__ = [
    "ActivePlayback",
    "PlaySourceSpec",
    "PlaybackCandidate",
    "PlaybackLoader",
]
