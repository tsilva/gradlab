from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from gradlab.dstack_backend import ComputeRequest, DstackResources, DstackTask
from gradlab.metric_names import METRICS_SCHEMA_VERSION
from gradlab.experiment_cli import (
    _bind_launch_contract,
    _bind_vizdoom_iwad_for_launch,
    _bound_retry_compute_request,
    _catalog_rebuild_contract_failures,
    _compute,
    _dstack_backend_for_attempt,
    _finish_launch_command,
    _follow_run,
    _follow_fingerprint,
    _goal_path_for_recipe,
    _latest_attempt_terminal,
    _manifest_rom_asset,
    _manifest_vizdoom_iwad,
    _operator_preflight,
    _preflight_mlflow_compute_route,
    _preflight_mlflow_service_uri,
    _poll_status,
    _project_reconciled_terminal,
    _public_dstack_state,
    _record_pre_submit_failure,
    _record_terminal_task_without_receipt,
    _reconciliation_manifest,
    _require_retryable_attempt_terminal,
    _required_operator_environment,
    _run_completed,
    _run_description,
    _stage_rom,
    _stage_vizdoom_iwad,
    _status,
    _task_name,
    _task_request,
    _wandb_identity,
    build_parser,
    cmd_cancel,
    cmd_follow,
    cmd_fault_test,
    cmd_launch,
    cmd_reconcile,
    cmd_resume_submit,
    cmd_wait,
    main,
)
from gradlab.operator_credentials import OperatorConfigurationError
from gradlab.goal_variants import build_goal_variant_descriptor
from gradlab.policy_bundle import build_recipe_document
from gradlab.recipe_documents import (
    compose_resolved_train_documents,
)
from gradlab.run_contracts import (
    DEFAULT_LIVENESS_POLICY,
    RunManifest,
    new_attempt_id,
    new_run_id,
)
from gradlab.vizdoom_assets import vizdoom_iwad_binding


@pytest.mark.parametrize(
    ("goal_slug", "expected_goal"),
    [
        ("SuperMarioBros-Nes-v0/Level1-1", "Level1-1"),
        ("SuperMarioBros-Nes-v0/World1/Level1-1", "World1--Level1-1"),
        ("SuperMarioBros-Nes-v0", "SuperMarioBros-Nes-v0"),
        ("custom/Level1-1", "custom--Level1-1"),
    ],
)
def test_wandb_identity_uses_project_relative_goal_display_names(
    goal_slug: str,
    expected_goal: str,
) -> None:
    run_id = "gradlab-0123456789abcdef0123456789abcdef"
    document = {
        "train_config": {
            "env_provider": "env-supermariobrosnes-turbo-emu",
            "game": "SuperMarioBros-Nes-v0",
        }
    }

    with mock.patch("gradlab.experiment_cli.wandb_entity_from_env", return_value="entity"):
        identity = _wandb_identity(
            document,
            run_id,
            goal_slug=goal_slug,
            recipe_slug="ppo-local",
            recipe_variant="base",
            seed=7,
        )

    assert identity["project"] == "SuperMarioBros-Nes-v0"
    assert identity["display_name"] == f"{expected_goal}__ppo-local__s7__01234567"
    assert identity["group"] == f"cohort::{goal_slug}::ppo-local::base"
    assert identity["run_id"] == run_id
    assert identity["url"].endswith(f"/runs/{run_id}")


def test_wandb_identity_prefers_declared_campaign_group() -> None:
    document = {
        "campaign_id": "mario-local-confirmation",
        "train_config": {
            "env_provider": "env-supermariobrosnes-turbo-emu",
            "game": "SuperMarioBros-Nes-v0",
        },
    }

    with mock.patch("gradlab.experiment_cli.wandb_entity_from_env", return_value="entity"):
        identity = _wandb_identity(
            document,
            "gradlab-fedcba9876543210fedcba9876543210",
            goal_slug="SuperMarioBros-Nes-v0/Level1-1",
            recipe_slug="ppo-local",
            recipe_variant="v-12345678",
            seed=123,
        )

    assert identity["group"] == "campaign::mario-local-confirmation"


def test_catalog_cli_exposes_only_the_current_rebuild_command() -> None:
    args = build_parser().parse_args(["catalog-rebuild", "--json"])

    assert args.command == "catalog-rebuild"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["unknown-catalog-command"])


def test_catalog_rebuild_rejects_conflicting_current_descriptors_before_clear() -> None:
    first = _manifest_only_run()
    second_run_id = new_run_id()
    second = replace(
        first,
        run_id=second_run_id,
        attempt_id=new_attempt_id(),
        compute={**first.compute, "dstack_task": second_run_id},
        wandb={
            **first.wandb,
            "run_id": second_run_id,
            "url": f"https://wandb.example/runs/{second_run_id}",
        },
        goal_variant={**dict(first.goal_variant or {}), "label": "Conflicting label"},
    )
    second.validate()

    failures = _catalog_rebuild_contract_failures(
        [
            (f"runs/{first.run_id}/manifest.json", first, None),
            (f"runs/{second.run_id}/manifest.json", second, None),
        ]
    )

    assert failures == [
        {
            "key": f"runs/{second.run_id}/manifest.json",
            "error_type": "ValueError",
            "error": "goal variant descriptor conflicts with another current run",
        }
    ]


def test_wandb_identity_cohort_group_includes_override_variant() -> None:
    document = {
        "train_config": {
            "env_provider": "env-supermariobrosnes-turbo-emu",
            "game": "SuperMarioBros-Nes-v0",
        }
    }

    with mock.patch("gradlab.experiment_cli.wandb_entity_from_env", return_value="entity"):
        identity = _wandb_identity(
            document,
            "gradlab-fedcba9876543210fedcba9876543210",
            goal_slug="SuperMarioBros-Nes-v0/Level1-1",
            recipe_slug="ppo-local",
            recipe_variant="v-12345678",
            seed=123,
        )

    assert identity["group"] == ("cohort::SuperMarioBros-Nes-v0/Level1-1::ppo-local::v-12345678")


def _manifest_only_run() -> RunManifest:
    run_id = new_run_id()
    attempt_id = new_attempt_id()
    source_sha = "a" * 40
    compute = {
        "request": {
            "kind": "local",
            "target": "local-gpu",
            "max_price": None,
            "max_cost_usd": None,
            "allow_on_demand": False,
            "max_duration_seconds": 3600,
        },
        "selected": {
            "kind": "local",
            "target": "local-gpu",
            "max_price": None,
            "max_cost_usd": None,
            "allow_on_demand": False,
            "max_duration_seconds": 3600,
        },
        "selected_offer": None,
        "dstack_coordinator_id": "primary",
        "dstack_project": "research",
        "coordinator_binding_basis": "launch-selection",
        "dstack_task": run_id,
        "runtime_workflow_run_id": "12345",
        "runtime_input_sha256": "b" * 64,
        "runtime_build_source_sha": source_sha,
    }
    goal_variant = build_goal_variant_descriptor(
        goal_slug="example/goal",
        source_sha=source_sha,
        authored_goal={"goal_id": "goal"},
        effective_goal={"goal_id": "goal"},
    )
    manifest = RunManifest(
        run_id=run_id,
        attempt_id=attempt_id,
        created_at=(datetime.now(UTC) - timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
        source_sha=source_sha,
        image_digest="docker:example/gradlab@sha256:" + "c" * 64,
        goal_slug="example/goal",
        goal_sha256=goal_variant["effective_goal_contract_sha256"],
        recipe_slug="ppo",
        recipe_sha256="e" * 64,
        recipe_overrides=[],
        environment_sha256="f" * 64,
        seed=123,
        run_description="manifest-only recovery regression",
        compute=compute,
        wandb={
            "run_id": run_id,
            "entity": "example",
            "project": "example",
            "url": f"https://wandb.example/runs/{run_id}",
        },
        modal={
            "enabled": True,
            "environment_name": "gradlab-eval",
            "app_name": f"gradlab-eval-v3-{source_sha[:12]}",
            "function_name": "evaluate_checkpoint",
            "deployment_source_sha": source_sha,
            "rom_asset_manifest": None,
        },
        storage={
            "control": "s3://control-private",
            "evaluation": "s3://eval-private",
            "models": "s3://models-public",
            "public_models_base_url": "https://models.example",
        },
        goal_variant=goal_variant,
        liveness=DEFAULT_LIVENESS_POLICY,
    )
    manifest.validate()
    return manifest


def test_launch_parser_exposes_bounded_compute_and_hash_bound_overrides() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "launch",
            "--recipe-file",
            "experiments/goals/goal/recipes/ppo.yaml",
            "--seed",
            "123",
            "--run-description",
            "one isolated learning-rate ablation",
            "--resume-checkpoint",
            "https://models.example/runs/gradlab-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"
            "checkpoints/1-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/"
            "manifest.json",
            "--set",
            "train.backend.config.learning_rate=0.0002",
            "--compute",
            "spot",
            "--target",
            "aws",
            "--max-price",
            "1.25",
            "--max-cost-usd",
            "5",
            "--max-duration",
            "8h",
        ]
    )

    assert args.recipe_overrides == ["train.backend.config.learning_rate=0.0002"]
    assert args.resume_checkpoint.endswith("/manifest.json")
    assert args.checkpoint_eval_backend is None
    assert args.follow is False
    compute = _compute(args)
    assert compute.kind == "spot"
    assert compute.target == "aws"
    assert compute.max_duration_seconds == 8 * 60 * 60
    assert compute.bounded_duration_seconds == 4 * 60 * 60


def test_local_launch_defaults_to_no_wall_clock_limit() -> None:
    args = build_parser().parse_args(["launch", "--recipe-file", "recipe.yaml", "--compute", "local"])
    compute = _compute(args, default_local_fleet="local-gpu")
    assert compute.bounded_duration_seconds is None


def test_fault_test_is_bounded_and_not_exposed_as_a_launch_override() -> None:
    parser = build_parser()
    args = parser.parse_args(["fault-test", "--json"])
    with mock.patch("gradlab.experiment_cli.cmd_launch", return_value=0) as launch:
        assert cmd_fault_test(args) == 0

    forwarded = launch.call_args.args[0]
    assert forwarded.max_duration == 120
    assert forwarded.compute == "local"
    assert forwarded.target is None
    assert forwarded.checkpoint_eval_backend == "none"
    assert forwarded.recipe_overrides == []
    assert forwarded.follow is False
    assert forwarded.supervision_fault_fixture == "failed-result-live-process"
    launch_args = parser.parse_args(
        [
            "launch",
            "--recipe-file",
            "experiments/goals/VizdoomBasic-v1/recipes/ppo.yaml",
            "--seed",
            "17",
            "--run-description",
            "normal launch",
        ]
    )
    assert not hasattr(launch_args, "supervision_fault_fixture")


def test_launch_parser_accepts_native_follow_mode() -> None:
    args = build_parser().parse_args(
        [
            "launch",
            "--recipe-file",
            "experiments/goals/CartPole-v1/recipes/ppo.yaml",
            "--follow",
            "--json",
        ]
    )

    assert args.follow is True
    assert args.json is True
    assert args.seed == 12
    assert args.run_description is None
    assert args.goal_file is None


def test_launch_resolves_goal_and_description_from_recipe() -> None:
    root = Path("/repo")
    recipe = root / "experiments/goals/CartPole-v1/recipes/ppo.yaml"
    goal = _goal_path_for_recipe(root, recipe)

    assert goal == root / "experiments/goals/CartPole-v1/_goal.yaml"
    assert (
        _run_description(
            root=root,
            goal_path=goal,
            recipe_path=recipe,
            seed=12,
            requested=None,
        )
        == "CartPole-v1 ppo seed 12"
    )


def test_launch_rejects_recipe_outside_goal_owned_recipes_directory() -> None:
    root = Path("/repo")

    with pytest.raises(ValueError, match="launchable recipe must be under"):
        _goal_path_for_recipe(root, root / "experiments/recipes/_presets/ppo.yaml")


def test_launch_follow_emits_launch_event_and_hands_off_in_memory_run_id(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_id = "gradlab-" + "c" * 32
    output = {"schema_version": 1, "run_id": run_id, "attempt_id": "attempt-1234"}
    args = SimpleNamespace(follow=True, json=True)

    with mock.patch("gradlab.experiment_cli._follow_run", return_value=0) as follow:
        result = _finish_launch_command(
            root=tmp_path,
            args=args,
            output=output,
            human_output="unused human output",
            follow_timeout=43_200,
        )

    assert result == 0
    assert json.loads(capsys.readouterr().out)["event"] == "launch"
    follow.assert_called_once_with(
        tmp_path,
        run_id,
        timeout=43_200,
        poll_seconds=2.0,
        json_events=True,
        terminal_exit_status=True,
    )


def test_launch_without_follow_remains_asynchronous(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = {"schema_version": 1, "run_id": "gradlab-" + "d" * 32}
    args = SimpleNamespace(follow=False, json=True)

    with mock.patch("gradlab.experiment_cli._follow_run") as follow:
        result = _finish_launch_command(
            root=tmp_path,
            args=args,
            output=output,
            human_output="unused human output",
            follow_timeout=43_200,
        )

    assert result == 0
    assert json.loads(capsys.readouterr().out) == output
    follow.assert_not_called()


def test_auto_without_cloud_budget_uses_operator_local_fleet() -> None:
    compute = _compute(
        SimpleNamespace(
            compute="auto",
            target=None,
            max_price=None,
            max_cost_usd=None,
            allow_on_demand=False,
            max_duration=3600,
        ),
        default_local_fleet="local-gpu",
    )
    assert compute.kind == "auto"
    assert compute.target == "local-gpu"
    assert compute.max_price is None
    assert compute.bounded_duration_seconds == 3600


def test_operator_preflight_parser_defers_eval_mode_to_recipe() -> None:
    args = build_parser().parse_args(["operator-preflight", "--json"])

    assert args.checkpoint_eval_backend is None
    assert args.target is None
    assert args.json is True


def test_operator_preflight_parser_accepts_local_target_override() -> None:
    args = build_parser().parse_args(
        ["operator-preflight", "--target", "alternate-local", "--json"]
    )

    assert args.target == "alternate-local"


def test_retry_uses_immutable_binding_target() -> None:
    request = _bound_retry_compute_request(
        {
            "request": {
                "kind": "local",
                "target": None,
                "max_price": None,
                "max_cost_usd": None,
                "allow_on_demand": False,
                "max_duration_seconds": 3600,
            },
            "selected": {"kind": "local", "target": "recorded-local"},
        },
        binding_target="recorded-local",
    )

    assert request["target"] == "recorded-local"


def test_local_retry_without_binding_target_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="binding has no local fleet"):
        _bound_retry_compute_request(
            {
                "request": {"kind": "auto", "target": None},
                "selected": {"kind": "spot", "target": None},
            },
            binding_target=None,
        )


def test_bound_attempt_resolves_only_its_selected_coordinator(tmp_path: Path) -> None:
    manifest = _manifest_only_run()
    compute = {
        **manifest.compute,
        "request": {**manifest.compute["request"], "target": "b2"},
        "selected": {**manifest.compute["selected"], "target": "b2"},
        "dstack_coordinator_id": "b2",
        "dstack_project": "main",
    }
    attempt = {**manifest.to_dict(), "compute": compute}
    binding = SimpleNamespace(
        coordinator_id="b2",
        project="main",
        target="b2",
    )
    authority = mock.MagicMock()
    authority.coordinator_binding.return_value = binding
    coordinator = SimpleNamespace(
        coordinator_id="b2",
        project="main",
        server_url="http://127.0.0.1:3002",
    )
    fleet = SimpleNamespace(name="b2", coordinator_id="b2")
    config = SimpleNamespace(
        coordinator=mock.Mock(return_value=coordinator),
        fleet=mock.Mock(return_value=fleet),
    )
    report = SimpleNamespace(dstack=config, config_path=tmp_path / "operator.toml")

    with (
        mock.patch("gradlab.experiment_cli._load_environment", return_value=report),
        mock.patch("gradlab.experiment_cli._ensure_coordinator_connection") as connection,
        mock.patch(
            "gradlab.experiment_cli.resolve_dstack_token",
            return_value=("b2-token", "macos-keychain"),
        ) as token,
    ):
        backend, observed_binding = _dstack_backend_for_attempt(
            tmp_path,
            authority,
            attempt,
        )

    assert observed_binding is binding
    assert backend.project == "main"
    assert backend.server_url == "http://127.0.0.1:3002"
    assert backend.environment["DSTACK_TOKEN"] == "b2-token"
    config.coordinator.assert_called_once_with("b2")
    config.fleet.assert_called_once_with("b2")
    connection.assert_called_once_with(coordinator)
    token.assert_called_once_with(coordinator)


def test_operator_preflight_reports_resolved_project_fleet_and_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracking = {"backend": "wandb", "delivery": "online"}
    for name in _required_operator_environment("none", tracking):
        monkeypatch.setenv(name, "operator-value")
    coordinator = SimpleNamespace(
        coordinator_id="primary",
        project="research",
        server_url="http://127.0.0.1:3000",
    )
    fleet = SimpleNamespace(
        name="configured-local",
        coordinator_id="primary",
        resources=DstackResources(),
    )
    dstack = SimpleNamespace(
        default_coordinator="primary",
        default_fleet="configured-local",
        coordinator=lambda _name=None: coordinator,
        fleet=lambda _name=None: fleet,
    )
    environment_report = SimpleNamespace(
        config_path=tmp_path / "operator.toml",
        config_present=True,
        dstack=dstack,
        source_for=lambda name, environment: (
            "operator-config" if str(environment.get(name) or "").strip() else "missing"
        ),
    )
    storage = SimpleNamespace(
        control=SimpleNamespace(),
        evaluation=SimpleNamespace(),
        models=SimpleNamespace(),
    )
    bucket = mock.MagicMock()
    bucket.iter_keys.return_value = iter(())
    connection_report = SimpleNamespace(
        as_manifest=lambda: {
            "mode": "managed-ssh-tunnel",
            "endpoint": "http://127.0.0.1:3000",
            "coordinator_id": "primary",
            "owned": True,
        }
    )
    with (
        mock.patch(
            "gradlab.experiment_cli._load_environment",
            return_value=environment_report,
        ),
        mock.patch(
            "gradlab.experiment_cli.RunStorageConfig.from_env",
            return_value=storage,
        ),
        mock.patch("gradlab.experiment_cli.RunAuthority", return_value=mock.MagicMock()),
        mock.patch("gradlab.experiment_cli.R2Bucket", return_value=bucket),
        mock.patch(
            "gradlab.experiment_cli._ensure_coordinator_connection",
            return_value=connection_report,
        ) as connection,
        mock.patch("gradlab.experiment_cli.DstackBackend.preflight"),
        mock.patch(
            "gradlab.experiment_cli.resolve_dstack_token",
            return_value=("token", "macos-keychain"),
        ),
        mock.patch(
            "gradlab.experiment_cli.wandb_entity_from_env",
            return_value="example-entity",
        ),
        mock.patch("wandb.Api") as wandb_api,
    ):
        wandb_api.return_value.projects.return_value = []
        _storage, _authority, backend, report = _operator_preflight(
            tmp_path,
            checkpoint_eval_backend="none",
            tracking=tracking,
        )

    assert backend.project == "research"
    assert report["dstack"]["coordinator_id"] == "primary"
    assert report["dstack"]["project"] == "research"
    assert report["dstack"]["connection"] == connection_report.as_manifest()
    connection.assert_called_once_with(coordinator)
    assert report["compute"] == {
        "local_fleet": "configured-local",
        "source": "operator-config",
        "resources": {"cpu": 12, "memory": "40GB", "gpu": "1", "disk": "50GB"},
        "resources_source": "operator-config",
    }


def test_main_always_closes_owned_coordinator_connections() -> None:
    handler = mock.Mock(side_effect=OperatorConfigurationError("unavailable"))
    parser = mock.Mock()
    parser.parse_args.return_value = SimpleNamespace(func=handler)

    with (
        mock.patch("gradlab.experiment_cli.build_parser", return_value=parser),
        mock.patch("gradlab.experiment_cli.close_coordinator_connections") as close,
    ):
        result = main([])

    assert result == 2
    close.assert_called_once_with()


def test_resume_submit_parser_requires_one_existing_run() -> None:
    run_id = new_run_id()
    args = build_parser().parse_args(["resume-submit", "--run", run_id, "--json"])

    assert args.run_id == run_id
    assert args.json is True


def test_launch_operator_preflight_runs_before_runtime_readiness(
    tmp_path: Path,
) -> None:
    goal = tmp_path / "experiments/goals/example/_goal.yaml"
    recipe = goal.parent / "recipes/ppo.yaml"
    args = SimpleNamespace(
        goal_file=None,
        recipe_file=recipe,
        seed=12,
        run_description=None,
        recipe_overrides=[],
        checkpoint_eval_backend="modal",
        compute="local",
        target="local-gpu",
        max_price=None,
        max_cost_usd=None,
        allow_on_demand=False,
        max_duration=3600,
        rom_path=None,
    )

    with (
        mock.patch("gradlab.experiment_cli.repository_root", return_value=tmp_path),
        mock.patch("gradlab.experiment_cli.clean_git_source_sha", return_value="a" * 40),
        mock.patch("gradlab.experiment_cli.current_git_branch", return_value="main"),
        mock.patch(
            "gradlab.experiment_cli._tracked_committed_path",
            side_effect=[recipe, goal],
        ),
        mock.patch(
            "gradlab.experiment_cli.compose_resolved_train_documents",
            return_value=SimpleNamespace(
                effective={
                    "train_config": {
                        "checkpoint_eval_backend": "modal",
                        "env_provider": "gradlab",
                        "tracking": {"backend": "wandb", "delivery": "online"},
                    }
                },
            ),
        ),
        mock.patch(
            "gradlab.experiment_cli._operator_preflight",
            side_effect=OperatorConfigurationError("missing operator credentials"),
        ),
        mock.patch("gradlab.experiment_cli.runtime_release_from_args") as runtime_release,
    ):
        with pytest.raises(OperatorConfigurationError, match="missing operator"):
            cmd_launch(args)

    runtime_release.assert_not_called()


def test_dedicated_direct_r2_launch_does_not_require_a_vault_worker_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRADLAB_DIRECT_R2_DEDICATED", "1")
    monkeypatch.delenv("GRADLAB_VAULT_WORKER_CAPABILITY_TOKEN", raising=False)
    monkeypatch.setenv("MLFLOW_OPERATOR_PROFILE", "fixture")
    monkeypatch.setenv("MLFLOW_ALLOWED_FLEETS", "b3")
    args = build_parser().parse_args([
        "launch",
        "--recipe-file", "experiments/goals/SuperMarioBros-Nes-v0/Level1-1/recipes/ppo_sil.yaml",
        "--worker-access", "direct-r2",
        "--compute", "local",
        "--target", "b3",
        "--checkpoint-eval-backend", "none",
        "--max-duration", "4h",
    ])
    backend = SimpleNamespace(select_compute=lambda request, **kwargs: (request, None))
    preflight = {"compute": {"local_fleet": "b3", "resources": DstackResources().as_manifest()}}
    with (
        mock.patch("gradlab.experiment_cli.clean_git_source_sha", return_value="a" * 40),
        mock.patch(
            "gradlab.experiment_cli._operator_preflight",
            return_value=(None, None, backend, preflight),
        ),
        mock.patch("gradlab.experiment_cli.mlflow_auth_mode", return_value="network"),
        mock.patch("gradlab.training_vault.worker_context") as worker_context,
        mock.patch(
            "gradlab.experiment_cli.runtime_release_from_args",
            side_effect=RuntimeError("reached runtime readiness"),
        ),
        pytest.raises(RuntimeError, match="reached runtime readiness"),
    ):
        cmd_launch(args)

    worker_context.assert_not_called()


def test_launch_rejects_invalid_recipe_override_before_external_preflight() -> None:
    root = Path.cwd().resolve()
    goal = (root / "experiments/goals/Breakout-Atari2600-v0/FirstWall/_goal.yaml").resolve()
    recipe = (goal.parent / "recipes/ppo.yaml").resolve()
    args = SimpleNamespace(
        goal_file=None,
        recipe_file=recipe,
        seed=12,
        run_description=None,
        recipe_overrides=["train.preprocessing.frame_skip=1"],
        checkpoint_eval_backend="none",
        compute="local",
        target="local-gpu",
        max_price=None,
        max_cost_usd=None,
        allow_on_demand=False,
        max_duration=3600,
        rom_path=None,
    )

    with (
        mock.patch("gradlab.experiment_cli.repository_root", return_value=root),
        mock.patch("gradlab.experiment_cli.clean_git_source_sha", return_value="a" * 40),
        mock.patch("gradlab.experiment_cli.current_git_branch", return_value="main"),
        mock.patch(
            "gradlab.experiment_cli._tracked_committed_path",
            side_effect=[recipe, goal],
        ),
        mock.patch("gradlab.experiment_cli._operator_preflight") as preflight,
        mock.patch("gradlab.experiment_cli.runtime_release_from_args") as runtime_release,
        pytest.raises(
            ValueError,
            match=r"unsupported flat field\(s\): preprocessing",
        ),
    ):
        cmd_launch(args)

    preflight.assert_not_called()
    runtime_release.assert_not_called()


def test_operator_configuration_error_is_concise_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GRADLAB_OPERATOR_CONFIG", str(tmp_path / "missing.toml"))
    for name in _required_operator_environment("none"):
        monkeypatch.delenv(name, raising=False)

    assert main(["operator-preflight", "--checkpoint-eval-backend", "none"]) == 2

    error = capsys.readouterr().err
    assert "operator configuration error" in error
    assert "GRADLAB_CONTROL_R2_ACCESS_KEY_ID" in error
    assert "Traceback" not in error


def test_public_dstack_state_never_exposes_raw_task_environment() -> None:
    value = _public_dstack_state(
        DstackTask(
            project="research",
            name="run-one",
            status="running",
            raw={
                "fleet": {"name": "local-gpu"},
                "submitted_at": "2026-07-24T16:00:00Z",
                "run_spec": {
                    "configuration": {
                        "env": {
                            "WANDB_API_KEY": "should-never-appear",
                            "GRADLAB_CONTROL_R2_SECRET_ACCESS_KEY": "also-secret",
                        }
                    }
                },
            },
        )
    )

    encoded = json.dumps(value, sort_keys=True)
    assert value["fleet"] == "local-gpu"
    assert "raw" not in value
    assert "should-never-appear" not in encoded
    assert "also-secret" not in encoded


def test_status_poller_observes_once_before_an_immediate_timeout(tmp_path: Path) -> None:
    value = {"completed": False}
    with (
        mock.patch("gradlab.experiment_cli._status", return_value=value) as status,
        mock.patch("gradlab.experiment_cli.time.monotonic", side_effect=[10.0, 10.0]),
        mock.patch("gradlab.experiment_cli.time.sleep") as sleep,
    ):
        assert list(
            _poll_status(
                tmp_path,
                "gradlab-" + "0" * 32,
                timeout=0.0,
                poll_seconds=2.0,
            )
        ) == [(value, True)]

    status.assert_called_once()
    sleep.assert_not_called()


def test_status_preserves_r2_semantics_when_bound_coordinator_is_unreachable(
    tmp_path: Path,
) -> None:
    manifest = _manifest_only_run()
    attempt = manifest.to_dict()
    semantic = {
        "run_id": manifest.run_id,
        "manifest": attempt,
        "terminal": None,
        "promotion": None,
        "public_index": None,
        "attempts": [attempt],
        "attempt_terminals": [],
        "cancel_requests": [],
    }
    authority = mock.MagicMock()
    authority.semantic_state.return_value = semantic
    authority.coordinator_binding.return_value = SimpleNamespace(
        coordinator_id="b2",
        project="main",
    )

    with (
        mock.patch(
            "gradlab.experiment_cli._storage",
            return_value=(SimpleNamespace(), authority),
        ),
        mock.patch(
            "gradlab.experiment_cli._dstack_backend_for_attempt",
            side_effect=RuntimeError("selected coordinator is offline"),
        ),
    ):
        value = _status(tmp_path, manifest.run_id)

    assert value["semantic"] == semantic
    assert value["dstack"] == {
        "coordinator_id": "b2",
        "project": "main",
        "task": manifest.compute["dstack_task"],
        "status": "unreachable",
        "terminal": False,
        "error_type": "RuntimeError",
    }
    assert value["completed"] is False
    assert value["scientific_success"] is False


@pytest.mark.parametrize("command", (cmd_follow, cmd_wait))
def test_observers_prefer_completion_over_simultaneous_timeout(
    command,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    value = {
        "completed": True,
        "dstack": {"status": "done"},
        "semantic": {},
    }
    args = SimpleNamespace(
        run_id="gradlab-" + "0" * 32,
        timeout=0.0,
        poll_seconds=2.0,
        until="terminal",
    )
    with (
        mock.patch("gradlab.experiment_cli.repository_root", return_value=tmp_path),
        mock.patch("gradlab.experiment_cli._poll_status", return_value=iter([(value, True)])),
    ):
        assert command(args) == 0

    assert json.loads(capsys.readouterr().out) == value


def test_follow_fingerprint_ignores_only_poll_observation_time() -> None:
    first = {
        "run_id": "gradlab-" + "a" * 32,
        "semantic": {
            "observed_at": 1.0,
            "attempts": [{"attempt_id": "attempt-" + "b" * 16}],
        },
    }
    second = {
        **first,
        "semantic": {**first["semantic"], "observed_at": 2.0},
    }

    assert _follow_fingerprint(first) == _follow_fingerprint(second)
    second["semantic"]["attempts"] = [
        {"attempt_id": "attempt-" + "b" * 16},
        {"attempt_id": "attempt-" + "c" * 16},
    ]
    assert _follow_fingerprint(first) != _follow_fingerprint(second)


@pytest.mark.parametrize(
    ("terminal_state", "expected_exit_code"),
    [
        ("succeeded", 0),
        ("stopped", 0),
        ("failed", 1),
        ("canceled", 1),
        ("interrupted", 1),
        ("resumable_failure", 1),
    ],
)
def test_launch_follow_streams_json_events_and_reflects_terminal_state(
    terminal_state: str,
    expected_exit_code: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_id = "gradlab-" + "a" * 32
    running = {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_terminal": None,
        "completed": False,
        "dstack": {"status": "running"},
        "semantic": {},
    }
    terminal = {
        **running,
        "attempt_terminal": {"state": terminal_state},
        "completed": True,
        "dstack": {"status": "done"},
    }

    with mock.patch(
        "gradlab.experiment_cli._poll_status",
        return_value=iter([(running, False), (terminal, False)]),
    ):
        result = _follow_run(
            tmp_path,
            run_id,
            timeout=3600,
            poll_seconds=2.0,
            json_events=True,
            terminal_exit_status=True,
        )

    assert result == expected_exit_code
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["event"] for event in events] == ["status", "terminal"]
    assert events[-1]["attempt_terminal"]["state"] == terminal_state


def test_launch_follow_reports_timeout_as_a_json_event(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_id = "gradlab-" + "b" * 32
    status = {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_terminal": None,
        "completed": False,
        "dstack": {"status": "unreachable"},
        "semantic": {},
    }

    with mock.patch(
        "gradlab.experiment_cli._poll_status",
        return_value=iter([(status, True)]),
    ):
        result = _follow_run(
            tmp_path,
            run_id,
            timeout=3600,
            poll_seconds=2.0,
            json_events=True,
            terminal_exit_status=True,
        )

    assert result == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["event"] for event in events] == ["status", "follow_timeout"]
    assert events[-1]["timeout_seconds"] == 3600


@pytest.mark.parametrize(
    ("semantic_terminal", "attempt_terminal", "dstack_terminal", "expected"),
    [
        (None, None, False, False),
        (
            None,
            {"state": "succeeded", "acceptance_required": True},
            False,
            False,
        ),
        (
            None,
            {"state": "succeeded", "acceptance_required": True},
            True,
            False,
        ),
        (
            {"state": "succeeded"},
            {"state": "succeeded", "acceptance_required": True},
            True,
            True,
        ),
        (
            None,
            {"state": "succeeded", "acceptance_required": False},
            True,
            True,
        ),
        (
            None,
            {"state": "failed", "acceptance_required": True},
            True,
            True,
        ),
        (
            None,
            {"state": "resumable_failure", "acceptance_required": True},
            True,
            True,
        ),
    ],
)
def test_run_completed_requires_receipts_expected_for_the_attempt(
    semantic_terminal: dict[str, object] | None,
    attempt_terminal: dict[str, object] | None,
    dstack_terminal: bool,
    expected: bool,
) -> None:
    assert (
        _run_completed(
            semantic_terminal=semantic_terminal,
            attempt_terminal=attempt_terminal,
            dstack_terminal=dstack_terminal,
        )
        is expected
    )


def test_designed_early_stop_failure_is_non_resumable() -> None:
    with pytest.raises(RuntimeError, match="non-resumable"):
        _require_retryable_attempt_terminal(
            {
                "state": "failed",
                "stop_reason": "early_stop_failure:return_plateau",
            }
        )

    _require_retryable_attempt_terminal(
        {
            "state": "resumable_failure",
            "stop_reason": "supervisor_failure",
        }
    )

    with pytest.raises(RuntimeError, match="non-resumable"):
        _require_retryable_attempt_terminal(
            {
                "state": "stopped",
                "stop_reason": "early_stop_neutral:return_plateau",
            }
        )


def test_on_demand_requires_explicit_permission() -> None:
    with pytest.raises(ValueError, match="requires --allow-on-demand"):
        _compute(
            SimpleNamespace(
                compute="on-demand",
                target="aws",
                max_price=2.0,
                max_cost_usd=10.0,
                allow_on_demand=False,
                max_duration=3600,
            )
        )


def test_retry_task_name_preserves_run_and_changes_attempt() -> None:
    run_id = new_run_id()
    attempt_id = new_attempt_id()

    assert _task_name(run_id, attempt_id, initial=True) == run_id
    retry_name = _task_name(run_id, attempt_id, initial=False)
    assert retry_name.startswith("gradlab-")
    assert len(retry_name) == len(run_id)
    assert _task_name(run_id, attempt_id, initial=False) == retry_name
    assert _task_name(new_run_id(), attempt_id, initial=False) != retry_name
    assert _task_name(run_id, new_attempt_id(), initial=False) != retry_name


def test_latest_attempt_terminal_does_not_reuse_prior_attempt_receipt() -> None:
    first = _manifest_only_run().to_dict()
    second = {
        **first,
        "attempt_id": new_attempt_id(),
        "created_at": "2026-07-26T00:00:01Z",
    }
    first_terminal = {
        "attempt_id": first["attempt_id"],
        "completed_at": "2026-07-26T00:00:00Z",
    }
    state = {
        "attempts": [first, second],
        "attempt_terminals": [first_terminal],
    }

    assert _latest_attempt_terminal(state) is None
    second_terminal = {
        "attempt_id": second["attempt_id"],
        "completed_at": "2026-07-26T00:00:02Z",
    }
    state["attempt_terminals"].append(second_terminal)
    assert _latest_attempt_terminal(state) == second_terminal


def test_reconciliation_accepts_deployed_goal_variant_schema_one_without_mutating_source() -> None:
    document = _manifest_only_run().to_dict()
    document["goal_variant"]["schema_version"] = 1

    manifest = _reconciliation_manifest(document)

    assert manifest.goal_variant["schema_version"] == 2
    assert document["goal_variant"]["schema_version"] == 1


def _pre_submit_authority(tmp_path: Path):
    from gradlab.r2_store import BucketConfig, RunStorageConfig
    from gradlab.run_authority import RunAuthority

    return RunAuthority(
        RunStorageConfig(
            control=BucketConfig((tmp_path / "control").as_uri()),
            evaluation=BucketConfig((tmp_path / "eval").as_uri()),
            models=BucketConfig(
                (tmp_path / "models").as_uri(),
                public_base_url="https://models.example.test",
            ),
        )
    )


def test_pre_submit_failure_records_typed_attempt_evidence(tmp_path: Path) -> None:
    manifest = _manifest_only_run()
    authority = _pre_submit_authority(tmp_path)
    authority.create_manifest(manifest)

    _record_pre_submit_failure(authority, manifest)

    receipt = authority.semantic_state(manifest.run_id)["attempt_terminals"][0]
    assert receipt["run_id"] == manifest.run_id
    assert receipt["attempt_id"] == manifest.attempt_id
    assert receipt["state"] == "resumable_failure"
    assert receipt["stop_reason"] == "pre_submit_failure"
    assert receipt["final_step"] == 0
    assert receipt["drain"]["complete"] is False


def test_retry_cannot_change_frozen_tracking_or_service_identity(tmp_path: Path) -> None:
    manifest = _manifest_only_run()
    authority = _pre_submit_authority(tmp_path)
    authority.create_manifest(manifest)
    attempt_id = new_attempt_id()
    tracking = {
        "backend": "mlflow",
        "delivery": "online",
        "sources": {"backend": "launch override", "delivery": "built-in default"},
    }
    with pytest.raises(ValueError, match="tracking selection"):
        authority.create_attempt_manifest(replace(manifest, attempt_id=attempt_id, tracking=tracking, wandb={}))
    with pytest.raises(ValueError, match="service identity"):
        authority.create_attempt_manifest(
            replace(manifest, attempt_id=attempt_id, wandb={**manifest.wandb, "entity": "other"})
        )


def test_mlflow_private_route_rejects_unapproved_fleet(monkeypatch) -> None:
    monkeypatch.setenv("MLFLOW_OPERATOR_PROFILE", "pilot-profile")
    monkeypatch.setenv("MLFLOW_ALLOWED_FLEETS", "private-gpu")
    local = ComputeRequest(
        kind="local", target="private-gpu", max_price=None, max_cost_usd=None,
        allow_on_demand=False, max_duration_seconds=3600,
    )
    assert _preflight_mlflow_compute_route(local) == "pilot-profile"
    with pytest.raises(RuntimeError, match="approved private route"):
        _preflight_mlflow_compute_route(replace(local, target="other-gpu"))
    with pytest.raises(RuntimeError, match="approved private route"):
        _preflight_mlflow_compute_route(replace(local, kind="spot"))
    assert _preflight_mlflow_service_uri("https://private.example.test/mlflow") == (
        "https://private.example.test/mlflow"
    )
    with pytest.raises(RuntimeError, match="HTTPS service URI"):
        _preflight_mlflow_service_uri("http://private.example.test/mlflow")


def test_local_only_mlflow_launch_requires_storage_but_no_service_credentials() -> None:
    required = _required_operator_environment(
        "training-container", {"backend": "mlflow", "delivery": "local_only"}
    )
    assert "GRADLAB_CONTROL_R2_URI" in required
    assert not any(name.startswith("MLFLOW_") for name in required)
    assert "WANDB_API_KEY" not in required


def test_private_mlflow_ca_is_frozen_as_required_task_secret() -> None:
    tracking = {
        "backend": "mlflow",
        "delivery": "online",
        "private_tls_ca": True,
        "auth_mode": "network",
    }
    required = _required_operator_environment("none", tracking)
    assert "GRADLAB_MLFLOW_TLS_CA_B64" in required
    assert "GRADLAB_MLFLOW_TLS_CA_B64" not in _required_operator_environment(
        "none", {"backend": "mlflow", "delivery": "online"}
    )
    assert "GRADLAB_MLFLOW_TLS_CA_B64" not in _required_operator_environment(
        "none", {"backend": "wandb", "delivery": "online"}
    )

    manifest = SimpleNamespace(
        run_id=new_run_id(),
        image_digest="docker:example/gradlab@sha256:" + "a" * 64,
        compute={
            "selected": {
                "kind": "local", "target": "private-gpu", "max_price": None,
                "max_cost_usd": None, "allow_on_demand": False,
                "max_duration_seconds": 3600,
            },
            "dstack_task": "private-mlflow-ca",
        },
        modal={"enabled": False, "environment_name": "gradlab-eval"},
        tracking=tracking,
    )
    task = _task_request(manifest, manifest_uri="s3://control/run/manifest.json")
    assert "GRADLAB_MLFLOW_TLS_CA_B64" in task.secret_env
    assert "MLFLOW_AUTH_MODE" in task.secret_env
    assert "MLFLOW_TRACKING_PASSWORD" not in task.secret_env

    run = _manifest_only_run()
    tracking = {
        **tracking,
        "sources": {"backend": "launch override", "delivery": "launch override"},
        "operator_profile": "pilot",
    }
    private_run = replace(run, tracking=tracking, wandb={})
    private_run.validate()
    assert RunManifest.from_dict(private_run.to_dict()).tracking["auth_mode"] == "network"
    with pytest.raises(ValueError, match="auth_mode"):
        replace(private_run, tracking={**tracking, "auth_mode": "anonymous"}).validate()
    with pytest.raises(ValueError, match="private_tls_ca"):
        replace(private_run, tracking={**tracking, "private_tls_ca": "yes"}).validate()


@pytest.mark.parametrize("invalid", ["activity", "binding_hash", "missing_binding"])
def test_pre_submit_failure_rejects_activity_or_invalid_binding(
    tmp_path: Path, invalid: str
) -> None:
    manifest = _manifest_only_run()
    authority = _pre_submit_authority(tmp_path)
    authority.create_manifest(manifest)
    prefix = f"runs/{manifest.run_id}/attempts/{manifest.attempt_id}"
    if invalid == "activity":
        authority.control.put_json(f"{prefix}/activity.json", {"started": True})
    elif invalid == "binding_hash":
        key = f"{prefix}/coordinator.json"
        binding = authority.control.get_json_optional(key)
        binding["manifest_sha256"] = "0" * 64
        authority.control.put_json(key, binding, create_only=False)
    else:
        (tmp_path / "control" / prefix / "coordinator.json").unlink()

    with pytest.raises(RuntimeError):
        _record_pre_submit_failure(authority, manifest)
    assert authority.control.get_json_optional(f"{prefix}/terminal.json") is None


def test_terminal_task_without_receipt_records_typed_startup_failure() -> None:
    manifest = _manifest_only_run()
    authority = mock.MagicMock()
    task = DstackTask(project="research", name="gradlab-retry", status="failed")

    _record_terminal_task_without_receipt(
        authority,
        manifest,
        task,
        writer_lease=SimpleNamespace(
            run_id=manifest.run_id,
            attempt_id=manifest.attempt_id,
        ),
    )

    receipt = authority.create_attempt_terminal.call_args.args[0]
    assert receipt.run_id == manifest.run_id
    assert receipt.attempt_id == manifest.attempt_id
    assert receipt.state == "resumable_failure"
    assert receipt.stop_reason == "supervisor_startup_failure"
    assert receipt.drain["phase"] == "startup/recovery"
    assert "terminal status 'failed'" in receipt.drain["failure"]


def test_active_task_without_receipt_cannot_be_sealed() -> None:
    manifest = _manifest_only_run()
    authority = mock.MagicMock()
    task = DstackTask(project="research", name="gradlab-retry", status="running")

    with pytest.raises(RuntimeError, match="while its dstack task is active"):
        _record_terminal_task_without_receipt(
            authority,
            manifest,
            task,
            writer_lease=SimpleNamespace(
                run_id=manifest.run_id,
                attempt_id=manifest.attempt_id,
            ),
        )


def test_reconcile_acquires_lease_writes_r2_before_wandb_and_releases(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = _manifest_only_run()
    document = manifest.to_dict()
    state = {
        "run_id": manifest.run_id,
        "manifest": document,
        "attempts": [document],
        "attempt_terminals": [],
        "public_index": {
            "checkpoints": [
                {
                    "checkpoint_id": "checkpoint-17-" + "a" * 16,
                    "step": 17,
                }
            ]
        },
    }
    authority = mock.MagicMock()
    authority.semantic_state.side_effect = [state, state]
    lease = SimpleNamespace(
        run_id=manifest.run_id,
        attempt_id=manifest.attempt_id,
    )
    authority.acquire_lease.return_value = lease
    events: list[str] = []
    authority.create_attempt_terminal.side_effect = lambda _receipt, **_kwargs: events.append("r2")
    backend = mock.MagicMock()
    backend.status.return_value = DstackTask(
        project="research",
        name=str(manifest.compute["dstack_task"]),
        status="failed",
    )
    args = SimpleNamespace(
        run_id=manifest.run_id,
        stop_reason="learner_failure",
        evidence_sha256=["f" * 64],
        json=True,
    )

    with (
        mock.patch("gradlab.experiment_cli.repository_root", return_value=tmp_path),
        mock.patch(
            "gradlab.experiment_cli._storage",
            return_value=(SimpleNamespace(), authority),
        ),
        mock.patch(
            "gradlab.experiment_cli._dstack_backend_for_attempt",
            return_value=(backend, SimpleNamespace(coordinator_id="primary")),
        ),
        mock.patch(
            "gradlab.experiment_cli._project_reconciled_terminal",
            side_effect=lambda *_args, **_kwargs: (events.append("wandb") or True),
        ),
    ):
        assert cmd_reconcile(args) == 0

    assert events == ["r2", "wandb"]
    authority.acquire_lease.assert_called_once()
    authority.release_lease.assert_called_once_with(lease)
    receipt = authority.create_attempt_terminal.call_args.args[0]
    assert receipt.state == "resumable_failure"
    assert receipt.stop_reason == "learner_failure"
    assert receipt.final_step == 17
    assert receipt.checkpoint_inventory == tuple(state["public_index"]["checkpoints"])
    assert receipt.drain["recovered_checkpoint_count"] == 1
    assert receipt.drain["evidence_sha256"] == ["f" * 64]
    output = json.loads(capsys.readouterr().out)
    assert output["wandb_projected"] is True


def test_reconciled_failure_closes_wandb_with_nonzero_exit() -> None:
    manifest = _manifest_only_run()
    projector = mock.MagicMock()
    receipt = SimpleNamespace(
        state="resumable_failure", stop_reason="supervisor_startup_failure",
        final_step=0, checkpoint_inventory=(),
    )

    with (
        mock.patch(
            "gradlab.experiment_cli.WandbProjector.resume",
            return_value=projector,
        ) as resume,
        mock.patch("gradlab.experiment_cli.publish_terminal_summary") as publish,
    ):
        _project_reconciled_terminal(manifest, receipt)

    resume.assert_called_once_with(
        {
            "wandb_run_id": manifest.run_id,
            "wandb_entity": manifest.wandb["entity"],
            "wandb_project": manifest.wandb["project"],
            "wandb_mode": "online",
            "wandb_display_name": manifest.wandb.get("display_name"),
            "wandb_group": manifest.wandb.get("group"),
            "metrics_schema_version": METRICS_SCHEMA_VERSION,
        },
        allow_create=True,
        update_finish_state=True,
    )
    publish.assert_called_once_with(projector.run, receipt)
    projector.close.assert_called_once_with(timeout_seconds=300, exit_code=1)


def test_reconciled_stopped_run_closes_wandb_with_zero_exit() -> None:
    manifest = _manifest_only_run()
    projector = mock.MagicMock()
    receipt = SimpleNamespace(
        state="stopped", stop_reason="training_plateau", final_step=17,
        checkpoint_inventory=({"step": 17},),
    )

    with (
        mock.patch(
            "gradlab.experiment_cli.WandbProjector.resume",
            return_value=projector,
        ) as resume,
        mock.patch("gradlab.experiment_cli.publish_terminal_summary"),
    ):
        _project_reconciled_terminal(manifest, receipt)

    projector.close.assert_called_once_with(timeout_seconds=300, exit_code=0)
    assert resume.call_args.kwargs["allow_create"] is False


def _reconciled_mlflow_manifest(delivery="online"):
    return replace(_manifest_only_run(), tracking={
        "backend": "mlflow", "delivery": delivery,
        "sources": {"backend": "test override", "delivery": "test override"},
    }, wandb={})


@pytest.mark.parametrize("delivery", ["online", "local_only"])
def test_reconciled_mlflow_uses_only_its_existing_binding(monkeypatch, delivery) -> None:
    manifest = _reconciled_mlflow_manifest(delivery)
    receipt = SimpleNamespace(state="resumable_failure", stop_reason="forced_cancel_before_drain")
    uri = "https://mlflow.example.test"
    service_id = "1" * 32
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "proxy-placeholder")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "proxy-placeholder")
    authority = mock.MagicMock()
    authority.control.get_json_optional.return_value = {
        "schema_version": 1, "run_id": manifest.run_id, "backend": "mlflow",
        "service_run_id": service_id, "service_url": f"{uri}/#/experiments/7/runs/{service_id}",
    }
    client = mock.MagicMock()
    client.get_run.return_value = SimpleNamespace(
        info=SimpleNamespace(experiment_id="7"), data=SimpleNamespace(tags={"gradlab.run_id": manifest.run_id}),
    )
    with (
        mock.patch("mlflow.tracking.MlflowClient", return_value=client) as constructor,
        mock.patch("gradlab.mlflow_delivery.MlflowDelivery.publish_terminal") as publish,
        mock.patch("gradlab.experiment_cli.WandbProjector.resume") as wandb,
    ):
        assert _project_reconciled_terminal(manifest, receipt, authority=authority) is (delivery == "online")
    wandb.assert_not_called()
    if delivery == "online":
        constructor.assert_called_once_with(tracking_uri=uri)
        client.get_run.assert_called_once_with(service_id)
        client.create_run.assert_not_called()
        publish.assert_called_once_with(state=receipt.state, reason=receipt.stop_reason, timeout_seconds=300)
    else:
        constructor.assert_not_called()
        publish.assert_not_called()
        authority.control.get_json_optional.assert_not_called()


@pytest.mark.parametrize("mismatch", ["missing", "binding_run", "backend", "service_uri", "service_run_tag"])
def test_reconciled_mlflow_rejects_unverified_identity(monkeypatch, mismatch) -> None:
    manifest = _reconciled_mlflow_manifest()
    receipt = SimpleNamespace(state="resumable_failure", stop_reason="forced_cancel_before_drain")
    uri = "https://mlflow.example.test"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "proxy-placeholder")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "proxy-placeholder")
    authority = mock.MagicMock()
    binding = {"schema_version": 1, "run_id": manifest.run_id, "backend": "mlflow",
               "service_run_id": "1" * 32, "service_url": uri + "/#/experiments/7/runs/" + "1" * 32}
    if mismatch == "binding_run":
        binding["run_id"] = new_run_id()
    if mismatch == "backend":
        binding["backend"] = "wandb"
    if mismatch == "service_uri":
        binding["service_url"] = "https://another.example.test/#/experiments/7/runs/" + "1" * 32
    authority.control.get_json_optional.return_value = None if mismatch == "missing" else binding
    client = mock.MagicMock()
    client.get_run.return_value = SimpleNamespace(
        info=SimpleNamespace(experiment_id="7"), data=SimpleNamespace(tags={"gradlab.run_id": new_run_id()}),
    )
    with (
        mock.patch("mlflow.tracking.MlflowClient", return_value=client),
        mock.patch("gradlab.mlflow_delivery.MlflowDelivery.publish_terminal") as publish,
        mock.patch("gradlab.experiment_cli.WandbProjector.resume") as wandb,
        pytest.raises(RuntimeError, match="binding|identity"),
    ):
        _project_reconciled_terminal(manifest, receipt, authority=authority)
    publish.assert_not_called()
    wandb.assert_not_called()


def test_reconcile_projection_retry_preserves_one_authoritative_receipt(tmp_path, capsys) -> None:
    manifest = _reconciled_mlflow_manifest()
    authority = _pre_submit_authority(tmp_path)
    authority.create_manifest(manifest)
    backend = mock.MagicMock()
    backend.status.return_value = DstackTask(
        project="research", name=str(manifest.compute["dstack_task"]), status="failed",
    )
    args = SimpleNamespace(run_id=manifest.run_id, stop_reason="forced_cancel_before_drain",
                           evidence_sha256=["f" * 64], json=True)
    with (
        mock.patch("gradlab.experiment_cli.repository_root", return_value=tmp_path),
        mock.patch("gradlab.experiment_cli._storage", return_value=(None, authority)),
        mock.patch("gradlab.experiment_cli._dstack_backend_for_attempt", return_value=(backend, None)),
        mock.patch("gradlab.experiment_cli._project_reconciled_terminal",
                   side_effect=[RuntimeError("temporary selected-service failure"), True]) as project,
    ):
        with pytest.raises(RuntimeError, match="selected-service failure"):
            cmd_reconcile(args)
        first = authority.semantic_state(manifest.run_id)["attempt_terminals"]
        assert len(first) == 1
        assert cmd_reconcile(args) == 0
    assert authority.semantic_state(manifest.run_id)["attempt_terminals"] == first
    assert project.call_count == 2
    output = json.loads(capsys.readouterr().out)
    assert output["terminal_created"] is False
    assert output["tracking_backend"] == "mlflow"
    assert output["service_projected"] is True
    assert output["wandb_projected"] is False


def test_shared_submission_checks_only_the_staged_direct_r2_recipe() -> None:
    from gradlab.experiment_cli import _manifest_only_submission
    from gradlab.run_authority import RunAuthority

    original = _manifest_only_run()
    payload = b'{"fixture":true}'
    manifest = replace(
        original,
        recipe_sha256=hashlib.sha256(payload).hexdigest(),
        compute={**original.compute, "direct_r2": {"secret_ref": "fixture"},
                 "shared_training": {"max_concurrent_runs": 2}},
    )
    authority = object.__new__(RunAuthority)
    authority.control = mock.Mock()
    authority.evaluation = mock.Mock()
    authority.models = mock.Mock()
    authority.semantic_state = mock.Mock(return_value={
        "manifest": manifest.to_dict(), "attempts": [manifest.to_dict()],
    })
    authority.evaluation.iter_keys.return_value = iter(())
    authority.models.iter_keys.return_value = iter(())
    run = manifest.run_id
    recipe = authority.scoped_recipe_document_key(run, manifest.recipe_sha256)
    base = [f"runs/{run}/manifest.json", f"runs/{run}/attempts/{manifest.attempt_id}/manifest.json",
            authority.coordinator_binding_key(run, manifest.attempt_id)]
    authority.control.iter_keys.return_value = [*base, recipe]
    authority.control.get_bytes.return_value = payload
    assert _manifest_only_submission(authority, run).to_dict() == manifest.to_dict()
    authority.control.get_bytes.assert_called_once_with(recipe)
    authority.control.get_bytes.return_value = b"changed"
    with pytest.raises(RuntimeError, match="recipe"):
        _manifest_only_submission(authority, run)
    authority.control.get_bytes.return_value = payload
    for extra in ([], [recipe, f"runs/{run}/writer-lease.json"], [recipe, recipe + ".other"]):
        authority.control.iter_keys.return_value = [*base, *extra]
        with pytest.raises(RuntimeError):
            _manifest_only_submission(authority, run)
    non_direct = replace(manifest, compute=original.compute).to_dict()
    authority.semantic_state.return_value = {"manifest": non_direct, "attempts": [non_direct]}
    authority.control.iter_keys.return_value = [*base, recipe]
    with pytest.raises(RuntimeError, match="beyond"):
        _manifest_only_submission(authority, run)


def test_dedicated_submit_claim_survives_lost_acknowledgement() -> None:
    from gradlab.direct_r2_access import CAPABILITY, secret_ref
    from gradlab.experiment_cli import _dedicated_submission_key, _submit_dedicated_direct_r2
    from gradlab.r2_store import ConditionalWriteConflict

    original = _manifest_only_run()
    ref = secret_ref(original.attempt_id)
    manifest = replace(
        original, compute={**original.compute, "direct_r2": {"secret_ref": ref}},
        modal={**original.modal, "enabled": False},
    )
    authority = mock.Mock()
    authority.control.put_json.side_effect = [None, ConditionalWriteConflict("already claimed")]
    backend = mock.Mock()
    backend.environment = {"GRADLAB_DIRECT_R2_SCHEDULING": "1", "GRADLAB_DIRECT_R2_DEDICATED": "1"}
    uri = f"s3://control-private/runs/{manifest.run_id}/manifest.json"

    def lose_acknowledgement(request):
        assert request.secret_bindings == {CAPABILITY: ref}
        assert request.plain_env["GRADLAB_DIRECT_R2_RUN_ID"] == manifest.run_id
        assert request.plain_env["GRADLAB_DIRECT_R2_ATTEMPT_ID"] == manifest.attempt_id
        assert backend.environment[ref] == "synthetic grant"
        assert authority.control.put_json.call_args.args[0] == _dedicated_submission_key(manifest)
        assert authority.control.put_json.call_args.kwargs == {"create_only": True}
        raise RuntimeError("lost coordinator acknowledgement")

    backend.submit.side_effect = lose_acknowledgement
    with mock.patch("gradlab.direct_r2_access.issue", return_value="synthetic grant"):
        with pytest.raises(RuntimeError, match="lost coordinator acknowledgement"):
            _submit_dedicated_direct_r2(manifest, uri, None, authority, backend)
        assert ref not in backend.environment
        with pytest.raises(ConditionalWriteConflict):
            _submit_dedicated_direct_r2(manifest, uri, None, authority, backend)
    assert backend.submit.call_count == 1


def test_resume_submit_recovers_only_the_original_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = _manifest_only_run()
    document = manifest.to_dict()
    prefix = f"runs/{manifest.run_id}"
    authority = mock.MagicMock()
    authority.run_prefix.return_value = prefix
    binding_key = f"{prefix}/attempts/{manifest.attempt_id}/coordinator.json"
    authority.coordinator_binding_key.return_value = binding_key
    authority.semantic_state.return_value = {
        "run_id": manifest.run_id,
        "manifest": document,
        "terminal": None,
        "promotion": None,
        "public_index": None,
        "eval_intents": 0,
        "eval_results": 0,
        "verified_eval_results": 0,
        "attempts": [document],
        "attempt_terminals": [],
    }
    authority.control.iter_keys.return_value = iter(
        [
            f"{prefix}/manifest.json",
            f"{prefix}/attempts/{manifest.attempt_id}/manifest.json",
            binding_key,
        ]
    )
    authority.control.uri.side_effect = lambda key: f"s3://control-private/{key}"
    authority.evaluation.iter_keys.return_value = iter(())
    authority.models.iter_keys.return_value = iter(())
    authority.models.public_url.return_value = (
        f"https://models.example/runs/{manifest.run_id}/index.json"
    )
    storage = SimpleNamespace()
    backend = mock.MagicMock()
    backend.status.side_effect = KeyError("not found")
    backend.submit.return_value = DstackTask(
        project="research",
        name=manifest.run_id,
        status="submitted",
    )

    with (
        mock.patch("gradlab.experiment_cli.repository_root", return_value=tmp_path),
        mock.patch(
            "gradlab.experiment_cli._storage",
            return_value=(storage, authority),
        ),
        mock.patch("gradlab.experiment_cli._required_operator_environment", return_value=()),
        mock.patch(
            "gradlab.experiment_cli._dstack_backend_for_attempt",
            return_value=(backend, SimpleNamespace(coordinator_id="primary")),
        ),
    ):
        assert cmd_resume_submit(SimpleNamespace(run_id=manifest.run_id, json=True)) == 0

    submitted_request = backend.submit.call_args.args[0]
    assert submitted_request.run_id == manifest.run_id
    assert submitted_request.task_name == manifest.run_id
    assert submitted_request.manifest_uri == (
        f"s3://control-private/runs/{manifest.run_id}/manifest.json"
    )
    output = json.loads(capsys.readouterr().out)
    assert output["run_id"] == manifest.run_id
    assert output["attempt_id"] == manifest.attempt_id
    assert output["resumed_submission"] is True


def test_resume_submit_rejects_any_post_manifest_run_state(
    tmp_path: Path,
) -> None:
    manifest = _manifest_only_run()
    document = manifest.to_dict()
    prefix = f"runs/{manifest.run_id}"
    authority = mock.MagicMock()
    authority.run_prefix.return_value = prefix
    authority.semantic_state.return_value = {
        "run_id": manifest.run_id,
        "manifest": document,
        "terminal": None,
        "promotion": None,
        "public_index": None,
        "eval_intents": 0,
        "eval_results": 0,
        "verified_eval_results": 0,
        "attempts": [document],
        "attempt_terminals": [],
    }
    authority.control.iter_keys.return_value = iter(
        [
            f"{prefix}/manifest.json",
            f"{prefix}/writer-lease.json",
            f"{prefix}/attempts/{manifest.attempt_id}/manifest.json",
        ]
    )

    with (
        mock.patch("gradlab.experiment_cli.repository_root", return_value=tmp_path),
        mock.patch(
            "gradlab.experiment_cli._storage",
            return_value=(SimpleNamespace(), authority),
        ),
        mock.patch("gradlab.experiment_cli._operator_preflight") as preflight,
        pytest.raises(RuntimeError, match="control state beyond"),
    ):
        cmd_resume_submit(SimpleNamespace(run_id=manifest.run_id, json=True))

    preflight.assert_not_called()


def test_launch_parser_supports_explicit_training_only_runs() -> None:
    args = build_parser().parse_args(
        [
            "launch",
            "--recipe-file",
            "experiments/goals/goal/recipes/ppo.yaml",
            "--seed",
            "123",
            "--run-description",
            "training-only search rung",
            "--checkpoint-eval-backend",
            "none",
            "--submission-key",
            "autoresearch-study-rung-1",
        ]
    )

    assert args.checkpoint_eval_backend == "none"
    assert args.submission_key == "autoresearch-study-rung-1"


def test_training_only_task_does_not_receive_modal_credentials() -> None:
    manifest = SimpleNamespace(
        run_id=new_run_id(),
        image_digest="docker:example/gradlab@sha256:" + "a" * 64,
        compute={
            "selected": {
                "kind": "local",
                "target": "local-gpu",
                "max_price": None,
                "max_cost_usd": None,
                "allow_on_demand": False,
                "max_duration_seconds": 3600,
            },
            "dstack_task": "training-only",
        },
        modal={"enabled": False, "environment_name": "gradlab-eval"},
    )

    task = _task_request(manifest, manifest_uri="s3://control/run/manifest.json")

    assert "MODAL_TOKEN_ID" not in task.secret_env
    assert "MODAL_TOKEN_SECRET" not in task.secret_env
    assert not any(value.startswith("MODAL_ENVIRONMENT=") for value in task.secret_env)
    assert task.rom_mount is None


def test_fault_fixture_switch_is_bound_only_through_manifest_compute() -> None:
    manifest = SimpleNamespace(
        run_id=new_run_id(),
        image_digest="docker:example/gradlab@sha256:" + "a" * 64,
        compute={
            "selected": {
                "kind": "local",
                "target": "local-gpu",
                "max_price": None,
                "max_cost_usd": None,
                "allow_on_demand": False,
                "max_duration_seconds": 120,
            },
            "dstack_task": "fault-fixture",
            "supervision_fault_fixture": "failed-result-live-process",
        },
        modal={"enabled": False, "environment_name": "gradlab-eval"},
    )

    task = _task_request(manifest, manifest_uri="s3://control/run/manifest.json")

    assert task.plain_env == {"GRADLAB_SUPERVISION_FAULT_FIXTURE": "failed-result-live-process"}
    assert "GRADLAB_SUPERVISION_FAULT_FIXTURE" not in task.secret_env


def test_rom_free_provider_does_not_require_or_stage_an_asset() -> None:
    assert (
        _stage_rom(
            SimpleNamespace(),
            env_provider="gradlab",
            game="Bandit-v0",
            rom_path=None,
        )
        is None
    )


def test_vizdoom_iwad_is_staged_by_digest_in_private_evaluation_storage(
    tmp_path: Path,
) -> None:
    iwad = tmp_path / "doom2.wad"
    iwad.write_bytes(b"IWADdoom")

    writes: list[tuple[str, object]] = []

    class EvaluationBucket:
        @staticmethod
        def uri(key: str) -> str:
            return f"s3://private-evaluation/{key}"

        @staticmethod
        def put_file(key: str, path: Path, **kwargs) -> None:
            writes.append((key, (path.read_bytes(), kwargs)))

        @staticmethod
        def put_json(key: str, value: object, **kwargs) -> None:
            writes.append((key, (value, kwargs)))

    staged = _stage_vizdoom_iwad(
        SimpleNamespace(evaluation=EvaluationBucket()),
        vizdoom_iwad_binding(iwad),
    )

    assert staged["object_uri"].startswith(
        "s3://private-evaluation/vizdoom-iwad/v1/objects/sha256/"
    )
    assert staged["sha256"] in staged["object_uri"]
    assert writes[0][1][0] == iwad.read_bytes()
    assert writes[1][0] == f"vizdoom-iwad/v1/manifests/sha256/{staged['sha256']}.json"


def test_rom_free_launch_contract_omits_null_asset() -> None:
    goal = Path("experiments/goals/gradlab__bandit/_goal.yaml")
    resolved = compose_resolved_train_documents(
        goal,
        goal.parent / "recipes/ppo.yaml",
        source_sha="a" * 40,
    )
    contract = _bind_launch_contract(
        resolved.effective,
        asset=None,
        checkpoint_eval_backend="none",
    )
    base_contract = _bind_launch_contract(
        resolved.base,
        asset=None,
        checkpoint_eval_backend="none",
    )

    assert "rom_asset_manifest" not in contract["train_config"]
    build_recipe_document(
        contract,
        repo_root=Path.cwd(),
        source_commit="a" * 40,
        run_description="ROM-free launch contract regression",
        seed=123,
        runtime_image_ref="docker:example/gradlab@sha256:" + "b" * 64,
        base_materialized_recipe=base_contract,
        canonical_goal=resolved.canonical_goal,
    )


@pytest.mark.parametrize("abort", [False, True])
def test_cancel_persists_request_before_optional_dstack_abort(
    abort: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_id = "gradlab-0123456789abcdef0123456789abcdef"
    attempt_id = "attempt-0123456789abcdef"
    attempt = {
        "attempt_id": attempt_id,
        "compute": {"dstack_task": run_id},
    }
    authority = mock.Mock()
    authority.semantic_state.return_value = {
        "run_id": run_id,
        "attempts": [attempt],
        "attempt_terminals": [],
    }
    authority.request_cancel.return_value = {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "requested_at": "2026-08-07T12:00:00Z",
    }
    backend = mock.Mock()

    with (
        mock.patch("gradlab.experiment_cli.repository_root", return_value=Path.cwd()),
        mock.patch(
            "gradlab.experiment_cli._storage",
            return_value=(mock.Mock(), authority),
        ),
        mock.patch(
            "gradlab.experiment_cli._dstack_backend_for_attempt",
            return_value=(backend, SimpleNamespace(coordinator_id="primary")),
        ),
    ):
        assert cmd_cancel(SimpleNamespace(run_id=run_id, abort=abort)) == 0

    authority.request_cancel.assert_called_once_with(run_id=run_id, attempt_id=attempt_id)
    if abort:
        backend.cancel.assert_called_once_with(run_id, abort=True)
    else:
        backend.cancel.assert_not_called()
    output = json.loads(capsys.readouterr().out)
    assert output["dstack_cancel_sent"] is abort
    assert output["cancel_requested_at"] == "2026-08-07T12:00:00Z"


def test_repair_runtime_accepts_rom_free_manifest() -> None:
    assert _manifest_rom_asset({"enabled": False, "rom_asset_manifest": None}) is None
    assert _manifest_rom_asset({"enabled": True, "rom_asset_manifest": {"game": "Example-v0"}}) == {
        "game": "Example-v0"
    }

    with pytest.raises(ValueError, match="object or null"):
        _manifest_rom_asset({"rom_asset_manifest": "invalid"})


def test_local_vizdoom_iwad_contract_is_hash_bound_and_mounts_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    iwad = tmp_path / "doom2.wad"
    iwad.write_bytes(b"IWADdoom")
    monkeypatch.setattr(
        "gradlab.vizdoom_assets.REQUIRED_VIZDOOM_IWAD_SIZE_BYTES",
        iwad.stat().st_size,
    )
    monkeypatch.setattr(
        "gradlab.vizdoom_assets.REQUIRED_VIZDOOM_IWAD_SHA256",
        hashlib.sha256(iwad.read_bytes()).hexdigest(),
    )
    binding = _bind_vizdoom_iwad_for_launch(
        env_provider="env-vizdoom-turbo",
        rom_path=iwad,
    )
    assert binding is not None
    assert (
        _bind_vizdoom_iwad_for_launch(
            env_provider="env-gradoom-turbo-torch",
            rom_path=iwad,
        )
        == binding
    )
    goal = Path("experiments/goals/VizdoomDefendLine-v1/_goal.yaml")
    resolved = compose_resolved_train_documents(
        goal,
        goal.parent / "recipes/ppo.yaml",
        source_sha="a" * 40,
    )

    contract = _bind_launch_contract(
        resolved.effective,
        asset=None,
        vizdoom_iwad=binding,
        checkpoint_eval_backend="none",
    )

    config = contract["train_config"]
    assert config["env_args"]["rom_path"] == binding
    assert config["checkpoint_eval_environment"]["env_args"]["rom_path"] == binding
    assert _manifest_vizdoom_iwad({"vizdoom_iwad_binding": binding}) == binding

    manifest = _manifest_only_run()
    manifest = replace(
        manifest,
        modal={
            **manifest.modal,
            "rom_asset_manifest": None,
            "vizdoom_iwad_binding": binding,
        },
    )
    manifest.validate()
    task = _task_request(manifest, manifest_uri="s3://control/run/manifest.json")
    assert task.rom_mount == "/var/lib/gradlab/rom-cache:/rom-cache"
