from __future__ import annotations

import sys
from pathlib import Path

from gradlab.cli_args import explicit_arg_dests
from gradlab.play_args import build_parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    argv_list = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv_list)
    if args.register_links:
        if argv_list != ["--register-links"]:
            parser.error("--register-links must be used alone")
        from subprocess import CalledProcessError
        from gradlab.player_links import register_links

        try:
            launcher = register_links()
        except (OSError, ValueError, CalledProcessError) as exc:
            parser.error(f"Could not register GradLab links: {exc}")
        print(f"Registered gradlab:// links with {launcher}")
        return 0

    from concurrent.futures import ThreadPoolExecutor
    from gradlab.catalog_errors import CatalogError, CatalogIntegrityError, CatalogUnavailable
    from gradlab.play_catalog_authority import (
        scrub_protected_environment,
        start_catalog_authority_helper,
    )
    from gradlab.play_dev_assets import source_checkout_root
    from gradlab.recipe_catalog import experiments_root

    if args.hotreload and source_checkout_root() is None:
        parser.error("--hotreload requires a source checkout")
    args.hot_reload = args.hotreload
    selected_sources = sum(
        bool(value)
        for value in (
            args.latest,
            args.artifact_ref,
            args.model,
            args.recipe,
            args.run,
            args.recording,
        )
    )
    if selected_sources > 1:
        parser.error(
            "pass exactly one of --latest, --run, --recipe, a positional remote source, --model, or --recording"
        )
    if args.recording and not args.recording.expanduser().is_file():
        parser.error(f"recording file does not exist: {args.recording}")
    repo_root = experiments_root().parent
    catalog_executor = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="gradlab-catalog-start")
        if selected_sources == 0 or args.latest
        else None
    )
    catalog_future = (
        catalog_executor.submit(start_catalog_authority_helper, repo_root)
        if catalog_executor is not None
        else None
    )

    from gradlab.model_sources import (
        NoDefaultPublicRunCheckpointError,
        is_huggingface_model_ref,
        is_public_checkpoint_manifest_ref,
        public_checkpoint_manifest,
        public_run_checkpoint_manifest_url,
    )
    from gradlab.play_catalog import PlayCatalog, parse_wandb_location
    from gradlab.play_runtime import PlaySourceSpec
    from gradlab.playback_worker import IsolatedPlaybackHost
    from gradlab.play_web import run_web_player_application
    from gradlab.recipe_catalog import (
        latest_local_recipe_model,
        recipe_identity,
        resolve_recipe_source,
    )
    from gradlab.recipe_documents import compose_train_document

    catalog_authority = None
    catalog_control_error = ""
    if catalog_future is not None:
        try:
            catalog_authority = catalog_future.result()
        except CatalogError as exc:
            catalog_control_error = str(exc)
    if catalog_executor is not None:
        catalog_executor.shutdown(wait=True)

    wandb_location = parse_wandb_location(args.artifact_ref)
    if args.recipe:
        recipe_source = resolve_recipe_source(args.recipe)
        materialized_recipe = compose_train_document(
            recipe_source.goal_path,
            recipe_source.recipe_path,
        )
        goal_id, recipe_id = recipe_identity(materialized_recipe)
        args.model = str(
            latest_local_recipe_model(
                args.runs_dir,
                goal_id=goal_id,
                recipe_id=recipe_id,
            )
        )
    args.respect_task_termination = not args.continuous_play
    explicit_dests = explicit_arg_dests(parser, argv_list)

    def start_private_catalog() -> None:
        nonlocal catalog_authority, catalog_control_error
        try:
            catalog_authority = start_catalog_authority_helper(repo_root)
        except CatalogError as exc:
            catalog_control_error = str(exc)

    catalog = PlayCatalog(
        public_models_base_url=args.public_models_base_url,
        repo_root=repo_root,
        control_bucket=catalog_authority,
        control_error=catalog_control_error,
        wandb_run_location=wandb_location,
    )
    initial_route: dict[str, object] = {"level": "environments"}
    initial_source: PlaySourceSpec | None = None
    if args.latest:
        try:
            for initial_route in catalog.latest_run_routes():
                run_id = str(initial_route["run_id"])
                try:
                    manifest_url = public_run_checkpoint_manifest_url(
                        run_id, public_base_url=args.public_models_base_url, latest=True,
                    )
                except NoDefaultPublicRunCheckpointError:
                    continue
                break
            else:
                raise ValueError("No runs in the player catalog have a published checkpoint yet")
            checkpoint = public_checkpoint_manifest(manifest_url)
            initial_route["checkpoint_id"] = checkpoint.checkpoint_id
            initial_source = PlaySourceSpec(
                "public_run", manifest_url,
                run_id=run_id, checkpoint_id=checkpoint.checkpoint_id,
            )
            print(f"Latest checkpoint: {run_id} · step {checkpoint.step} · {checkpoint.checkpoint_id}", flush=True)
        except (CatalogError, ValueError, OSError) as exc:
            if catalog_authority is not None:
                catalog_authority.close()
            scrub_protected_environment()
            parser.error(str(exc))
    elif args.run:
        run_ref = str(args.run)
        exact_checkpoint = (
            public_checkpoint_manifest(run_ref)
            if is_public_checkpoint_manifest_ref(run_ref)
            else None
        )
        run_id = exact_checkpoint.run_id if exact_checkpoint is not None else run_ref
        initial_route = {
            "level": "runs",
            "run_id": run_id,
        }
        try:
            initial_route = catalog.public_run_route(run_id=run_id)
        except CatalogError:
            pass
        except ValueError:
            pass
        initial_source = PlaySourceSpec(
            "public_run",
            run_ref,
            run_id=run_id,
            checkpoint_id=(exact_checkpoint.checkpoint_id if exact_checkpoint is not None else ""),
        )
    elif args.model:
        initial_source = PlaySourceSpec("local", str(Path(args.model).expanduser()))
    elif args.artifact_ref:
        if wandb_location is not None:
            try:
                goal_id, goal_variant_id = catalog.run_goal_variant(
                    environment_id=wandb_location.project,
                    run_id=wandb_location.run_id,
                )
            except CatalogIntegrityError:
                raise
            except CatalogUnavailable as exc:
                if exc.problem.code not in {
                    "public_proof_absent",
                    "public_catalog_transient",
                }:
                    raise
                start_private_catalog()
                if catalog_authority is None:
                    raise CatalogUnavailable(
                        catalog_control_error or "private catalog authority could not be started",
                        code="catalog_configuration",
                        retryable=False,
                        source="control-catalog",
                    ) from exc
                catalog = PlayCatalog(
                    public_models_base_url=args.public_models_base_url,
                    repo_root=repo_root,
                    control_bucket=catalog_authority,
                    control_error=catalog_control_error,
                    wandb_run_location=wandb_location,
                )
                goal_id, goal_variant_id = catalog.run_goal_variant(
                    environment_id=wandb_location.project,
                    run_id=wandb_location.run_id,
                )
            initial_route = {
                "level": "runs",
                "environment_id": wandb_location.project,
                "goal_id": goal_id,
                "goal_variant_id": goal_variant_id,
                "run_id": wandb_location.run_id,
            }
        elif is_huggingface_model_ref(args.artifact_ref):
            initial_source = PlaySourceSpec("huggingface", str(args.artifact_ref))
        else:
            initial_source = PlaySourceSpec("manifest", str(args.artifact_ref))

    scrub_protected_environment()

    host = IsolatedPlaybackHost(
        args,
        argv=argv_list,
        explicit_seed="seed" in explicit_dests,
        initial_route=initial_route,
        initial_source=initial_source,
    )
    try:
        if args.recording:
            host.import_trajectory(str(args.recording.expanduser().resolve()))
        return run_web_player_application(host, args, catalog=catalog, repo_root=repo_root)
    finally:
        host.stop()
        if catalog_authority is not None:
            catalog_authority.close()


if __name__ == "__main__":
    raise SystemExit(main())
