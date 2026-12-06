import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from gradlab.file_utils import file_sha256
from gradlab.interrupted_import import import_interrupted_checkpoint
from gradlab.policy_bundle import (
    build_model_document,
    load_policy_bundle_from_checkpoint,
    write_canonical_json,
    write_huggingface_recipe,
)
from tests.test_policy_bundle import backend_metadata, level1_1_recipe_document


@pytest.fixture
def snapshot(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    checkpoint = source / "periodic.zip"
    checkpoint.write_bytes(b"selected weights")
    recipe = level1_1_recipe_document()
    recipe_path = write_canonical_json(checkpoint.with_suffix(".recipe.json"), recipe)
    run_id = "gradlab-" + "a" * 32
    attempt_id = "attempt-" + "b" * 16
    write_canonical_json(
        checkpoint.with_suffix(".model.json"),
        build_model_document(checkpoint, recipe_path, {
            **backend_metadata(recipe["recipe"]["train_config"]),
            "kind": "checkpoint", "checkpoint_step": 120,
            "run_name": "level1-1", "wandb_run_id": run_id, "attempt_id": attempt_id, "seed": 7,
        }),
    )
    bundle = load_policy_bundle_from_checkpoint(checkpoint)
    receipt = {
        "document_type": "gradlab.local-run", "format_version": 1,
        "run_id": run_id, "attempt_id": attempt_id, "status": "running", "seed": 7,
        "training_execution": {"mode": "local-training"},
        "recipe_sha256": bundle.recipe_sha256, "started_at": "2026-11-01T10:00:00Z",
    }
    write_canonical_json(source / "local-run.json", receipt)
    with sqlite3.connect(source / "gradlab.sqlite") as db:
        db.execute("CREATE TABLE checkpoints (id INTEGER, path TEXT, sha256 TEXT, run_name TEXT, kind TEXT, step INTEGER)")
        db.execute("INSERT INTO checkpoints VALUES (1, ?, NULL, 'level1-1', 'checkpoint', 120)", (str(checkpoint),))
        db.execute("CREATE TABLE metric_frames (step INTEGER)")
        db.execute("INSERT INTO metric_frames VALUES (125)")
    export = tmp_path / "bundle"
    export.mkdir()
    shutil.copyfile(checkpoint, export / "model.zip")
    write_huggingface_recipe(bundle.model, bundle.recipe, export)
    (export / "README.md").write_text("Selected checkpoint")
    (export / "replay.mp4").write_bytes(b"verified upstream replay")
    operator = tmp_path / "stop.json"
    write_canonical_json(operator, {
        "document_type": "gradlab.operator-stop", "format_version": 1, "status": "stopped",
        "run_id": run_id, "attempt_id": attempt_id, "compute_exited": True,
        "checkpoint_sha256": bundle.checkpoint_sha256, "observed_at": "2026-11-01T11:00:00Z",
    })
    return source, export, bundle.checkpoint_sha256, operator


def test_operator_stop_allows_only_a_bound_checkpoint_and_leaves_final_step_unknown(snapshot, tmp_path):
    source, export, digest, operator = snapshot
    selected, destination = Path("periodic.zip"), tmp_path / "imported"
    with pytest.raises(ValueError, match="operator evidence"):
        import_interrupted_checkpoint(source, selected, export, destination, expected_checkpoint=digest)
    receipt = import_interrupted_checkpoint(
        source, selected, export, destination, expected_checkpoint=digest, stop_evidence=operator,
    )
    assert receipt["run_outcome"] == "operator_stopped"
    assert receipt["final_step"] is None and receipt["step"] == 120
    assert json.loads((source / "local-run.json").read_bytes())["status"] == "running"
    assert file_sha256(destination / "export/model.zip") == digest
    assert receipt == import_interrupted_checkpoint(
        source, selected, export, destination, expected_checkpoint=digest, stop_evidence=operator,
    )
    evidence = json.loads(operator.read_bytes())
    write_canonical_json(operator, {**evidence, "attempt_id": "attempt-" + "e" * 16})
    with pytest.raises(ValueError, match="does not bind"):
        import_interrupted_checkpoint(
            source, selected, export, tmp_path / "rejected", expected_checkpoint=digest, stop_evidence=operator,
        )


def test_learner_interruption_binds_a_periodic_checkpoint_without_rewriting_source(snapshot, tmp_path):
    source, export, digest, _ = snapshot
    run = json.loads((source / "local-run.json").read_bytes())
    outcome = {"final_step": 150, "model": "final_model.zip", "status": "interrupted",
               "model_kind": "interrupted", "terminal_reason": "local_interruption"}
    write_canonical_json(source / "local-run.json", {
        **run, **outcome, "interrupted_at": "2026-11-01T11:00:01Z",
    })
    terminal = {
        **outcome, "format_version": 3, "document_type": "gradlab.training-result",
        "execution_mode": "local-training", "terminal_at": "2026-11-01T11:00:00Z",
        "run_id": run["run_id"], "attempt_id": run["attempt_id"],
    }
    write_canonical_json(source / "training-result.json", terminal)
    destination = tmp_path / "imported"
    record = import_interrupted_checkpoint(source, Path("periodic.zip"), export, destination, expected_checkpoint=digest)
    assert record["run_outcome"] == "interrupted" and record["final_step"] == 150
    assert (destination / "original/training-result.json").read_bytes() == (source / "training-result.json").read_bytes()
    write_canonical_json(source / "training-result.json", {**terminal, "final_step": 119})
    with pytest.raises(ValueError, match="receipts disagree"):
        import_interrupted_checkpoint(
            source, Path("periodic.zip"), export, tmp_path / "rejected", expected_checkpoint=digest,
        )
