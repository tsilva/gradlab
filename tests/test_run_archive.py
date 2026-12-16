import hashlib
import json
from pathlib import Path
import zipfile

from mlflow import MlflowClient
from mlflow.entities import Metric
import pytest

from gradlab.file_utils import atomic_write_json, file_sha256
from gradlab.run_archive import build_archive, restore_archive
from gradlab.run_contracts import CheckpointManifest, checkpoint_id


def stage_snapshot(tmp_path: Path):
    run_id = "gradlab-" + "1" * 32
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    model = tmp_path / "source.zip"
    with zipfile.ZipFile(model, "w") as archive:
        archive.writestr("policy.pth", bytes(range(256)))
        archive.writestr("policy.optimizer.pth", b"optimizer bytes")
    digest = file_sha256(model)
    metadata = json.dumps(
        {
            "checkpoint": {"step": 7, "sha256": digest},
            "provenance": {"wandb_run_id": run_id, "attempt_id": "test", "goal_slug": "Level1-1"},
        }
    ).encode()
    checkpoint = CheckpointManifest(
        run_id=run_id,
        checkpoint_id=checkpoint_id(step=7, sha256=digest),
        step=7,
        purpose="final",
        sha256=digest,
        size_bytes=model.stat().st_size,
        public_url="https://example.test/model.zip",
        model_document_url="https://example.test/model.json",
        model_document_sha256=hashlib.sha256(metadata).hexdigest(),
        recipe_document_url="https://example.test/recipe.json",
        recipe_document_sha256=hashlib.sha256(b"{}").hexdigest(),
        goal_sha256="4" * 64,
        recipe_sha256="5" * 64,
        environment_sha256="6" * 64,
        evaluation_contract_sha256="7" * 64,
        recovery_sidecar_key="sidecar.json",
        created_at="2026-01-01T00:00:00Z",
    )
    directory = snapshot / "checkpoints" / f"7-{digest}"
    directory.mkdir(parents=True)
    original = directory / "model.zip"
    original.write_bytes(model.read_bytes())
    (directory / "model.json").write_bytes(metadata)
    (directory / "recipe.json").write_bytes(b"{}")
    atomic_write_json(directory / "manifest.json", checkpoint.to_dict())
    atomic_write_json(directory / "recovery-sidecar.json", {})
    atomic_write_json(
        snapshot / "public_index.json", {"run_id": run_id, "checkpoints": [checkpoint.to_dict()]}
    )
    uri = f"sqlite:///{tmp_path / 'source.sqlite'}"
    mlflow = MlflowClient(tracking_uri=uri)
    experiment = mlflow.create_experiment(
        "archive-test", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    run = mlflow.create_run(
        experiment, start_time=1000, tags={"gradlab.run_id": run_id}, run_name="original"
    ).info
    mlflow.log_param(run.run_id, "seed", 42)
    mlflow.log_batch(
        run.run_id, metrics=[Metric("loss", 0.75, 1100, 3), Metric("loss", 0.25, 1150, 3)]
    )
    artifact = tmp_path / "note.txt"
    artifact.write_text("artifact bytes")
    mlflow.log_artifact(run.run_id, str(artifact), artifact_path="nested/results")
    mlflow.set_terminated(run.run_id, status="FINISHED", end_time=1200)
    atomic_write_json(
        snapshot / "metrics-binding.json",
        {"run_id": run_id, "backend": "mlflow", "service_run_id": run.run_id},
    )
    return snapshot, original, uri, run.run_id


def test_finished_run_archive_round_trip(tmp_path: Path):
    snapshot, model, tracking_uri, origin = stage_snapshot(tmp_path)
    archive = tmp_path / "archive.tar.zst"
    summary = build_archive(snapshot, tracking_uri, archive)
    assert summary["sha256"] == file_sha256(archive)
    restored = tmp_path / "restored"
    receipt = restore_archive(archive, restored)
    preserved = restored / "gradlab" / model.relative_to(snapshot)
    assert preserved.read_bytes() == model.read_bytes()
    assert receipt["checkpoints"] == receipt["zip_checkpoints_with_sb3_optimizer"] == 1
    assert receipt["original_mlflow_run_id"] == origin
    assert receipt["restored_mlflow_run_id"] != origin
    assert receipt["metric_points"] == 2
    assert receipt["artifacts"] == 1
    assert json.loads((restored / "restore-receipt.json").read_text()) == receipt


def test_changed_checkpoint_prevents_archive(tmp_path: Path):
    snapshot, model, tracking_uri, _ = stage_snapshot(tmp_path)
    model.write_bytes(model.read_bytes()[:-1] + b"!")
    output = tmp_path / "archive.tar.zst"
    with pytest.raises(ValueError, match="original Checkpoint"):
        build_archive(snapshot, tracking_uri, output)
    assert not output.exists()


def test_saved_panel_survives_private_archive(tmp_path, monkeypatch):
    folder = Path(__file__).resolve().parents[1] / ".agents/skills/gradlab_discover-stories/scripts"
    monkeypatch.syspath_prepend(str(folder))
    from evidence import stage, verify
    from dashboard import link

    snapshot, model, uri, _ = stage_snapshot(tmp_path)
    run_id = json.loads((snapshot / "public_index.json").read_bytes())["run_id"]
    keys = dict(reset_seed=15, delay=0)
    deck = tmp_path / "panel.json"
    atomic_write_json(deck, dict(batches=[dict(action_seed=40, cases=[keys])]))
    report = tmp_path / "result-evaluation.json"
    ids = dict(run_id=run_id, attempt_id="test", level="Level1-1")
    fingerprint = file_sha256(model)
    atomic_write_json(
        report,
        dict(
            **ids,
            step=7,
            checkpoint_sha256=fingerprint,
            deck_sha256=file_sha256(deck),
            episodes=1,
            clears=1,
            outcomes=[dict(action_seed=40, **keys, clear=True)],
        ),
    )
    protocol = tmp_path / "procedure.txt"
    protocol.write_text("Synthetic selection panel")
    staged = stage(snapshot, [report], deck, protocol, [])
    archive = tmp_path / "private.tar.zst"
    build_archive(snapshot, uri, archive)
    restored = tmp_path / "restored"
    restore_archive(archive, restored)
    root = restored / "gradlab"
    assert verify(root, root / staged.relative_to(snapshot)) == verify(snapshot, staged)
    pin = dict(
        **ids,
        row=dict(
            checkpoint_sha256=fingerprint, training_steps="7", total_clears="1", total_episodes="1"
        ),
    )
    result = link(pin, restored, snapshot=root)
    assert Path(result["sources"]["steps"]["7"]["score"]).is_relative_to(root)
    assert result["eval"][0]["report_sha256"] == file_sha256(report)
