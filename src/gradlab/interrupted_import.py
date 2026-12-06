"""Verify a saved checkpoint from a stopped local Run for Hub publication."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sqlite3

from gradlab.cli_parser import ExactArgumentParser
from gradlab.clock import parse_utc_datetime
from gradlab.file_utils import atomic_write_json, file_sha256
from gradlab.policy_bundle import load_policy_bundle, load_policy_bundle_from_checkpoint
from gradlab.run_contracts import ATTEMPT_ID_PATTERN, RUN_ID_PATTERN, SHA256_PATTERN, checkpoint_id


_EXPORT_FILES = ("model.zip", "model.json", "recipe.yaml", "README.md", "replay.mp4")


def _regular(path: Path) -> Path:
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"expected a regular file: {path.name}")
    return path


def _read(path: Path) -> dict:
    document = json.loads(_regular(path).read_bytes())
    if not isinstance(document, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return document


def _stop_record(run_dir, receipt, checkpoint, digest, stop_evidence):
    identity = {key: receipt[key] for key in ("run_id", "attempt_id")}
    started_at = parse_utc_datetime(receipt["started_at"])
    result_path = run_dir / "training-result.json"
    if receipt["status"] == "interrupted":
        terminal = _read(result_path)
        if (
            stop_evidence is not None
            or terminal.get("document_type") != "gradlab.training-result"
            or terminal.get("format_version") != 3
            or terminal.get("execution_mode") != "local-training"
            or terminal.get("status") != "interrupted"
            or any(terminal.get(key) != value for key, value in identity.items())
            or any(terminal.get(key) != receipt.get(key) for key in
                   ("final_step", "model", "model_kind", "terminal_reason"))
            or type(terminal.get("final_step")) is not int
            or terminal["final_step"] < checkpoint["step"]
            or (checkpoint["kind"] == "interrupted" and terminal["final_step"] != checkpoint["step"])
            or not started_at <= parse_utc_datetime(terminal["terminal_at"]) <= parse_utc_datetime(receipt["interrupted_at"])
        ):
            raise ValueError("local Run and learner interruption receipts disagree")
        return "interrupted", terminal["final_step"]

    if (
        receipt["status"] != "running"
        or result_path.exists()
        or result_path.is_symlink()
        or checkpoint["kind"] != "checkpoint"
        or stop_evidence is None
    ):
        raise ValueError("expected learner interruption or operator evidence of a stopped Run")
    observed = _read(stop_evidence)
    if (
        observed.get("document_type") != "gradlab.operator-stop"
        or observed.get("format_version") != 1
        or observed.get("status") != "stopped"
        or observed.get("compute_exited") is not True
        or any(observed.get(key) != value for key, value in identity.items())
        or observed.get("checkpoint_sha256") != digest
        or parse_utc_datetime(observed["observed_at"]) < started_at
    ):
        raise ValueError("operator evidence does not bind the stopped Run and checkpoint")
    return "operator_stopped", None


def _journal(directory, checkpoint_path, checkpoint, provenance, digest):
    path = _regular(directory / "gradlab.sqlite")
    if any(path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("provide a closed SQLite journal snapshot")
    with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("local journal integrity check failed")
        rows = db.execute(
            "SELECT id, path, sha256 FROM checkpoints WHERE run_name=? AND kind=? AND step=?",
            (provenance["run_name"], checkpoint["kind"], checkpoint["step"]),
        ).fetchall()
        count, last_step = db.execute("SELECT COUNT(*), MAX(step) FROM metric_frames").fetchone()
    if (
        len(rows) != 1 or Path(rows[0][1]).name != checkpoint_path.name
        or rows[0][2] not in (None, digest) or count < 1
    ):
        raise ValueError("closed journal does not bind the selected checkpoint")
    return {"checkpoint_ledger_id": rows[0][0], "metric_frames": count, "last_logged_step": last_step}


def import_interrupted_checkpoint(run_dir, checkpoint, export, destination, *, expected_checkpoint, stop_evidence=None):
    """Keep local evidence and a verified public export under a private import receipt."""
    run_dir, export, destination = run_dir.resolve(), export.resolve(), destination.resolve()
    if destination.is_relative_to(run_dir) or destination.is_relative_to(export):
        raise ValueError("the import destination must be separate from both inputs")
    if SHA256_PATTERN.fullmatch(expected_checkpoint) is None:
        raise ValueError("expected checkpoint must be a full lowercase SHA-256")
    if checkpoint.is_absolute() or ".." in checkpoint.parts or checkpoint.suffix != ".zip":
        raise ValueError("expected a relative local checkpoint ZIP path")
    checkpoint_path = _regular(run_dir / checkpoint)
    receipt_path = run_dir / "local-run.json"
    receipt = _read(receipt_path)
    run_id, attempt_id = receipt.get("run_id"), receipt.get("attempt_id")
    if (
        receipt.get("document_type") != "gradlab.local-run"
        or receipt.get("format_version") != 1
        or receipt.get("training_execution", {}).get("mode") != "local-training"
        or not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id)
        or not isinstance(attempt_id, str) or not ATTEMPT_ID_PATTERN.fullmatch(attempt_id)
    ):
        raise ValueError("expected an identified direct local Run")
    originals = {
        "local-run.json": receipt_path,
        "gradlab.sqlite": _regular(run_dir / "gradlab.sqlite"),
        **{str(checkpoint.with_suffix(suffix)): _regular(checkpoint_path.with_suffix(suffix))
           for suffix in (".zip", ".model.json", ".recipe.json")},
    }
    if receipt["status"] == "interrupted":
        originals["training-result.json"] = _regular(run_dir / "training-result.json")
    elif stop_evidence is not None:
        stop_evidence = _regular(stop_evidence.absolute())
        originals["operator-stop.json"] = stop_evidence
    exports = {name: _regular(export / name) for name in _EXPORT_FILES}
    original_hashes = {name: file_sha256(path) for name, path in originals.items()}
    export_hashes = {name: file_sha256(path) for name, path in exports.items()}
    original = load_policy_bundle_from_checkpoint(checkpoint_path)
    rendered = load_policy_bundle(export)
    checkpoint_metadata = original.model["checkpoint"]
    provenance = original.model["provenance"]
    kind, step = checkpoint_metadata["kind"], checkpoint_metadata["step"]
    if (
        kind not in {"checkpoint", "interrupted"} or type(step) is not int or step < 1
        or original.checkpoint_sha256 != expected_checkpoint
        or original.recipe_sha256 != receipt.get("recipe_sha256")
        or (provenance.get("wandb_run_id"), provenance.get("attempt_id")) != (run_id, attempt_id)
        or provenance.get("kind") != kind
        or provenance.get("seed") != receipt.get("seed")
        or (kind == "interrupted" and str(checkpoint) != receipt.get("model"))
        or rendered.checkpoint_sha256 != expected_checkpoint
        or rendered.recipe_sha256 != original.recipe_sha256
        or {key: value for key, value in rendered.model.items() if key != "recipe"}
        != {key: value for key, value in original.model.items() if key != "recipe"}
    ):
        raise ValueError("the selected checkpoint, local Run and Hub export do not match")
    outcome, final_step = _stop_record(run_dir, receipt, checkpoint_metadata, expected_checkpoint, stop_evidence)
    journal = _journal(run_dir, checkpoint_path, checkpoint_metadata, provenance, expected_checkpoint)
    record = {
        "document_type": "gradlab.interrupted-checkpoint-import",
        "format_version": 1,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "run_outcome": outcome,
        "final_step": final_step,
        "checkpoint_id": checkpoint_id(step=step, sha256=expected_checkpoint),
        "checkpoint_sha256": expected_checkpoint,
        "step": step,
        "kind": kind,
        "recipe_sha256": original.recipe_sha256,
        "journal": journal,
        "source_files": original_hashes,
        "export_files": export_hashes,
    }
    inputs = {
        **{f"original/{name}": (path, original_hashes[name]) for name, path in originals.items()},
        **{f"export/{name}": (path, export_hashes[name]) for name, path in exports.items()},
    }
    if destination.exists():
        if _read(destination / "import.json") != record or any(
            file_sha256(_regular(destination / name)) != digest for name, (_, digest) in inputs.items()
        ):
            raise ValueError("existing import does not match the verified evidence")
        return record
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        for name, (path, digest) in inputs.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            if file_sha256(target) != digest:
                raise ValueError(f"import input changed during copying: {name}")
        atomic_write_json(destination / "import.json", record)
    except BaseException:
        shutil.rmtree(destination)
        raise
    return record


def main(argv: list[str] | None = None) -> int:
    parser = ExactArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, help="Closed snapshot of the local Run")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint path relative to the Run")
    parser.add_argument("--checkpoint-sha256", required=True, help="Expected checkpoint digest")
    parser.add_argument("--hub-export", type=Path, required=True, help="Verified public checkpoint bundle")
    parser.add_argument("--destination", type=Path, required=True, help="Private import directory")
    parser.add_argument("--stop-evidence", type=Path, help="Scoped operator stop evidence for a missing learner receipt")
    args = parser.parse_args(argv)
    record = import_interrupted_checkpoint(
        args.run_directory, args.checkpoint, args.hub_export, args.destination,
        expected_checkpoint=args.checkpoint_sha256, stop_evidence=args.stop_evidence,
    )
    print(json.dumps(record, sort_keys=True))
    return 0
