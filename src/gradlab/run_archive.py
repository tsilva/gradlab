"""Capture a finished Run and verify its offline restoration."""

from __future__ import annotations

from compression import zstd
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from typing import Any
import zipfile

from gradlab.cli_parser import ExactArgumentParser
from gradlab.file_utils import atomic_write_json, file_sha256
from gradlab.json_utils import canonical_json_bytes
from gradlab.run_archive_mlflow import export_mlflow, relative_path, restore_mlflow
from gradlab.run_contracts import CheckpointManifest, RUN_ID_PATTERN


RUN_ARCHIVE_VERSION = 1
COMPLETED_ATTEMPT_STATES = {
    "succeeded",
    "complete_local",
    "stopped",
    "canceled",
    "resumable_failure",
}


def _checkpoint_set(rows: list[dict]) -> dict[str, CheckpointManifest]:
    checkpoints = {}
    for row in rows:
        checkpoint = CheckpointManifest.from_dict(row)
        checkpoints[checkpoint.checkpoint_id] = checkpoint
    if len(checkpoints) != len(rows):
        raise ValueError("Run index repeats a Checkpoint")
    return checkpoints


def collect_r2(authority: Any, run_id: str, destination: Path) -> dict:
    from gradlab.run_authority import parse_utc_datetime

    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("Invalid GradLab Run ID")
    prefix = f"runs/{run_id}"
    lease = authority.control.get_json_optional(f"{prefix}/writer-lease.json")
    if lease is not None and parse_utc_datetime(lease["expires_at"]) > datetime.now(timezone.utc):
        raise ValueError("Cannot archive a Run with an active writer lease")
    state = authority.semantic_state(run_id)
    attempts = state["attempts"]
    terminals = state["attempt_terminals"]
    attempt_ids = {row["attempt_id"] for row in attempts if row["run_id"] == run_id}
    terminal_ids = {
        row["attempt_id"]
        for row in terminals
        if row["run_id"] == run_id and row["state"] in COMPLETED_ATTEMPT_STATES
    }
    if not attempt_ids or len(attempt_ids) != len(attempts) or terminal_ids != attempt_ids:
        raise ValueError("Every Run Attempt must have a terminal receipt")
    latest = next(row for row in terminals if row["attempt_id"] == attempts[-1]["attempt_id"])
    if (
        latest["state"] not in {"succeeded", "complete_local", "stopped"}
        or latest["drain"].get("complete") is not True
    ):
        raise ValueError("The latest Attempt must have finalized its Checkpoint inventory")
    index = state["public_index"]
    if not index or index.get("run_id") != run_id:
        raise ValueError("No verified public Checkpoint index for the Run")
    checkpoints = _checkpoint_set(index["checkpoints"])
    expected = {}
    for terminal in terminals:
        for checkpoint in terminal["checkpoint_inventory"]:
            record = (checkpoint["sha256"], int(checkpoint["step"]))
            previous = expected.setdefault(checkpoint["checkpoint_id"], record)
            if previous != record:
                raise ValueError("Terminal Checkpoint inventory conflicts across Attempts")
    if (
        not checkpoints
        or {key: (row.sha256, row.step) for key, row in checkpoints.items()} != expected
    ):
        raise ValueError("Public and terminal Checkpoint inventories disagree")
    binding = authority.control.get_json(f"{prefix}/metrics-binding.json")
    if binding.get("run_id") != run_id or binding.get("backend") != "mlflow":
        raise ValueError("Run does not have a verified MLflow binding")

    destination.mkdir(mode=0o700)
    for name in (
        "manifest",
        "terminal",
        "promotion",
        "public_index",
        "attempts",
        "attempt_terminals",
        "coordinator_bindings",
        "cancel_requests",
    ):
        if state[name] is not None:
            if isinstance(state[name], dict):
                atomic_write_json(destination / f"{name}.json", state[name])
            else:
                (destination / f"{name}.json").write_bytes(canonical_json_bytes(state[name]))
    atomic_write_json(destination / "metrics-binding.json", binding)
    for checkpoint in checkpoints.values():
        if checkpoint.run_id != run_id:
            raise ValueError("Checkpoint belongs to another Run")
        name = f"{checkpoint.step}-{checkpoint.sha256}"
        published = f"{prefix}/checkpoints/{name}"
        output = destination / "checkpoints" / name
        for filename, digest, size in (
            ("model.zip", checkpoint.sha256, checkpoint.size_bytes),
            ("model.json", checkpoint.model_document_sha256, None),
            ("recipe.json", checkpoint.recipe_document_sha256, None),
        ):
            key = f"{published}/{filename}"
            authority.models.download_verified(
                key,
                output / filename,
                size=size if size is not None else authority.models.head(key)["size"],
                sha256=digest,
            )
        original_manifest = authority.models.get_json(f"{published}/manifest.json")
        if CheckpointManifest.from_dict(original_manifest) != checkpoint:
            raise ValueError("Checkpoint manifest differs from index")
        atomic_write_json(output / "manifest.json", original_manifest)
        sidecar = checkpoint.recovery_sidecar_key
        if sidecar != f"{prefix}/checkpoints/{checkpoint.checkpoint_id}/recovery-sidecar.json":
            raise ValueError("Recovery sidecar belongs to another Checkpoint")
        atomic_write_json(output / "recovery-sidecar.json", authority.control.get_json(sidecar))
    if (
        authority.control.get_json_optional(f"{prefix}/writer-lease.json") != lease
        or authority.models.get_json(f"{prefix}/index.json") != index
    ):
        raise ValueError("Run changed during the R2 capture")
    return {
        "run_id": run_id,
        "checkpoints": len(checkpoints),
        "mlflow_run_id": binding["service_run_id"],
    }


def _payloads(directory: Path, prefix: str) -> dict[str, Path]:
    result = {}
    for path in directory.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Archive sources must be regular files and directories")
        if path.is_file():
            result[f"{prefix}/{path.relative_to(directory).as_posix()}"] = path
    return result


def _verify_checkpoint_files(snapshot: Path, checkpoint: CheckpointManifest) -> None:
    bundle = snapshot / "checkpoints" / f"{checkpoint.step}-{checkpoint.sha256}"
    for name, digest in (
        ("model.zip", checkpoint.sha256),
        ("model.json", checkpoint.model_document_sha256),
        ("recipe.json", checkpoint.recipe_document_sha256),
    ):
        path = bundle / name
        if not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"Archived {name} differs from the original Checkpoint")
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (
        (bundle / "model.zip").stat().st_size != checkpoint.size_bytes
        or CheckpointManifest.from_dict(manifest) != checkpoint
        or not (bundle / "recovery-sidecar.json").is_file()
    ):
        raise ValueError("Archived bundle differs from the original Checkpoint")


def build_archive(snapshot: Path, tracking_uri: str, output: Path, *, level: int = 10) -> dict:
    from mlflow import MlflowClient

    binding = json.loads((snapshot / "metrics-binding.json").read_text())
    index = json.loads((snapshot / "public_index.json").read_text())
    run_id = binding["run_id"]
    if (
        not RUN_ID_PATTERN.fullmatch(run_id)
        or index["run_id"] != run_id
        or binding["backend"] != "mlflow"
    ):
        raise ValueError("R2 snapshot and MLflow binding do not match")
    checkpoints = _checkpoint_set(index["checkpoints"])
    for checkpoint in checkpoints.values():
        _verify_checkpoint_files(snapshot, checkpoint)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".gradlab-run-archive-", dir=output.parent) as stage:
        work = Path(stage)
        tracking = work / "mlflow"
        export_mlflow(
            MlflowClient(tracking_uri=tracking_uri), binding["service_run_id"], run_id, tracking
        )
        files = _payloads(snapshot, "gradlab") | _payloads(tracking, "mlflow")
        manifest = {
            "format_version": RUN_ARCHIVE_VERSION,
            "run_id": run_id,
            "checkpoint_count": len(checkpoints),
            "members": {
                name: {"size": path.stat().st_size, "sha256": file_sha256(path)}
                for name, path in files.items()
            },
        }
        header = work / "archive.json"
        atomic_write_json(header, manifest)
        temporary = work / "run.tar.zst"
        with (
            zstd.open(temporary, "wb", level=level) as compressed,
            tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as tar,
        ):
            tar.add(header, arcname="archive.json")
            for name, path in sorted(files.items()):
                tar.add(path, arcname=name)
        with TemporaryDirectory(dir=work) as verification:
            unpack_archive(temporary, Path(verification) / "archive")
        os.chmod(temporary, 0o600)
        os.link(temporary, output)
    return {
        "run_id": run_id,
        "checkpoints": len(checkpoints),
        "size_bytes": output.stat().st_size,
        "sha256": file_sha256(output),
    }


def unpack_archive(archive: Path, destination: Path) -> dict:
    destination.mkdir(mode=0o700)
    with zstd.open(archive, "rb") as compressed, tarfile.open(fileobj=compressed, mode="r|") as tar:
        first = tar.next()
        if (
            first is None
            or first.name != "archive.json"
            or not first.isfile()
            or first.size > 16 * 1024 * 1024
        ):
            raise ValueError("Missing or invalid Run archive manifest")
        with tar.extractfile(first) as stream:
            manifest = json.load(stream)
        if manifest["format_version"] != RUN_ARCHIVE_VERSION or not RUN_ID_PATTERN.fullmatch(
            manifest["run_id"]
        ):
            raise ValueError("Unsupported Run archive")
        members = manifest["members"]
        remaining = dict(members)
        while (item := tar.next()) is not None:
            name = relative_path(item.name)
            expected = remaining.pop(item.name, None)
            if expected is None or not item.isfile() or item.size != expected["size"]:
                raise ValueError("Unexpected Run archive member")
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(item) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            if file_sha256(target) != expected["sha256"]:
                raise ValueError("Run archive member hash mismatch")
        if remaining:
            raise ValueError("Run archive is missing declared members")
        while compressed.read(1024 * 1024):
            pass
    atomic_write_json(destination / "archive.json", manifest)
    index = json.loads((destination / "gradlab" / "public_index.json").read_text())
    checkpoints = _checkpoint_set(index["checkpoints"])
    if index["run_id"] != manifest["run_id"] or len(checkpoints) != manifest["checkpoint_count"]:
        raise ValueError("Restored Checkpoint index differs from Run manifest")
    for checkpoint in checkpoints.values():
        _verify_checkpoint_files(destination / "gradlab", checkpoint)
    return manifest


def restore_archive(archive: Path, destination: Path) -> dict:
    manifest = unpack_archive(archive, destination)
    tracking = json.loads((destination / "mlflow" / "run.json").read_text())
    binding = json.loads((destination / "gradlab" / "metrics-binding.json").read_text())
    if (
        tracking["run_id"] != manifest["run_id"]
        or tracking["service_run_id"] != binding["service_run_id"]
    ):
        raise ValueError("Archived MLflow export and GradLab binding disagree")
    result = restore_mlflow(destination / "mlflow", destination / "mlflow-restored")
    model_paths = (destination / "gradlab" / "checkpoints").glob("*/model.zip")
    optimizer_checkpoints = 0
    for path in model_paths:
        with zipfile.ZipFile(path) as model:
            optimizer_checkpoints += sum(
                name == "policy.optimizer.pth" for name in model.namelist()
            )
    receipt = {
        "run_id": manifest["run_id"],
        "checkpoints": manifest["checkpoint_count"],
        "zip_checkpoints_with_sb3_optimizer": optimizer_checkpoints,
        **result,
    }
    atomic_write_json(destination / "restore-receipt.json", receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = ExactArgumentParser(prog="gradlab archive-run", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser(
        "collect-r2", help="capture verified R2 Checkpoints and Run receipts"
    )
    collect.add_argument("--run", required=True)
    collect.add_argument("--destination", required=True, type=Path)
    build = commands.add_parser(
        "build", help="include the full MLflow run and create a lossless archive"
    )
    build.add_argument("--snapshot", required=True, type=Path)
    build.add_argument("--mlflow-uri", required=True)
    build.add_argument("--output", required=True, type=Path)
    restore = commands.add_parser(
        "restore", help="verify the archive and rebuild MLflow in a fresh SQLite store"
    )
    restore.add_argument("--archive", required=True, type=Path)
    restore.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "collect-r2":
        from gradlab.r2_store import RunStorageConfig
        from gradlab.run_authority import RunAuthority

        result = collect_r2(
            RunAuthority(RunStorageConfig.from_env()), args.run, args.destination.resolve()
        )
    elif args.command == "build":
        result = build_archive(args.snapshot.resolve(), args.mlflow_uri, args.output.resolve())
    else:
        result = restore_archive(args.archive.resolve(), args.destination.resolve())
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
