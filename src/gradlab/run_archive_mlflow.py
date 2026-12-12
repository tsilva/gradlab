"""Portable export and replay of the MLflow records owned by a finished Run."""

from __future__ import annotations

from collections import Counter
from itertools import batched
import json
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

from gradlab.file_utils import atomic_write_json, file_sha256
from gradlab.mlflow_delivery import RUN_ID_TAG


def relative_path(value: str) -> Path:
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or not path.parts
        or ".." in path.parts
        or "\\" in value
        or path.as_posix() != value
    ):
        raise ValueError(f"Invalid archive member path: {value!r}")
    return Path(*path.parts)


def _artifact_inventory(client: Any, run_id: str) -> dict[str, int]:
    folders = [None]
    visited = set()
    result = {}
    while folders:
        folder = folders.pop()
        if folder in visited:
            raise ValueError("MLflow artifact listing contains a repeated directory")
        visited.add(folder)
        for entry in client.list_artifacts(run_id, folder):
            path = relative_path(entry.path)
            if folder is not None and not path.is_relative_to(relative_path(folder)):
                raise ValueError("MLflow artifact listing returned an unrelated path")
            if entry.is_dir:
                folders.append(entry.path)
            else:
                if (
                    entry.path in result
                    or not isinstance(entry.file_size, int)
                    or entry.file_size < 0
                ):
                    raise ValueError("MLflow artifact inventory is ambiguous")
                result[entry.path] = entry.file_size
    return result


def export_mlflow(client: Any, service_run_id: str, run_id: str, destination: Path) -> dict:
    run = client.get_run(service_run_id)
    if run.info.run_id != service_run_id or run.data.tags.get(RUN_ID_TAG) != run_id:
        raise ValueError("MLflow run does not match the GradLab Run")
    if (
        run.info.status != "FINISHED"
        or run.info.end_time is None
        or run.info.lifecycle_stage != "active"
    ):
        raise ValueError("MLflow export requires a finished run")
    inputs = run.inputs.to_dictionary() if run.inputs else {}
    outputs = run.outputs.to_dictionary() if run.outputs else {}
    if any(inputs.values()) or any(outputs.values()):
        raise ValueError(
            "Run has linked MLflow inputs or models that require a separate restore contract"
        )
    experiment = client.get_experiment(run.info.experiment_id)
    destination.mkdir(mode=0o700)
    metadata = {
        "run_id": run_id,
        "service_run_id": service_run_id,
        "experiment": dict(experiment),
        "info": dict(run.info),
        "params": run.data.params,
        "tags": run.data.tags,
        "inputs": inputs,
        "outputs": outputs,
    }
    inventory = _artifact_inventory(client, service_run_id)
    for key, size in inventory.items():
        target = destination / "artifacts" / relative_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination) as scratch:
            path = Path(client.download_artifacts(service_run_id, key, scratch))
            if (
                not path.resolve().is_relative_to(Path(scratch).resolve())
                or not path.is_file()
                or path.stat().st_size != size
            ):
                raise ValueError("Downloaded MLflow artifact differs from inventory")
            shutil.copyfile(path, target)
    counts = {}
    with (destination / "metrics.jsonl").open("x") as out:
        for name in sorted(run.data.metrics):
            rows = client.get_metric_history(service_run_id, name)
            if not rows or any(row.key != name for row in rows):
                raise ValueError("MLflow returned an incomplete metric history")
            counts[name] = len(rows)
            for row in rows:
                out.write(json.dumps(row.to_dictionary(), separators=(",", ":")) + "\n")
    if (
        client.get_run(service_run_id).to_dictionary() != run.to_dictionary()
        or _artifact_inventory(client, service_run_id) != inventory
    ):
        raise ValueError("MLflow run changed during export")
    metadata.update(metric_counts=counts, artifacts=inventory)
    atomic_write_json(destination / "run.json", metadata)
    return metadata


def _metric_identity(metric: dict) -> tuple:
    return (
        metric["key"],
        int(metric["step"]),
        int(metric["timestamp"]),
        float(metric["value"]).hex(),
        metric.get("model_id"),
        metric.get("dataset_name"),
        metric.get("dataset_digest"),
    )


def restore_mlflow(source: Path, destination: Path) -> dict:
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param

    metadata = json.loads((source / "run.json").read_text())
    info = metadata["info"]
    destination.mkdir(mode=0o700)
    client = MlflowClient(tracking_uri=f"sqlite:///{destination / 'tracking.sqlite'}")
    experiment = metadata["experiment"]
    experiment_id = client.create_experiment(
        experiment["name"],
        artifact_location=(destination / "artifacts").as_uri(),
        tags=experiment.get("tags"),
    )
    restored = client.create_run(
        experiment_id,
        start_time=info["start_time"],
        run_name=info["run_name"],
        tags=metadata["tags"],
    )
    run_id = restored.info.run_id
    for batch in batched(metadata["params"].items(), 100):
        client.log_batch(
            run_id, params=[Param(name, value) for name, value in batch], synchronous=True
        )
    expected = Counter()
    with (source / "metrics.jsonl").open() as stream:
        for batch in batched(map(json.loads, stream), 500):
            expected.update(map(_metric_identity, batch))
            client.log_batch(
                run_id,
                metrics=[
                    Metric(
                        row["key"],
                        float(row["value"]),
                        int(row["timestamp"]),
                        int(row["step"]),
                        model_id=row.get("model_id"),
                        dataset_name=row.get("dataset_name"),
                        dataset_digest=row.get("dataset_digest"),
                        run_id=run_id,
                    )
                    for row in batch
                ],
                synchronous=True,
            )
    actual = Counter(
        _metric_identity(metric.to_dictionary())
        for name in metadata["metric_counts"]
        for metric in client.get_metric_history(run_id, name)
    )
    if actual != expected or sum(actual.values()) != sum(metadata["metric_counts"].values()):
        raise ValueError("Restored MLflow metric histories differ from the archive")
    for name in metadata["artifacts"]:
        path = relative_path(name)
        client.log_artifact(
            run_id,
            str(source / "artifacts" / path),
            artifact_path=str(path.parent) if path.parent != Path(".") else None,
        )
    if _artifact_inventory(client, run_id) != metadata["artifacts"]:
        raise ValueError("Restored MLflow artifact inventory differs from the archive")
    with TemporaryDirectory(dir=destination) as directory:
        for name in metadata["artifacts"]:
            restored_artifact = client.download_artifacts(run_id, name, directory)
            if file_sha256(restored_artifact) != file_sha256(
                source / "artifacts" / relative_path(name)
            ):
                raise ValueError("Restored MLflow artifact hash differs from the archive")
    client.set_terminated(run_id, status=info["status"], end_time=info["end_time"])
    confirmed = client.get_run(run_id)
    if (
        (
            confirmed.info.status,
            confirmed.info.start_time,
            confirmed.info.end_time,
            confirmed.info.run_name,
        )
        != (
            info["status"],
            info["start_time"],
            info["end_time"],
            info["run_name"],
        )
        or confirmed.data.params != metadata["params"]
        or any(confirmed.data.tags.get(name) != value for name, value in metadata["tags"].items())
    ):
        raise ValueError("Restored MLflow metadata differs from the archive")
    return {
        "original_mlflow_run_id": metadata["service_run_id"],
        "restored_mlflow_run_id": run_id,
        "metric_series": len(metadata["metric_counts"]),
        "metric_points": sum(actual.values()),
        "parameters": len(metadata["params"]),
        "tags": len(metadata["tags"]),
        "artifacts": len(metadata["artifacts"]),
    }
