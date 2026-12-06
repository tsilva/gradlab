"""Preserve a completed supervised learner and verify its checkpoint export."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sqlite3

from gradlab.cli_parser import ExactArgumentParser
from gradlab.clock import parse_utc_datetime
from gradlab.file_utils import atomic_write_json, file_sha256
from gradlab.policy_bundle import (
    load_policy_bundle,
    load_policy_bundle_from_checkpoint,
    playback_contract,
)
from gradlab.run_contracts import ATTEMPT_ID_PATTERN, RUN_ID_PATTERN, SHA256_PATTERN, checkpoint_id

_RUN_FILES = (
    "final_model.zip",
    "final_model.model.json",
    "final_model.recipe.json",
    "gradlab.sqlite",
    "training-result.json",
)
_SOURCE_FILES = ("started.json", "exit.json", "selected.json", "train.json", "recipe.json")
_EXPORT_FILES = ("model.zip", "model.json", "recipe.yaml", "README.md", "replay.mp4")
_POOL_OVERRIDE = "train.environment.env_config.max_pool_frames=true"


def _file(root: Path, name: str) -> Path:
    path = root / name
    if not path.is_file() or path.is_symlink() or path.resolve() != path:
        raise ValueError(f"expected a regular file beneath the import root: {name}")
    return path


def _json(root: Path, name: str) -> dict:
    value = json.loads(_file(root, name).read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain a JSON object")
    return value


def _journal(run: Path, run_id: str, step: int, digest: str) -> dict:
    path = _file(run, "gradlab.sqlite")
    if any(path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("the learner journal must be a closed SQLite snapshot")
    with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("the learner journal failed its integrity check")
        checkpoints = db.execute(
            "SELECT run_name, kind, step, sha256, eval_required, path FROM checkpoints"
        ).fetchall()
        if len(checkpoints) != 1:
            raise ValueError("the journal must contain exactly one checkpoint")
        name, kind, stored_step, stored_hash, eval_required, model_path = checkpoints[0]
        if (
            (name, kind, stored_step, eval_required) != (run_id, "final", step, 0)
            or stored_hash not in (None, digest)
            or Path(model_path).name != "final_model.zip"
        ):
            raise ValueError("the journal does not bind this single unevaluated final checkpoint")
        count, last = db.execute("SELECT COUNT(*), MAX(step) FROM metric_frames").fetchone()
        if count < 1 or last != step:
            raise ValueError("the learner journal does not reach the final checkpoint step")
    return {"frames": count, "last_step": last}


def _verify_export(original, exported) -> None:
    if original.model["checkpoint"] != exported.model["checkpoint"]:
        raise ValueError("the export changes the checkpoint")
    if original.model["policy"] != exported.model["policy"]:
        raise ValueError("the export changes the policy identity")
    old_meta = {**original.model["provenance"]}
    new_meta = {**exported.model["provenance"]}
    old_meta.pop("effective_goal_contract_sha256", None)
    new_meta.pop("effective_goal_contract_sha256", None)
    if old_meta != new_meta or original.recipe["provenance"] != exported.recipe["provenance"]:
        raise ValueError("the export changes source or learner provenance")
    old_recipe = original.recipe["recipe"]
    new_recipe = exported.recipe["recipe"]
    old_config = dict(old_recipe["train_config"])
    new_config = dict(new_recipe["train_config"])
    old_config.pop("effective_goal_contract_sha256", None)
    new_config.pop("effective_goal_contract_sha256", None)
    overrides = list(old_recipe.get("recipe_overrides", ())) + [_POOL_OVERRIDE]
    if (
        old_config.get("max_pool_frames") is not False
        or new_config != {**old_config, "max_pool_frames": True}
        or new_recipe.get("recipe_overrides") != overrides
        or new_recipe.get("eval") != old_recipe.get("eval")
    ):
        raise ValueError("the export must only correct the recorded max-pooling setting")
    old_playback = playback_contract(original.recipe)
    new_playback = playback_contract(exported.recipe)
    if new_playback["environment"] != {**old_playback["environment"], "max_pool_frames": True}:
        raise ValueError("the export changes the playback inputs beyond max-pooling")


def import_supervised_run(
    source: Path,
    export: Path,
    destination: Path,
    *,
    expected_checkpoint: str,
) -> dict:
    """Import one supervised student and its separately verified Hub export."""
    source, export, destination = source.resolve(), export.resolve(), destination.absolute()
    if any(destination.is_relative_to(path) for path in (source, export)):
        raise ValueError("the import destination must be separate from both inputs")
    if SHA256_PATTERN.fullmatch(expected_checkpoint) is None:
        raise ValueError("expected checkpoint must be a full lowercase SHA-256")
    selected = _json(source, "selected.json")
    run_id, attempt_id = selected.get("run_id"), selected.get("attempt_id")
    if (
        not isinstance(run_id, str)
        or not RUN_ID_PATTERN.fullmatch(run_id)
        or not isinstance(attempt_id, str)
        or not ATTEMPT_ID_PATTERN.fullmatch(attempt_id)
        or selected.get("checkpoint_sha256") != expected_checkpoint
    ):
        raise ValueError("supervised run selection does not match the requested checkpoint")
    run = source / "runs" / run_id
    receipt = _json(run, "training-result.json")
    config = _json(source, "train.json")
    started, exited = _json(source, "started.json"), _json(source, "exit.json")
    if (
        receipt.get("document_type") != "gradlab.training-result"
        or receipt.get("format_version") != 3
        or receipt.get("execution_mode") != "supervised"
        or receipt.get("status") != "completed"
        or receipt.get("training_backend_id") != "gradlab.distill"
        or receipt.get("model") != "final_model.zip"
        or receipt.get("model_kind") != "final"
        or receipt.get("run_id") != run_id
        or receipt.get("attempt_id") != attempt_id
        or config.get("run_name") != run_id
        or config.get("attempt_id") != attempt_id
        or config.get("checkpoint_eval_backend") != "none"
        or exited.get("exit") != 0
    ):
        raise ValueError("source is not a successfully exited supervised distillation")
    if not (
        parse_utc_datetime(started["started"])
        <= parse_utc_datetime(receipt["terminal_at"])
        <= parse_utc_datetime(exited["ended"])
    ):
        raise ValueError("supervised run timestamps are inconsistent")
    originals = {
        **{name: _file(source, name) for name in _SOURCE_FILES},
        **{f"run/{name}": _file(run, name) for name in _RUN_FILES},
    }
    exports = {name: _file(export, name) for name in _EXPORT_FILES}
    original_hashes = {name: file_sha256(path) for name, path in originals.items()}
    export_hashes = {name: file_sha256(path) for name, path in exports.items()}
    original = load_policy_bundle_from_checkpoint(originals["run/final_model.zip"])
    exported = load_policy_bundle(export)
    metadata = original.model["provenance"]
    step = receipt.get("final_step")
    if (
        type(step) is not int
        or step < 1
        or step != original.model["checkpoint"]["step"]
        or original.checkpoint_sha256 != expected_checkpoint
        or metadata.get("run_name") != run_id
        or metadata.get("attempt_id") != attempt_id
        or metadata.get("training_execution", {}).get("mode") != "supervised"
        or original_hashes["recipe.json"] != original.recipe_sha256
    ):
        raise ValueError("source recipe, checkpoint and terminal learner identities disagree")
    journal = _journal(run, run_id, step, expected_checkpoint)
    _verify_export(original, exported)
    record = {
        "document_type": "gradlab.supervised-checkpoint-import",
        "format_version": 1,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "checkpoint_id": checkpoint_id(step=step, sha256=expected_checkpoint),
        "checkpoint_sha256": expected_checkpoint,
        "original_recipe_sha256": original.recipe_sha256,
        "playback_recipe_sha256": exported.recipe_sha256,
        "playback_correction": _POOL_OVERRIDE,
        "original_tracking": config.get("tracking"),
        "journal": journal,
        "source_files": original_hashes,
        "export_files": export_hashes,
    }
    inputs = {
        **{f"original/{name}": (path, original_hashes[name]) for name, path in originals.items()},
        **{f"export/{name}": (path, export_hashes[name]) for name, path in exports.items()},
    }
    if destination.exists():
        if _json(destination, "import.json") != record or any(
            file_sha256(_file(destination, name)) != digest for name, (_, digest) in inputs.items()
        ):
            raise ValueError("existing import does not match the verified evidence")
        return record

    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        for name, (path, digest) in inputs.items():
            copy = destination / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, copy)
            if file_sha256(copy) != digest:
                raise ValueError(f"import input changed during copying: {name}")
        atomic_write_json(destination / "import.json", record)
    except BaseException:
        shutil.rmtree(destination)
        raise
    return record


def main(argv: list[str] | None = None) -> int:
    parser = ExactArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Closed supervised learner evidence directory")
    parser.add_argument("--playback-export", type=Path, required=True, help="Verified Hub bundle")
    parser.add_argument("--destination", type=Path, required=True, help="Private import directory")
    parser.add_argument(
        "--checkpoint-sha256", required=True, help="Expected original weight digest"
    )
    args = parser.parse_args(argv)
    record = import_supervised_run(
        args.source,
        args.playback_export,
        args.destination,
        expected_checkpoint=args.checkpoint_sha256,
    )
    print(json.dumps(record, sort_keys=True))
    return 0
