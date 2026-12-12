"""Domain checks and dispatch for the explicitly selected training transport."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class LaunchError(RuntimeError):
    pass


def check_storage():
    import uuid
    from gradlab.r2_store import ConditionalWriteConflict, ObjectNotFound, R2Bucket, RunStorageConfig

    from gradlab.operator_environment import load_repository_operator_environment
    load_repository_operator_environment(ROOT)
    storage = RunStorageConfig.from_env()
    key = "vault-verification/" + uuid.uuid4().hex
    payload = b"GradLab scoped Agent Vault R2 verification\n" * 32
    checked = []
    for role in ("control", "evaluation", "models"):
        bucket = R2Bucket(getattr(storage, role))
        created = False
        copy_key = key + "/copy"
        try:
            etag = bucket.put_bytes(key, payload, metadata={"sha256": hashlib.sha256(payload).hexdigest()})
            created = True
            assert bucket.get_bytes(key) == payload
            assert bucket.head(key)["metadata"]["sha256"] == hashlib.sha256(payload).hexdigest()
            try:
                bucket.put_bytes(key, b"conflicting synthetic bytes")
            except ConditionalWriteConflict:
                pass
            else:
                raise LaunchError("R2 conditional create did not reject conflicting bytes")
            changed = payload + b"conditional replacement\n"
            etag = bucket.put_bytes(key, changed, create_only=False, if_match=etag)
            assert bucket.get_bytes(key) == changed
            bucket.copy_within(key, copy_key)
            assert bucket.get_bytes(copy_key) == changed
            bucket.delete(copy_key)
            assert key in list(bucket.iter_keys("vault-verification/"))
            bucket.delete(key, if_match=etag)
            created = False
            try:
                bucket.head(key)
            except ObjectNotFound:
                pass
            else:
                raise LaunchError("R2 verification cleanup is incomplete")
            checked.append(role)
        finally:
            bucket.delete(copy_key)
            if created:
                bucket.delete(key)
    print(json.dumps({"ok": True, "r2_roles": checked, "conditional_writes": True,
                      "hashes_verified": True, "probe_objects_removed": True}))


def _fleet_backend(target=None, coordinator_id=None):
    from gradlab.dstack_backend import DstackBackend
    from gradlab.operator_credentials import load_operator_environment, resolve_dstack_token

    report = load_operator_environment(requested_names=())
    if report.dstack is None:
        raise LaunchError("Training requires the configured dstack profiles")
    fleet = report.dstack.fleet(target)
    if coordinator_id is not None and coordinator_id != fleet.coordinator_id:
        raise LaunchError("The study coordinator differs from its configured fleet")
    coordinator = report.dstack.coordinator(fleet.coordinator_id)
    token, _ = resolve_dstack_token(coordinator)
    backend = DstackBackend(project=coordinator.project, server_url=coordinator.server_url, token=token)
    return fleet, backend


def inventory():
    fleet, backend = _fleet_backend()
    result = backend._command(["offer", "--project", backend.project, "--json", "--fleet", fleet.name,
                               "--reuse", "--cpu", "12..", "--memory", "40GB..", "--gpu", "1", "--disk", "50GB.."])
    offers = json.loads(result.stdout)["offers"]
    print(json.dumps({"fleet": fleet.name, "offers": offers}))


def check_follow():
    from gradlab.operator_environment import load_repository_operator_environment
    from gradlab.r2_store import R2Bucket, RunStorageConfig

    _, backend = _fleet_backend()
    result = backend._command(
        ["ps", "--project", backend.project, "--last", "1", "--json"], timeout=10,
    )
    runs = json.loads(result.stdout)["runs"]
    if not isinstance(runs, list) or len(runs) > 1:
        raise LaunchError("Unexpected dstack listing")
    load_repository_operator_environment(ROOT)
    storage = RunStorageConfig.from_env()
    for role in ("control", "evaluation", "models"):
        bucket = R2Bucket(getattr(storage, role))
        name, prefix = bucket._s3_parts("runs/")
        bucket._s3_client().list_objects_v2(Bucket=name, Prefix=prefix, MaxKeys=1)
    print(json.dumps({"ok": True, "read_only": True, "coordinator": True, "r2_buckets": 3}))


def reservations(path):
    from gradlab.autoresearch import load_state, study_path

    state = load_state(study_path(path))
    policy = state.get("policy")
    if state.get("repo_root") != str(ROOT) or not isinstance(policy, dict):
        raise LaunchError("Reservation checks require a study in this checkout")
    target, coordinator_id = policy.get("compute_target"), policy.get("dstack_coordinator_id")
    if not all(isinstance(value, str) and value.strip() for value in (target, coordinator_id)):
        raise LaunchError("The study is missing its pinned fleet and coordinator")
    fleet, backend = _fleet_backend(target, coordinator_id)
    active = backend.active_training_reservations(fleet.name)
    print(json.dumps({"fleet": fleet.name, "active_reservations": active}))


def main(arguments=None):
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    follow_check = arguments == ["check-follow"] and os.environ.get("GRADLAB_TRAINING_FOLLOW") == "1"
    reservation_check = len(arguments) == 3 and arguments[:2] == ["reservations", "--study"]
    if os.environ.get("GRADLAB_TRAINING_STUDY_READ") == "1":
        if arguments[:1] in (["reconcile"], ["collect-training-evidence"]):
            arguments.insert(0, "autoresearch")
        elif not follow_check and not reservation_check:
            raise LaunchError("Use the study profile for read-only observation and evidence")
    command = arguments[:2]
    allowed = {
        "experiment": {
            "operator-preflight", "launch", "status", "follow", "logs", "cancel",
            "retry", "resume-submit", "reconcile", "submit-shared", "retire-direct-r2",
        },
        "autoresearch": {"reconcile", "collect-training-evidence"},
    }
    if os.environ.get("GRADLAB_DIRECT_R2_SCHEDULING") == "1":
        dedicated = os.environ.get("GRADLAB_DIRECT_R2_DEDICATED") == "1"
        operations = {"operator-preflight", "launch", "status", "retire-direct-r2"}
        if dedicated:
            operations.update({"retry", "resume-submit"})
        else:
            operations.add("submit-shared")
        if arguments != ["inventory"] and not (
            len(command) == 2 and command[0] == "experiment" and command[1] in operations
        ):
            raise LaunchError("The direct R2 operator only supports bounded local operations")
        if command == ["experiment", "launch"]:
            # This entry point accepts only the reviewed launch vocabulary.
            # In particular, argparse abbreviations cannot replace the pinned image.
            required = {
                "--worker-access": "direct-r2", "--compute": "local",
                "--checkpoint-eval-backend": "none",
            }
            flags = {
                *required, "--recipe-file", "--target", "--seed", "--max-duration",
                "--existing-runtime-only", "--submission-key", "--run-description",
                "--stage-shared-allocation", "--json", "--set",
            }
            if (
                any(arg.startswith("--") and arg not in flags for arg in arguments)
                or any(arguments.count(arg) != 1 for arg in flags - {"--json", "--set", "--stage-shared-allocation"})
                or arguments.count("--stage-shared-allocation") != (0 if dedicated else 1)
                or any(arguments[arguments.index(k) + 1:][:1] != [v] for k, v in required.items())
            ):
                raise LaunchError("This operator only admits bounded local direct R2 workers")
            receipt = Path(os.environ.get("GRADLAB_DIRECT_R2_RUNTIME_RECEIPT", ""))
            if not receipt.is_absolute() or receipt.is_symlink() or not receipt.is_file():
                raise LaunchError("A pinned training image receipt is required")
            arguments += ["--runtime-image-ref-file", str(receipt)]
    if not reservation_check and not follow_check and arguments not in (["check"], ["inventory"]) and (
        len(command) != 2 or command[1] not in allowed.get(command[0], ())
    ):
        raise LaunchError("Use a reviewed training inventory, lifecycle or evidence operation")
    if arguments[:2] == ["experiment", "follow"] and os.environ.get("GRADLAB_TRAINING_FOLLOW") != "1":
        raise LaunchError("Use the reviewed long-lived follow profile")
    from gradlab.training_vault import validate_session
    validate_session()
    # Preserve the existing command-scoped HTTPS/gh transport for domain Git work.
    os.environ.update({
        "GIT_CONFIG_COUNT": "3",
        "GIT_CONFIG_KEY_0": "url.https://github.com/.insteadOf", "GIT_CONFIG_VALUE_0": "git@github.com:",
        "GIT_CONFIG_KEY_1": "credential.helper", "GIT_CONFIG_VALUE_1": "",
        "GIT_CONFIG_KEY_2": "credential.https://github.com.helper", "GIT_CONFIG_VALUE_2": "!gh auth git-credential",
    })
    if arguments == ["check"]:
        check_storage()
    elif follow_check:
        check_follow()
    elif arguments == ["inventory"] or reservation_check:
        from gradlab.training_vault import TrainingVaultCommandError

        try:
            if reservation_check:
                reservations(arguments[2])
            else:
                inventory()
        except TrainingVaultCommandError as error:
            print(json.dumps({"probe_error": error.category}))
            raise SystemExit(1) from None
    else:
        if arguments[:2] == ["experiment", "launch"] and "--json" not in arguments:
            arguments.append("--json")
        sys.argv = ["gradlab", *arguments]
        runpy.run_module("gradlab.main", run_name="__main__")


if __name__ == "__main__":
    try:
        main()
    except (LaunchError, OSError, ValueError, KeyError):
        print("Training access unavailable; private details withheld. No fallback.", file=sys.stderr)
        raise SystemExit(1) from None
