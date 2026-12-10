"""Finite R2 grants for training supervisors and read-only batch observers."""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from gradlab.goal_catalog import goal_catalog_event_prefix

MODE = "direct-r2"
TTL_SECONDS = 24 * 60 * 60
DELIVERY_MARGIN_SECONDS = 300
CAPABILITY = "GRADLAB_DIRECT_R2_CAPABILITY"
ISSUER_COMMAND = "GRADLAB_DIRECT_R2_ISSUER_COMMAND"
ROLES = ("control", "evaluation", "models")
ENV_PREFIXES = dict(zip(ROLES, ("GRADLAB_CONTROL_R2", "GRADLAB_EVAL_R2", "GRADLAB_MODELS_R2")))
_FIELDS = {"access_key_id", "secret_access_key", "session_token", "endpoint_url"}


def secret_ref(attempt_id: str) -> str:
    if not re.fullmatch(r"attempt-[a-f0-9]{16}", attempt_id):
        raise ValueError("Invalid direct R2 Attempt identity")
    return "GRADLAB_DIRECT_R2_" + attempt_id.removeprefix("attempt-").upper()


def observer_keys(run_id: str, attempt_id: str) -> tuple[str, str]:
    secret_ref(attempt_id)
    if not re.fullmatch(r"gradlab-[a-f0-9]{32}", run_id):
        raise ValueError("Invalid direct R2 Run identity")
    return (
        f"runs/{run_id}/writer-lease.json",
        f"runs/{run_id}/attempts/{attempt_id}/terminal.json",
    )


def check_duration(duration: int | None) -> None:
    if duration is None or duration < 1 or duration + DELIVERY_MARGIN_SECONDS >= TTL_SECONDS:
        raise ValueError("Direct R2 requires a finite task duration below 24 hours with delivery margin")


def _validate(payload: str, *, run_id: str, attempt_id: str, duration: int = 0,
              observer_ttl: int | None = None) -> dict:
    try:
        grant = json.loads(payload)
        fields = {"run_id", "attempt_id", "expires_at", "credentials"}
        if observer_ttl is not None:
            fields.add("bucket_uri")
        if set(grant) != fields:
            raise ValueError
        if (grant["run_id"], grant["attempt_id"]) != (run_id, attempt_id):
            raise ValueError
        remaining = (datetime.fromisoformat(grant["expires_at"]) - datetime.now(timezone.utc)).total_seconds()
        if not duration < remaining <= (observer_ttl or TTL_SECONDS):
            raise ValueError
        if observer_ttl is not None and not re.fullmatch(
            r"s3://[a-z0-9][a-z0-9-]{1,61}[a-z0-9](?:/[a-zA-Z0-9_-]+)*", grant["bucket_uri"]
        ):
            raise ValueError
        if set(grant["credentials"]) != (set(ROLES) if observer_ttl is None else {"observer"}):
            raise ValueError
        for value in grant["credentials"].values():
            if set(value) != _FIELDS or any(
                not isinstance(text, str) or not re.fullmatch(r"[!-~]{1,8192}", text)
                for text in value.values()
            ):
                raise ValueError
            if not re.fullmatch(r"https://[a-f0-9]{32}\.r2\.cloudflarestorage\.com", value["endpoint_url"]):
                raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        raise ValueError("Invalid, expired or mismatched direct R2 credential grant") from None
    return grant


def issuer_command() -> list[str]:
    try:
        command = json.loads(os.environ[ISSUER_COMMAND])
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError
        if not Path(command[0]).is_absolute():
            raise ValueError
    except (KeyError, ValueError):
        raise ValueError("Direct R2 requires an explicitly configured trusted issuer command") from None
    return command


def issue(manifest, storage, duration: int) -> str:
    check_duration(duration)
    from gradlab.r2_store import R2Bucket

    run_prefix = f"runs/{manifest.run_id}/"
    event_prefix = f"{goal_catalog_event_prefix(manifest.goal_slug)}{manifest.run_id}/{manifest.attempt_id}/"
    scopes = {}
    for role in ROLES:
        bucket = R2Bucket(getattr(storage, role))
        name, prefix = bucket._s3_parts(run_prefix)
        prefixes = [prefix.rstrip("/") + "/"]
        if role == "control":
            for key in (event_prefix, f"expiring-metric-journals/{manifest.run_id}/"):
                _, scoped = bucket._s3_parts(key)
                prefixes.append(scoped + "/")
        scopes[role] = {"bucket": name, "prefixes": prefixes}
    request = {
        "run_id": manifest.run_id,
        "attempt_id": manifest.attempt_id,
        "goal_slug": manifest.goal_slug,
        "ttl_seconds": TTL_SECONDS,
        "scopes": scopes,
    }
    grant = _validate(_request_grant(request), run_id=manifest.run_id,
                      attempt_id=manifest.attempt_id, duration=duration + DELIVERY_MARGIN_SECONDS)
    return json.dumps(grant, separators=(",", ":"))


def issue_observer(run_id: str, attempt_id: str, ttl: int) -> dict:
    observer_keys(run_id, attempt_id)
    if type(ttl) is not int or not 1 <= ttl <= TTL_SECONDS:
        raise ValueError("Invalid direct R2 observer lifetime")
    request = {"purpose": "observe", "run_id": run_id, "attempt_id": attempt_id, "ttl_seconds": ttl}
    return _validate(_request_grant(request), run_id=run_id, attempt_id=attempt_id, observer_ttl=ttl)


def _request_grant(request: dict) -> str:
    command = issuer_command()
    if request.get("purpose") == "observe":
        command = [*command, "--observer-only"]
    try:
        result = subprocess.run(
            command, input=json.dumps(request), text=True, capture_output=True, timeout=60,
            env={name: os.environ[name] for name in ("HOME", "PATH") if name in os.environ},
        )
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError("Direct R2 issuer unavailable; private diagnostics withheld") from None
    if result.returncode or len(result.stdout) > 65536:
        raise RuntimeError("Direct R2 issuer did not issue a valid grant; private diagnostics withheld")
    return result.stdout


def activate(payload: str, *, run_id: str, attempt_id: str, environment: dict[str, str]) -> None:
    grant = _validate(payload, run_id=run_id, attempt_id=attempt_id)
    environment["GRADLAB_DIRECT_R2_EXPIRES_AT"] = grant["expires_at"]
    for role, values in grant["credentials"].items():
        prefix = ENV_PREFIXES[role]
        for key, value in values.items():
            environment[f"{prefix}_{key.upper()}"] = value


def storage_metadata(environment: Mapping[str, str]) -> dict[str, str]:
    fields = [f"{prefix}_{suffix}" for prefix in ENV_PREFIXES.values() for suffix in ("URI", "REGION")]
    fields.append("GRADLAB_MODELS_R2_PUBLIC_BASE_URL")
    return {name: environment[name] for name in fields if name in environment}
