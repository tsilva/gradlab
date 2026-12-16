"""Read only the two R2 records needed to observe an admitted shared Attempt."""

from __future__ import annotations

import json
import math
import time
from contextlib import closing
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from gradlab.clock import parse_utc_datetime
from gradlab.direct_r2_access import TTL_SECONDS, issue_observer, observer_keys

_MAX_RECORD_BYTES = 256 * 1024


@dataclass
class _Reader:
    client: object = field(repr=False)
    bucket: str
    keys: tuple[str, str]
    expires_at: float

    def get(self, key):
        from botocore.exceptions import ClientError

        try:
            result = self.client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in {"NoSuchKey", "404"}:
                return None
            raise
        with closing(result["Body"]) as body:
            data = body.read(_MAX_RECORD_BYTES + 1)
        if len(data) > _MAX_RECORD_BYTES:
            raise ValueError("Observation record exceeds its size bound")
        value = json.loads(data)
        if not isinstance(value, dict):
            raise ValueError("Invalid observation record")
        return value


# The queue makes a fresh handler for every claim. Grants live for the duration
# of the flusher process and never appear in durable claim or subject data.
_READERS: dict[tuple[str, str, str, str], _Reader] = {}


def _client(grant):
    import boto3
    from botocore.config import Config

    credentials = grant["credentials"]["observer"]
    return boto3.client(
        "s3", endpoint_url=credentials["endpoint_url"], region_name="auto", verify=True,
        aws_access_key_id=credentials["access_key_id"],
        aws_secret_access_key=credentials["secret_access_key"],
        aws_session_token=credentials["session_token"],
        config=Config(signature_version="s3v4", proxies={}, s3={"addressing_style": "path"},
                      connect_timeout=5, read_timeout=10, retries={"total_max_attempts": 1}),
    )


def forget(queue_root, job_id):
    for key in tuple(_READERS):
        if key[:2] == (queue_root, job_id):
            _READERS.pop(key).client.close()


def observe(queue_root, job_id, run_id, attempt_id, not_after):
    from botocore.exceptions import ClientError

    now = time.time()
    for key in tuple(_READERS):
        if _READERS[key].expires_at <= now:
            _READERS.pop(key).client.close()
    cache_key = (queue_root, job_id, run_id, attempt_id)
    try:
        if now >= not_after:
            return "unavailable"
        reader = _READERS.get(cache_key)
        if reader is None:
            ttl = min(TTL_SECONDS, math.ceil(not_after - now))
            grant = issue_observer(run_id, attempt_id, ttl)
            uri = urlsplit(grant["bucket_uri"])
            prefix = uri.path.lstrip("/")
            lease_key, terminal_key = observer_keys(run_id, attempt_id)
            reader = _Reader(_client(grant), uri.netloc, (
                f"{prefix}/{lease_key}" if prefix else lease_key,
                f"{prefix}/{terminal_key}" if prefix else terminal_key,
            ), min(not_after, parse_utc_datetime(grant["expires_at"]).timestamp()))
            _READERS[cache_key] = reader
        lease = reader.get(reader.keys[0])
        if lease is not None and (
            lease.get("run_id") == run_id and lease.get("attempt_id") == attempt_id
            and lease.get("schema_version") == 1
            and parse_utc_datetime(lease["expires_at"]).timestamp() > time.time()
        ):
            return "live"
        terminal = reader.get(reader.keys[1])
        if terminal is not None:
            if terminal.get("run_id") != run_id or terminal.get("attempt_id") != attempt_id:
                raise ValueError("Observation receipt has a different identity")
            return "terminal-receipt"
        return "stale"
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {
            "ExpiredToken", "InvalidToken", "InvalidAccessKeyId",
        }:
            stale = _READERS.pop(cache_key, None)
            if stale is not None:
                stale.client.close()
        return "unavailable"
    except Exception:
        # Provider exception text and credential-bearing client data must not
        # enter the queue, including via its generic exception logger.
        return "unavailable"
