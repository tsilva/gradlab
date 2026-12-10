"""Trusted private-pipe adapter for Cloudflare's temporary R2 credentials API."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

from gradlab.direct_r2_access import ROLES, TTL_SECONDS, secret_ref
from gradlab.goal_catalog import goal_catalog_event_prefix

_ACTIONS = {
    "control": ("HeadObject", "GetObject", "ListObjectsV2", "PutObject", "CopyObject", "DeleteObject"),
    "evaluation": ("HeadObject", "GetObject", "ListObjectsV2"),
    "models": ("HeadObject", "GetObject", "ListObjectsV2", "PutObject"),
}
_PLACEHOLDER = "gradlab_direct_r2_issuer_placeholder"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _read_config(path: Path) -> dict:
    info = path.lstat()
    if (path.resolve() != path or not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or info.st_mode & 0o077 or info.st_size > 65536):
        raise ValueError("Direct R2 issuer requires protected local policy")
    return json.loads(path.read_text())


def _mint(config: dict, request: dict, *, open_url=urllib.request.urlopen) -> dict:
    run_id = request["run_id"]
    attempt_id = request["attempt_id"]
    secret_ref(attempt_id)
    if (re.fullmatch(r"gradlab-[a-f0-9]{32}", run_id) is None
            or request["ttl_seconds"] != TTL_SECONDS or set(request["scopes"]) != set(ROLES)):
        raise ValueError("Invalid direct R2 grant request")
    if set(config) != {"account_id", "buckets"} or set(config["buckets"]) != set(ROLES):
        raise ValueError("Invalid direct R2 issuer policy")
    account = config["account_id"]
    if re.fullmatch(r"[a-f0-9]{32}", account) is None:
        raise ValueError("Invalid direct R2 account")
    event_prefix = f"{goal_catalog_event_prefix(request['goal_slug'])}{run_id}/{attempt_id}/"
    bodies = {}
    for role, policy in config["buckets"].items():
        bucket, parent, base = (policy[name] for name in ("name", "parent_access_key_id", "key_prefix"))
        if (re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", bucket) is None
                or re.fullmatch(r"[a-f0-9]{32}", parent) is None
                or re.fullmatch(r"(?:[a-zA-Z0-9_-]+/)*", base) is None):
            raise ValueError("Invalid direct R2 bucket policy")
        prefixes = [f"{base}runs/{run_id}/"]
        if role == "control":
            prefixes.extend((base + event_prefix, f"{base}expiring-metric-journals/{run_id}/"))
        if request["scopes"][role] != {"bucket": bucket, "prefixes": prefixes}:
            raise ValueError("Direct R2 grant does not match the reviewed bucket scope")
        bodies[role] = {
            "bucket": bucket, "prefixes": prefixes, "parentAccessKeyId": parent,
            "ttlSeconds": TTL_SECONDS, "actions": _ACTIONS[role],
        }

    expiry = datetime.now(timezone.utc) + timedelta(seconds=TTL_SECONDS)
    credentials = {}
    for role, body in bodies.items():
        outgoing = urllib.request.Request(
            f"https://api.cloudflare.com/client/v4/accounts/{account}/r2/temp-access-credentials",
            method="POST", data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {_PLACEHOLDER}", "Content-Type": "application/json"},
        )
        with open_url(outgoing, timeout=15) as response:
            payload = json.loads(response.read(32768))
        if payload["success"] is not True:
            raise ValueError("Cloudflare rejected a direct R2 grant")
        result = payload["result"]
        credentials[role] = {
            "endpoint_url": f"https://{account}.r2.cloudflarestorage.com",
            "access_key_id": result["accessKeyId"],
            "secret_access_key": result["secretAccessKey"],
            "session_token": result["sessionToken"],
        }
    return {"run_id": run_id, "attempt_id": attempt_id, "expires_at": expiry.isoformat(),
            "credentials": credentials}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    proxy_url = os.environ.get("HTTPS_PROXY", "")
    proxy = urlsplit(proxy_url)
    if (not all(stat.S_ISFIFO(os.fstat(stream.fileno()).st_mode) for stream in (sys.stdin, sys.stdout))
            or proxy.scheme != "http" or proxy.hostname != "127.0.0.1" or proxy.port != 8283
            or proxy.username != "x-agent-vault" or not (proxy.password or "").startswith("agv_")
            or os.environ.get("HTTP_PROXY") != proxy_url
            or os.environ.get("https_proxy", proxy_url) != proxy_url
            or os.environ.get("no_proxy") or os.environ.get("NO_PROXY")):
        parser.exit(1, "Direct R2 issuer requires the shared Mac Vault proxy and private pipes\n")
    try:
        opener = urllib.request.build_opener(_NoRedirect())
        result = _mint(_read_config(args.config), json.loads(sys.stdin.read(65536)), open_url=opener.open)
    except Exception:
        parser.exit(1, "Direct R2 grant failed; private diagnostics withheld\n")
    json.dump(result, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
