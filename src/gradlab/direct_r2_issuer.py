"""Trusted private-pipe adapter for Cloudflare's temporary R2 credentials API."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import ssl
import stat
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

from gradlab.direct_r2_access import ROLES, TTL_SECONDS, observer_keys, secret_ref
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
    if set(config) != {"account_id", "buckets"} or set(config["buckets"]) != set(ROLES):
        raise ValueError("Invalid direct R2 issuer policy")
    account = config["account_id"]
    if re.fullmatch(r"[a-f0-9]{32}", account) is None:
        raise ValueError("Invalid direct R2 account")
    buckets = {}
    for role, policy in config["buckets"].items():
        bucket, parent, base = (policy[name] for name in ("name", "parent_access_key_id", "key_prefix"))
        if (re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", bucket) is None
                or re.fullmatch(r"[a-f0-9]{32}", parent) is None
                or re.fullmatch(r"(?:[a-zA-Z0-9_-]+/)*", base) is None):
            raise ValueError("Invalid direct R2 bucket policy")
        buckets[role] = bucket, parent, base

    ttl = request["ttl_seconds"]
    if request.get("purpose") == "observe":
        if (set(request) != {"purpose", "run_id", "attempt_id", "ttl_seconds"}
                or type(ttl) is not int or not 1 <= ttl <= TTL_SECONDS):
            raise ValueError("Invalid direct R2 observer request")
        bucket, parent, base = buckets["control"]
        objects = [base + key for key in observer_keys(run_id, attempt_id)]
        return _issue(account, run_id, attempt_id, ttl, {"observer": {
            "bucket": bucket, "parentAccessKeyId": parent, "ttlSeconds": ttl,
            "objects": objects, "permission": "object-read-only",
        }}, open_url) | {"bucket_uri": f"s3://{bucket}/{base}".rstrip("/")}

    secret_ref(attempt_id)
    if (set(request) != {"run_id", "attempt_id", "goal_slug", "ttl_seconds", "scopes"}
            or re.fullmatch(r"gradlab-[a-f0-9]{32}", run_id) is None
            or ttl != TTL_SECONDS or set(request["scopes"]) != set(ROLES)):
        raise ValueError("Invalid direct R2 grant request")
    event_prefix = f"{goal_catalog_event_prefix(request['goal_slug'])}{run_id}/{attempt_id}/"
    bodies = {}
    for role, (bucket, parent, base) in buckets.items():
        prefixes = [f"{base}runs/{run_id}/"]
        if role == "control":
            prefixes.extend((base + event_prefix, f"{base}expiring-metric-journals/{run_id}/"))
        if request["scopes"][role] != {"bucket": bucket, "prefixes": prefixes}:
            raise ValueError("Direct R2 grant does not match the reviewed bucket scope")
        bodies[role] = {
            "bucket": bucket, "prefixes": prefixes, "parentAccessKeyId": parent,
            "ttlSeconds": TTL_SECONDS, "actions": _ACTIONS[role],
        }

    return _issue(account, run_id, attempt_id, ttl, bodies, open_url)


def _issue(account, run_id, attempt_id, ttl, bodies, open_url):
    expiry = datetime.now(timezone.utc) + timedelta(seconds=ttl)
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


def _opener():
    proxy_url = os.environ.get("HTTPS_PROXY", "")
    proxy = urlsplit(proxy_url)
    address = os.environ.get("GRADLAB_VAULT_PROXY_ADDRESS", "127.0.0.1:8283")
    if (proxy.scheme != "http" or proxy.hostname != "127.0.0.1"
            or proxy.netloc.rsplit("@", 1)[-1] != address or not proxy.port or proxy.port < 1024
            or proxy.username != "x-agent-vault" or not (proxy.password or "").startswith("agv_")
            or proxy.path or proxy.query or proxy.fragment
            or os.environ.get("HTTP_PROXY") != proxy_url
            or any(os.environ.get(k, proxy_url) != proxy_url for k in ("http_proxy", "https_proxy"))
            or os.environ.get("no_proxy") or os.environ.get("NO_PROXY")
            or urllib.request.proxy_bypass("api.cloudflare.com")):
        raise ValueError("Unreviewed issuer transport")
    handlers = [urllib.request.ProxyHandler({"https": proxy_url}), _NoRedirect()]
    if address != "127.0.0.1:8283" or "GRADLAB_R2_ISSUER_BUNDLE" in os.environ:
        ca = Path(os.environ["SSL_CERT_FILE"])
        pem = ca.read_text()
        if (ca.is_symlink() or pem.count("-----BEGIN") != 1 or "PRIVATE KEY" in pem
                or hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest()
                != os.environ["GRADLAB_VAULT_CA_SHA256"]):
            raise ValueError("Invalid issuer CA")
        context = ssl.create_default_context(cadata=pem)
        handlers.append(urllib.request.HTTPSHandler(context=context))
    return urllib.request.build_opener(*handlers)


def _check_scope(opener, policy, observer):
    host = "app.infisical.com"
    if urllib.request.proxy_bypass(host):
        raise ValueError("Unverified discovery path")
    with opener.open(f"https://{host}/api/v1/agent-vault/session/services", timeout=10) as result:
        response = json.loads(result.read(65536))
    item, = response["services"]
    if (response["session"]["accessBundle"] != os.environ["GRADLAB_R2_ISSUER_BUNDLE"]
            or item["hosts"] != ["api.cloudflare.com"] or item["allowedMethods"] != ["POST"]
            or item["allowedPathPrefixes"] != [
                f"/client/v4/accounts/{policy['account_id']}/r2/temp-access-credentials"]
            or item["localSigning"] is not True or item["observerOnly"] is not observer):
        raise ValueError("Credential issuer scope mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--observer-only", action="store_true")
    parser.add_argument("--check-scope", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.check_scope and not all(
            stat.S_ISFIFO(os.fstat(stream.fileno()).st_mode) for stream in (sys.stdin, sys.stdout)
        ):
            raise ValueError("Private pipes required")
        opener = _opener()
        policy = _read_config(args.config)
        if args.check_scope or "GRADLAB_R2_ISSUER_BUNDLE" in os.environ:
            _check_scope(opener, policy, args.observer_only)
        if args.check_scope:
            return 0
        request = json.loads(sys.stdin.read(65536))
        if args.observer_only != (request.get("purpose") == "observe"):
            raise ValueError("Direct R2 request does not match the reviewed command")
        result = _mint(policy, request, open_url=opener.open)
    except Exception:
        parser.exit(1, "Direct R2 grant failed; private diagnostics withheld\n")
    json.dump(result, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
