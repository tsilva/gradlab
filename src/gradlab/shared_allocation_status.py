"""Read one admitted shared dstack task over its scoped Agent Vault route."""

import argparse
import base64
import ssl
import json
import os
import re
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from gradlab.direct_r2_issuer import _NoRedirect
from gradlab.dstack_backend import DSTACK_VERSION, DstackTask, validate_allocation_id
from gradlab.operator_credentials import load_operator_environment
from gradlab.training_vault import MARKERS, validate_session


def _open_status(request, *, timeout):
    """Use the verified proxy even when the OS exempts loopback from proxying."""
    proxy = urlsplit(validate_session(dstack_only=True))
    auth = base64.b64encode(f"{proxy.username}:{proxy.password}".encode()).decode()
    request.add_unredirected_header("Proxy-Authorization", "Basic " + auth)
    request.set_proxy(f"{proxy.hostname}:{proxy.port}", "http")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    return opener.open(request, timeout=timeout)


def check_status_scope(coordinator_id, project):
    """Inspect this session's read grant without looking up an allocation."""
    proxy = validate_session(dstack_only=True)
    coordinator = _coordinator(coordinator_id, project)
    host = urlsplit(coordinator.server_url).netloc
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"https": proxy}),
        urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])),
        _NoRedirect(),
    )
    if urllib.request.proxy_bypass("app.infisical.com"):
        raise ValueError("Discovery requires the configured proxy")
    with opener.open("https://app.infisical.com/api/v1/agent-vault/session/services", timeout=8) as response:
        data = response.read(131073)
    if len(data) > 131072:
        raise ValueError("Oversized discovery response")
    catalog = json.loads(data)
    service, = catalog["services"]
    if (catalog["session"]["accessBundle"] != os.environ["GRADLAB_ALLOCATION_READ_BUNDLE"]
            or service["type"] != "http" or service["status"] != "ready"
            or service["hosts"] != [host] or service["allowedMethods"] != ["POST"]
            or service["allowedPathPrefixes"] != [f"/api/project/{project}/runs/get"]
            or service["customHeaders"] != [] or service["credential"]["addedByProxy"] is not True
            or service["credential"]["header"].lower() != "authorization"):
        raise ValueError("Allocation discovery scope mismatch")


def read_allocation(allocation, coordinator_id, project, *, open_url):
    validate_allocation_id(allocation)
    validate_session(dstack_only=True)
    coordinator = _coordinator(coordinator_id, project)
    return _request_allocation(allocation, coordinator, project, coordinator_id, open_url)


def _coordinator(coordinator_id, project):
    config = load_operator_environment(environment={},
                                       config_path=Path(os.environ["GRADLAB_OPERATOR_CONFIG"]),
                                       requested_names=()).dstack
    if config is None or coordinator_id != os.environ.get("GRADLAB_VAULT_COORDINATOR_ID"):
        raise ValueError("Allocation coordinator is outside the reviewed status route")
    coordinator = config.coordinator(coordinator_id)
    endpoint = urlsplit(coordinator.server_url)
    if (project != coordinator.project or not re.fullmatch(r"[a-zA-Z0-9_-]+", project)
            or endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1"
            or endpoint.port is None or endpoint.username is not None
            or endpoint.path not in {"", "/"} or endpoint.query or endpoint.fragment):
        raise ValueError("Allocation project is outside the reviewed status route")
    return coordinator


def _request_allocation(allocation, coordinator, project, coordinator_id, open_url):
    request = urllib.request.Request(
        f"{coordinator.server_url.rstrip('/')}/api/project/{project}/runs/get",
        data=json.dumps({"run_name": allocation}).encode(), method="POST",
        headers={"Authorization": f"Bearer {MARKERS['DSTACK_TOKEN']}",
                 "Content-Type": "application/json", "X-API-VERSION": DSTACK_VERSION},
    )
    with open_url(request, timeout=15) as response:
        limit = 4 * 1024 * 1024
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("dstack allocation response exceeds its size bound")
    raw = json.loads(data)
    if (raw["project_name"] != project or raw["run_spec"]["run_name"] != allocation
            or not re.fullmatch(r"[a-zA-Z_-]{1,32}", raw["status"])):
        raise ValueError("dstack returned a different allocation or an invalid status")
    task = DstackTask(project, allocation, raw["status"])
    return {"task": task.name, "coordinator_id": coordinator_id, "project": task.project,
            "status": task.status, "terminal": task.terminal}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--allocation")
    operation.add_argument("--check-scope", action="store_true")
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--project", required=True)
    args = parser.parse_args(argv)
    try:
        if args.check_scope:
            check_status_scope(args.coordinator, args.project)
            return 0
        result = read_allocation(args.allocation, args.coordinator, args.project, open_url=_open_status)
    except Exception:
        parser.exit(1, "Shared allocation status unavailable; private diagnostics withheld\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
