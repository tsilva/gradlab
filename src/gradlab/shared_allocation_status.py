"""Read one admitted shared dstack task over its scoped Agent Vault route."""

import argparse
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


def read_allocation(allocation, coordinator_id, project, *, open_url):
    validate_allocation_id(allocation)
    validate_session(dstack_only=True)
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
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--project", required=True)
    args = parser.parse_args(argv)
    try:
        result = read_allocation(args.allocation, args.coordinator, args.project,
                                 open_url=urllib.request.build_opener(_NoRedirect()).open)
    except Exception:
        parser.exit(1, "Shared allocation status unavailable; private diagnostics withheld\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
