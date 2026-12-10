from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest

from gradlab import direct_r2_access, direct_r2_issuer
from gradlab.goal_catalog import goal_catalog_event_prefix
from gradlab.r2_store import BucketConfig, RunStorageConfig


def test_direct_r2_issues_separate_24h_grants_for_only_the_run(monkeypatch) -> None:
    manifest = SimpleNamespace(
        run_id="gradlab-" + "a" * 32,
        attempt_id="attempt-" + "b" * 16,
        goal_slug="demo/level",
    )
    account = "c" * 32
    scopes = direct_r2_access.ROLES
    endpoint = f"https://{account}.r2.cloudflarestorage.com"
    storage = RunStorageConfig(*[
        BucketConfig(uri=f"s3://test-{role}/data", endpoint_url=endpoint,
                     access_key_id="synthetic", secret_access_key="synthetic")
        for role in scopes
    ])
    policy = {"account_id": account, "buckets": {
        role: {"name": f"test-{role}", "parent_access_key_id": str(index) * 32, "key_prefix": "data/"}
        for index, role in enumerate(scopes)
    }}
    requests = []
    raw_requests = []

    def fake_request(request, *, timeout):
        assert timeout == 15
        assert request.full_url.endswith(f"/accounts/{account}/r2/temp-access-credentials")
        body = json.loads(request.data)
        requests.append(body)
        return io.BytesIO(json.dumps({"success": True, "result": {
            "accessKeyId": str(len(requests)) * 32,
            "secretAccessKey": "synthetic-storage-key", "sessionToken": "synthetic-storage-session",
        }}).encode())

    def fake_subprocess(command, *, input, env, **kwargs):
        assert command == ["/reviewed/issuer"]
        assert "HTTPS_PROXY" not in env
        request = json.loads(input)
        raw_requests.append(request)
        return SimpleNamespace(returncode=0, stdout=json.dumps(direct_r2_issuer._mint(
            policy, request, open_url=fake_request,
        )))

    monkeypatch.setenv(direct_r2_access.ISSUER_COMMAND, '["/reviewed/issuer"]')
    monkeypatch.setattr(direct_r2_access.subprocess, "run", fake_subprocess)
    payload = direct_r2_access.issue(manifest, storage, 23 * 3600)
    environment = {}
    direct_r2_access.activate(payload, run_id=manifest.run_id,
                              attempt_id=manifest.attempt_id, environment=environment)
    assert environment["GRADLAB_MODELS_R2_SESSION_TOKEN"] == "synthetic-storage-session"
    assert environment["GRADLAB_CONTROL_R2_ENDPOINT_URL"] == endpoint
    assert "HTTP_PROXY" not in environment
    assert len(requests) == 3
    assert all(request["ttlSeconds"] == 86400 for request in requests)
    assert requests[0]["prefixes"] == [
        f"data/runs/{manifest.run_id}/",
        f"data/{goal_catalog_event_prefix(manifest.goal_slug)}{manifest.run_id}/{manifest.attempt_id}/",
        f"data/expiring-metric-journals/{manifest.run_id}/",
    ]
    assert requests[1]["prefixes"] == requests[2]["prefixes"] == [f"data/runs/{manifest.run_id}/"]
    with pytest.raises(ValueError, match="mismatched"):
        direct_r2_access.activate(payload, run_id=manifest.run_id,
                                  attempt_id="attempt-" + "0" * 16, environment={})
    raw_requests[0]["scopes"]["models"]["prefixes"].append("data/runs/")
    with pytest.raises(ValueError, match="does not match the reviewed bucket scope"):
        direct_r2_issuer._mint(policy, raw_requests[0], open_url=fake_request)
    assert len(requests) == 3


@pytest.mark.parametrize("duration", [None, 0, 24 * 3600, 24 * 3600 - 300])
def test_direct_r2_reserves_time_to_deliver(duration) -> None:
    with pytest.raises(ValueError, match="delivery margin"):
        direct_r2_access.check_duration(duration)
