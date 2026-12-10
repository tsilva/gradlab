from __future__ import annotations

import io
import json
from contextlib import closing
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
        assert "HTTPS_PROXY" not in env
        request = json.loads(input)
        assert command == ["/reviewed/issuer"] + (
            ["--observer-only"] if request.get("purpose") == "observe" else []
        )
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
    grant = direct_r2_access.issue_observer(manifest.run_id, manifest.attempt_id, 3600)
    assert set(grant["credentials"]) == {"observer"}
    assert grant["bucket_uri"] == "s3://test-control/data"
    assert requests[3] == {
        "bucket": "test-control", "parentAccessKeyId": "0" * 32, "ttlSeconds": 3600,
        "permission": "object-read-only", "objects": [
            f"data/runs/{manifest.run_id}/writer-lease.json",
            f"data/runs/{manifest.run_id}/attempts/{manifest.attempt_id}/terminal.json",
        ],
    }
    with pytest.raises(ValueError, match="Invalid direct R2 observer request"):
        direct_r2_issuer._mint(policy, raw_requests[1] | {"objects": ["runs/another-run"]},
                               open_url=fake_request)
    assert len(requests) == 4


@pytest.mark.parametrize("duration", [None, 0, 24 * 3600, 24 * 3600 - 300])
def test_direct_r2_reserves_time_to_deliver(duration) -> None:
    with pytest.raises(ValueError, match="delivery margin"):
        direct_r2_access.check_duration(duration)


def test_observer_s3_client_signs_exact_get_without_using_ambient_proxy(monkeypatch):
    from botocore.awsrequest import AWSResponse

    from gradlab import batch_observation

    class RawResponse(io.BytesIO):
        def stream(self, amt=None, decode_content=False):
            yield self.read()

    hostname = "c" * 32 + ".r2.cloudflarestorage.com"
    grant = {"credentials": {"observer": {
        "access_key_id": "synthetic-key", "secret_access_key": "synthetic-secret",
        "session_token": "synthetic-session", "endpoint_url": f"https://{hostname}",
    }}}
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ambient-unapproved-key")
    key = "data/runs/gradlab-" + "a" * 32 + "/writer-lease.json"
    calls = []

    def fake_send(request, **_):
        calls.append(request.method)
        assert request.url == f"https://{hostname}/test-control/{key}"
        assert request.headers["X-Amz-Security-Token"] == b"synthetic-session"
        assert b"Credential=synthetic-key/" in request.headers["Authorization"]
        return AWSResponse(request.url, 200, {"content-type": "application/json"},
                           RawResponse(b'{"schema_version": 1}'))

    with closing(batch_observation._client(grant)) as client:
        assert client.meta.config.proxies == {}
        client.meta.events.register("before-send.s3.GetObject", fake_send)
        reader = batch_observation._Reader(client, "test-control", (key, "unused"), 0)
        assert reader.get(key) == {"schema_version": 1}
    assert calls == ["GET"]
