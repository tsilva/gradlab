"""Boundary checks for the dedicated direct R2 scheduling profile."""

import io
import json
import sys
import urllib.request

import pytest

from gradlab import direct_r2_issuer as issuer
from gradlab import training_access, training_vault
from gradlab.dstack_backend import DstackBackend


def launch():
    return [
        "experiment", "launch", "--recipe-file", "recipe.yaml", "--target", "b3",
        "--compute", "local", "--checkpoint-eval-backend", "none", "--seed", "42",
        "--max-duration", "1200", "--existing-runtime-only", "--submission-key", "test",
        "--run-description", "Synthetic training", "--stage-shared-allocation", "task", "{}",
        "--json", "--set", "train.timesteps=65536", "--worker-access", "direct-r2",
    ]


def test_operator_requires_pinned_receipt_and_direct_batch(monkeypatch, tmp_path):
    monkeypatch.setenv("GRADLAB_DIRECT_R2_SCHEDULING", "1")
    monkeypatch.delenv("GRADLAB_DIRECT_R2_RUNTIME_RECEIPT", raising=False)
    with pytest.raises(training_access.LaunchError, match="pinned"):
        training_access.main(launch())
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}")
    monkeypatch.setenv("GRADLAB_DIRECT_R2_RUNTIME_RECEIPT", str(receipt))
    for argv in (
        ["check"], ["experiment", "cancel"], launch()[:-2], launch() + ["--follow"],
        launch() + ["--worker-access", "agent-vault"], launch() + ["--worker-a=agent-vault"],
        launch() + ["--runtime-image-ref-file", "other.json"],
        launch() + ["--runtime-image-ref=other.json"],
        ["agent-vault" if v == "direct-r2" else v for v in launch()],
    ):
        with pytest.raises(training_access.LaunchError):
            training_access.main(argv)
    monkeypatch.setattr(training_vault, "validate_session", lambda: None)
    monkeypatch.setattr(sys, "argv", [])
    monkeypatch.setattr(training_access.os, "environ", dict(training_access.os.environ))
    invoked = []
    monkeypatch.setattr(training_access.runpy, "run_module", lambda *a, **kw: invoked.append(sys.argv))
    training_access.main(launch())
    assert invoked == [["gradlab", *launch(), "--runtime-image-ref-file", str(receipt)]]


def test_grant_handoff_forces_reviewed_loopback_proxy(monkeypatch):
    proxy = "http://x-agent-vault:agv_fixture@127.0.0.1:19090"
    monkeypatch.setattr(training_vault, "selected", lambda _: True)
    monkeypatch.setattr(training_vault, "validate_session", lambda _: proxy)
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _: True)
    calls = []

    class Opener:
        def open(self, request, timeout):
            assert request.host == "127.0.0.1:19090"
            assert request.selector == "http://127.0.0.1:3000/api/project/main/secrets/create_or_update"
            assert request.get_header("Proxy-authorization").startswith("Basic ")
            assert "Proxy-authorization" not in request.headers
            calls.append(timeout)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: Opener())
    backend = DstackBackend(project="main", server_url="http://127.0.0.1:3000", token="placeholder")
    backend._open_secret_request(urllib.request.Request(
        backend.server_url + "/api/project/main/secrets/create_or_update", data=b"{}"
    ))
    backend.server_url = "http://other.invalid"
    with pytest.raises(ValueError, match="coordinator"):
        backend._open_secret_request(urllib.request.Request(backend.server_url))
    assert calls == [30]


@pytest.mark.parametrize("observer", [True, False])
def test_issuer_discovery_checks_exact_account_and_role(monkeypatch, observer):
    monkeypatch.setenv("GRADLAB_R2_ISSUER_BUNDLE", "fixture")
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _: False)
    item = {
        "hosts": ["api.cloudflare.com"], "allowedMethods": ["POST"],
        "allowedPathPrefixes": ["/client/v4/accounts/example/r2/temp-access-credentials"],
        "localSigning": True, "observerOnly": observer,
    }

    class Opener:
        def open(self, url, timeout):
            assert url == "https://app.infisical.com/api/v1/agent-vault/session/services"
            return io.BytesIO(json.dumps({
                "session": {"accessBundle": "fixture"}, "services": [item],
            }).encode())

    issuer._check_scope(Opener(), {"account_id": "example"}, observer)
    for account, role in (("other", observer), ("example", not observer)):
        with pytest.raises(ValueError, match="scope mismatch"):
            issuer._check_scope(Opener(), {"account_id": account}, role)
    item["localSigning"] = False
    with pytest.raises(ValueError, match="scope mismatch"):
        issuer._check_scope(Opener(), {"account_id": "example"}, observer)


def test_queue_receipt_is_bounded_even_for_large_histories(monkeypatch, capsys):
    from types import SimpleNamespace
    from gradlab import experiment_cli as cli

    run, attempt, task = "gradlab-" + "1" * 32, "attempt-" + "2" * 16, "gradlab-" + "3" * 32
    large = "x" * 100000
    status = {
        "schema_version": 1, "run_id": run, "attempt_id": attempt, "shared_allocation": task,
        "dstack": {"task": task, "terminal": True, "status": "done", "termination_reason": large},
        "semantic": {"history": large}, "completed": True, "scientific_success": True,
        "attempt_finalized": True, "attempt_terminal": {
            "run_id": run, "attempt_id": attempt, "state": "succeeded",
            "drain": {"complete": True, "details": large},
        },
    }
    monkeypatch.setattr(cli, "repository_root", lambda: None)
    monkeypatch.setattr(cli, "_status", lambda *args: status)
    args = SimpleNamespace(run_id=run, json=True)
    monkeypatch.setenv("GRADLAB_DIRECT_R2_SCHEDULING", "1")
    assert cli.cmd_status(args) == 0
    line = capsys.readouterr().out
    assert len(line.encode()) < 4096
    receipt = json.loads(line)
    assert receipt["shared_allocation"] == receipt["dstack"]["task"] == task
    assert receipt["completed"] and receipt["dstack"]["terminal"]
    assert receipt["attempt_terminal"] == {
        "run_id": run, "attempt_id": attempt, "state": "succeeded", "drain": {"complete": True},
    }
    monkeypatch.delenv("GRADLAB_DIRECT_R2_SCHEDULING")
    assert cli.cmd_status(args) == 0
    assert json.loads(capsys.readouterr().out) == status


def test_shared_image_submission_excludes_credentials_and_repository_setup(monkeypatch, tmp_path):
    import subprocess
    from types import SimpleNamespace
    from gradlab import dstack_backend as dstack

    launcher = tmp_path / "dstack"
    python = str(tmp_path / "python")
    launcher.write_text(f"#!{python}\n")
    env = {
        "GRADLAB_DIRECT_R2_SCHEDULING": "1",
        "GRADLAB_DIRECT_R2_1111111111111111": "synthetic-supervisor-capability",
        "GRADLAB_DIRECT_R2_ISSUER_COMMAND": "not-for-dstack",
        "HOME": str(tmp_path),
        "HTTP_PROXY": "http://127.0.0.1:19090",
    }
    backend = DstackBackend(project="main", server_url="http://127.0.0.1:3000",
                            token="placeholder", executable=str(launcher), environment=env)
    config = {"name": "gradlab-" + "a" * 32,
              "commands": ["python -m gradlab.shared_training_runner"],
              "creation_policy": "reuse", "fleets": ["b3"]}
    monkeypatch.setattr(training_vault, "validate_session", lambda values: values["HTTP_PROXY"])
    calls = []

    def invoke(command, **kwargs):
        assert command == [python, "-I", "-B", "-c", dstack._SHARED_IMAGE_APPLY]
        assert kwargs["env"]["HTTP_PROXY"] == env["HTTP_PROXY"]
        assert not any(k.startswith("GRADLAB_") for k in kwargs["env"])
        assert json.loads(kwargs["input"]) == config
        calls.append(True)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", invoke)
    assert backend._apply_task(config).name == config["name"]
    assert calls == [True]
    launcher.write_text("#!/other/interpreter\n")
    with pytest.raises(ValueError, match="interpreter"):
        backend._apply_task(config)
    assert calls == [True]


def test_coordinator_credential_cleanup_verifies_absence(monkeypatch):
    backend = DstackBackend(project="main", server_url="http://127.0.0.1:3000",
                            token="placeholder", environment={})
    ref = "GRADLAB_DIRECT_R2_" + "1" * 16
    remaining = [{"name": ref}, {"name": "other"}]
    calls = []

    def coordinator(request):
        calls.append(request.full_url.rsplit("/", 1)[-1])
        if calls[-1] == "delete":
            assert json.loads(request.data) == {"secrets_names": [ref]}
            remaining.pop(0)
            return io.BytesIO(b"null")
        return io.BytesIO(json.dumps(remaining).encode())

    monkeypatch.setattr(backend, "_open_secret_request", coordinator)
    backend.remove_direct_r2_secret(ref)
    assert calls == ["list", "delete", "list"] and remaining == [{"name": "other"}]
    backend.remove_direct_r2_secret(ref)
    assert calls[-2:] == ["list", "list"]
    with pytest.raises(ValueError):
        backend.remove_direct_r2_secret("other")
