import io
import json
import urllib.request

import pytest

from gradlab import shared_allocation_status as reader


def test_loopback_status_always_uses_reviewed_proxy(monkeypatch):
    proxy = "http://x-agent-vault:agv_fixture@127.0.0.1:19090"
    monkeypatch.setattr(reader, "validate_session", lambda **_: proxy)
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _: True)
    calls = []

    class Opener:
        def open(self, request, timeout):
            assert request.host == "127.0.0.1:19090"
            assert request.selector == "http://127.0.0.1:3000/api/project/main/runs/get"
            assert request.get_header("Proxy-authorization").startswith("Basic ")
            calls.append(timeout)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: Opener())
    reader._open_status(urllib.request.Request(
        "http://127.0.0.1:3000/api/project/main/runs/get"
    ), timeout=15)
    assert calls == [15]


def test_catalog_requires_only_the_expected_status_grant(monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "fixture.pem")
    monkeypatch.setenv("GRADLAB_ALLOCATION_READ_BUNDLE", "allocation-read")
    monkeypatch.setattr(reader.ssl, "create_default_context", lambda **_: None)
    monkeypatch.setattr(reader, "validate_session", lambda **_: "http://127.0.0.1:8888")
    monkeypatch.setattr(reader, "_coordinator", lambda *_: type("Coordinator", (), {
        "server_url": "http://127.0.0.1:3000"
    }))
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _: False)
    service = {
        "type": "http", "status": "ready", "hosts": ["127.0.0.1:3000"],
        "allowedMethods": ["POST"], "allowedPathPrefixes": ["/api/project/main/runs/get"],
        "customHeaders": [], "credential": {"addedByProxy": True, "header": "Authorization"},
    }
    catalog = {"session": {"accessBundle": "allocation-read"}, "services": [service]}

    class Opener:
        def open(self, url, timeout):
            assert url == "https://app.infisical.com/api/v1/agent-vault/session/services"
            assert timeout == 8
            return io.BytesIO(json.dumps(catalog).encode())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: Opener())
    reader.check_status_scope("b3", "main")
    service["allowedPathPrefixes"] = ["/api"]
    with pytest.raises(ValueError, match="scope mismatch"):
        reader.check_status_scope("b3", "main")
