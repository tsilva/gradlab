import io
import json
from types import SimpleNamespace

import pytest

from gradlab import shared_allocation_status as reader


def test_allocation_reader_requests_only_the_admitted_task(monkeypatch, tmp_path):
    monkeypatch.setenv("GRADLAB_VAULT_COORDINATOR_ID", "b3")
    monkeypatch.setenv("GRADLAB_OPERATOR_CONFIG", str(tmp_path / "operator.toml"))
    monkeypatch.setattr(reader, "validate_session", lambda *, dstack_only: None if dstack_only else pytest.fail())
    coordinator = SimpleNamespace(server_url="http://127.0.0.1:3000", project="example")
    graph = SimpleNamespace(coordinator=lambda cid: coordinator if cid == "b3" else pytest.fail())

    def metadata(*, environment, config_path, requested_names):
        assert not environment and requested_names == ()
        assert config_path == tmp_path / "operator.toml"
        return SimpleNamespace(dstack=graph)

    monkeypatch.setattr(reader, "load_operator_environment", metadata)
    allocation = "gradlab-" + "a" * 32
    body = {"project_name": "example", "run_spec": {"run_name": allocation}, "status": "done"}
    requests = []

    def open_url(request, *, timeout):
        requests.append(request)
        assert timeout == 15
        assert request.full_url == "http://127.0.0.1:3000/api/project/example/runs/get"
        assert request.get_method() == "POST"
        assert json.loads(request.data) == {"run_name": allocation}
        assert request.get_header("Authorization") == "Bearer gradlab_dstack_vault_placeholder"
        return io.BytesIO(json.dumps(body).encode())

    assert reader.read_allocation(allocation, "b3", "example", open_url=open_url) == {
        "task": allocation, "coordinator_id": "b3", "project": "example", "status": "done", "terminal": True,
    }
    with pytest.raises(ValueError, match="outside"):
        reader.read_allocation(allocation, "b3", "wrong-project", open_url=open_url)
    assert len(requests) == 1
    body["run_spec"]["run_name"] = "gradlab-" + "b" * 32
    with pytest.raises(ValueError, match="different allocation"):
        reader.read_allocation(allocation, "b3", "example", open_url=open_url)
