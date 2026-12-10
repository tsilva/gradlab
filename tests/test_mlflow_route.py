from __future__ import annotations

import os
import socket
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gradlab.mlflow_route import (
    MlflowRouteError,
    MlflowRouteManager,
    mlflow_service_address,
)
from gradlab.operator_credentials import (
    OperatorConfigurationError,
    SshTunnelProfile,
    load_operator_environment,
)

from tests.test_coordinator_connection import FakeProcess


URI = "https://10.0.0.5:5443"
TUNNEL = SshTunnelProfile(
    destinations=("gpu-host", "gpu-host-fallback"),
    remote_host="10.0.0.5",
    remote_port=5443,
)


def _manager(*, reachable, processes, commands, ports=(41001, 41002), cancels=None):
    port_iter = iter(ports)

    def factory(command, **kwargs):
        commands.append(command)
        return processes.pop(0)

    return MlflowRouteManager(
        executable_lookup=lambda name: f"/usr/bin/{name}",
        tcp_probe=lambda host, port, timeout: (host, port) in reachable,
        process_factory=factory,
        command_runner=lambda command, **kwargs: (cancels if cancels is not None else []).append(command),
        port_allocator=lambda: next(port_iter),
        monotonic=iter(range(1000)).__next__,
        sleep=lambda seconds: None,
        startup_timeout=3,
    )


def test_service_address_uses_scheme_default_port() -> None:
    assert mlflow_service_address("https://mlflow.internal") == ("mlflow.internal", 443)
    assert mlflow_service_address(URI) == ("10.0.0.5", 5443)
    with pytest.raises(OperatorConfigurationError):
        mlflow_service_address("file:///tmp/mlruns")


def test_network_probe_uses_managed_route_without_operator_proxy(monkeypatch) -> None:
    import requests

    from gradlab import mlflow_route
    from gradlab.mlflow_access import probe_mlflow_network_route

    configure = MagicMock()
    monkeypatch.setattr(mlflow_route, "configure_mlflow_route", configure)
    monkeypatch.setenv("MLFLOW_AUTH_MODE", "network")
    monkeypatch.delenv("GRADLAB_MLFLOW_TLS_CA_B64", raising=False)
    mocked_session = MagicMock()
    monkeypatch.setattr(requests, "Session", lambda: mocked_session)
    session = mocked_session.__enter__.return_value
    response = session.get.return_value.__enter__.return_value
    response.status_code = 404
    response.raw.read.return_value = b'{"error_code": "RESOURCE_DOES_NOT_EXIST"}'

    probe_mlflow_network_route(URI, TUNNEL)

    assert session.trust_env is False
    configure.assert_called_once_with(URI, TUNNEL)
    assert session.get.call_args.args[0] == URI + "/api/2.0/mlflow/experiments/get-by-name"
    assert session.get.call_args.kwargs["verify"] is True
    assert session.get.call_args.kwargs["allow_redirects"] is False


def test_directly_reachable_service_opens_no_tunnel() -> None:
    commands: list[list[str]] = []
    manager = _manager(reachable={("10.0.0.5", 5443)}, processes=[], commands=commands)
    manager.configure(URI, TUNNEL)

    assert manager.target(("10.0.0.5", 5443)) is None
    assert manager.target(("10.0.0.5", 5443)) is None
    assert commands == []
    assert manager.report().mode == "direct"


def test_other_addresses_are_never_redirected() -> None:
    commands: list[list[str]] = []
    manager = _manager(reachable=set(), processes=[], commands=commands)
    manager.configure(URI, TUNNEL)

    assert manager.target(("r2.example.com", 443)) is None
    assert manager.target(("10.0.0.5", 443)) is None
    assert commands == []
    assert manager.report().mode == "unused"


def test_unreachable_service_is_forwarded_lazily_and_closed() -> None:
    commands: list[list[str]] = []
    cancels: list[list[str]] = []
    process = FakeProcess()
    manager = _manager(
        reachable={("127.0.0.1", 41001)}, processes=[process], commands=commands, cancels=cancels,
    )
    manager.configure(URI, TUNNEL)
    assert commands == []

    assert manager.target(("10.0.0.5", 5443)) == ("127.0.0.1", 41001)
    assert manager.target(("10.0.0.5", 5443)) == ("127.0.0.1", 41001)
    assert len(commands) == 1
    command = commands[0]
    assert command[0] == "/usr/bin/ssh"
    assert "BatchMode=yes" in command and "ExitOnForwardFailure=yes" in command
    assert command[command.index("-L") + 1] == "127.0.0.1:41001:10.0.0.5:5443"
    assert command[-2:] == ["--", "gpu-host"]
    report = manager.report()
    assert (report.mode, report.destination) == ("managed-ssh-tunnel", "gpu-host")

    assert cancels == []
    manager.close()
    assert process.terminated
    assert cancels == [[
        "/usr/bin/ssh", "-O", "cancel", "-L", "127.0.0.1:41001:10.0.0.5:5443", "--", "gpu-host",
    ]]


def test_forward_falls_back_to_next_destination_and_reports_failures() -> None:
    commands: list[list[str]] = []
    failed = FakeProcess(returncode=255, stderr="Connection closed")
    working = FakeProcess()
    manager = _manager(
        reachable={("127.0.0.1", 41002)}, processes=[failed, working], commands=commands,
    )
    manager.configure(URI, TUNNEL)
    assert manager.target(("10.0.0.5", 5443)) == ("127.0.0.1", 41002)
    assert [command[-1] for command in commands] == ["gpu-host", "gpu-host-fallback"]

    commands.clear()
    broken = _manager(
        reachable=set(),
        processes=[FakeProcess(returncode=255, stderr="denied"), FakeProcess(returncode=255)],
        commands=commands,
    )
    broken.configure(URI, TUNNEL)
    with pytest.raises(MlflowRouteError, match="gpu-host: denied; gpu-host-fallback"):
        broken.target(("10.0.0.5", 5443))


def test_exited_forward_is_reopened() -> None:
    commands: list[list[str]] = []
    cancels: list[list[str]] = []
    first, second = FakeProcess(), FakeProcess()
    manager = _manager(
        reachable={("127.0.0.1", 41001), ("127.0.0.1", 41002)},
        processes=[first, second],
        commands=commands,
        cancels=cancels,
    )
    manager.configure(URI, TUNNEL)
    assert manager.target(("10.0.0.5", 5443)) == ("127.0.0.1", 41001)
    first.returncode = 255
    assert manager.target(("10.0.0.5", 5443)) == ("127.0.0.1", 41002)
    assert len(commands) == 2
    assert [command[4] for command in cancels] == ["127.0.0.1:41001:10.0.0.5:5443"]


def test_connection_hook_redirects_only_the_service_socket(monkeypatch) -> None:
    import gradlab.mlflow_route as route
    from urllib3.util import connection

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    local_port = server.getsockname()[1]
    accepted: list[bool] = []
    thread = threading.Thread(target=lambda: accepted.append(bool(server.accept())), daemon=True)
    thread.start()

    class Redirect:
        def target(self, address):
            return ("127.0.0.1", local_port) if tuple(address) == ("10.0.0.5", 5443) else None

    original = connection.create_connection
    monkeypatch.setattr(route, "_ROUTE_MANAGER", Redirect())
    monkeypatch.setattr(route, "_HOOK_INSTALLED", False)
    try:
        route._install_connection_hook()
        sock = connection.create_connection(("10.0.0.5", 5443), timeout=2)
        sock.close()
        thread.join(timeout=2)
        assert accepted == [True]
    finally:
        connection.create_connection = original
        server.close()


def _write_config(path: Path, mlflow_section: str) -> Path:
    path.write_text(
        "schema_version = 3\n"
        "[environment]\n"
        f'MLFLOW_TRACKING_URI = "{URI}"\n'
        + mlflow_section
    )
    os.chmod(path, 0o600)
    return path


def test_operator_config_parses_mlflow_tunnel(tmp_path: Path) -> None:
    config = _write_config(
        tmp_path / "operator.toml",
        '[mlflow]\nssh_tunnel = { destinations = ["gpu-host"], '
        'remote_host = "10.0.0.5", remote_port = 5443 }\n',
    )
    report = load_operator_environment(environment={}, config_path=config)
    assert report.mlflow_tunnel == SshTunnelProfile(("gpu-host",), "10.0.0.5", 5443)


def test_operator_config_rejects_unknown_mlflow_keys(tmp_path: Path) -> None:
    config = _write_config(tmp_path / "operator.toml", '[mlflow]\nproxy = "socks5://x"\n')
    with pytest.raises(OperatorConfigurationError, match=r"\[mlflow\] has unknown keys: proxy"):
        load_operator_environment(environment={}, config_path=config)


def test_forward_handed_to_multiplexing_master_is_reused_and_cancelled() -> None:
    commands: list[list[str]] = []
    cancels: list[list[str]] = []
    manager = _manager(
        reachable={("127.0.0.1", 41001)},
        processes=[FakeProcess(returncode=0)],
        commands=commands,
        cancels=cancels,
    )
    manager.configure(URI, TUNNEL)

    assert manager.target(("10.0.0.5", 5443)) == ("127.0.0.1", 41001)
    assert manager.target(("10.0.0.5", 5443)) == ("127.0.0.1", 41001)
    assert len(commands) == 1
    assert manager.report().mode == "managed-ssh-tunnel"

    manager.close()
    assert [command[4] for command in cancels] == ["127.0.0.1:41001:10.0.0.5:5443"]
    assert manager.report().mode == "unused"


def test_connection_hook_reopens_a_vanished_forward_once(monkeypatch) -> None:
    import gradlab.mlflow_route as route
    from urllib3.util import connection

    calls: list[tuple[str, int]] = []

    class Manager:
        targets = iter((("127.0.0.1", 41001), ("127.0.0.1", 41002)))
        invalidated = 0

        def target(self, address):
            return next(self.targets)

        def invalidate(self):
            Manager.invalidated += 1

    def fake_original(address, *args, **kwargs):
        calls.append(address)
        if address == ("127.0.0.1", 41001):
            raise ConnectionRefusedError
        return "socket"

    original = connection.create_connection
    monkeypatch.setattr(connection, "create_connection", fake_original)
    monkeypatch.setattr(route, "_ROUTE_MANAGER", Manager())
    monkeypatch.setattr(route, "_HOOK_INSTALLED", False)
    try:
        route._install_connection_hook()
        assert connection.create_connection(("10.0.0.5", 5443)) == "socket"
    finally:
        connection.create_connection = original
    assert calls == [("127.0.0.1", 41001), ("127.0.0.1", 41002)]
    assert Manager.invalidated == 1


def test_client_handing_forward_to_master_after_startup_keeps_route() -> None:
    process = FakeProcess()
    manager = _manager(
        reachable={("127.0.0.1", 41001)}, processes=[process], commands=[], cancels=[],
    )
    manager.configure(URI, TUNNEL)
    assert manager.target(("10.0.0.5", 5443)) == ("127.0.0.1", 41001)
    process.returncode = 0
    assert manager.target(("10.0.0.5", 5443)) == ("127.0.0.1", 41001)
    assert manager.report().mode == "managed-ssh-tunnel"
