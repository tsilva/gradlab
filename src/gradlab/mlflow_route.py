"""Reach an operator-configured private MLflow service through a managed SSH forward.

The tracking URI never changes. Only TCP connections from this process to the
URI's exact host and port are redirected to a process-owned loopback forward, so
TLS still verifies the original service name and Run manifests keep their
logical destination. The forward opens lazily on the first connection that
cannot reach the service directly and closes when the process exits.
"""

from __future__ import annotations

import atexit
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

from gradlab.coordinator_connection import (
    CoordinatorConnectionManager,
    TUNNEL_POLL_SECONDS,
    TUNNEL_STARTUP_TIMEOUT_SECONDS,
    wait_for_forward,
)
from gradlab.operator_credentials import OperatorConfigurationError, SshTunnelProfile


DIRECT_PROBE_TIMEOUT_SECONDS = 1.5
LOOPBACK = "127.0.0.1"


class MlflowRouteError(OSError):
    pass


@dataclass(frozen=True)
class MlflowRouteReport:
    mode: Literal["unused", "direct", "managed-ssh-tunnel"]
    service: str
    destination: str | None = None


def _tcp_reachable(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((LOOPBACK, 0))
        return int(probe.getsockname()[1])


def mlflow_service_address(uri: str) -> tuple[str, int]:
    try:
        parsed = urlsplit(str(uri).strip())
        host = str(parsed.hostname or "")
        port = parsed.port or {"https": 443, "http": 80}.get(parsed.scheme)
    except ValueError as exc:
        raise OperatorConfigurationError("MLFLOW_TRACKING_URI is not a valid URL") from exc
    if parsed.scheme not in {"http", "https"} or not host or port is None:
        raise OperatorConfigurationError(
            "an MLflow ssh_tunnel requires an HTTP(S) MLFLOW_TRACKING_URI with a host"
        )
    return host, int(port)


class MlflowRouteManager:
    def __init__(
        self,
        *,
        ssh_executable: str = "ssh",
        executable_lookup: Callable[[str], str | None] = shutil.which,
        tcp_probe: Callable[[str, int, float], bool] = _tcp_reachable,
        process_factory: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
        command_runner: Callable[..., Any] = subprocess.run,
        port_allocator: Callable[[], int] = _free_loopback_port,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        startup_timeout: float = TUNNEL_STARTUP_TIMEOUT_SECONDS,
        poll_seconds: float = TUNNEL_POLL_SECONDS,
        direct_timeout: float = DIRECT_PROBE_TIMEOUT_SECONDS,
    ):
        self._ssh_executable = ssh_executable
        self._executable_lookup = executable_lookup
        self._tcp_probe = tcp_probe
        self._process_factory = process_factory
        self._command_runner = command_runner
        self._port_allocator = port_allocator
        self._monotonic = monotonic
        self._sleep = sleep
        self._startup_timeout = float(startup_timeout)
        self._poll_seconds = float(poll_seconds)
        self._direct_timeout = float(direct_timeout)
        self._lock = threading.RLock()
        self._service: tuple[str, int] | None = None
        self._tunnel: SshTunnelProfile | None = None
        self._direct: bool | None = None
        self._process: subprocess.Popen[str] | None = None
        self._local_port: int | None = None
        self._destination: str | None = None
        self._forward: tuple[str, str, str] | None = None

    def configure(self, uri: str, tunnel: SshTunnelProfile) -> None:
        service = mlflow_service_address(uri)
        with self._lock:
            if self._service == service and self._tunnel == tunnel:
                return
            self._close_locked()
            self._service = service
            self._tunnel = tunnel
            self._direct = None

    def report(self) -> MlflowRouteReport:
        with self._lock:
            service = "" if self._service is None else f"{self._service[0]}:{self._service[1]}"
            if self._direct:
                return MlflowRouteReport(mode="direct", service=service)
            if self._forward_active():
                return MlflowRouteReport(
                    mode="managed-ssh-tunnel", service=service, destination=self._destination,
                )
            return MlflowRouteReport(mode="unused", service=service)

    def target(self, address: tuple[Any, Any]) -> tuple[str, int] | None:
        """Return the loopback forward for the configured service, else None."""
        with self._lock:
            if self._service is None or self._tunnel is None:
                return None
            try:
                requested = (str(address[0]), int(address[1]))
            except (TypeError, ValueError, IndexError):
                return None
            if requested != self._service:
                return None
            if self._direct is None:
                self._direct = self._tcp_probe(*self._service, self._direct_timeout)
            if self._direct:
                return None
            if not self._forward_active():
                self._open_locked()
            assert self._local_port is not None
            return LOOPBACK, self._local_port

    def invalidate(self) -> None:
        """Drop a forward that stopped accepting connections so the next use reopens it."""
        with self._lock:
            self._close_locked()

    def _forward_active(self) -> bool:
        if self._forward is None:
            return False
        # A live client holds the forward itself; without one, a multiplexing
        # master holds it until it is cancelled.
        return self._process is None or self._process.poll() in (None, 0)

    def _open_locked(self) -> None:
        assert self._service is not None and self._tunnel is not None
        self._close_locked()
        executable = self._executable_lookup(self._ssh_executable)
        if executable is None:
            raise MlflowRouteError(f"{self._ssh_executable} is required for the MLflow ssh_tunnel")
        failures: list[str] = []
        for destination in self._tunnel.destinations:
            port = self._port_allocator()
            command = CoordinatorConnectionManager._tunnel_command(
                ssh_executable=executable,
                destination=destination,
                local_host=LOOPBACK,
                local_port=port,
                tunnel=self._tunnel,
            )
            candidate = self._process_factory(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            if self._wait_until_reachable(candidate, port) and candidate.poll() in (None, 0):
                self._process = candidate if candidate.poll() is None else None
                self._local_port = port
                self._destination = destination
                self._forward = (
                    executable,
                    destination,
                    CoordinatorConnectionManager._forward_spec(
                        local_host=LOOPBACK, local_port=port, tunnel=self._tunnel,
                    ),
                )
                return
            detail = CoordinatorConnectionManager._process_detail(candidate)
            CoordinatorConnectionManager._stop_process(candidate)
            failures.append(f"{destination}: {detail or 'connection failed'}")
        raise MlflowRouteError(
            "MLflow service is not directly reachable and its ssh_tunnel failed: "
            + "; ".join(failures)
        )

    def _wait_until_reachable(self, process: subprocess.Popen[str], port: int) -> bool:
        return wait_for_forward(
            process,
            probe=lambda: self._tcp_probe(LOOPBACK, port, min(self._poll_seconds, 0.2)),
            monotonic=self._monotonic,
            sleep=self._sleep,
            timeout=self._startup_timeout,
            poll_seconds=self._poll_seconds,
        )

    def _close_locked(self) -> None:
        if self._process is not None:
            CoordinatorConnectionManager._stop_process(self._process)
        if self._forward is not None:
            executable, destination, spec = self._forward
            CoordinatorConnectionManager.release_forward(
                self._command_runner, ssh_executable=executable, destination=destination, spec=spec,
            )
        self._forward = None
        self._process = None
        self._local_port = None
        self._destination = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()


_ROUTE_MANAGER = MlflowRouteManager()
_HOOK_LOCK = threading.Lock()
_HOOK_INSTALLED = False


def _install_connection_hook() -> None:
    global _HOOK_INSTALLED
    with _HOOK_LOCK:
        if _HOOK_INSTALLED:
            return
        from urllib3.util import connection

        original = connection.create_connection

        def create_connection(address, *args, **kwargs):  # type: ignore[no-untyped-def]
            target = _ROUTE_MANAGER.target(address)
            if target is None:
                return original(address, *args, **kwargs)
            try:
                return original(target, *args, **kwargs)
            except OSError:
                _ROUTE_MANAGER.invalidate()
                retry = _ROUTE_MANAGER.target(address)
                return original(address if retry is None else retry, *args, **kwargs)

        connection.create_connection = create_connection
        _HOOK_INSTALLED = True


def configure_mlflow_route(uri: str, tunnel: SshTunnelProfile) -> None:
    """Route this process's connections to the MLflow service through ``tunnel`` when needed."""
    _ROUTE_MANAGER.configure(uri, tunnel)
    _install_connection_hook()


def mlflow_route_report() -> MlflowRouteReport:
    return _ROUTE_MANAGER.report()


def close_mlflow_route() -> None:
    _ROUTE_MANAGER.close()


atexit.register(close_mlflow_route)
