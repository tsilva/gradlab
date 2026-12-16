from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import yaml

from gradlab.run_contracts import RUN_ID_PATTERN


DSTACK_VERSION = "0.20.28"
DEFAULT_PAID_MAX_DURATION_SECONDS = 48 * 3600
TERMINAL_DSTACK_STATUSES = {
    "done",
    "failed",
    "stopped",
    "terminated",
    "aborted",
}
SECRET_ENV_NAME_PATTERN = re.compile(r"[A-Z][A-Z0-9_]*")
DSTACK_TASK_NAME_PATTERN = re.compile(r"[a-z][a-z0-9-]{1,40}")
SENSITIVE_ENV_NAME_PATTERN = re.compile(r"(?:API_KEY|ACCESS_KEY|CREDENTIAL|PASSWORD|SECRET|TOKEN)")
RESOURCE_SIZE_PATTERN = re.compile(r"[1-9][0-9]*(?:MB|GB|TB)")
TRAIN_SOURCE_DIRECTORY = "/opt/gradlab-source"


ALLOCATION_ENV = "GRADLAB_SHARED_TRAINING"
MEMBER_SECRET_PREFIX = "GRADLAB_SHARED_TRAINING_CAPABILITY_"
_ALLOCATION_ID = re.compile(r"gradlab-[0-9a-f]{32}\Z")


def allocation_id(batch_id: str) -> str:
    digest = hashlib.sha256(f"shared-training-v1:{batch_id}".encode()).hexdigest()
    return f"gradlab-{digest[:32]}"


def validate_allocation_id(value: str) -> str:
    if not _ALLOCATION_ID.fullmatch(value):
        raise ValueError("Invalid shared training allocation identity")
    return value


@dataclass(frozen=True)
class SharedTraining:
    """Finite capacity requested for one fixed group of Attempts."""

    max_concurrent_runs: int
    member_ram_mib: int
    member_vram_mib: int
    member_disk_mib: int

    def __post_init__(self) -> None:
        if type(self.max_concurrent_runs) is not int or not 1 <= self.max_concurrent_runs <= 31:
            raise ValueError("Shared training requires a positive concurrency limit up to 31")
        for value in (self.member_ram_mib, self.member_vram_mib, self.member_disk_mib):
            if type(value) is not int or value <= 0:
                raise ValueError("Shared training requires positive RAM, VRAM and disk reservations")

    def document(self) -> dict[str, int]:
        return {
            "max_concurrent_runs": self.max_concurrent_runs,
            "member_ram_mib": self.member_ram_mib,
            "member_vram_mib": self.member_vram_mib,
            "member_disk_mib": self.member_disk_mib,
        }

    @classmethod
    def from_document(cls, value: Mapping[str, Any]) -> SharedTraining:
        if not isinstance(value, Mapping) or set(value) != {
            "max_concurrent_runs", "member_ram_mib", "member_vram_mib", "member_disk_mib"
        }:
            raise ValueError("Invalid shared training resource policy")
        return cls(**value)

    def slot_count(self, member_count: int, cpu_count: int) -> int:
        """Only simultaneous members share the CPU and device budget."""
        slots = min(member_count, self.max_concurrent_runs)
        if not 2 <= member_count <= 31 or not 2 <= slots <= cpu_count:
            raise ValueError("Shared training requires 2..31 members and enough CPUs for all active slots")
        return slots


def task_document(
    task: str, policy: SharedTraining, members: Sequence[Mapping[str, Any]], *, cpu_limit: int
) -> str:
    return json.dumps(
        {"version": 1, "task": validate_allocation_id(task), "policy": policy.document(),
         "members": list(members), "cpu_limit": cpu_limit},
        sort_keys=True,
        separators=(",", ":"),
    )

@dataclass(frozen=True)
class ComputeRequest:
    kind: Literal["auto", "local", "spot", "on-demand"]
    target: str | None
    max_price: float | None
    max_cost_usd: float | None
    allow_on_demand: bool
    max_duration_seconds: int | None

    def validate(self) -> None:
        if self.kind not in {"auto", "local", "spot", "on-demand"}:
            raise ValueError(f"unsupported compute policy: {self.kind}")
        if self.kind in {"auto", "local"} and not str(self.target or "").strip():
            raise ValueError("local compute requires a configured dstack fleet target")
        if self.max_duration_seconds is not None and (
            type(self.max_duration_seconds) is not int or self.max_duration_seconds <= 0
        ):
            raise ValueError("max_duration_seconds must be a positive integer when supplied")
        for label, value in (
            ("max_price", self.max_price),
            ("max_cost_usd", self.max_cost_usd),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{label} must be finite and positive")
        if (self.max_price is None) != (self.max_cost_usd is None):
            raise ValueError("--max-price and --max-cost-usd must be supplied together")
        if self.kind == "spot" and self.max_price is None:
            raise ValueError("spot compute requires --max-price and --max-cost-usd")
        if self.kind == "on-demand":
            if not self.allow_on_demand:
                raise ValueError("on-demand compute requires --allow-on-demand")
            if self.max_price is None:
                raise ValueError("on-demand compute requires a finite cloud budget")
        if self.kind != "on-demand" and self.allow_on_demand:
            raise ValueError("--allow-on-demand is valid only with --compute on-demand")

    @property
    def bounded_duration_seconds(self) -> int | None:
        self.validate()
        if self.max_price is None or self.max_cost_usd is None:
            return self.max_duration_seconds
        cost_seconds = math.floor(self.max_cost_usd / self.max_price * 3600)
        duration = self.max_duration_seconds or DEFAULT_PAID_MAX_DURATION_SECONDS
        bounded = min(duration, cost_seconds)
        if bounded < 60:
            raise ValueError("cloud budget allows less than 60 seconds of runtime")
        return bounded

    def as_manifest(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "max_price": self.max_price,
            "max_cost_usd": self.max_cost_usd,
            "allow_on_demand": self.allow_on_demand,
            "max_duration_seconds": self.bounded_duration_seconds,
        }


@dataclass(frozen=True)
class DstackResources:
    cpu: int = 12
    memory: str = "40GB"
    gpu: str = "1"
    disk: str = "50GB"

    def validate(self) -> None:
        if isinstance(self.cpu, bool) or int(self.cpu) <= 0:
            raise ValueError("dstack resource cpu must be a positive integer")
        for label, value in (("memory", self.memory), ("disk", self.disk)):
            if RESOURCE_SIZE_PATTERN.fullmatch(str(value)) is None:
                raise ValueError(
                    f"dstack resource {label} must be a positive whole MB, GB, or TB value"
                )
        if not str(self.gpu).strip() or any(character in str(self.gpu) for character in "\r\n\0"):
            raise ValueError("dstack resource gpu must be non-empty single-line text")

    def as_manifest(self) -> dict[str, Any]:
        self.validate()
        return {
            "cpu": int(self.cpu),
            "memory": str(self.memory),
            "gpu": str(self.gpu),
            "disk": str(self.disk),
        }

    @classmethod
    def from_manifest(cls, value: Mapping[str, Any] | None) -> DstackResources:
        resources = cls(**dict(value or {}))
        resources.validate()
        return resources


@dataclass(frozen=True)
class TaskRequest:
    run_id: str
    task_name: str
    image: str
    manifest_uri: str
    compute: ComputeRequest
    secret_env: Sequence[str]
    plain_env: Mapping[str, str] = field(default_factory=dict)
    resources: DstackResources = field(default_factory=DstackResources)
    retry_duration: str = "24h"
    rom_mount: str | None = None
    distillation_input_id: str | None = None
    secret_bindings: Mapping[str, str] = field(default_factory=dict)
    shared_manifest_sha256: str | None = None
    working_directory: str = "/root/gradlab"

    def validate(self) -> None:
        if RUN_ID_PATTERN.fullmatch(self.run_id) is None:
            raise ValueError("run_id must be the immutable gradlab run id")
        if not self.task_name or DSTACK_TASK_NAME_PATTERN.fullmatch(self.task_name) is None:
            raise ValueError("dstack task_name must be a lowercase DNS-style name")
        if "@sha256:" not in self.image:
            raise ValueError("dstack task image must be immutable")
        if not self.manifest_uri:
            raise ValueError("manifest URI must not be empty")
        if self.working_directory not in {"/root/gradlab", TRAIN_SOURCE_DIRECTORY}:
            raise ValueError("Unknown training runtime working directory")
        self.resources.validate()
        invalid_secret_names = sorted(
            {
                str(name)
                for name in self.secret_env
                if SECRET_ENV_NAME_PATTERN.fullmatch(str(name)) is None
            }
        )
        if invalid_secret_names:
            raise ValueError(
                "secret_env must contain environment-variable names only: "
                + ", ".join(invalid_secret_names)
            )
        if any(
            SECRET_ENV_NAME_PATTERN.fullmatch(name) is None
            for pair in self.secret_bindings.items() for name in pair
        ):
            raise ValueError("secret_bindings must map environment names to secret names")
        if set(self.secret_bindings) & (set(self.plain_env) | set(self.secret_env)):
            raise ValueError("secret bindings must not overlap existing environment names")
        invalid_plain_names = sorted(
            {
                str(name)
                for name in self.plain_env
                if SECRET_ENV_NAME_PATTERN.fullmatch(str(name)) is None
            }
        )
        if invalid_plain_names:
            raise ValueError(
                "plain_env must contain environment-variable names only: "
                + ", ".join(invalid_plain_names)
            )
        sensitive_plain_names = sorted(
            name for name in self.plain_env if SENSITIVE_ENV_NAME_PATTERN.search(name) is not None
        )
        if sensitive_plain_names:
            raise ValueError(
                "secret-like environment names must use secret_env: "
                + ", ".join(sensitive_plain_names)
            )
        overlapping_names = sorted(set(self.plain_env) & set(self.secret_env))
        if overlapping_names:
            raise ValueError(
                "environment names cannot be both plain and secret: " + ", ".join(overlapping_names)
            )
        invalid_plain_values = sorted(
            name
            for name, value in self.plain_env.items()
            if not str(value) or any(character in str(value) for character in "\r\n\0")
        )
        if invalid_plain_values:
            raise ValueError(
                "plain_env values must be non-empty single-line text: "
                + ", ".join(invalid_plain_values)
            )
        if self.rom_mount is not None:
            source, separator, destination = self.rom_mount.partition(":")
            if separator != ":" or not source.startswith("/") or not destination.startswith("/"):
                raise ValueError("ROM mount must be /host/path:/container/path")
        if self.distillation_input_id is not None and (
            self.compute.kind != "local"
            or re.fullmatch(r"[0-9a-f]{64}", self.distillation_input_id) is None
        ):
            raise ValueError("distillation input mounts require local compute and a SHA-256 ID")
        self.compute.validate()


@dataclass(frozen=True)
class DstackTask:
    project: str
    name: str
    status: str
    submitted_config: Mapping[str, Any] | None = None
    raw: Mapping[str, Any] | None = None

    @property
    def terminal(self) -> bool:
        return self.status.lower().replace("_", "-") in TERMINAL_DSTACK_STATUSES


def _duration_text(seconds: int | None) -> str:
    if seconds is None:
        return "off"
    if seconds % 86400 == 0:
        return f"{seconds // 86400}d"
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 60 == 0:
        return f"{seconds // 60}m"
    return f"{seconds}s"


def render_task_config(request: TaskRequest) -> dict[str, Any]:
    request.validate()
    compute = request.compute
    config: dict[str, Any] = {
        "type": "task",
        "name": request.task_name,
        "image": request.image.removeprefix("docker:"),
        "working_dir": request.working_directory,
        "env": [
            f"GRADLAB_RUN_MANIFEST_URI={request.manifest_uri}",
            "GRADLAB_ORCHESTRATOR=dstack",
            *[f"{name}={value}" for name, value in sorted(request.plain_env.items())],
            *[f"{name}=${{{{ secrets.{name} }}}}" for name in sorted(set(request.secret_env))],
            *[f"{name}=${{{{ secrets.{source} }}}}" for name, source in sorted(request.secret_bindings.items())],
        ],
        "commands": [_SUPERVISOR_COMMAND],
        "resources": {
            # An unsplit SSH fleet contributes the whole machine as one block.
            # Minimum ranges admit that block while retaining the resource floor
            # for cloud offers; exact CPU/RAM values reject larger local hosts.
            "cpu": f"{int(request.resources.cpu)}..",
            "memory": f"{request.resources.memory}..",
            "gpu": request.resources.gpu,
            "disk": f"{request.resources.disk}..",
        },
        "max_duration": _duration_text(compute.bounded_duration_seconds),
        "stop_duration": "10m",
        "retry": {
            "on_events": ["no-capacity", "interruption"],
            "duration": request.retry_duration,
        },
        "tags": {
            "managed-by": "gradlab",
            "gradlab-run-id": request.run_id,
        },
    }
    if request.rom_mount:
        config["volumes"] = [request.rom_mount]
        config["env"].append("GRADLAB_ROM_CACHE_READ_ONLY=1")
    if request.distillation_input_id:
        from gradlab.training.distill import CONTAINER_INPUT, DATASET_CACHE_ENV

        source = f"/var/lib/gradlab/distillation-cache/{request.distillation_input_id}"
        config.setdefault("volumes", []).append(f"{source}:{CONTAINER_INPUT}")
        config["env"].append(f"{DATASET_CACHE_ENV}={CONTAINER_INPUT}")
    target = str(compute.target or "").strip()
    if compute.kind == "auto" and compute.max_price is not None:
        config["creation_policy"] = "reuse-or-create"
        # With no explicit fleet filter dstack considers reusable fleet instances
        # before provisionable backend offers. That gives idle local hosts priority
        # while retaining the bounded spot fallback.
        if target:
            config["fleets"] = [target]
        config["spot_policy"] = "spot"
        config["max_price"] = float(compute.max_price)
        config["idle_duration"] = "0s"
    elif compute.kind in {"auto", "local"}:
        config["creation_policy"] = "reuse"
        config["fleets"] = [target]
    else:
        config["creation_policy"] = "create"
        config["spot_policy"] = "spot" if compute.kind == "spot" else "on-demand"
        config["max_price"] = float(compute.max_price)
        if target:
            config["backends"] = [target]
        config["idle_duration"] = "0s"
    return config


def render_shared_task_config(
    requests: Sequence[TaskRequest], *, policy: SharedTraining
) -> dict[str, Any]:
    from gradlab.direct_r2_access import CAPABILITY, MODE as DIRECT_R2
    from gradlab.training_vault import MODE, MARKERS

    if not requests:
        raise ValueError("Shared training requires member Attempts")
    first = requests[0]
    first.validate()
    slots = policy.slot_count(len(requests), first.resources.cpu)
    units = {"MB": 1, "GB": 1024, "TB": 1024**2}
    for kind, requested, per_run in (
        ("RAM", first.resources.memory, policy.member_ram_mib),
        ("disk", first.resources.disk, policy.member_disk_mib),
    ):
        # Workspaces survive until allocation teardown, including failed members.
        count = len(requests) if kind == "disk" else slots
        if per_run * count >= int(requested[:-2]) * units[requested[-2:]]:
            raise ValueError(f"Shared training {kind} reservations exceed the task request")
    if len({request.run_id for request in requests}) != len(requests):
        raise ValueError("Shared training requires distinct Runs")
    members, bindings = [], []
    for index, request in enumerate(requests):
        request.validate()
        if (
            request.task_name != first.task_name
            or request.image != first.image
            or request.compute.kind != "local"
            or request.compute.target != first.compute.target
            or request.resources != first.resources
            or request.resources.gpu != "1"
            or request.rom_mount != first.rom_mount
            or request.distillation_input_id is not None
            or request.working_directory != TRAIN_SOURCE_DIRECTORY
            or re.fullmatch(r"[a-f0-9]{64}", request.shared_manifest_sha256 or "") is None
        ):
            raise ValueError("Shared training requires one local GPU, pinned image and compatible mounts")
        mode = request.plain_env.get(MODE)
        if mode == DIRECT_R2:
            session_ref = request.secret_bindings.get(CAPABILITY, "")
            expected_bindings = {CAPABILITY: session_ref}
            ref_pattern = r"GRADLAB_DIRECT_R2_[A-F0-9]{16}"
        elif mode == "agent-vault":
            session_ref = request.secret_bindings.get("HTTPS_PROXY", "")
            expected_bindings = {"HTTP_PROXY": session_ref, "HTTPS_PROXY": session_ref}
            ref_pattern = r"GRADLAB_VAULT_SESSION_[A-F0-9]{32}"
        else:
            raise ValueError("Unsupported shared training credential mode")
        if (mode != first.plain_env.get(MODE) or request.secret_bindings != expected_bindings
                or re.fullmatch(ref_pattern, session_ref) is None):
            raise ValueError("Shared training requires a separate brokered session for every Attempt")
        variable = f"{MEMBER_SECRET_PREFIX}{index}"
        bindings.append(f"{variable}=${{{{ secrets.{session_ref} }}}}")
        members.append({
            "run_id": request.run_id,
            "manifest_uri": request.manifest_uri,
            "manifest_sha256": request.shared_manifest_sha256,
            "environment": dict(request.plain_env),
            "service_environment": sorted(set(request.secret_env) - set(MARKERS)),
            "session_ref": session_ref,
        })
    if len({member["session_ref"] for member in members}) != len(members):
        raise ValueError("Shared training session references must be distinct")

    config = render_task_config(first)
    config["env"] = [
        "GRADLAB_ORCHESTRATOR=dstack",
        f"{ALLOCATION_ENV}={task_document(first.task_name, policy, members, cpu_limit=first.resources.cpu)}",
        *bindings,
        *[
            f"{name}=${{{{ secrets.{name} }}}}"
            for name in sorted(
                {name for member in members for name in member["service_environment"]}
            )
        ],
    ]
    if first.rom_mount:
        config["env"].append("GRADLAB_ROM_CACHE_READ_ONLY=1")
    config["commands"] = ["python -m gradlab.shared_training_runner"]
    durations = []
    for request in requests:
        duration = request.compute.bounded_duration_seconds
        if duration is None:
            raise ValueError("Shared training requires a finite task duration while worker sessions cannot renew")
        durations.append(duration)
    config["max_duration"] = _duration_text(max(durations))
    config["retry"] = {"on_events": ["no-capacity"], "duration": "5m"}
    config["tags"] = {"managed-by": "gradlab", "gradlab-allocation-id": first.task_name}
    return config


def render_fleet_config(
    *,
    name: str,
    hostname: str,
    user: str,
    identity_file: str,
) -> dict[str, Any]:
    if not all(str(value).strip() for value in (name, hostname, user, identity_file)):
        raise ValueError("fleet name, hostname, user, and identity file are required")
    return {
        "type": "fleet",
        "name": name,
        "placement": "any",
        "blocks": 1,
        "ssh_config": {
            "user": user,
            "identity_file": identity_file,
            "hosts": [hostname],
        },
    }


_SUPERVISOR_COMMAND = 'python -m gradlab.run_supervisor --manifest-uri "$GRADLAB_RUN_MANIFEST_URI"'

# Use the SDK shipped with the reviewed CLI. The interactive CLI initializes
# repository metadata even for a virtual repo. An enrolled image-only fleet
# already has its virtual repo, and admission needs only get_plan and apply.
_SHARED_IMAGE_APPLY = """
import json, os, sys
from dstack.api import Client, Task
from dstack._internal.core.models.profiles import Profile
config = json.load(sys.stdin)
task = Task.parse_obj(config)
if task.files or task.repos or task.creation_policy != 'reuse' or not task.fleets:
    raise RuntimeError('Expected an existing image-only fleet')
client = Client.from_config(project_name=os.environ['DSTACK_PROJECT'],
                            server_url=os.environ['DSTACK_SERVER_URL'],
                            user_token=os.environ['DSTACK_TOKEN'])
plan = client.runs.get_run_plan(configuration=task, profile=Profile(name='default'), configuration_path='-')
if (plan.current_resource is not None or plan.action != 'create' or plan.run_spec.run_name != task.name
        or not plan.job_plans or not plan.job_plans[0].offers):
    raise RuntimeError('Expected a new task on an available worker')
run = client.runs.apply_plan(run_plan=plan, reserve_ports=False)
if run.name != task.name:
    raise RuntimeError('Unconfirmed task identity')
"""


class DstackBackend:
    def __init__(
        self,
        *,
        project: str,
        server_url: str,
        token: str,
        executable: str = "dstack",
        environment: Mapping[str, str] | None = None,
    ):
        self.environment = dict(os.environ if environment is None else environment)
        self.project = str(project or "").strip()
        if not self.project:
            raise ValueError("dstack project must identify the selected coordinator project")
        resolved_server_url = str(server_url or "").strip().rstrip("/")
        resolved_token = str(token or "").strip()
        if not resolved_server_url:
            raise ValueError("dstack server_url must identify the selected coordinator")
        if not resolved_token:
            raise ValueError("dstack token must authenticate the selected coordinator")
        self.server_url = resolved_server_url
        self.environment["DSTACK_PROJECT"] = self.project
        self.environment["DSTACK_SERVER_URL"] = self.server_url
        self.environment["DSTACK_TOKEN"] = resolved_token
        if executable == "dstack" and self.environment.get("GRADLAB_DSTACK_EXECUTABLE"):
            executable = self.environment["GRADLAB_DSTACK_EXECUTABLE"]
            if not os.path.isabs(executable):
                raise ValueError("Configured dstack executable must be an absolute path")
        self.executable = executable

    def _command(
        self,
        arguments: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float = 60,
    ) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            [self.executable, *arguments],
            input=input_text,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            env={name: value for name, value in self.environment.items()
                 if re.fullmatch(r"GRADLAB_DIRECT_R2_[A-F0-9]{16}", name) is None},
            timeout=timeout,
        )
        if result.returncode != 0:
            from gradlab.training_vault import TrainingVaultCommandError, selected

            if selected(self.environment):
                raise TrainingVaultCommandError(result.stdout or "", result.stderr or "")
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(
                f"dstack {' '.join(arguments[:2])} failed with exit {result.returncode}: {detail}"
            )
        return result

    def preflight(self) -> None:
        if shutil.which(self.executable, path=self.environment.get("PATH")) is None:
            raise RuntimeError(f"{self.executable} is not installed")
        result = self._command(["-v"])
        if result.stdout.strip() != DSTACK_VERSION:
            raise RuntimeError(
                f"dstack CLI must be {DSTACK_VERSION}, got {result.stdout.strip() or 'unknown'}"
            )
        if not self.environment.get("DSTACK_SERVER_URL", "").strip():
            raise RuntimeError("DSTACK_SERVER_URL must identify the pinned private server")
        if not self.environment.get("DSTACK_TOKEN", "").strip():
            raise RuntimeError("DSTACK_TOKEN must be set outside source control")
        self._command(
            ["ps", "--project", self.project, "--all", "--json"],
            timeout=30,
        )

    def _open_secret_request(self, request):
        from gradlab.training_vault import selected, validate_session

        if not selected(self.environment):
            return urllib.request.urlopen(request, timeout=30)
        # macOS can exempt loopback from environment proxies. A direct request
        # here would send the worker grant to an unauthenticated local listener.
        from gradlab.direct_r2_issuer import _NoRedirect
        from urllib.parse import urlsplit
        import base64

        proxy = urlsplit(validate_session(self.environment))
        endpoint = urlsplit(self.server_url)
        if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1"
                or endpoint.username is not None or not endpoint.port or endpoint.path
                or endpoint.query or endpoint.fragment):
            raise ValueError("Expected the reviewed dstack coordinator")
        auth = base64.b64encode(f"{proxy.username}:{proxy.password}".encode()).decode()
        request.add_unredirected_header("Proxy-Authorization", "Basic " + auth)
        request.set_proxy(f"{proxy.hostname}:{proxy.port}", "http")
        return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect()).open(
            request, timeout=30,
        )

    def sync_project_secrets(self, names: Sequence[str]) -> None:
        self.preflight()
        server_url = self.environment["DSTACK_SERVER_URL"].rstrip("/")
        token = self.environment["DSTACK_TOKEN"]
        for name in sorted(set(names)):
            if SECRET_ENV_NAME_PATTERN.fullmatch(name) is None:
                raise ValueError(f"invalid dstack secret environment name: {name}")
            value = self.environment.get(name)
            if value is None or not str(value):
                raise RuntimeError(f"required launch secret is not set: {name}")
            request = urllib.request.Request(
                (f"{server_url}/api/project/{self.project}/secrets/create_or_update"),
                data=json.dumps({"name": name, "value": value}).encode(),
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "X-API-VERSION": DSTACK_VERSION,
                },
                method="POST",
            )
            try:
                with self._open_secret_request(request) as response:
                    response.read()
            except urllib.error.HTTPError as exc:
                raise RuntimeError(
                    f"failed to synchronize dstack project secret {name}: HTTP {exc.code}"
                ) from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"failed to synchronize dstack project secret {name}") from exc

    def select_compute(
        self,
        request: ComputeRequest,
        *,
        resources: DstackResources | None = None,
    ) -> tuple[ComputeRequest, Mapping[str, Any] | None]:
        request.validate()
        resolved_resources = resources or DstackResources()
        resolved_resources.validate()
        if request.kind != "auto":
            return request, None
        local = replace(
            request,
            kind="local",
            target=str(request.target),
            max_price=None,
            max_cost_usd=None,
        )
        if request.max_price is None:
            return local, None
        self.preflight()
        result = self._command(
            [
                "offer",
                "--project",
                self.project,
                "--json",
                "--fleet",
                str(request.target),
                "--reuse",
                "--cpu",
                f"{int(resolved_resources.cpu)}..",
                "--memory",
                f"{resolved_resources.memory}..",
                "--gpu",
                resolved_resources.gpu,
                "--disk",
                f"{resolved_resources.disk}..",
            ],
            timeout=60,
        )
        document = json.loads(result.stdout or "{}")
        offers = document.get("offers") if isinstance(document, Mapping) else None
        for offer in offers if isinstance(offers, list) else []:
            if not isinstance(offer, Mapping):
                continue
            if str(offer.get("availability") or "") != "idle":
                continue
            return local, dict(offer)
        cloud = replace(
            request,
            kind="spot",
            target=None,
            allow_on_demand=False,
        )
        cloud.validate()
        return cloud, None

    def submit(self, request: TaskRequest) -> DstackTask:
        from gradlab.direct_r2_access import CAPABILITY

        config = render_task_config(request)
        if CAPABILITY in request.secret_bindings:
            config["retry"] = {"on_events": ["no-capacity"], "duration": "5m"}
            self._sync_direct_secrets(request.secret_env, (request.secret_bindings[CAPABILITY],))
        else:
            self.sync_project_secrets((
                *request.secret_env,
                *(name for name in request.secret_bindings.values() if name in self.environment),
            ))
        return self._apply_task(config)

    def submit_shared(self, requests: Sequence[TaskRequest], *, policy: SharedTraining) -> DstackTask:
        config = render_shared_task_config(requests, policy=policy)
        from gradlab.direct_r2_access import CAPABILITY
        from gradlab.training_vault import MARKERS

        direct_refs = tuple(request.secret_bindings[CAPABILITY] for request in requests
                            if CAPABILITY in request.secret_bindings)
        names = tuple(name for request in requests for name in request.secret_env if name not in MARKERS)
        self._sync_direct_secrets(names, direct_refs)
        return self._apply_task(config)

    def _sync_direct_secrets(self, names: Sequence[str], direct_refs: Sequence[str]) -> None:
        try:
            self.sync_project_secrets((*names, *direct_refs))
        except Exception as exc:
            for name in direct_refs:
                try:
                    self.remove_direct_r2_secret(name)
                except RuntimeError:
                    exc.add_note(f"Check whether coordinator secret {name} needs removal before any recovery")
            raise

    def direct_r2_secret_names(self) -> set[str]:
        endpoint = f"{self.server_url}/api/project/{self.project}/secrets/list"
        headers = {"Authorization": f"Bearer {self.environment['DSTACK_TOKEN']}",
                   "Content-Type": "application/json", "X-API-VERSION": DSTACK_VERSION}
        request = urllib.request.Request(endpoint, data=b"{}", headers=headers, method="POST")
        with self._open_secret_request(request) as response:
            return {row["name"] for row in json.load(response)
                    if re.fullmatch(r"GRADLAB_DIRECT_R2_[A-F0-9]{16}", row["name"])}

    def remove_direct_r2_secret(self, name: str) -> None:
        if re.fullmatch(r"GRADLAB_DIRECT_R2_[A-F0-9]{16}", name) is None:
            raise ValueError("Invalid direct R2 secret reference")
        endpoint = f"{self.server_url}/api/project/{self.project}/secrets/"
        headers = {"Authorization": f"Bearer {self.environment['DSTACK_TOKEN']}",
                   "Content-Type": "application/json", "X-API-VERSION": DSTACK_VERSION}

        try:
            if name in self.direct_r2_secret_names():
                request = urllib.request.Request(
                    endpoint + "delete", data=json.dumps({"secrets_names": [name]}).encode(),
                    headers=headers, method="POST",
                )
                with self._open_secret_request(request):
                    pass
                if name in self.direct_r2_secret_names():
                    raise ValueError("Direct R2 secret is still present")
        except (OSError, KeyError, TypeError, ValueError):
            raise RuntimeError("Direct R2 coordinator secret removal could not be verified") from None

    def _apply_task(self, config: dict[str, Any]) -> DstackTask:
        if self.environment.get("GRADLAB_DIRECT_R2_SCHEDULING") == "1":
            from gradlab.training_vault import validate_session

            validate_session(self.environment)
            commands = config.get("commands")
            dedicated = (
                self.environment.get("GRADLAB_DIRECT_R2_DEDICATED") == "1"
                and commands == [_SUPERVISOR_COMMAND]
                and "gradlab-run-id" in config.get("tags", {})
            )
            if not os.path.isabs(self.executable) or (
                commands != ["python -m gradlab.shared_training_runner"] and not dedicated
            ):
                raise ValueError("Expected the pinned training adapter")
            interpreter = os.path.join(os.path.dirname(self.executable), "python")
            with open(self.executable, "rb") as launcher:
                if launcher.readline().strip() != b"#!" + os.fsencode(interpreter):
                    raise ValueError("Unexpected dstack interpreter")
            result = subprocess.run(
                [interpreter, "-I", "-B", "-c", _SHARED_IMAGE_APPLY],
                input=json.dumps(config), text=True, capture_output=True, timeout=180,
                env={k: self.environment[k] for k in (
                    "HOME", "PATH", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                    "NO_PROXY", "no_proxy", "DSTACK_PROJECT", "DSTACK_SERVER_URL", "DSTACK_TOKEN",
                    "DSTACK_CLI_TRACKING_DISABLED", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE",
                ) if k in self.environment},
            )
            if result.returncode:
                raise RuntimeError("Image admission failed. Reconcile before recovery.")
        else:
            self._command(
                [
                    "apply",
                    "--project",
                    self.project,
                    "-f",
                    "-",
                    "-y",
                    "-d",
                ],
                input_text=yaml.safe_dump(config, sort_keys=False),
                timeout=180,
            )
        return DstackTask(
            project=self.project,
            name=str(config["name"]),
            status="submitted",
            submitted_config=config,
        )

    def status(self, name: str) -> DstackTask:
        result = self._command(
            ["ps", "--project", self.project, "--all", "--json"],
            timeout=30,
        )
        parsed = json.loads(result.stdout or "{}")
        if not isinstance(parsed, Mapping) or not isinstance(parsed.get("runs"), list):
            raise ValueError("dstack ps response must contain a runs list")
        rows = parsed["runs"]
        ordered_rows = sorted(
            (row for row in rows if isinstance(row, Mapping)),
            key=lambda row: str(row.get("submitted_at") or ""),
            reverse=True,
        )
        if len(ordered_rows) != len(rows):
            raise ValueError("dstack ps runs must contain objects")
        for row in ordered_rows:
            run_spec = row.get("run_spec")
            configuration = run_spec.get("configuration") if isinstance(run_spec, Mapping) else None
            if not isinstance(configuration, Mapping):
                raise ValueError("dstack ps run must contain run_spec.configuration")
            configured_name = str(configuration.get("name") or "")
            status = row.get("status")
            if not configured_name or not isinstance(status, str) or not status.strip():
                raise ValueError("dstack ps run must contain configuration.name and status")
            if configured_name != name:
                continue
            return DstackTask(
                project=self.project,
                name=name,
                status=status.strip(),
                raw=dict(row),
            )
        raise KeyError(f"dstack task not found: {self.project}/{name}")

    def active_training_reservations(self, fleet: str) -> int:
        """Count unfinished GradLab tasks assigned or explicitly targeted to the fleet."""
        result = self._command(["ps", "--project", self.project, "--json"], timeout=30)
        # The pinned client can print its daily update notice before JSON.
        output = re.sub(
            r"\AA new version of dstack is available: [0-9][\w.+!-]*\r?\n",
            "", result.stdout, count=1,
        )
        response = json.loads(output)
        rows = response.get("runs") if isinstance(response, Mapping) else None
        if not isinstance(rows, list) or len(rows) >= 100:
            raise ValueError("dstack did not return a complete active-run inventory")
        active = 0
        for row in rows:
            if not isinstance(row, Mapping) or not isinstance(row.get("status"), str):
                raise ValueError("dstack run status is missing or invalid")
            status = row["status"].strip().lower().replace("_", "-")
            if not status:
                raise ValueError("dstack run status is missing or invalid")
            if status in TERMINAL_DSTACK_STATUSES:
                continue
            spec = row.get("run_spec")
            config = spec.get("configuration") if isinstance(spec, Mapping) else None
            if not isinstance(config, Mapping):
                raise ValueError("dstack run configuration is missing or invalid")
            name = spec.get("run_name") or config.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("dstack run name is missing or invalid")
            if not RUN_ID_PATTERN.fullmatch(name):
                continue
            allocation = row.get("fleet")
            if allocation is not None:
                assigned = allocation.get("name") if isinstance(allocation, Mapping) else None
                if not isinstance(assigned, str) or not assigned.strip():
                    raise ValueError("dstack fleet assignment is invalid")
                active += assigned == fleet
                continue
            targets = config.get("fleets")
            if not isinstance(targets, list) or not targets or any(
                not isinstance(target, Mapping)
                or not isinstance(target.get("name"), str)
                or not target["name"].strip()
                for target in targets
            ):
                raise ValueError("Unassigned active GradLab task has no confirmed fleet target")
            active += any(
                target["name"] == fleet and target.get("project") in (None, self.project)
                for target in targets
            )
        return active

    def logs(self, name: str, *, since: str | None = None) -> str:
        arguments = ["logs", "--project", self.project]
        if since:
            arguments.extend(["--since", since])
        arguments.append(name)
        return self._command(arguments, timeout=300).stdout

    def cancel(self, name: str, *, abort: bool = False) -> None:
        arguments = ["stop", "--project", self.project, "-y"]
        if abort:
            arguments.append("-x")
        arguments.append(name)
        self._command(arguments, timeout=60)
