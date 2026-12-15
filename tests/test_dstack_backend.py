from __future__ import annotations

import json
import subprocess
import unittest
from unittest import mock

from gradlab.dstack_backend import (
    ALLOCATION_ENV,
    DSTACK_VERSION,
    TRAIN_SOURCE_DIRECTORY,
    ComputeRequest,
    DstackBackend,
    DstackResources,
    SharedTraining,
    TaskRequest,
    allocation_id,
    render_fleet_config,
    render_shared_task_config,
    render_task_config,
)
from gradlab.run_contracts import new_run_id


class DstackBackendTests(unittest.TestCase):
    def compute(self, **overrides) -> ComputeRequest:
        values = {
            "kind": "local",
            "target": "local-gpu",
            "max_price": None,
            "max_cost_usd": None,
            "allow_on_demand": False,
            "max_duration_seconds": 24 * 3600,
        }
        values.update(overrides)
        return ComputeRequest(**values)

    def task(self, **overrides) -> TaskRequest:
        run_id = new_run_id()
        values = {
            "run_id": run_id,
            "task_name": run_id,
            "image": "docker:registry.example/gradlab@sha256:" + "a" * 64,
            "manifest_uri": "s3://control/runs/manifest.json",
            "compute": self.compute(),
            "plain_env": {"MODAL_ENVIRONMENT": "gradlab-eval"},
            "secret_env": [
                "GRADLAB_CONTROL_R2_ACCESS_KEY_ID",
                "GRADLAB_CONTROL_R2_SECRET_ACCESS_KEY",
            ],
            "rom_mount": "/srv/gradlab/roms-ro:/roms",
        }
        values.update(overrides)
        return TaskRequest(**values)

    def test_local_config_reuses_one_named_fleet_machine(self) -> None:
        config = render_task_config(self.task())
        self.assertEqual(config["working_dir"], "/root/gradlab")
        self.assertEqual(config["fleets"], ["local-gpu"])
        self.assertEqual(config["creation_policy"], "reuse")
        self.assertEqual(config["resources"]["cpu"], "12..")
        self.assertEqual(config["resources"]["memory"], "40GB..")
        self.assertEqual(config["resources"]["gpu"], "1")
        self.assertEqual(config["resources"]["disk"], "50GB..")
        self.assertEqual(config["retry"]["on_events"], ["no-capacity", "interruption"])
        self.assertNotIn("error", config["retry"]["on_events"])
        self.assertEqual(config["max_duration"], "1d")
        self.assertNotIn("max_price", config)
        self.assertEqual(config["volumes"], ["/srv/gradlab/roms-ro:/roms"])
        self.assertIn("GRADLAB_ROM_CACHE_READ_ONLY=1", config["env"])
        self.assertIn(
            "GRADLAB_CONTROL_R2_ACCESS_KEY_ID=${{ secrets.GRADLAB_CONTROL_R2_ACCESS_KEY_ID }}",
            config["env"],
        )
        self.assertNotIn("GRADLAB_CONTROL_R2_ACCESS_KEY_ID", config["env"])
        self.assertIn("MODAL_ENVIRONMENT=gradlab-eval", config["env"])

    def test_local_config_uses_bound_fleet_resource_profile(self) -> None:
        config = render_task_config(
            self.task(
                resources=DstackResources(
                    cpu=12,
                    memory="28GB",
                    gpu="1",
                    disk="50GB",
                )
            )
        )
        self.assertEqual(
            config["resources"],
            {"cpu": "12..", "memory": "28GB..", "gpu": "1", "disk": "50GB.."},
        )

    def test_local_config_can_use_the_recipe_as_its_only_training_budget(self) -> None:
        compute = self.compute(max_duration_seconds=None)
        config = render_task_config(self.task(compute=compute))
        self.assertIsNone(compute.as_manifest()["max_duration_seconds"])
        self.assertEqual(config["max_duration"], "off")
        self.assertEqual(config["creation_policy"], "reuse")

    def test_shared_config_reserves_one_gpu_and_binds_distinct_member_sessions(self) -> None:
        task = allocation_id("test-shared")
        requests = []
        for key in "ABC":
            reference = "GRADLAB_VAULT_SESSION_" + key * 32
            requests.append(self.task(
                task_name=task,
                manifest_uri=f"s3://control/{key}/manifest.json",
                plain_env={"GRADLAB_TRAINING_TRANSPORT": "agent-vault"},
                secret_bindings={"HTTP_PROXY": reference, "HTTPS_PROXY": reference},
                shared_manifest_sha256=key.lower() * 64,
                working_directory=TRAIN_SOURCE_DIRECTORY,
            ))
        policy = SharedTraining(3, 8192, 3072, 2048)
        config = render_shared_task_config(requests, policy=policy)
        self.assertEqual(config["name"], task)
        self.assertEqual(config["resources"]["gpu"], "1")
        self.assertEqual(config["retry"]["on_events"], ["no-capacity"])
        self.assertEqual(config["commands"], ["python -m gradlab.shared_training_runner"])
        plan = json.loads(next(row.split("=", 1)[1] for row in config["env"]
                               if row.startswith(ALLOCATION_ENV + "=")))
        self.assertEqual([x["run_id"] for x in plan["members"]], [x.run_id for x in requests])
        self.assertEqual(len([row for row in config["env"] if "${{ secrets." in row]), 3)
        rolling = render_shared_task_config(requests, policy=SharedTraining(2, 15000, 3072, 2048))
        plan = json.loads(next(row.split("=", 1)[1] for row in rolling["env"]
                               if row.startswith(ALLOCATION_ENV + "=")))
        self.assertEqual(plan["policy"]["max_concurrent_runs"], 2)
        self.assertEqual([x["run_id"] for x in plan["members"]], [x.run_id for x in requests])
        with self.assertRaisesRegex(ValueError, "disk"):
            render_shared_task_config(requests, policy=SharedTraining(2, 8192, 3072, 18000))
        with self.assertRaisesRegex(ValueError, "CPUs"):
            policy.slot_count(4, 2)
        with self.assertRaisesRegex(ValueError, "RAM"):
            render_shared_task_config(requests, policy=SharedTraining(3, 20000, 3072, 2048))

    def test_direct_shared_config_passes_only_distinct_credential_references(self) -> None:
        from gradlab.direct_r2_access import CAPABILITY, secret_ref

        task = allocation_id("direct-test")
        requests = []
        for key in "abc":
            attempt_id = f"attempt-{key * 16}"
            requests.append(self.task(
                task_name=task,
                compute=self.compute(max_duration_seconds=23 * 3600),
                manifest_uri=f"s3://control/{key}/manifest.json",
                plain_env={"GRADLAB_TRAINING_TRANSPORT": "direct-r2",
                           "GRADLAB_DIRECT_R2_ATTEMPT_ID": attempt_id},
                secret_env=(),
                secret_bindings={CAPABILITY: secret_ref(attempt_id)},
                shared_manifest_sha256=key * 64,
                working_directory=TRAIN_SOURCE_DIRECTORY,
            ))
        config = render_shared_task_config(requests, policy=SharedTraining(3, 8192, 3072, 2048))
        text = json.dumps(config)
        self.assertNotIn("HTTPS_PROXY", text)
        self.assertNotIn("GRADLAB_CONTROL_R2_ACCESS_KEY_ID", text)
        for key in "abc":
            self.assertIn("${{ secrets." + secret_ref(f"attempt-{key * 16}") + " }}", text)

    def test_distillation_mount_is_bound_to_a_local_digest(self) -> None:
        digest = "a" * 64
        config = render_task_config(self.task(distillation_input_id=digest))
        self.assertIn(
            f"/var/lib/gradlab/distillation-cache/{digest}:/distillation-input",
            config["volumes"],
        )
        self.assertIn("GRADLAB_DISTILLATION_INPUT=/distillation-input", config["env"])
        with self.assertRaisesRegex(ValueError, "SHA-256 ID"):
            render_task_config(self.task(distillation_input_id="../host"))

    def test_task_rejects_inline_secret_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "names only"):
            self.task(secret_env=["WANDB_API_KEY=inline-value"]).validate()
        with self.assertRaisesRegex(ValueError, "must use secret_env"):
            self.task(plain_env={"WANDB_API_KEY": "inline-value"}).validate()

    def test_worker_capability_uses_an_individual_secret_reference(self) -> None:
        reference = "GRADLAB_VAULT_SESSION_" + "A" * 32
        task = self.task(secret_bindings={"HTTP_PROXY": reference, "HTTPS_PROXY": reference})
        config = render_task_config(task)
        self.assertIn("HTTP_PROXY=${{ secrets." + reference + " }}", config["env"])
        self.assertIn("HTTPS_PROXY=${{ secrets." + reference + " }}", config["env"])
        self.assertNotIn("agv_", json.dumps(config))
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.task(secret_bindings={"MODAL_ENVIRONMENT": reference}).validate()

    def test_task_rejects_names_longer_than_dstack_limit(self) -> None:
        self.task(task_name="r" * 41).validate()
        with self.assertRaisesRegex(ValueError, "DNS-style name"):
            self.task(task_name="r" * 42).validate()
        with self.assertRaisesRegex(ValueError, "DNS-style name"):
            self.task(task_name="1-invalid").validate()

    def test_spot_requires_both_price_and_total_cost(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires --max-price"):
            self.compute(kind="spot", target="aws").validate()
        compute = self.compute(
            kind="spot",
            target="aws",
            max_price=1.0,
            max_cost_usd=2.0,
            max_duration_seconds=10 * 3600,
        )
        config = render_task_config(self.task(compute=compute))
        self.assertEqual(config["spot_policy"], "spot")
        self.assertEqual(config["max_price"], 1.0)
        self.assertEqual(config["max_duration"], "2h")

    def test_on_demand_requires_explicit_permission(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires --allow-on-demand"):
            self.compute(
                kind="on-demand",
                max_price=1.0,
                max_cost_usd=10.0,
            ).validate()

    def test_paid_compute_keeps_the_time_and_cost_ceiling_with_no_duration_argument(self) -> None:
        for cost, hours in ((3.0, 3), (100.0, 48)):
            with self.subTest(cost=cost):
                compute = self.compute(
                    kind="spot", max_price=1.0, max_cost_usd=cost, max_duration_seconds=None,
                )
                self.assertEqual(compute.bounded_duration_seconds, hours * 3600)

    def test_auto_without_budget_waits_for_local_capacity(self) -> None:
        config = render_task_config(self.task(compute=self.compute(kind="auto")))
        self.assertEqual(config["fleets"], ["local-gpu"])
        self.assertEqual(config["creation_policy"], "reuse")

    def test_auto_with_budget_prefers_reuse_and_allows_bounded_spot(self) -> None:
        config = render_task_config(
            self.task(
                compute=self.compute(
                    kind="auto",
                    max_price=1.0,
                    max_cost_usd=3.0,
                ),
            )
        )
        self.assertEqual(config["creation_policy"], "reuse-or-create")
        self.assertEqual(config["spot_policy"], "spot")
        self.assertEqual(config["fleets"], ["local-gpu"])
        self.assertEqual(config["max_duration"], "3h")

    def test_auto_selection_uses_idle_local_fleet_before_spot(self) -> None:
        backend = DstackBackend(
            project="research",
            server_url="http://127.0.0.1:3000",
            token="token",
            environment={},
        )
        request = self.compute(
            kind="auto",
            max_price=1.0,
            max_cost_usd=3.0,
        )
        with (
            mock.patch.object(backend, "preflight"),
            mock.patch.object(
                backend,
                "_command",
                return_value=subprocess.CompletedProcess(
                    ["dstack", "offer"],
                    0,
                    json.dumps(
                        {
                            "offers": [
                                {
                                    "backend": "ssh",
                                    "availability": "idle",
                                    "price": 0.0,
                                }
                            ]
                        }
                    ),
                    "",
                ),
            ),
        ):
            selected, offer = backend.select_compute(request)
        self.assertEqual(selected.kind, "local")
        self.assertEqual(selected.target, "local-gpu")
        self.assertEqual(offer["backend"], "ssh")

    def test_auto_selection_falls_back_to_bounded_spot_when_local_fleet_is_busy(self) -> None:
        backend = DstackBackend(
            project="research",
            server_url="http://127.0.0.1:3000",
            token="token",
            environment={},
        )
        request = self.compute(
            kind="auto",
            max_price=1.0,
            max_cost_usd=3.0,
        )
        with (
            mock.patch.object(backend, "preflight"),
            mock.patch.object(
                backend,
                "_command",
                return_value=subprocess.CompletedProcess(
                    ["dstack", "offer"],
                    0,
                    json.dumps({"offers": [{"availability": "busy"}]}),
                    "",
                ),
            ),
        ):
            selected, offer = backend.select_compute(request)
        self.assertEqual(selected.kind, "spot")
        self.assertIsNone(selected.target)
        self.assertIsNone(offer)

    def test_fleet_is_one_unsplit_ssh_host(self) -> None:
        config = render_fleet_config(
            name="local-gpu",
            hostname="gpu-host.internal",
            user="operator",
            identity_file="~/.ssh/operator-key",
        )
        self.assertEqual(config["blocks"], 1)
        self.assertEqual(config["ssh_config"]["hosts"], ["gpu-host.internal"])

    def test_backend_requires_explicit_coordinator_project(self) -> None:
        with self.assertRaisesRegex(ValueError, "selected coordinator project"):
            DstackBackend(
                project="",
                server_url="http://127.0.0.1:3000",
                token="token",
                environment={"DSTACK_PROJECT": "ambient-project"},
            )

    def test_explicit_coordinator_metadata_overwrites_ambient_routing(self) -> None:
        backend = DstackBackend(
            project="bound-project",
            server_url="http://127.0.0.1:3002",
            token="bound-token",
            environment={
                "DSTACK_PROJECT": "ambient-project",
                "DSTACK_SERVER_URL": "http://127.0.0.1:3999",
                "DSTACK_TOKEN": "ambient-token",
            },
        )

        self.assertEqual(backend.project, "bound-project")
        self.assertEqual(backend.server_url, "http://127.0.0.1:3002")
        self.assertEqual(backend.environment["DSTACK_PROJECT"], "bound-project")
        self.assertEqual(backend.environment["DSTACK_SERVER_URL"], "http://127.0.0.1:3002")
        self.assertEqual(backend.environment["DSTACK_TOKEN"], "bound-token")

    @mock.patch("gradlab.dstack_backend.urllib.request.urlopen")
    @mock.patch("gradlab.dstack_backend.shutil.which", return_value="/bin/dstack")
    @mock.patch("gradlab.dstack_backend.subprocess.run")
    def test_submit_checks_version_and_sends_yaml_on_stdin(
        self,
        run,
        _which,
        urlopen,
    ) -> None:
        run.side_effect = [
            subprocess.CompletedProcess(["dstack", "-v"], 0, DSTACK_VERSION + "\n", ""),
            subprocess.CompletedProcess(["dstack", "ps"], 0, '{"runs": []}\n', ""),
            subprocess.CompletedProcess(["dstack", "apply"], 0, "submitted\n", ""),
        ]
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = b"{}"
        urlopen.return_value = response
        backend = DstackBackend(
            project="research",
            server_url="http://127.0.0.1:3000",
            token="secret",
            environment={
                "PATH": "/bin",
                "DSTACK_PROJECT": "research",
                "DSTACK_SERVER_URL": "http://127.0.0.1:3000",
                "DSTACK_TOKEN": "secret",
                "GRADLAB_CONTROL_R2_ACCESS_KEY_ID": "access-key",
                "GRADLAB_CONTROL_R2_SECRET_ACCESS_KEY": "secret-key",
            },
        )
        request = self.task()
        task = backend.submit(request)
        self.assertEqual(task.name, request.task_name)
        submitted = run.call_args_list[2]
        self.assertIn("on_events:", submitted.kwargs["input"])
        self.assertNotIn("DSTACK_TOKEN", submitted.kwargs["input"])

    @mock.patch("gradlab.dstack_backend.shutil.which", return_value="/bin/dstack")
    @mock.patch("gradlab.dstack_backend.subprocess.run")
    def test_preflight_authenticates_to_the_live_server(self, run, _which) -> None:
        run.side_effect = [
            subprocess.CompletedProcess(["dstack", "-v"], 0, DSTACK_VERSION + "\n", ""),
            subprocess.CompletedProcess(["dstack", "ps"], 0, '{"runs": []}\n', ""),
        ]
        backend = DstackBackend(
            project="research",
            server_url="http://127.0.0.1:3000",
            token="admin-token",
            environment={
                "PATH": "/bin",
                "DSTACK_PROJECT": "research",
                "DSTACK_SERVER_URL": "http://127.0.0.1:3000",
                "DSTACK_TOKEN": "admin-token",
            },
        )

        backend.preflight()

        self.assertEqual(
            run.call_args_list[1].args[0],
            ["dstack", "ps", "--project", "research", "--all", "--json"],
        )

    @mock.patch("gradlab.dstack_backend.urllib.request.urlopen")
    @mock.patch("gradlab.dstack_backend.shutil.which", return_value="/bin/dstack")
    @mock.patch("gradlab.dstack_backend.subprocess.run")
    def test_sync_project_secrets_uses_authenticated_server_api(
        self,
        run,
        _which,
        urlopen,
    ) -> None:
        run.return_value = subprocess.CompletedProcess(
            ["dstack", "-v"],
            0,
            DSTACK_VERSION + "\n",
            "",
        )
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = b"{}"
        urlopen.return_value = response
        backend = DstackBackend(
            project="research",
            server_url="http://127.0.0.1:3000",
            token="admin-token",
            environment={
                "PATH": "/bin",
                "DSTACK_PROJECT": "research",
                "DSTACK_SERVER_URL": "http://127.0.0.1:3000",
                "DSTACK_TOKEN": "admin-token",
                "WANDB_API_KEY": "credential-value",
            },
        )

        backend.sync_project_secrets(["WANDB_API_KEY"])

        request = urlopen.call_args.args[0]
        self.assertEqual(
            json.loads(request.data),
            {"name": "WANDB_API_KEY", "value": "credential-value"},
        )
        self.assertEqual(request.headers["Authorization"], "Bearer admin-token")
        self.assertEqual(request.headers["X-api-version"], DSTACK_VERSION)

    @mock.patch("gradlab.dstack_backend.subprocess.run")
    def test_status_reads_json(self, run) -> None:
        run.return_value = subprocess.CompletedProcess(
            ["dstack", "ps"],
            0,
            json.dumps(
                {
                    "runs": [
                        {
                            "run_name": None,
                            "submitted_at": "2026-07-24T12:00:00Z",
                            "status": "terminated",
                            "run_spec": {"configuration": {"name": "run-one"}},
                        },
                        {
                            "run_name": None,
                            "submitted_at": "2026-07-24T13:00:00Z",
                            "status": "running",
                            "run_spec": {"configuration": {"name": "run-one"}},
                        },
                    ]
                }
            ),
            "",
        )
        backend = DstackBackend(
            project="research",
            server_url="http://127.0.0.1:3000",
            token="token",
            environment={},
        )
        self.assertEqual(backend.status("run-one").status, "running")

    @mock.patch("gradlab.dstack_backend.subprocess.run")
    def test_reservations_count_assigned_and_waiting_training_tasks(self, run) -> None:
        def row(name, status, assigned=None, targets=None):
            return {
                "status": status,
                "fleet": {"name": assigned} if assigned is not None else None,
                "run_spec": {"configuration": {
                    "name": name, "fleets": targets,
                }},
            }

        rows = [
            row("gradlab-" + "a" * 32, "running", assigned="local"),
            row("gradlab-" + "b" * 32, "pending", targets=[{"project": None, "name": "local"}]),
            row("gradlab-" + "c" * 32, "running", assigned="other"),
            row("gradlab-" + "d" * 32, "terminated", assigned="local"),
            row("gradlab-" + "e" * 32, "pending", targets=[{"project": "other", "name": "local"}]),
            row("other-task", "running", assigned="local"),
        ]
        output = "A new version of dstack is available: 0.21.0\n\n" + json.dumps({"runs": rows})
        run.return_value = subprocess.CompletedProcess([], 0, output, "")
        backend = DstackBackend(
            project="research", server_url="http://127.0.0.1:3000",
            token="synthetic-placeholder", environment={},
        )

        self.assertEqual(backend.active_training_reservations("local"), 2)
        self.assertEqual(run.call_args.args[0], ["dstack", "ps", "--project", "research", "--json"])
        self.assertEqual(run.call_args.kwargs["timeout"], 30)

    @mock.patch("gradlab.dstack_backend.subprocess.run")
    def test_reservations_refuse_truncation_and_ambiguous_fleet(self, run) -> None:
        row = {
            "status": "pending",
            "run_spec": {"configuration": {"name": "gradlab-" + "a" * 32}},
        }
        backend = DstackBackend(
            project="research", server_url="http://127.0.0.1:3000",
            token="synthetic-placeholder", environment={},
        )
        for rows, message in (([row] * 100, "complete active-run inventory"),
                              ([row], "no confirmed fleet target")):
            with self.subTest(message=message):
                run.return_value = subprocess.CompletedProcess([], 0, json.dumps({"runs": rows}), "")
                with self.assertRaisesRegex(ValueError, message):
                    backend.active_training_reservations("local")

    @mock.patch("gradlab.dstack_backend.subprocess.run")
    def test_status_rejects_noncurrent_name_and_state_aliases(self, run) -> None:
        run.return_value = subprocess.CompletedProcess(
            ["dstack", "ps"],
            0,
            json.dumps(
                {
                    "runs": [
                        {
                            "name": "run-one",
                            "state": "running",
                            "submitted_at": "2026-07-24T13:00:00Z",
                        }
                    ]
                }
            ),
            "",
        )

        with self.assertRaisesRegex(ValueError, "run_spec.configuration"):
            DstackBackend(
                project="research",
                server_url="http://127.0.0.1:3000",
                token="token",
                environment={},
            ).status("run-one")


if __name__ == "__main__":
    unittest.main()
