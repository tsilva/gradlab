from __future__ import annotations

import argparse
from dataclasses import replace
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gradlab.benchmark import main as benchmark_main, validate_benchmark_results
from gradlab.benchmark_profiles import (
    _assert_ppo_backend_equivalence,
    build_benchmark_commands,
    find_benchmark_profile,
    load_benchmark_profile,
    load_benchmark_profiles,
)
from gradlab.main import COMMANDS
from gradlab.metric_store import MetricStore, metric_store_path
from experiments.scripts.benchmarks.benchmark_env_sps import benchmark_config


class BenchmarkProfileTests(unittest.TestCase):
    @staticmethod
    def _train_loop_comparison_profile():
        # Exercise the generic comparison machinery without a retired launch recipe.
        base = find_benchmark_profile("train-loop-throughput-mario-l11")
        payload = {
            **base.payload,
            "kind": "train_loop_comparison",
            "baseline_recipe_file": base.payload["recipe_file"],
            "candidate_recipe_file": base.payload["recipe_file"],
            "repeats": 2,
            "max_candidate_slowdown": 0.10,
        }
        payload.pop("recipe_file")
        payload.pop("run_name", None)
        return replace(base, payload=payload)

    def test_mario_env_throughput_benchmark_always_requests_all_info(self) -> None:
        config = benchmark_config(
            argparse.Namespace(
                env_provider="env-supermariobrosnes-turbo-emu",
                game="SuperMarioBros-Nes-v0",
                state="Level1-1",
                envs=16,
            )
        )

        self.assertEqual(config.env_args["info_filter"], "all")

    def test_checked_in_benchmark_profiles_validate(self) -> None:
        profiles = load_benchmark_profiles()

        self.assertEqual(len(profiles), 4)
        self.assertEqual(
            sorted(profile.name for profile in profiles),
            [
                "local-smoke-mario-l11",
                "mario-env-throughput-l11",
                "ppo-backend-throughput-gate",
                "train-loop-throughput-mario-l11",
            ],
        )
        self.assertTrue(all(profile.path.suffix == ".yaml" for profile in profiles))

    def test_checked_in_benchmark_profiles_are_yaml_not_json(self) -> None:
        benchmark_files = sorted(Path("experiments/benchmarks").rglob("*"))
        json_profiles = [
            path
            for path in benchmark_files
            if path.suffix == ".json" and path.parent.name in {"benchmarks", "profiles"}
        ]
        self.assertEqual(json_profiles, [])

    def test_benchmark_profile_loader_rejects_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text('{"name":"bad","kind":"local_smoke"}\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "must be YAML"):
                load_benchmark_profile(path)

    def test_env_throughput_profile_rejects_state_none_without_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(
                """
schema_version: 1
name: bad
kind: env_throughput
env_provider: env-supermariobrosnes-turbo-emu
game: SuperMarioBros-Nes-v0
state: State.NONE
modes: [fast]
envs: [1]
steps: 10
warmup: 1
""",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "actual saved state"):
                load_benchmark_profile(path)

    def test_benchmark_profile_rejects_non_executable_gate_vocabulary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(
                """
schema_version: 1
name: bad
kind: env_throughput
env_provider: env-supermariobrosnes-turbo-emu
game: SuperMarioBros-Nes-v0
state: Level1-1
envs: [1]
modes: [compare]
steps: 10
warmup: 1
gates: {}
""",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "executable kind-specific gate fields"):
                load_benchmark_profile(path)

    def test_benchmark_profile_rejects_unknown_kind_field(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(
                """
schema_version: 1
name: bad
kind: env_throughput
env_provider: env-supermariobrosnes-turbo-emu
game: SuperMarioBros-Nes-v0
state: Level1-1
modes: [compare]
envs: [1]
steps: 10
warmup: 1
max_runtime_overhead: 0.05
timstepz: 10
""",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "unknown field.*timstepz"):
                load_benchmark_profile(path)

    def test_local_smoke_keeps_its_bounded_recipe_overrides(self) -> None:
        profile = find_benchmark_profile("local-smoke-mario-l11")
        command = build_benchmark_commands(profile)[0]
        overrides = [command.argv[i + 1] for i, arg in enumerate(command.argv) if arg == "--set"]
        self.assertEqual(overrides, profile.payload["recipe_overrides"])
        self.assertIn("train.timesteps=512", overrides)
        self.assertIn("train.checkpoint_candidates=null", overrides)

    def test_local_smoke_uses_dstack_local_compute(self) -> None:
        profile = find_benchmark_profile("local-smoke-mario-l11")
        commands = build_benchmark_commands(profile)

        self.assertEqual(
            [command.label for command in commands],
            ["train-local-smoke"],
        )
        self.assertEqual(
            commands[0].argv[:3],
            ("gradlab", "experiment", "launch"),
        )
        self.assertIn("--compute", commands[0].argv)
        self.assertEqual(
            commands[0].argv[commands[0].argv.index("--compute") + 1],
            "local",
        )
        self.assertNotIn("--target", commands[0].argv)
        self.assertIn("--max-duration", commands[0].argv)
        self.assertIn("--json", commands[0].argv)
        self.assertEqual(commands[0].argv[commands[0].argv.index("--seed") + 1], "123")

        from gradlab.experiment_cli import build_parser as build_experiment_parser

        parsed = build_experiment_parser().parse_args(list(commands[0].argv[2:]))
        self.assertEqual(parsed.command, "launch")
        self.assertEqual(parsed.compute, "local")
        self.assertIsNone(parsed.target)
        self.assertTrue(parsed.json)

    def test_env_throughput_generates_mode_env_matrix(self) -> None:
        profile = find_benchmark_profile("mario-env-throughput-l11")
        commands = build_benchmark_commands(profile)

        self.assertEqual(
            [command.label for command in commands],
            ["compare-1env", "compare-16env", "compare-32env"],
        )
        for command in commands:
            self.assertIn("experiments/scripts/benchmarks/benchmark_env_sps.py", command.argv)
            self.assertIn("env-supermariobrosnes-turbo-emu", command.argv)
            self.assertIn("Level1-1", command.argv)
            self.assertEqual(command.env, {"STABLE_RETRO_DISABLE_AUDIO": "1"})
            self.assertEqual(command.argv[command.argv.index("--max-overhead") + 1], "0.05")

    def test_benchmark_train_config_rejects_unknown_field(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(
                """
schema_version: 1
name: bad
kind: train_loop_throughput
goal_file: experiments/goals/SuperMarioBros-Nes-v0/Level1-1/_goal.yaml
recipe_file: experiments/goals/SuperMarioBros-Nes-v0/Level1-1/recipes/ppo_sil.yaml
recipe_overrides:
- train.backend.config.timstepz=512
required_metrics: [train/throughput/rate]
""",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "unexpected fields.*timstepz"):
                load_benchmark_profile(path)

    def test_train_benchmark_rejects_unknown_required_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(
                """
schema_version: 1
name: bad
kind: train_loop_throughput
goal_file: experiments/goals/SuperMarioBros-Nes-v0/Level1-1/_goal.yaml
recipe_file: experiments/goals/SuperMarioBros-Nes-v0/Level1-1/recipes/ppo_sil.yaml
required_metrics: [train/throughput/not_real]
""",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "unknown metric name"):
                load_benchmark_profile(path)

    def test_train_benchmark_derives_current_core_config_from_recipe(self) -> None:
        profile = find_benchmark_profile("train-loop-throughput-mario-l11")
        self.assertIn("goal_file", profile.payload)
        self.assertIn("recipe_file", profile.payload)
        self.assertNotIn("train_config", profile.payload)
        command = build_benchmark_commands(profile)[0]
        self.assertEqual(
            command.argv[-4:],
            ("--train-config-json", "/dev/stdin", "--execution-mode", "supervised"),
        )
        self.assertIsNotNone(command.stdin)
        train_config = json.loads(command.stdin)
        self.assertEqual(train_config["training_backend"]["id"], "gradlab.ppo")
        self.assertEqual(
            train_config["training_backend"]["config"]["execution_profile"], "sb3-parity"
        )
        self.assertEqual(train_config["checkpoint_eval_backend"], "none")
        self.assertNotIn("checkpoint_eval_stages", train_config)
        self.assertIsNone(train_config["early_stop"])
        self.assertEqual(train_config["post_train_eval_episodes"], 0)
        self.assertNotIn("wandb", train_config)
        self.assertEqual(train_config["wandb_mode"], "disabled")
        self.assertEqual(train_config["seed"], 123)

    def test_train_loop_comparison_uses_ab_ba_order_and_algorithm_neutral_config(self) -> None:
        profile = self._train_loop_comparison_profile()
        commands = build_benchmark_commands(profile)

        self.assertEqual(
            [command.label for command in commands],
            ["baseline-1", "candidate-1", "candidate-2", "baseline-2"],
        )
        candidate = json.loads(commands[1].stdin or "{}")
        baseline = json.loads(commands[0].stdin or "{}")
        self.assertEqual(candidate["training_backend"], baseline["training_backend"])
        self.assertEqual(candidate["task"], baseline["task"])

    def test_ppo_backend_equivalence_preserves_nonempty_checkpoint_schedule_difference(self) -> None:
        baseline = {"training_backend": {"id": "sb3.ppo", "config": {}}}
        candidate = {
            "training_backend": {
                "id": "gradlab.ppo", "config": {"checkpoint_update_steps": [8192]},
            },
        }
        with self.assertRaisesRegex(ValueError, "differ beyond backend identity"):
            _assert_ppo_backend_equivalence(baseline, candidate, label="checkpoint schedule")

    def test_ppo_backend_gate_uses_five_pairs_and_equivalent_production_shapes(self) -> None:
        profile = find_benchmark_profile("ppo-backend-throughput-gate")
        commands = build_benchmark_commands(profile)

        self.assertEqual(len(commands), 30)
        self.assertEqual(
            [command.label for command in commands[:6]],
            [
                "mario-baseline-1",
                "mario-candidate-1",
                "mario-candidate-2",
                "mario-baseline-2",
                "mario-baseline-3",
                "mario-candidate-3",
            ],
        )
        expected_shapes = {
            "mario": (16, 512, 512, 10),
            "breakout": (64, 128, 512, 4),
            "vizdoom": (32, 128, 256, 4),
        }
        for case_name, shape in expected_shapes.items():
            baseline_command = next(
                command
                for command in commands
                if command.label == f"{case_name}-baseline-1"
            )
            candidate_command = next(
                command
                for command in commands
                if command.label == f"{case_name}-candidate-1"
            )
            baseline = json.loads(baseline_command.stdin or "{}")
            candidate = json.loads(candidate_command.stdin or "{}")
            baseline_backend = baseline["training_backend"]
            candidate_backend = candidate["training_backend"]
            self.assertEqual(baseline_backend["id"], "sb3.ppo")
            self.assertEqual(candidate_backend["id"], "gradlab.ppo")
            self.assertEqual(candidate_backend["config"]["precision"], "fp32")
            self.assertEqual(
                candidate_backend["config"]["execution_profile"],
                "max-throughput",
            )
            candidate_config = dict(candidate_backend["config"])
            candidate_config.pop("precision")
            candidate_config.pop("execution_profile")
            self.assertEqual(candidate_config.pop("checkpoint_update_steps"), [])
            self.assertEqual(candidate_config, baseline_backend["config"])
            self.assertEqual(
                (
                    baseline["n_envs"],
                    baseline_backend["config"]["n_steps"],
                    baseline_backend["config"]["batch_size"],
                    baseline_backend["config"]["n_epochs"],
                ),
                shape,
            )

    def test_queue_backed_benchmark_commands_resolve_goal_from_recipe(self) -> None:
        command = build_benchmark_commands(find_benchmark_profile("local-smoke-mario-l11"))[0]
        self.assertNotIn("--goal-file", command.argv)
        self.assertIn("--recipe-file", command.argv)

    def test_local_smoke_result_gate_requires_successful_terminal_jobs(self) -> None:
        profile = find_benchmark_profile("local-smoke-mario-l11")
        commands = build_benchmark_commands(profile)
        result = {
            "label": "train-local-smoke",
            "returncode": 0,
            "stdout": json.dumps({"wait": {"reached": True}, "jobs": [{"status": "failed"}]}),
        }

        validation = validate_benchmark_results(profile, commands, [result])

        self.assertFalse(validation["passed"])
        self.assertIn("not all successful", validation["issues"][0])

    def test_env_throughput_result_gate_rejects_excess_overhead(self) -> None:
        profile = find_benchmark_profile("mario-env-throughput-l11")
        commands = build_benchmark_commands(profile)
        results = [
            {
                "label": command.label,
                "returncode": 0,
                "stdout": json.dumps(
                    {
                        "mode": "compare",
                        "envs": int(command.argv[command.argv.index("--envs") + 1]),
                        "results": {},
                        "runtime_overhead_fraction": 0.06,
                        "overhead_gate_passed": False,
                    }
                ),
            }
            for command in commands
        ]

        validation = validate_benchmark_results(profile, commands, results)

        self.assertFalse(validation["passed"])
        self.assertEqual(len(validation["issues"]), 3)

    def test_train_loop_result_gate_requires_declared_metrics(self) -> None:
        profile = find_benchmark_profile("train-loop-throughput-mario-l11")
        command = build_benchmark_commands(profile)[0]
        with tempfile.TemporaryDirectory() as tmp:
            config = json.loads(command.stdin or "{}")
            config["runs_dir"] = tmp
            command = replace(command, stdin=json.dumps(config))
            store = MetricStore(metric_store_path(Path(tmp) / config["run_name"]))
            store.init()
            store.append_metrics(
                {name: 1.0 for name in profile.payload["required_metrics"]},
                step=1,
                source="test",
                publish=False,
            )
            result = {"label": "train", "returncode": 0, "stdout": ""}

            validation = validate_benchmark_results(profile, [command], [result])

        self.assertTrue(validation["passed"])
        self.assertEqual(
            sorted(validation["evidence"]["metrics"]),
            sorted(profile.payload["required_metrics"]),
        )

    def test_train_loop_comparison_gates_candidate_slowdown(self) -> None:
        profile = self._train_loop_comparison_profile()
        commands = build_benchmark_commands(profile)
        prepared = []
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for command in commands:
                config = json.loads(command.stdin or "{}")
                config["runs_dir"] = tmp
                prepared_command = replace(command, stdin=json.dumps(config))
                prepared.append(prepared_command)
                store = MetricStore(metric_store_path(Path(tmp) / config["run_name"]))
                store.init()
                is_candidate = command.label.startswith("candidate-")
                payload = {
                    "train/throughput/rate": 95.0 if is_candidate else 100.0,
                }
                if is_candidate:
                    payload.update(
                        {
                            "train/curriculum/transitions/fraction": 0.2,
                            "train/curriculum/capture/count": 1.0,
                        }
                    )
                store.append_metrics(payload, step=1, source="test", publish=False)
                results.append({"label": command.label, "returncode": 0, "stdout": ""})

            validation = validate_benchmark_results(profile, prepared, results)

        self.assertTrue(validation["passed"])
        self.assertAlmostEqual(
            validation["evidence"]["comparison"]["candidate_slowdown_fraction"],
            0.05,
        )

    def test_ppo_backend_gate_uses_offline_history_after_warmup(self) -> None:
        profile = find_benchmark_profile("ppo-backend-throughput-gate")
        commands = build_benchmark_commands(profile)
        prepared = []
        results = []
        candidate_fps = {"mario": 130.0, "breakout": 125.0, "vizdoom": 125.0}
        with tempfile.TemporaryDirectory() as tmp:
            for command in commands:
                config = json.loads(command.stdin or "{}")
                config["runs_dir"] = tmp
                prepared_command = replace(command, stdin=json.dumps(config))
                prepared.append(prepared_command)
                store = MetricStore(metric_store_path(Path(tmp) / config["run_name"]))
                store.init()
                case_name = command.label.split("-", 1)[0]
                variant = "candidate" if "-candidate-" in command.label else "baseline"
                fps = candidate_fps[case_name] if variant == "candidate" else 100.0
                for step, value in enumerate((1.0, 2.0, fps, fps), start=1):
                    payload = {
                        metric: value
                        for metric in profile.payload["required_metrics"]
                    }
                    store.append_metrics(
                        payload,
                        step=step,
                        source="train",
                        publish=False,
                    )
                results.append({"label": command.label, "returncode": 0, "stdout": ""})

            validation = validate_benchmark_results(profile, prepared, results)

        self.assertTrue(validation["passed"], validation["issues"])
        comparison = validation["evidence"]["comparison"]
        self.assertGreaterEqual(comparison["geometric_mean_speedup"], 1.25)
        first = validation["evidence"]["samples"][0]
        self.assertEqual(first["warmup_iterations"], 2)
        self.assertEqual(first["loop_rate_measured_median"], 100.0)
        self.assertEqual(
            {sample["status"] for sample in first["loop_rate_history"]},
            {"local_only"},
        )

    def test_benchmark_is_registered_on_unified_cli(self) -> None:
        self.assertIn("benchmark", COMMANDS)

    def test_benchmark_list_json_cli(self) -> None:
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            exit_code = benchmark_main(["list", "--json"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertIn("mario-env-throughput-l11", {row["name"] for row in payload})

    def test_benchmark_show_emits_installed_cli_commands(self) -> None:
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            exit_code = benchmark_main(["show", "local-smoke-mario-l11"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertNotIn("execution_mode", payload)
        self.assertEqual(
            payload["commands"][0]["argv"][:3],
            ["gradlab", "experiment", "launch"],
        )


if __name__ == "__main__":
    unittest.main()
