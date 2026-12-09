"""Distill Mario specialists from frozen, level-start trajectories.

Run with the checkout's locked environment. The output directory holds pinned
teacher identities, memory-mapped training shards, development metrics, and the
student's tensor-only checkpoint. Results compare isolated starts. To evaluate a
saved student, supply its weights with --evaluate and the original recording
manifest's directory with --dataset. The manifest pins the teacher revisions.
Use --all-levels to collect from all 32 stages.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gradlab.action_contract import action_contract_meanings, assert_action_contract_compatible
from gradlab.env import make_eval_vec_env, resolve_env_config
from gradlab.env_metadata import env_config_from_config_dict
from gradlab.env_registry import environment_spec
from gradlab.eval_metrics import (
    drain_episode_records,
    episode_is_complete,
    episode_result_from_record,
)
from gradlab.model_sources import download_huggingface_model_source
from gradlab.policy_bundle import evaluation_contract
from gradlab.policy_execution import verify_policy_execution_contract
from gradlab.policy_models import load_policy_model
from gradlab.policy_registry import resolve_policy_algorithm
from gradlab.policy_runtime import bind_policy_action_space
from gradlab.rom_runtime import bind_rom_path
from gradlab.trusted_inputs import stage_model_input, verify_staged_model


LEVELS = tuple(f"Level1-{index}" for index in range(1, 5))
ALL_LEVELS = tuple(f"Level{world}-{stage}" for world in range(1, 9) for stage in range(1, 5))
OWNER = "tsilva"
GAME = "SuperMarioBros-Nes-v0"


def report(**row: Any) -> None:
    print(json.dumps(row), flush=True)


def pixels(observation: Any) -> np.ndarray:
    image = np.asarray(observation["image"] if isinstance(observation, Mapping) else observation)
    if image.ndim != 4 or image.dtype != np.uint8:
        raise ValueError(f"expected batched uint8 CHW images, got {image.shape} {image.dtype}")
    return image


@dataclass
class Teacher:
    level: str
    model: Any
    config: Any
    rom: Any
    saved_actions: Mapping[str, Any]
    watchdog: int
    identity: dict[str, Any]
    actions: tuple[str, ...] = ()

    @torch.inference_mode()
    def distribution(self, obs: Any) -> torch.Tensor:
        policy = self.model.policy
        tensor, _ = policy.obs_to_tensor(obs)
        dist = policy.get_distribution(tensor).distribution
        if not isinstance(dist, torch.distributions.Categorical):
            raise ValueError(f"{self.level} requires a categorical controller distribution")
        return dist.probs


def load_teacher(
    level: str, root: Path, rom_path: Path, device: str, *, revision: str | None = None
) -> Teacher:
    ref = f"hf://{OWNER}/{GAME}_{level}"
    resolved = download_huggingface_model_source(ref, root=root, revision=revision)
    bundle = resolved.bundle
    if bundle is None or bundle.revision is None:
        raise ValueError(f"{ref} did not resolve to a verified immutable checkpoint")
    recorded = evaluation_contract(bundle.recipe)
    config = resolve_env_config(env_config_from_config_dict(recorded["environment"]))
    if config.state != level or config.game != GAME or recorded["action_sampling"] != "stochastic":
        raise ValueError(f"{ref} does not describe the expected level-start evaluation")
    rom = bind_rom_path(recorded["asset"], rom_path)
    model_input = stage_model_input(
        bundle.checkpoint_path, source_identity=f"{ref}@{bundle.revision}"
    )
    try:
        with verify_staged_model(model_input) as approved:
            model = load_policy_model(
                approved,
                device=device,
                algorithm_id=resolve_policy_algorithm(bundle.model["policy"]),
            )
    except BaseException:
        model_input.cleanup()
        raise
    model.policy.set_training_mode(False)
    action_contract = bundle.model["provenance"]["training_metadata"]["action_contract"]
    identity = {
        "ref": ref,
        "revision": bundle.revision,
        "checkpoint_sha256": bundle.checkpoint_sha256,
        "recipe_sha256": bundle.recipe_sha256,
    }
    report(phase="teacher", level=level, **identity)
    return Teacher(
        level,
        model,
        config,
        rom,
        action_contract,
        int(recorded["watchdog_steps"]),
        identity,
        action_contract_meanings(action_contract),
    )


def rollouts(
    teacher: Teacher,
    policy: Callable[[Any], torch.Tensor],
    *,
    lanes: int,
    seed: int,
    record: bool = False,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]], int]:
    """Run one fresh episode per lane and optionally retain cleared episodes."""
    env = make_eval_vec_env(teacher.config, n_envs=lanes, seed=seed, rom_binding=teacher.rom)
    semantics = environment_spec(teacher.config.env_provider, teacher.config.game).eval_semantics
    frames, choices = [], []
    clears = np.zeros(lanes, dtype=bool)
    lengths = np.zeros(lanes, dtype=np.int32)
    waiting = np.ones(lanes, dtype=bool)
    torch.manual_seed(seed)
    try:
        runtime_contract = env.runtime.action_contract
        assert_action_contract_compatible(teacher.saved_actions, runtime_contract)
        actions = action_contract_meanings(runtime_contract)
        if not actions or env.action_space.n != len(actions) or env.action_space.start != 0:
            raise ValueError("expected a discrete zero-based controller vocabulary")
        if teacher.actions and teacher.actions != actions:
            raise ValueError("runtime controller vocabulary changed")
        teacher.actions = actions
        bind_policy_action_space(teacher.model, env.action_space, runtime_contract)
        verify_policy_execution_contract(teacher.model, env)
        env.seed(seed)
        observation = env.reset()
        for step in range(1, teacher.watchdog + 1):
            distribution = policy(observation)
            if distribution.shape != (lanes, len(actions)):
                raise ValueError("policy output does not match the controller vocabulary")
            if record:
                frames.append(pixels(observation).copy())
                choices.append(distribution.cpu().numpy().astype(np.float16))
            observation, _, _, infos = env.step(
                torch.multinomial(distribution, 1).squeeze(1).cpu().numpy()
            )
            for boundary in drain_episode_records(env):
                lane = int(boundary.lane)
                if waiting[lane]:
                    clears[lane] = episode_is_complete(
                        episode_result_from_record(
                            boundary,
                            semantics=semantics,
                            terminal_info=infos[lane],
                        )
                    )
                    lengths[lane] = step
                    waiting[lane] = False
            if not waiting.any():
                break
        if waiting.any():
            raise RuntimeError(
                f"{teacher.level}: {int(waiting.sum())} lanes expired without an episode boundary"
            )
    finally:
        env.close()
    retained = (
        [
            (
                np.stack([frame[lane] for frame in frames[: lengths[lane]]]),
                np.stack([choice[lane] for choice in choices[: lengths[lane]]]),
            )
            for lane in np.flatnonzero(clears)
        ]
        if record
        else []
    )
    return clears, retained, int(lengths.sum())


class Student(nn.Module):
    """One actor with a common image encoder and a level condition."""

    def __init__(
        self, shape: tuple[int, ...], action_count: int, level_count: int = len(LEVELS)
    ) -> None:
        super().__init__()
        self.level_count = level_count
        self.encoder = nn.Sequential(
            nn.Conv2d(shape[0], 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            width = self.encoder(torch.zeros(1, *shape)).shape[1]
        self.actor = nn.Sequential(
            nn.Linear(width + level_count, 512), nn.ReLU(), nn.Linear(512, action_count)
        )

    def forward(self, images: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images.float() / 255)
        return self.actor(torch.cat((features, F.one_hot(levels, self.level_count)), dim=1))


def local_actions(evidence: dict[str, Any], level: str) -> tuple[str, ...]:
    return tuple(evidence.get("level_actions", {}).get(level, evidence["actions"]))


def action_columns(teachers: list[Teacher], actions: tuple[str, ...]) -> list[tuple[int, ...]]:
    return [tuple(actions.index(action) for action in teacher.actions) for teacher in teachers]


def balanced_batch(
    shards: list[tuple[np.ndarray, np.ndarray]],
    rows_per_level: int,
    rng: np.random.Generator,
    device: str,
    *,
    columns: list[tuple[int, ...]],
    action_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image_rows, target_rows = [], []
    for (images, targets), action_ids in zip(shards, columns, strict=True):
        indices = rng.integers(len(images), size=rows_per_level)
        image_rows.append(images[indices])
        aligned = np.zeros((rows_per_level, action_count), dtype=np.float16)
        aligned[:, action_ids] = targets[indices]
        target_rows.append(aligned)
    images = torch.from_numpy(np.concatenate(image_rows)).to(device)
    soft_targets = torch.from_numpy(np.concatenate(target_rows)).to(
        device=device, dtype=torch.float32
    )
    levels = torch.arange(len(shards), device=device).repeat_interleave(rows_per_level)
    return images, levels, soft_targets / soft_targets.sum(dim=-1, keepdim=True)


def assess(
    teachers: list[Teacher],
    student: Student | None,
    *,
    episodes: int,
    lanes: int,
    seed: int,
    device: str,
    temperature: float = 1.0,
    columns: list[tuple[int, ...]] | None = None,
) -> dict[str, list[int]]:
    results = {}
    for index, teacher in enumerate(teachers):
        action_ids = torch.tensor(columns[index], device=device) if columns is not None else None

        @torch.inference_mode()
        def distribution(obs: Any) -> torch.Tensor:
            batch = torch.from_numpy(pixels(obs)).to(device)
            levels = torch.full((len(batch),), index, device=device, dtype=torch.long)
            logits = student(batch, levels)
            if action_ids is not None:
                logits = logits.index_select(dim=1, index=action_ids)
            return (logits / temperature).softmax(dim=-1)

        policy = teacher.distribution if student is None else distribution
        panel = []
        for start in range(0, episodes, lanes):
            clears, _, _ = rollouts(
                teacher, policy, lanes=min(lanes, episodes - start), seed=seed + start
            )
            panel.extend(int(value) for value in clears)
        results[teacher.level] = panel
    return results


def counts(panel: dict[str, list[int]]) -> dict[str, int]:
    return {level: sum(clears) for level, clears in panel.items()}


def write_recording_manifest(root: Path, evidence: dict[str, Any]) -> None:
    temporary = root / "dataset.tmp"
    temporary.write_text(json.dumps(evidence, indent=2) + "\n")
    temporary.replace(root / "dataset.json")


def collect_recordings(
    args: argparse.Namespace,
    teachers: list[Teacher],
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    shards = []
    level_actions = {teacher.level: teacher.actions for teacher in teachers}
    if any(not ids or len(ids) != len(set(ids)) for ids in level_actions.values()):
        raise ValueError("teachers require ordered, unique controller semantics")
    actions = tuple(dict.fromkeys(action for ids in level_actions.values() for action in ids))
    evidence: dict[str, Any] = {
        "levels": [teacher.level for teacher in teachers],
        "teachers": {teacher.level: teacher.identity for teacher in teachers},
        "collection": {},
        "actions": actions,
        "level_actions": level_actions,
        "collection_seed": 50_000,
        "lanes": args.lanes,
        "dev_seed": 100_000,
    }
    reused = None
    if args.reuse_recordings is not None:
        reused = json.loads((args.reuse_recordings / "dataset.json").read_bytes())
        if (
            reused["collection_seed"] != evidence["collection_seed"]
            or reused["lanes"] != args.lanes
        ):
            raise ValueError("reused recordings have a different sampling configuration")
    for teacher in teachers:
        shard_root = args.output / teacher.level
        shard_root.mkdir()
        if reused and teacher.level in reused["collection"]:
            level = teacher.level
            record = reused["collection"][level]
            if (
                reused["teachers"][level] != teacher.identity
                or record["episodes"] != args.record_episodes
                or local_actions(reused, level) != teacher.actions
            ):
                raise ValueError(f"{level} recordings do not match the selected teacher or budget")
            shard = recording_shard(args.reuse_recordings, reused, level)
            for name in ("images.bin", "probabilities.bin", "episodes.json"):
                os.link(args.reuse_recordings / level / name, shard_root / name)
            shards.append(shard)
            evidence["collection"][level] = record
            evidence["image_shape"] = shards[0][0].shape[1:]
            write_recording_manifest(args.output, evidence)
            report(phase="collection_level", level=level, reused=True, **record)
            continue
        spans = []
        retained_rows = 0
        image_shape = None
        cleared = transitions = 0
        with (
            (shard_root / "images.bin").open("xb") as image_file,
            (shard_root / "probabilities.bin").open("xb") as target_file,
        ):
            for start in range(0, args.record_episodes, args.lanes):
                result, retained, steps = rollouts(
                    teacher,
                    teacher.distribution,
                    record=True,
                    lanes=min(args.lanes, args.record_episodes - start),
                    seed=50_000 + start,
                )
                cleared += int(result.sum())
                transitions += steps
                required = sum(
                    images.nbytes + probabilities.nbytes for images, probabilities in retained
                )
                if shutil.disk_usage(args.output).free < required + 2 * 1024**3:
                    raise RuntimeError("insufficient recording disk headroom")
                for lane, (frames, probabilities) in zip(
                    np.flatnonzero(result), retained, strict=True
                ):
                    if image_shape is None:
                        image_shape = frames.shape[1:]
                    if frames.shape[1:] != image_shape:
                        raise ValueError("pixel observation layout changed within a level")
                    spans.append(
                        {
                            "batch_seed": 50_000 + start,
                            "lane": int(lane),
                            "offset": retained_rows,
                            "length": len(frames),
                        }
                    )
                    frames.tofile(image_file)
                    probabilities.tofile(target_file)
                    retained_rows += len(frames)
                report(
                    phase="collection_batch",
                    level=teacher.level,
                    completed=min(start + args.lanes, args.record_episodes),
                    clears=cleared,
                )
        if image_shape is None:
            raise RuntimeError(f"{teacher.level} produced no clearing episodes")
        if shards and image_shape != shards[0][0].shape[1:]:
            raise ValueError("teachers do not share a pixel observation layout")
        shards.append(
            (
                np.memmap(
                    shard_root / "images.bin",
                    dtype=np.uint8,
                    mode="r",
                    shape=(retained_rows, *image_shape),
                ),
                np.memmap(
                    shard_root / "probabilities.bin",
                    dtype=np.float16,
                    mode="r",
                    shape=(retained_rows, len(teacher.actions)),
                ),
            )
        )
        (shard_root / "episodes.json").write_text(json.dumps(spans, indent=2) + "\n")
        evidence["collection"][teacher.level] = {
            "episodes": args.record_episodes,
            "clears": cleared,
            "transitions": transitions,
            "retained_transitions": retained_rows,
        }
        evidence["image_shape"] = shards[0][0].shape[1:]
        write_recording_manifest(args.output, evidence)
        report(
            phase="collection_level", level=teacher.level, **evidence["collection"][teacher.level]
        )

    return shards, evidence


def recording_shard(
    root: Path, evidence: dict[str, Any], level: str
) -> tuple[np.ndarray, np.ndarray]:
    rows = evidence["collection"][level]["retained_transitions"]
    arrays = []
    for name, dtype, shape in (
        ("images.bin", np.uint8, (rows, *evidence["image_shape"])),
        ("probabilities.bin", np.float16, (rows, len(local_actions(evidence, level)))),
    ):
        path = root / level / name
        if rows < 1 or path.stat().st_size != int(np.prod(shape)) * np.dtype(dtype).itemsize:
            raise ValueError(f"incomplete recording shard at {level}/{name}")
        arrays.append(np.memmap(path, dtype=dtype, mode="r", shape=shape))
    return arrays[0], arrays[1]


def calibrate(
    args: argparse.Namespace,
    teachers: list[Teacher],
    student: Student,
    dev_teacher: dict[str, int],
    columns: list[tuple[int, ...]],
) -> dict[str, Any]:
    student.eval()
    scores = []
    for temperature in args.temperatures:
        clears = counts(
            assess(
                teachers,
                student,
                episodes=args.dev_episodes,
                lanes=args.lanes,
                seed=100_000,
                device=args.device,
                temperature=temperature,
                columns=columns,
            )
        )
        worst_deficit = max(dev_teacher[level] - value for level, value in clears.items())
        row = {"temperature": temperature, "clears": clears, "worst_deficit": worst_deficit}
        scores.append(row)
        report(phase="student_dev_temperature", episodes=args.dev_episodes, **row)
    best = min(scores, key=lambda row: (row["worst_deficit"], -sum(row["clears"].values())))
    return {"dev_student": scores, "selected_temperature": best["temperature"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rom", required=True, type=Path)
    parser.add_argument("--teacher-cache", required=True, type=Path)
    parser.add_argument("--all-levels", action="store_true", help="Collect from all 32 stages")
    parser.add_argument(
        "--teacher-revisions",
        type=Path,
        help="Pin collection to a verified level-to-revision map",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--lanes", type=int, default=32)
    parser.add_argument("--record-episodes", type=int, default=256)
    parser.add_argument("--dev-episodes", type=int, default=64)
    parser.add_argument("--test-episodes", type=int, default=128)
    parser.add_argument("--updates", type=int, nargs="+", default=[1500, 3500, 6500, 10000, 14500])
    parser.add_argument("--rows-per-level", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--dataset", type=Path, help="Reuse a frozen recording directory")
    parser.add_argument(
        "--reuse-recordings", type=Path, help="Reuse matching shards during collection"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--initialize", type=Path, help="Start from an existing student state dict")
    mode.add_argument("--evaluate", type=Path, help="Evaluate an existing student state dict")
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=[1.0],
        help="Student sampling temperatures to compare on development starts with --evaluate",
    )
    parser.add_argument("--test-seed", type=int, default=200_000)
    parser.add_argument(
        "--sampling-temperature",
        type=float,
        default=1.0,
        help="Fix the student's stochastic sampling temperature during checkpoint selection",
    )
    args = parser.parse_args()
    if any(
        value < 1
        for value in (
            args.lanes,
            args.record_episodes,
            args.dev_episodes,
            args.test_episodes,
            args.rows_per_level,
        )
    ):
        parser.error("positive rollout windows and batch sizes are required")
    if args.updates != sorted(set(args.updates)) or args.updates[0] < 1:
        parser.error("--updates must contain strictly increasing positive counts")
    if args.test_seed < max(100_000 + args.dev_episodes, 50_000 + args.record_episodes):
        parser.error("evaluation seed range overlaps collection or checkpoint selection")
    if args.evaluate is not None and args.dataset is None:
        parser.error("--evaluate requires --dataset with the original dataset.json")
    if args.dataset is not None and (
        args.all_levels or args.reuse_recordings or args.teacher_revisions
    ):
        parser.error("--dataset already specifies the levels and recording shards")
    if any(
        not math.isfinite(value) or value <= 0
        for value in [*args.temperatures, args.sampling_temperature]
    ):
        parser.error("sampling temperatures must be finite and positive")
    if args.evaluate is None and args.temperatures != [1.0]:
        parser.error("--temperatures requires --evaluate")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable")
    torch.set_num_threads(2)
    args.output.mkdir(parents=False)
    report(
        phase="start",
        device=args.device,
        torch=torch.__version__,
        configuration={
            key: value.name if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )
    if args.dataset is None:
        levels = ALL_LEVELS if args.all_levels else LEVELS
        revisions = dict.fromkeys(levels)
        if args.teacher_revisions is not None:
            revisions = json.loads(args.teacher_revisions.read_bytes())
            if set(revisions) != set(levels) or any(
                len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision)
                for revision in revisions.values()
            ):
                raise ValueError(
                    "teacher revisions must pin one immutable commit per selected level"
                )
        teachers = [
            load_teacher(
                level, args.teacher_cache, args.rom, args.device, revision=revisions[level]
            )
            for level in levels
        ]
        shards, evidence = collect_recordings(args, teachers)
    else:
        evidence = json.loads((args.dataset / "dataset.json").read_bytes())
        levels = tuple(evidence.get("levels", LEVELS))
        if levels not in (LEVELS, ALL_LEVELS):
            raise ValueError("recordings include an unsupported level order")
        teachers = [
            load_teacher(
                level,
                args.teacher_cache,
                args.rom,
                args.device,
                revision=evidence["teachers"][level]["revision"],
            )
            for level in levels
        ]
        if evidence["teachers"] != {teacher.level: teacher.identity for teacher in teachers}:
            raise ValueError("recordings bind different teacher checkpoints")
        shards = (
            [recording_shard(args.dataset, evidence, level) for level in levels]
            if args.evaluate is None
            else []
        )
        (args.output / "dataset.json").write_text(json.dumps(evidence, indent=2) + "\n")
    dev_teacher = assess(
        teachers,
        None,
        episodes=args.dev_episodes,
        lanes=args.lanes,
        seed=100_000,
        device=args.device,
    )
    report(phase="teacher_dev", episodes=args.dev_episodes, clears=counts(dev_teacher))

    if any(teacher.actions != local_actions(evidence, teacher.level) for teacher in teachers):
        raise ValueError("runtime controller vocabulary differs from the frozen recordings")
    actions = tuple(evidence["actions"])
    columns = action_columns(teachers, actions)
    torch.manual_seed(args.seed)
    student = Student(evidence["image_shape"], len(actions), len(levels)).to(args.device)
    weights = args.evaluate or args.initialize
    if weights is not None:
        student.load_state_dict(torch.load(weights, map_location=args.device, weights_only=True))
    if args.evaluate is not None:
        selection = calibrate(args, teachers, student, counts(dev_teacher), columns)
    else:
        selection = train_student(
            args, teachers, student, shards, dev_teacher, columns, len(actions)
        )
    test_args = {
        "episodes": args.test_episodes,
        "lanes": args.lanes,
        "seed": args.test_seed,
        "device": args.device,
    }
    teacher_panel = assess(teachers, None, **test_args)
    student_panel = assess(
        teachers,
        student,
        **test_args,
        temperature=selection["selected_temperature"],
        columns=columns,
    )
    result = (
        evidence
        | selection
        | {
            "dev_episodes": args.dev_episodes,
            "dev_teacher": counts(dev_teacher),
            "test_episodes": args.test_episodes,
            "test_seed": args.test_seed,
            "test_teacher": counts(teacher_panel),
            "test_student": counts(student_panel),
            "teacher_panel": teacher_panel,
            "student_panel": student_panel,
        }
    )
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    report(
        phase="finished",
        episodes=args.test_episodes,
        temperature=selection["selected_temperature"],
        teacher=counts(teacher_panel),
        student=counts(student_panel),
    )


def train_student(
    args: argparse.Namespace,
    teachers: list[Teacher],
    student: Student,
    shards: list[tuple[np.ndarray, np.ndarray]],
    dev_teacher: dict[str, list[int]],
    columns: list[tuple[int, ...]],
    action_count: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(args.seed)
    mask = torch.tensor(
        [[action in ids for action in range(action_count)] for ids in columns], device=args.device
    )
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.learning_rate)
    best_score = None
    best_step = 0
    stale = 0
    mean_loss = 0.0
    scores = []
    first_index = 0 if args.initialize is not None else 1
    for index in range(first_index, args.updates[-1] + 1):
        if index > 0:
            student.train()
            images, levels, targets = balanced_batch(
                shards,
                args.rows_per_level,
                rng,
                args.device,
                columns=columns,
                action_count=action_count,
            )
            logits = student(images, levels)
            logits = logits.masked_fill(~mask[levels], torch.finfo(logits.dtype).min)
            loss = -(targets * logits.log_softmax(dim=1)).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            mean_loss += float(loss.detach())
            if index % 250 == 0:
                report(phase="training", updates=index, mean_cross_entropy=mean_loss / 250)
                mean_loss = 0.0
        if index > 0 and index not in args.updates:
            continue
        student.eval()
        dev_student = assess(
            teachers,
            student,
            episodes=args.dev_episodes,
            lanes=args.lanes,
            seed=100_000,
            device=args.device,
            temperature=args.sampling_temperature,
            columns=columns,
        )
        clear_counts = counts(dev_student)
        deficits = [
            baseline - clear_counts[level] for level, baseline in counts(dev_teacher).items()
        ]
        score = (-max(deficits), sum(clear_counts.values()))
        row = {"updates": index, "clears": clear_counts, "worst_deficit": max(deficits)}
        scores.append(row)
        report(phase="student_dev", episodes=args.dev_episodes, **row)
        if best_score is None or score > best_score:
            best_score, best_step, stale = score, index, 0
            temporary = args.output / "student.tmp"
            torch.save(student.state_dict(), temporary)
            temporary.replace(args.output / "student.pt")
        else:
            stale += 1
        reached_target = (
            min(clear_counts.values()) > 0 and max(deficits) / args.dev_episodes <= 0.05
        )
        if reached_target or stale >= 2:
            break
        if stale == 1:
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
    student.load_state_dict(
        torch.load(args.output / "student.pt", map_location=args.device, weights_only=True)
    )
    student.eval()
    return {
        "student_seed": args.seed,
        "selected_updates": best_step,
        "completed_updates": index,
        "dev_student": scores,
        "selected_temperature": args.sampling_temperature,
        "initial_student": args.initialize.name if args.initialize else None,
    }


if __name__ == "__main__":
    main()
