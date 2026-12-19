from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from gradlab.batch_runtime import ProviderDescriptor, SignalSpec
from gradlab.recipe_documents import compose_train_document
from gradlab.play_catalog import PlayCatalog
from gradlab.task_kernels import IdentityTaskDefinition, with_event_rewards


ROOT = Path("experiments/goals/Breakout-Atari2600-v0")


def test_breakout_catalog_has_two_separate_goals():
    page = PlayCatalog(repo_root=Path.cwd()).goals(
        environment_id="Breakout-Atari2600-v0", include_evidence=False,
    )
    assert [(item["goal_id"], item["title"], item["recipe_count"]) for item in page.items] == [
        ("FirstWall", "Clear the first Breakout wall", 3),
        ("TwoWalls", "Clear both Breakout walls", 3),
    ]


def test_two_walls_sil_preserves_context_and_screening_contract():
    def compose(name):
        return compose_train_document(ROOT / "TwoWalls/_goal.yaml", ROOT / f"TwoWalls/recipes/{name}.yaml")

    baseline = compose("ppo-screening")["train_config"]
    train = compose("ppo_sil")["train_config"]
    assert train["task"] == baseline["task"]
    assert "ball_x" in train["task"]["model_inputs"]["context"]
    assert train["policy_model"]["share_features_extractor"] is False
    assert train["checkpoint_eval_backend"] == "none"
    config = train["training_backend"]["config"]
    assert config["sil"]["enabled"] and config["sil"].get("control_signal") is None
    assert config["sil"]["updates_per_rollout"] == 16
    assert config["gamma"] == 0.999 and not config["bootstrap_truncations"]


def test_two_wall_goal_preserves_ppo_settings():
    base = compose_train_document(ROOT / "FirstWall/_goal.yaml", ROOT / "FirstWall/recipes/ppo.yaml")
    two_walls = compose_train_document(ROOT / "TwoWalls/_goal.yaml", ROOT / "TwoWalls/recipes/ppo-two-walls.yaml")
    train = two_walls["train_config"]
    for key in ("training_backend", "policy_model", "timesteps", "n_envs", "frame_skip"):
        assert train[key] == base["train_config"][key]
    assert train["task"]["model_inputs"] == base["train_config"]["task"]["model_inputs"]
    assert train["checkpoint_eval_backend"] == "modal"
    assert two_walls["goal_variant"]["goal_slug"] != base["goal_variant"]["goal_slug"]
    assert train["occupancy"]["domains"] == [list(range(8))]


@pytest.mark.parametrize("goal,recipe,event,steps", [
    ("FirstWall", "ppo", 1, [(0, 107, 107, False), (1, 108, 21, True)]),
    ("TwoWalls", "ppo-two-walls", 2, [
        (0, 107, 107, False), (1, 108, 21, False),
        (1, 108, 0, False), (2, 216, 128, True),
    ]),
])
def test_goal_owns_wall_success_and_recipe_rewards(goal, recipe, event, steps):
    document = compose_train_document(ROOT / goal / "_goal.yaml", ROOT / goal / "recipes" / f"{recipe}.yaml")
    train = document["train_config"]
    goal_task = document["goal"]["train"]["environment"]["task"]
    condition = {"event": "wall_cleared", "count": event}
    assert goal_task["termination"]["success"] == [condition]
    assert train["task"]["termination"]["success"] == [condition]
    assert train["task"]["events"]["wall_cleared"] == goal_task["events"]["wall_cleared"]
    assert train["task"]["events"]["wall_cleared"]["operation"] == "increase"
    assert train["task"]["reward"]["event_rewards"]["wall_cleared"] == 20.0
    if goal == "TwoWalls":
        eval_task = document["goal"]["eval"]["environment"]["task"]
        assert eval_task["events"]["wall_cleared"] == goal_task["events"]["wall_cleared"]
        assert eval_task["termination"]["success"] == [condition]
        assert eval_task["reward"]["event_rewards"]["wall_cleared"] == 20.0

    task = train["task"]
    descriptor = ProviderDescriptor(
        provider_id="two-wall-contract-test",
        native_observation_space=gym.spaces.Box(0, 255, shape=(1, 8, 8), dtype=np.uint8),
        native_action_space=gym.spaces.Discrete(3),
        signal_schema={name: SignalSpec(name, np.float64) for name in task["signals"].values()},
    )
    kernel = with_event_rewards(
        IdentityTaskDefinition(
            signals=task["signals"], events=task["events"], termination=task["termination"],
        ).bind(descriptor, 1),
        task["reward"]["event_rewards"],
        event_delta_rewards=task["reward"]["event_delta_rewards"],
        include_native=False,
    )
    signals = {name: np.zeros(1) for name in descriptor.signal_schema}
    signals["ball_y"][:] = 1
    signals["lives"][:] = 5
    kernel.on_reset(np.zeros((1, 1, 8, 8), dtype=np.uint8), signals, np.ones(1, dtype=bool))
    flags = np.zeros(1, dtype=bool)
    for walls, bricks, expected_reward, done in steps:
        signals = {name: value.copy() for name, value in signals.items()}
        signals["walls_cleared"][:] = walls
        signals["bricks_destroyed"][:] = bricks
        result = kernel.process(np.array([999.0]), flags, flags, signals)
        np.testing.assert_allclose(result.rewards, [expected_reward])
        assert result.terminated.tolist() == [done]
        assert not result.truncated.any()


def test_wall_clear_count_is_per_lane_and_survives_restore():
    task = compose_train_document(
        ROOT / "TwoWalls/_goal.yaml",
        ROOT / "TwoWalls/recipes/ppo-two-walls.yaml",
    )["train_config"]["task"]
    descriptor = ProviderDescriptor(
        provider_id="wall-count-state-test",
        native_observation_space=gym.spaces.Box(0, 255, shape=(1, 8, 8), dtype=np.uint8),
        native_action_space=gym.spaces.Discrete(3),
        signal_schema={name: SignalSpec(name, np.float64) for name in task["signals"].values()},
    )

    def make_kernel():
        return IdentityTaskDefinition(
            signals=task["signals"], events=task["events"], termination=task["termination"],
        ).bind(descriptor, 2)

    kernel = make_kernel()
    signals = {name: np.zeros(2) for name in descriptor.signal_schema}
    flags = np.zeros(2, dtype=bool)
    mask = np.ones(2, dtype=bool)
    kernel.on_reset(np.zeros((2, 1, 8, 8), dtype=np.uint8), signals, mask)
    signals["walls_cleared"][:] = [1, 0]
    first = kernel.process(np.zeros(2), flags, flags, signals)
    assert first.event_bits.tolist()[0] & (1 << kernel.event_names.index("wall_cleared"))
    assert not first.terminated.any()

    saved = kernel.capture_lane_states(mask)
    restored = make_kernel()
    restored.on_reset(np.zeros((2, 1, 8, 8), dtype=np.uint8), signals, mask)
    restored.restore_lane_states(saved, mask)
    signals["walls_cleared"][:] = [2, 1]
    second = restored.process(np.zeros(2), flags, flags, signals)
    assert second.terminated.tolist() == [True, False]

    restored.on_reset(np.zeros((2, 1, 8, 8), dtype=np.uint8), signals, np.array([True, False]))
    signals["walls_cleared"][:] = [3, 2]
    after_reset = restored.process(np.zeros(2), flags, flags, signals)
    assert after_reset.terminated.tolist() == [False, True]
