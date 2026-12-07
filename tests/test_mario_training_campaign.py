from pathlib import Path
from types import SimpleNamespace

import pytest

from gradlab.action_contract import declared_action_contract
from gradlab.early_stop import MetricEarlyStopStateMachine, MetricSample
from gradlab.env_providers import provider_native_vec_kwargs
from gradlab.recipe_documents import compose_resolved_train_documents
from gradlab.training_metrics import EpisodeMetricsReducer


ROOT = Path(__file__).resolve().parents[1]
GOALS = ROOT / "experiments/goals/SuperMarioBros-Nes-v0"
LEVELS = tuple(
    f"Level{world}-{stage}"
    for world in range(1, 9)
    for stage in range(1, 5)
)


def campaign_recipe(level):
    return GOALS / level / "recipes/ppo_sil.yaml"


def test_campaign_covers_all_32_stages_with_identical_recipe_sources():
    recipes = {campaign_recipe(level) for level in LEVELS}
    assert set(GOALS.glob("Level[1-8]-[1-4]/recipes/*.yaml")) == recipes
    assert {path.parent.name for path in GOALS.glob("Level[1-8]-[1-4]/_goal.yaml")} == set(LEVELS)
    assert len(recipes) == 32
    shared = campaign_recipe("Level1-1").read_bytes()
    assert all(recipe.read_bytes() == shared for recipe in recipes)


@pytest.mark.parametrize("level", LEVELS)
def test_pooled_defaults_keep_uniform_noops_and_separate_evaluation(level):
    resolved = compose_resolved_train_documents(
        GOALS / level / "_goal.yaml", campaign_recipe(level),
    )
    document = resolved.effective
    config = document["train_config"]
    assert config["state"] == level
    assert config["env_provider"] == "env-supermariobrosnes-turbo-emu"
    assert config["n_envs"] == 16
    assert config["tracking"]["backend"] == "mlflow"
    assert config["tracking"]["delivery"] == "online"
    assert not (config.get("checkpoint_monitoring") or {}).get("enabled")
    assert not config.get("state_archive")
    assert config["training_backend"]["id"] == "gradlab.ppo"
    assert config["training_backend"]["config"]["device"] == "cuda"
    for phase in ("train", "eval"):
        environment = document["goal"][phase]["environment"]
        assert environment["env_config"]["state"] == level
        task = environment["task"]
        assert task["termination"]["failure"] == ["life_loss"]
        if level != "Level8-4":
            assert task["events"]["level_change"] == {"signal": "level", "operation": "change"}
            assert task["termination"]["success"] == ["level_change"]
    assert config["max_pool_frames"] is True
    assert config["env_args"]["noop_reset_max"] == 30
    assert config["env_args"]["noop_reset_include_zero"] is True
    assert config["training_backend"]["config"]["sil"]["enabled"] is True
    assert config["training_backend"]["config"]["ent_coef_final"] == 1.0e-4
    assert config["timesteps"] == 33_554_432
    assert config["checkpoint_steps"] == [8_388_608, 16_777_216, 20_971_520, 25_165_824, 29_360_128]
    assert set(config["early_stop"]["conditions"]) == {"clear_100"}
    clear_100 = config["early_stop"]["conditions"]["clear_100"]
    assert "start_after_steps" not in clear_100
    assert clear_100["threshold"] == 1.0
    assert clear_100["action"] == "stop"
    assert config["checkpoint_eval_backend"] == "none"
    assert document["goal"]["evaluation_mode"] == "evaluated"
    assert document["goal"]["eval"]["episodes"] == 100
    assert document["goal"]["eval"]["acceptance"] == [
        {"metric": "eval/success/min", "operator": ">=", "threshold": 1.0}
    ]
    assert not config.get("initialization")
    native_kwargs = provider_native_vec_kwargs(
        resolved.effective_training.environment, n_envs=1,
        native_obs_crop=lambda _: None, state_weight_mapping=lambda _: {},
    )
    assert "noop_reset_include_zero" not in native_kwargs


def test_final_castle_goal_preserves_pipe_controls_and_qualified_victory():
    goal = GOALS / "Level8-4"
    resolved = compose_resolved_train_documents(goal / "_goal.yaml", campaign_recipe("Level8-4"))
    config = resolved.effective["train_config"]
    assert config["state"] == "Level8-4"
    assert config["checkpoint_eval_backend"] == "none"
    assert config["reward_shape"] == "speedrun-v1"
    assert config["task"]["reward"]["terminal_reward"] > 0
    assert "progress_milestones" not in config["task"]["reward"]
    assert ["DOWN"] in declared_action_contract(config)["table"]
    for phase in ("train", "eval"):
        environment = resolved.effective["goal"][phase]["environment"]
        assert environment["env_config"]["state"] == "Level8-4"
        task = environment["task"]
        assert task["signals"]["game_mode"] == "game_mode"
        assert task["termination"]["success"] == ["game_complete"]
        assert task["events"]["game_complete"] == {
            "signal": "game_mode",
            "operation": "equals",
            "value": 2,
            "when": {"signal": "level", "value": [7, 3]},
        }


def test_final_castle_named_route_shape_adds_only_the_milestone_rewards():
    goal = GOALS / "Level8-4" / "_goal.yaml"
    recipe = campaign_recipe("Level8-4")
    baseline = compose_resolved_train_documents(
        goal, recipe, recipe_overrides=("reward_shape=sft-ppo-v1",),
    )
    route = compose_resolved_train_documents(
        goal, recipe, recipe_overrides=("reward_shape=sft-ppo-8-4-route-v1",),
    )
    control = baseline.effective["train_config"]
    candidate = route.effective["train_config"]
    assert candidate["reward_shape"] == "sft-ppo-8-4-route-v1"
    assert candidate["reward_shape_sha256"] != control["reward_shape_sha256"]
    assert candidate["training_backend"] == control["training_backend"]
    original_task = control["task"]
    route_task = candidate["task"]
    reward = dict(route_task["reward"])
    milestones = reward.pop("progress_milestones")
    assert [item["reward"] for item in milestones] == [300, 350, 650, 550, 300, 750]
    assert {**route_task, "reward": reward} == original_task

    def info_keys(documents):
        kwargs = provider_native_vec_kwargs(
            documents.effective_training.environment, n_envs=1,
            native_obs_crop=lambda _: None, state_weight_mapping=lambda _: {},
        )
        return set(kwargs["info_filter"]["keys"])

    assert info_keys(route) - info_keys(baseline) == {"area_type"}
    assert "coins" in info_keys(route)


def episode(success, *, origin="target"):
    return SimpleNamespace(
        start_id="Level2-3",
        start_origin=origin,
        episode_return=100000.0,
        episode_length=10,
        metrics={},
        outcome="success" if success else "failure",
    )


def test_stops_on_first_perfect_window_of_target_origin_episodes():
    config = compose_resolved_train_documents(
        GOALS / "Level2-3/_goal.yaml",
        campaign_recipe("Level2-3"),
    ).effective["train_config"]
    reducer = EpisodeMetricsReducer(configured_starts=("Level2-3",))
    assert reducer.window_size == 100
    machine = MetricEarlyStopStateMachine(config["early_stop"])
    assert machine.conditions["clear_100"]["start_after_steps"] == 0

    def observe(records, step):
        values = reducer.consume(records)
        return values, machine.update(
            {key: MetricSample(step=step, value=value) for key, value in values.items()}
        ).stop_decision

    # Even 99/99 actual clears cannot qualify during warm-up.
    warmup = EpisodeMetricsReducer(configured_starts=("Level2-3",))
    assert "train/success/min" not in warmup.consume([episode(True) for _ in range(99)])
    # Rewards/progress and non-episode records cannot fill the denominator.
    records = [episode(False) for _ in range(21)] + [episode(True) for _ in range(78)]
    values, decision = observe(records, 1)
    assert "train/success/min" not in values and decision is None
    values, decision = observe([SimpleNamespace(reward=1e9, progress=1.0)], 2)
    assert values["train/episodes/count"] == 99 and decision is None
    values, decision = observe([episode(True)], 3)
    assert values["train/success/min"] == 0.79 and decision is None
    values, decision = observe([episode(True, origin="archive") for _ in range(100)], 4)
    assert values["train/episodes/count"] == 200
    assert values["train/success/Level2-3/count"] == 79
    assert values["train/success/min"] == 0.79 and decision is None
    # The next genuine clear evicts a failure from the rolling window.
    values, decision = observe([episode(True)], 5)
    assert values["train/success/min"] == 0.8
    assert len(reducer.success_windows["Level2-3"]) == 100
    assert sum(reducer.success_windows["Level2-3"]) == 80
    assert decision is None
    values, decision = observe([episode(True) for _ in range(19)], 6)
    assert values["train/success/min"] == 0.99 and decision is None
    _, decision = observe([episode(True)], 7)
    assert decision["condition_id"] == "clear_100"
    assert decision["metric_step"] == 7
    assert decision["value"] == 1.0
