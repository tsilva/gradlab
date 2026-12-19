from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from gradlab.training.ppo import GradLabPPOBackend
from gradlab.training.sil import ReplayEpisode, SilConfig, SilEpisodes, SilReplay, SilUpdater


def test_sil_uses_the_existing_backend_config_boundary():
    backend = GradLabPPOBackend()
    baseline = backend.normalize_config({}, label="ppo")
    assert backend.normalize_config({"sil": {"enabled": False}}, label="ppo") == baseline
    enabled = backend.normalize_config(
        {"bootstrap_truncations": False, "sil": {"enabled": True, "updates_per_rollout": 4}},
        label="ppo",
    )
    assert enabled["sil"]["updates_per_rollout"] == 4
    backend.validate({"policy_model": {"share_features_extractor": False}}, enabled)
    with pytest.raises(ValueError, match="disjoint|share_features_extractor"):
        backend.validate({"policy_model": {}}, enabled)
    with pytest.raises(ValueError, match="unexpected fields"):
        backend.normalize_config({"sil": {"enabled": True, "udpates_per_rollout": 4}}, label="ppo")


def test_episode_capture_uses_all_rewards_before_filtering_actions():
    replay = SilReplay(SilConfig(), seed=19)
    episodes = SilEpisodes(replay, n_envs=2, gamma=0.5)
    episodes.collect(np.array([[11], [21]]), np.array([0, 1]), np.array([0, 4]), np.array([True, True]))
    episodes.complete(lane=1, length=1, success=False)
    episodes.collect(np.array([[12], [22]]), np.array([1, 0]), np.array([8, 0]), np.array([False, True]))
    episodes.complete(lane=0, length=2, success=True)
    episodes.complete(lane=1, length=1, success=False, discard=True)

    assert replay.size == 2
    assert replay.successes_seen == 1
    assert replay.successes[0].observations.tolist() == [[11]]
    assert replay.successes[0].actions.tolist() == [0]
    assert replay.successes[0].returns.tolist() == [4.0]


def test_replay_keeps_first_success_when_both_pools_evict():
    config = SilConfig(recent_capacity_transitions=4, success_capacity_transitions=4,
                       success_capacity_episodes=2, max_episode_transitions=2)
    replay = SilReplay(config, seed=19)
    for i in range(20):
        replay.add(ReplayEpisode(np.full((2, 1), i), np.zeros(2), np.ones(2), True))
    assert replay.recent[0].observations[0, 0] == 18
    assert replay.successes[0].observations[0, 0] == 0
    assert replay.size == replay.success_size == 4


class _Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Linear(1, 2, bias=False)
        self.critic = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.critic.weight)

    def predict_values(self, observations):
        return self.critic(observations)

    def evaluate_actions(self, observations, actions):
        distribution = torch.distributions.Categorical(logits=self.actor(observations))
        return self.predict_values(observations), distribution.log_prob(actions), None


def test_sil_skips_nonpositive_returns_and_only_updates_actor():
    policy = _Policy()
    replay = SilReplay(SilConfig(updates_per_rollout=2, batch_size=2), seed=19)
    updater = SilUpdater(policy, list(policy.actor.parameters()), replay,
                         device=torch.device("cpu"), max_grad_norm=0.5)
    observations = np.ones((1, 1), dtype=np.float32)
    actions = np.array([1])
    replay.add(ReplayEpisode(observations, actions, np.array([-1.0], dtype=np.float32), False))
    assert updater.update()["train/sil/updates"] == 0
    assert not updater.optimizer.state
    replay.add(ReplayEpisode(observations, actions, np.array([2.0], dtype=np.float32), True))
    stats = updater.update()
    assert stats["train/sil/updates"] > 0
    assert policy.actor(torch.ones((1, 1)))[0, 1] > 0
    assert policy.critic.weight.detach().tolist() == [[0.0]]
    assert policy.critic.weight.grad is None


def test_sil_preserves_context_alignment_across_lanes_pools_and_actor_updates():
    class ContextPolicy(_Policy):
        def predict_values(self, observations):
            image = observations["observation"]
            context = observations["context/x"]
            assert image.dtype == torch.uint8 and context.dtype == torch.float32
            torch.testing.assert_close(image.float(), context)
            return self.critic(context)

        def evaluate_actions(self, observations, actions):
            context = observations["context/x"]
            assert torch.equal((context[:, 0] > 4).long(), actions)
            distribution = torch.distributions.Categorical(logits=self.actor(context))
            return self.predict_values(observations), distribution.log_prob(actions), None

    config = SilConfig(updates_per_rollout=2, batch_size=8, recent_capacity_transitions=4,
                       success_capacity_transitions=4, max_episode_transitions=4)
    replay = SilReplay(config, seed=18)
    episodes = SilEpisodes(replay, n_envs=2, gamma=0.5)
    for i in range(4):
        pixels = np.array([[i + 1], [i + 5]], dtype=np.uint8)
        observation = {"observation": pixels, "context/x": pixels.astype(np.float32)}
        episodes.collect(observation, np.array([0, 1]), np.ones(2), np.ones(2, dtype=bool))
    episodes.complete(lane=0, length=4, success=True)
    episodes.complete(lane=1, length=4, success=False)
    obs, actions, _ = replay.sample(8)
    assert actions.tolist() == [1] * 4 + [0] * 4
    np.testing.assert_array_equal(obs["observation"], obs["context/x"])
    np.testing.assert_array_equal(obs["context/x"][:, 0] > 4, actions)
    policy = ContextPolicy()
    updater = SilUpdater(policy, list(policy.actor.parameters()), replay,
                         device=torch.device("cpu"), max_grad_norm=0.5)
    assert updater.update()["train/sil/updates"] == 2
    assert torch.count_nonzero(policy.actor.weight) > 0
    assert torch.count_nonzero(policy.critic.weight) == 0
    assert policy.critic.weight.grad is None


def test_context_sampling_matches_the_array_draws_and_preserves_return_order():
    config = SilConfig(success_sample_fraction=0.25)
    plain = SilReplay(config, seed=103)
    contextual = SilReplay(config, seed=103)
    for i, size in enumerate((7, 3, 5)):
        values = np.arange(size, dtype=np.uint8) + i * 10
        image = values.reshape(-1, 1, 1, 1)
        context = {"observation": image, "context/value": values.astype(np.float32)[:, None]}
        for replay, obs in ((plain, image), (contextual, context)):
            replay.add(ReplayEpisode(obs, values % 3, values.astype(np.float32), i == 1))
    expected, actions, returns = plain.sample(32)
    actual, replay_actions, replay_returns = contextual.sample(32)
    np.testing.assert_array_equal(actual["observation"], expected)
    np.testing.assert_array_equal(actual["context/value"][:, 0], returns)
    np.testing.assert_array_equal(replay_actions, actions)
    np.testing.assert_array_equal(replay_returns, returns)


def _focus(**overrides):
    return dict({
        "completed_signal": "walls_cleared", "remaining_signal": "bricks_remaining",
        "max_remaining": 4, "stages": 2, "sample_fraction": 0.25,
        "window_steps": 3, "windows_per_stage": 2,
    }, **overrides)


def test_stage_configuration_is_optional_bounded_and_round_trips():
    from gradlab.training.sil import normalize_sil

    ordinary = normalize_sil({"enabled": True}, label="sil")
    assert "focus" not in ordinary
    focused = normalize_sil({**ordinary, "focus": _focus()}, label="sil")
    assert normalize_sil(focused, label="sil") == focused
    for invalid in (
        {}, 3, _focus(extra=1), _focus(max_remaining=False), _focus(window_steps=0),
        _focus(completed_signal="bricks_remaining"), _focus(stages=-1),
        _focus(sample_fraction=1), _focus(sample_fraction=float("nan")),
        _focus(sample_fraction=0.00001), _focus(windows_per_stage=1000000),
    ):
        with pytest.raises(ValueError, match="focus"):
            normalize_sil({**ordinary, "focus": invalid}, label="sil")


def test_stage_windows_use_pre_action_signals_and_complete_returns_across_both_walls():
    replay = SilReplay(SilConfig(focus=_focus()), seed=9)
    episodes = SilEpisodes(replay, n_envs=2, gamma=0.5)
    for lane in range(2):
        episodes.reset_focus(lane, {"walls_cleared": 0, "bricks_remaining": 5})
    for i, (cleared, remaining) in enumerate([(0, 4), (0, 3), (0, 2), (0, 1), (1, 108),
                                               (1, 2), (1, 1), (2, 0)]):
        a = np.array([[i], [i + 20]], dtype=np.uint8)
        episodes.collect(
            {"img": a, "ctx": a.astype(np.float32)}, np.array([i, i + 20]),
            np.array([8 if i == 7 else 0, 1]), np.array([i != 3, True]),
            transition_info={"walls_cleared": [cleared, 0], "bricks_remaining": [remaining, 1]},
        )
    # No partial trajectories, and a stalled second lane never enters the focus pool.
    assert not any(replay.windows)
    episodes.complete(lane=1, length=8, success=False)
    assert not any(replay.windows)
    episodes.complete(lane=0, length=8, success=True)
    first, second = (pool[0] for pool in replay.windows)
    assert first.actions.tolist() == [2, 4]
    assert first.returns.tolist() == [0.25, 1.0]
    assert second.actions.tolist() == [6, 7]
    assert second.returns.tolist() == [4.0, 8.0]
    obs, actions, returns, origins = replay.candidates(32)
    assert np.bincount(origins).tolist() == [24, 4, 4]
    np.testing.assert_array_equal(obs["img"][:, 0], actions)
    np.testing.assert_array_equal(obs["ctx"][:, 0], actions)
    assert set(actions[origins == 1]) <= {2, 4}
    assert set(actions[origins == 2]) <= {6, 7}
    for action, value in zip(actions[origins > 0], returns[origins > 0], strict=True):
        assert value == 8 * 0.5 ** (7 - int(action))


def test_stage_windows_are_bounded_and_ignore_discarded_or_overlong_episodes():
    replay = SilReplay(SilConfig(focus=_focus(), max_episode_transitions=1), seed=12)
    episodes = SilEpisodes(replay, n_envs=1, gamma=0.99)
    for i in range(5):
        episodes.reset_focus(0, {"walls_cleared": 0, "bricks_remaining": 1})
        length = 2 if i == 4 else 1
        for _ in range(length):
            episodes.collect(
                np.array([[i]]), np.array([i]), np.ones(1), np.array([True]),
                transition_info={"walls_cleared": [1], "bricks_remaining": [108]},
            )
        episodes.complete(lane=0, length=length, success=False, discard=i == 3)
    assert episodes.dropped_episodes == 1
    assert [w.actions[0] for w in replay.windows[0]] == [1, 2]
    assert not replay.windows[1] and not replay.successes
    assert not any(w.success for w in replay.windows[0])
    assert np.bincount(replay.candidates(8)[3]).tolist() == [6, 2]


def test_stage_quota_survives_priority_sampling_only_for_positive_gaps():
    replay = SilReplay(SilConfig(focus=_focus(), batch_size=16), seed=3)
    origins = np.repeat([0, 1, 2], 3)
    priorities = np.array([0, 1e5, 0, 0, 1e-4, 0, 0, 1, 0], dtype=np.float32)
    draws = replay.minibatch(priorities, origins)
    assert np.all(priorities[draws] > 0)
    assert np.bincount(origins[draws]).tolist() == [12, 2, 2]
    priorities[7] = 0
    assert np.bincount(origins[replay.minibatch(priorities, origins)]).tolist() == [12, 4]
    priorities[1] = 0
    assert np.all(replay.minibatch(priorities, origins) == 4)
    priorities[4], priorities[1] = 0, 2
    assert np.all(replay.minibatch(priorities, origins) == 1)


def test_focus_metrics_measure_actual_actor_draws_and_preserve_critic():
    policy = _Policy()
    replay = SilReplay(SilConfig(focus=_focus(), updates_per_rollout=2, batch_size=16), seed=17)
    updater = SilUpdater(policy, list(policy.actor.parameters()), replay,
                         device=torch.device("cpu"), max_grad_norm=0.5)
    def episode(reward):
        return ReplayEpisode(np.ones((16, 1), dtype=np.float32), np.ones(16, dtype=np.int64),
                             np.full(16, reward, dtype=np.float32), False)
    replay.add(episode(1))
    assert updater.update()["train/sil/focus_sampled_fraction"] == 0
    replay.windows[0].append(episode(1))
    replay.windows[1].append(episode(-1))
    stats = updater.update()
    assert stats["train/sil/focus_candidate_fraction"] == 0.25
    assert stats["train/sil/focus_sampled_fraction"] == 0.25
    assert stats["train/sil/final_stage_sampled_fraction"] == 0
    replay.windows[1].clear()
    replay.windows[1].append(episode(1))
    stats = updater.update()
    assert stats["train/sil/focus_transitions"] == 32
    assert stats["train/sil/final_stage_sampled_fraction"] == 0.125
    assert torch.count_nonzero(policy.actor.weight) > 0
    assert torch.count_nonzero(policy.critic.weight) == 0
    assert policy.critic.weight.grad is None
