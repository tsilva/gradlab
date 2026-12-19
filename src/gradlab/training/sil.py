"""Actor-only self-imitation for native actor-critic learners."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
import math
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    import torch
    PolicyInput = torch.Tensor | dict[str, torch.Tensor]


HostInput = np.ndarray | dict[str, np.ndarray]


def _combine_inputs(inputs: Sequence[HostInput], combine) -> HostInput:
    """Apply the same row operation to the image and every context field."""
    first = inputs[0]
    if isinstance(first, np.ndarray):
        return combine(inputs)
    if any(not isinstance(item, dict) or item.keys() != first.keys() for item in inputs):
        raise ValueError("SIL observation fields changed during replay")
    return {key: combine([item[key] for item in inputs]) for key in first}


def _row(inputs: HostInput, index: int) -> HostInput:
    if isinstance(inputs, np.ndarray):
        return inputs[index]
    return {key: value[index] for key, value in inputs.items()}


def _policy_input(
    observations: HostInput, device: torch.device, indices: np.ndarray | None = None,
) -> PolicyInput:
    import torch

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array if indices is None else array[indices], device=device)

    if isinstance(observations, np.ndarray):
        return tensor(observations)
    return {key: tensor(value) for key, value in observations.items()}


@dataclass(frozen=True)
class SilFocus:
    """Keep short pre-action windows that actually completed a stage."""

    completed_signal: str
    remaining_signal: str
    stages: int
    max_remaining: int
    sample_fraction: float
    window_steps: int = 512
    windows_per_stage: int = 8

    def __post_init__(self):
        names = (self.completed_signal, self.remaining_signal)
        if any(not isinstance(s, str) or not s.strip() for s in names) or names[0] == names[1]:
            raise ValueError("SIL focus needs two distinct signal names")
        for value in (self.stages, self.max_remaining, self.window_steps, self.windows_per_stage):
            if type(value) is not int or value < 1:
                raise ValueError("SIL focus sizes must be positive integers")
        if type(self.sample_fraction) not in (int, float) or not 0 < self.sample_fraction < 1:
            raise ValueError("SIL focus sample_fraction must be between zero and one, exclusive")


@dataclass(frozen=True)
class SilConfig:
    enabled: bool = False
    learning_rate: float = 1e-4
    updates_per_rollout: int = 16
    batch_size: int = 256
    candidate_pool_size: int = 2048
    recent_capacity_transitions: int = 65536
    success_capacity_transitions: int = 65536
    success_capacity_episodes: int = 32
    success_sample_fraction: float = 0.5
    max_episode_transitions: int = 8192
    replay_seed: int | None = None
    control_signal: str | None = None
    control_value: int | None = None
    focus: dict[str, Any] | None = None


def normalize_sil(value: Any, *, label: str) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping or null")
    unknown = sorted(set(value) - {field.name for field in fields(SilConfig)})
    if unknown:
        raise ValueError(f"{label} has unexpected fields: {unknown}")
    config = SilConfig(**value)
    if not isinstance(config.enabled, bool):
        raise ValueError(f"{label}.enabled must be boolean")
    for field in fields(config):
        key = field.name
        if key in {"enabled", "learning_rate", "success_sample_fraction", "replay_seed",
                   "control_signal", "control_value", "focus"}:
            continue
        item = getattr(config, key)
        if type(item) is not int or item <= 0:
            raise ValueError(f"{label}.{key} must be a positive integer")
    rate = config.learning_rate
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"{label}.learning_rate must be finite and positive")
    fraction = config.success_sample_fraction
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError(f"{label}.success_sample_fraction must be between 0 and 1")
    if config.replay_seed is not None and (
        type(config.replay_seed) is not int or not 0 <= config.replay_seed < 2**64
    ):
        raise ValueError(f"{label}.replay_seed must be an unsigned 64-bit integer or null")
    if config.control_signal is not None and (
        not isinstance(config.control_signal, str) or not config.control_signal.strip()
        or type(config.control_value) is not int
    ):
        raise ValueError(f"{label}.control_signal requires a nonempty name and integer control_value")
    if config.control_signal is None and config.control_value is not None:
        raise ValueError(f"{label}.control_value requires control_signal")
    if config.max_episode_transitions > min(
        config.recent_capacity_transitions, config.success_capacity_transitions
    ):
        raise ValueError(f"{label}.max_episode_transitions must fit both replay pools")
    normalized = asdict(config)
    if config.focus is None:
        # Preserve the resolved recipe and sampling stream of ordinary SIL.
        normalized.pop("focus")
    else:
        try:
            focus = SilFocus(**config.focus)
        except TypeError as exc:
            raise ValueError(f"{label}.focus requires a valid stage window configuration") from exc
        if any(int(size * focus.sample_fraction) < focus.stages
               for size in (config.batch_size, config.candidate_pool_size)):
            raise ValueError(f"{label}.focus must allow at least one sample per stage")
        if focus.stages * focus.windows_per_stage * focus.window_steps > config.recent_capacity_transitions:
            raise ValueError(f"{label}.focus storage cannot exceed the recent pool budget")
        normalized["focus"] = asdict(focus)
    normalized.update(learning_rate=float(rate), success_sample_fraction=float(fraction))
    return normalized if config.enabled else None


def discounted_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    returns = np.empty(len(rewards), dtype=np.float32)
    future = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        future = float(rewards[index]) + gamma * future
        returns[index] = future
    return returns


@dataclass(frozen=True)
class ReplayEpisode:
    observations: HostInput
    actions: np.ndarray
    returns: np.ndarray
    success: bool

    def __len__(self) -> int:
        return len(self.actions)


class SilReplay:
    def __init__(self, config: SilConfig, *, seed: int) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.replay_seed if config.replay_seed is not None else seed)
        self.recent: deque[ReplayEpisode] = deque()
        self.successes: list[ReplayEpisode] = []
        self.size = 0
        self.success_size = 0
        self.successes_seen = 0
        self.focus = SilFocus(**config.focus) if config.focus is not None else None
        self.windows: list[deque[ReplayEpisode]] = (
            [deque(maxlen=self.focus.windows_per_stage) for _ in range(self.focus.stages)]
            if self.focus else []
        )

    def add(self, episode: ReplayEpisode) -> None:
        if not len(episode):
            return
        if len(episode) > self.config.max_episode_transitions:
            raise ValueError("SIL episode exceeds its configured transition limit")
        self.recent.append(episode)
        self.size += len(episode)
        while self.size > self.config.recent_capacity_transitions:
            self.size -= len(self.recent.popleft())
        if not episode.success:
            return
        self.successes_seen += 1
        if len(self.successes) < self.config.success_capacity_episodes:
            self.successes.append(episode)
            self.success_size += len(episode)
        else:
            # Reserve index zero for the first success, as in the Mario study.
            index = int(self.rng.integers(1, self.successes_seen))
            if index < len(self.successes):
                self.success_size += len(episode) - len(self.successes[index])
                self.successes[index] = episode
        while self.success_size > self.config.success_capacity_transitions:
            self.success_size -= len(self.successes.pop(int(self.rng.integers(1, len(self.successes)))))

    def _sample(self, episodes: Sequence[ReplayEpisode], count: int) -> tuple[HostInput, np.ndarray, np.ndarray]:
        ends = np.cumsum([len(episode) for episode in episodes])
        locations = self.rng.integers(int(ends[-1]), size=count)
        groups = np.searchsorted(ends, locations, side="right")
        starts = np.concatenate(([0], ends[:-1]))
        offsets = locations - starts[groups]
        rows = [(episodes[group], offset) for group, offset in zip(groups, offsets, strict=True)]
        if isinstance(episodes[0].observations, dict):
            # Use the same episode and offset for each field. Vectorize context
            # reads by episode instead of allocating a dict per candidate.
            selections = [(g, np.flatnonzero(groups == g)) for g in np.unique(groups)]

            def gather(arrays: Sequence[np.ndarray]) -> np.ndarray:
                batch = np.empty((count, *arrays[0].shape[1:]), dtype=arrays[0].dtype)
                for group, positions in selections:
                    batch[positions] = arrays[group][offsets[positions]]
                return batch

            observations = _combine_inputs([episode.observations for episode in episodes], gather)
        else:
            observations = np.stack([episode.observations[offset] for episode, offset in rows])
        return (
            observations,
            np.array([episode.actions[offset] for episode, offset in rows], dtype=np.int64),
            np.array([episode.returns[offset] for episode, offset in rows], dtype=np.float32),
        )

    def sample(self, count: int) -> tuple[HostInput, np.ndarray, np.ndarray]:
        success_count = int(count * self.config.success_sample_fraction) if self.successes else 0
        if success_count == 0:
            return self._sample(list(self.recent), count)
        if success_count == count:
            return self._sample(self.successes, count)
        recent = self._sample(list(self.recent), count - success_count)
        success = self._sample(self.successes, success_count)
        return (
            _combine_inputs([recent[0], success[0]], np.concatenate),
            np.concatenate((recent[1], success[1])),
            np.concatenate((recent[2], success[2])),
        )

    def candidates(self, count: int):
        """Origin zero is ordinary replay. Positive origins identify completed stages."""
        active = [i for i, windows in enumerate(self.windows, 1) if windows]
        reserved = int(count * self.focus.sample_fraction) if self.focus and active else 0
        if reserved < len(active) or not reserved:
            return (*self.sample(count), None)
        parts = [self.sample(count - reserved)]
        origins = np.zeros(count, dtype=np.int64)
        start = count - reserved
        for stage, size in _split_quota(active, reserved):
            parts.append(self._sample(list(self.windows[stage - 1]), size))
            origins[start:start + size] = stage
            start += size
        return (
            _combine_inputs([part[0] for part in parts], np.concatenate),
            np.concatenate([part[1] for part in parts]),
            np.concatenate([part[2] for part in parts]),
            origins,
        )

    def minibatch(self, priorities: np.ndarray, origins: np.ndarray | None) -> np.ndarray:
        """Split positive-gap draws across populated stages without imitating failures."""
        count = self.config.batch_size
        if origins is None:
            return self.rng.choice(
                len(priorities), size=count, replace=True,
                p=priorities.astype(np.float64) / priorities.sum(dtype=np.float64),
            )
        assert self.focus is not None
        groups = np.unique(origins[priorities > 0]).tolist()
        active = [g for g in groups if g]
        reserved = int(count * self.focus.sample_fraction) if active else 0
        if 0 not in groups:
            reserved = count
        quotas = [(0, count - reserved)] if count > reserved else []
        if reserved:
            quotas.extend(_split_quota(active, reserved))
        chosen = []
        for group, size in quotas:
            positions = np.flatnonzero(origins == group)
            weights = priorities[positions].astype(np.float64)
            chosen.append(self.rng.choice(positions, size=size, replace=True, p=weights / weights.sum()))
        return np.concatenate(chosen)


def _split_quota(stages: list[int], count: int):
    base, extra = divmod(count, len(stages))
    for i, stage in enumerate(stages):
        yield stage, base + int(i < extra)


@dataclass
class _Transition:
    observation: HostInput
    action: int
    reward: float
    eligible: bool
    focus_stage: int = 0


class SilEpisodes:
    """Accumulate complete episodes independently of the learner's rollout length."""

    def __init__(self, replay: SilReplay, *, n_envs: int, gamma: float) -> None:
        self.replay = replay
        self.gamma = gamma
        self.lanes: list[list[_Transition] | None] = [[] for _ in range(n_envs)]
        self.dropped_episodes = 0
        self._progress: list[tuple[int, int] | None] = [None] * n_envs
        self._clears: list[dict[int, int]] = [{} for _ in range(n_envs)]

    def reset_focus(self, lane: int, info: Mapping[str, Any]) -> None:
        focus = self.replay.focus
        if focus:
            self._progress[lane] = (int(info[focus.completed_signal]), int(info[focus.remaining_signal]))

    def collect(
        self, observations: HostInput, actions: np.ndarray, rewards: np.ndarray, eligible: np.ndarray,
        *, transition_info: Mapping[str, Any] | None = None,
    ) -> None:
        focus = self.replay.focus
        for lane, history in enumerate(self.lanes):
            if history is None:
                continue
            if len(history) == self.replay.config.max_episode_transitions:
                self.lanes[lane] = None
                self.dropped_episodes += 1
                continue
            stage = 0
            if focus:
                before = self._progress[lane]
                if before is None or transition_info is None:
                    raise ValueError("SIL focus requires reset and transition signals")
                completed, remaining = before
                after = int(transition_info[focus.completed_signal][lane])
                if 0 <= completed < focus.stages:
                    if 1 <= remaining <= focus.max_remaining:
                        stage = completed + 1
                    if after == completed + 1:
                        self._clears[lane][after] = len(history) + 1
                self._progress[lane] = (after, int(transition_info[focus.remaining_signal][lane]))
            history.append(_Transition(
                _row(observations, lane), int(actions[lane]), float(rewards[lane]), bool(eligible[lane]),
                stage,
            ))

    def complete(self, *, lane: int, length: int, success: bool, discard: bool = False) -> None:
        history = self.lanes[lane]
        self.lanes[lane] = []
        clears = self._clears[lane]
        self._clears[lane] = {}
        self._progress[lane] = None
        if history is None or discard:
            return
        if len(history) != length:
            raise RuntimeError(f"SIL episode length mismatch on lane {lane}: {len(history)} != {length}")
        eligible = np.array([row.eligible for row in history], dtype=bool)
        if eligible.any():
            returns = discounted_returns([row.reward for row in history], self.gamma)
            selected = [row for row in history if row.eligible]
            self.replay.add(ReplayEpisode(
                _combine_inputs([row.observation for row in selected], np.stack),
                np.array([row.action for row in selected], dtype=np.int64),
                returns[eligible],
                success,
            ))
            focus = self.replay.focus
            if focus:
                for stage, stop in clears.items():
                    # Preserve full episode returns, including play after this stage.
                    indices = [
                        i for i in range(max(0, stop - focus.window_steps), stop)
                        if history[i].eligible and history[i].focus_stage == stage
                    ]
                    if indices:
                        # Copy only the selected rows. Views would pin entire vector batches.
                        self.replay.windows[stage - 1].append(ReplayEpisode(
                            _combine_inputs([history[i].observation for i in indices], np.stack),
                            np.array([history[i].action for i in indices], dtype=np.int64),
                            returns[indices],
                            success,
                        ))


class SilPolicy(Protocol):
    def predict_values(self, observations: PolicyInput) -> torch.Tensor: ...

    def evaluate_actions(
        self, observations: PolicyInput, actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]: ...


class SilUpdater:
    def __init__(
        self, policy: SilPolicy, actor_parameters: Sequence[torch.nn.Parameter],
        replay: SilReplay, *, device: torch.device, max_grad_norm: float,
    ) -> None:
        import torch

        self.policy = policy
        self.parameters = tuple(actor_parameters)
        self.replay = replay
        self.device = device
        self.max_grad_norm = max_grad_norm
        self.optimizer = torch.optim.Adam(self.parameters, lr=replay.config.learning_rate, eps=1e-5)

    def update(self) -> dict[str, int | float]:
        import torch

        replay = self.replay
        config = replay.config
        attempts = config.updates_per_rollout if replay.size else 0
        eligible = []
        losses = []
        gaps = []
        focus_candidates = []
        focus_samples = []
        final_samples = []
        for _ in range(attempts):
            obs, actions, returns, origins = replay.candidates(min(config.candidate_pool_size, replay.size))
            if replay.focus:
                focus_candidates.append(float(np.mean(origins > 0)) if origins is not None else 0.0)
            with torch.no_grad():
                values = self.policy.predict_values(_policy_input(obs, self.device)).flatten()
                gap = (torch.as_tensor(returns, device=self.device) - values).clamp_min(0)
                priorities = gap.cpu().numpy()
            if not np.isfinite(priorities).all():
                raise RuntimeError("SIL encountered a nonfinite replay priority")
            positive = priorities > 0
            eligible.append(float(positive.mean()))
            if not positive.any():
                continue
            indices = replay.minibatch(priorities, origins)
            if replay.focus:
                chosen = origins[indices] if origins is not None else np.zeros(len(indices), dtype=np.int64)
                focus_samples.append(float(np.mean(chosen > 0)))
                final_samples.append(float(np.mean(chosen == replay.focus.stages)))
            values, log_probs, _ = self.policy.evaluate_actions(
                _policy_input(obs, self.device, indices),
                torch.as_tensor(actions[indices], device=self.device),
            )
            gap = (torch.as_tensor(returns[indices], device=self.device) - values.detach().flatten()).clamp_min(0)
            loss = -(log_probs * gap).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("SIL encountered a nonfinite policy loss")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters, self.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            losses.append(float(loss.detach()))
            gaps.append(float(gap.mean()))
        metrics = {
            "train/sil/attempts": attempts,
            "train/sil/updates": len(losses),
            "train/sil/recent_transitions": replay.size,
            "train/sil/success_transitions": replay.success_size,
            "train/sil/success_episodes": len(replay.successes),
        }
        if eligible:
            metrics["train/sil/eligible_fraction"] = float(np.mean(eligible))
        if replay.focus:
            metrics["train/sil/focus_transitions"] = sum(len(w) for pool in replay.windows for w in pool)
            if focus_candidates:
                metrics["train/sil/focus_candidate_fraction"] = float(np.mean(focus_candidates))
            if focus_samples:
                metrics["train/sil/focus_sampled_fraction"] = float(np.mean(focus_samples))
                metrics["train/sil/final_stage_sampled_fraction"] = float(np.mean(final_samples))
        if losses:
            metrics["train/sil/policy_loss"] = float(np.mean(losses))
            metrics["train/sil/positive_gap"] = float(np.mean(gaps))
        return metrics
