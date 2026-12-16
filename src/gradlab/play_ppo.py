"""Per-decision PPO teaching diagnostics for a single live checkpoint episode."""

from __future__ import annotations

import math
from array import array
from collections.abc import Mapping


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def inspection_settings(bundle):
    """Use the verified recipe, never infer PPO settings from a critic alone."""
    recipe = getattr(bundle, "recipe", {}).get("recipe", {})
    backend = (recipe.get("train_config") or {}).get("training_backend") or {}
    if backend.get("id") not in ("gradlab.ppo", "sb3.ppo"):
        return None
    config = backend.get("config") or {}
    lam, clip = config.get("gae_lambda"), config.get("clip_range")
    return {
        "gae_lambda": lam if _finite(lam) and 0 <= lam <= 1 else None,
        "clip_range": clip if _finite(clip) and clip > 0 else None,
    }


class EpisodePPO:
    """Index exact scalar inputs independently of the visible or sampled chart range.

    Retain two doubles per accepted step, bounded by the episode recording.
    Compute only the requested suffix, once per fixed recording prefix. The
    current live step never requires scanning the preceding trajectory.
    """

    def __init__(self, settings, first_step, discount):
        self.settings = settings
        self.first = first_step
        self.gamma = discount
        self.values = array("d")
        self.rewards = array("d")
        self.returns = array("d")
        self.advantages = array("d")
        self.end = "pending"
        self.bootstrap = None
        self.reason = None
        self.failure = "incomparable"

    def append(self, transition: Mapping, comparison: Mapping):
        if self.reason:
            return
        decision = transition.get("decision") or {}
        value = decision.get("value")
        reward = transition["reward"]["shaped"]
        if not comparison.get("available"):
            self.reason = next(iter(comparison.get("reasons") or []), "Incomparable trajectory")
        elif transition.get("action_source") != "policy" or decision.get("sampled") is not True:
            self.reason = "Requires stochastic policy actions throughout the episode."
        elif transition["step"] != self.first + len(self.values) or self.end != "pending":
            self.failure = "unavailable"
            self.reason = "The episode has a gap or an earlier boundary."
        elif not all(map(_finite, (reward, value, self.gamma))) or not 0 <= self.gamma <= 1:
            self.failure = "unavailable"
            self.reason = "Missing reward, value or discount."
        elif transition.get("boundary"):
            if transition.get("truncated"):
                tail = transition.get("return_bootstrap") or {}
                if tail.get("source") != "terminal_state_value" or not _finite(tail.get("value")):
                    self.failure = "unavailable"
                    self.reason = "Missing truncation bootstrap."
                else:
                    self.bootstrap = tail["value"]
                    self.end = "truncated"
            elif transition.get("terminated"):
                self.end = "terminal"
                self.bootstrap = 0.0
            else:
                self.failure = "unavailable"
                self.reason = "Unknown episode boundary."
        if self.reason:
            return
        self.values.append(value)
        self.rewards.append(reward)
        if self.returns:
            self.returns = array("d")
            self.advantages = array("d")

    def inspect(self, step, *, paused):
        data = {**self.settings, "step": step, "gamma": self.gamma}
        if self.reason:
            return dict(data, status=self.failure, reason=self.reason)
        index = step - self.first
        partial = self.end == "pending"
        # For an unfinished episode the last available prediction is PRE-action.
        # Its own reward is excluded, and no synthetic terminal zero is added.
        stop = len(self.values) - int(partial)
        if index < 0 or index >= stop or (partial and not paused):
            return dict(data, status="pending")
        lam = self.settings["gae_lambda"]
        if lam is None:
            return dict(data, status="unavailable", reason="Missing GAE lambda in the recipe.")
        tail = self.values[-1] if partial else self.bootstrap
        for i in range(stop - len(self.returns) - 1, index - 1, -1):
            future = self.returns[-1] if self.returns else tail
            following = self.values[i + 1] if self.returns else tail
            next_adv = self.advantages[-1] if self.advantages else 0.0
            total = self.rewards[i] + self.gamma * future
            delta = self.rewards[i] + self.gamma * following - self.values[i]
            advantage = delta + self.gamma * lam * next_adv
            if not math.isfinite(total) or not math.isfinite(advantage):
                return dict(data, status="unavailable", reason="Non-finite return or advantage.")
            self.returns.append(total)
            self.advantages.append(advantage)
        offset = stop - index - 1
        return dict(
            data,
            status="estimated" if partial else self.end,
            last_reward_step=self.first + stop - 1,
            bootstrap=tail,
            return_to_go=self.returns[offset],
            next_return=self.returns[offset - 1] if offset else tail,
            next_value=self.values[index + 1] if offset else tail,
            next_advantage=self.advantages[offset - 1] if offset else 0.0,
            advantage=self.advantages[offset],
        )
