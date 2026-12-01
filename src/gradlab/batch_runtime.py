from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
from numba import njit
from gradlab.json_utils import canonical_json_sha256
from gradlab.state_archive import (
    ArchiveCellConfig,
    ArchiveCellDetector,
    ArchiveCurriculum,
    ArchiveCurriculumConfig,
    ArchiveSelection,
    RuntimeLaneState,
    SNAPSHOT_CODECS,
    StateArchive,
    TaskLaneState,
    normalize_archive_cell_config,
    normalize_state_archive_config,
)
from gradlab.task_kernels import BoundTaskKernel, Outcome, event_names_from_bits


@njit(cache=True, nogil=True)
def _combine_step_outputs(
    provider_terminated,
    provider_truncated,
    task_terminated,
    task_truncated,
    task_rewards,
    terminated,
    truncated,
    dones,
    rewards,
    episode_returns,
    episode_lengths,
):
    any_done = False
    for lane in range(terminated.shape[0]):
        task_done = task_terminated[lane] or task_truncated[lane]
        if task_done:
            lane_terminated = task_terminated[lane]
            lane_truncated = task_truncated[lane] and not lane_terminated
        else:
            lane_terminated = provider_terminated[lane]
            lane_truncated = provider_truncated[lane] and not lane_terminated
        lane_done = lane_terminated or lane_truncated
        terminated[lane] = lane_terminated
        truncated[lane] = lane_truncated
        dones[lane] = lane_done
        rewards[lane] = task_rewards[lane]
        episode_returns[lane] += rewards[lane]
        episode_lengths[lane] += 1
        any_done = any_done or lane_done
    return any_done


@dataclass(frozen=True)
class SignalSpec:
    name: str
    dtype: np.dtype | str | type = np.float32
    shape: tuple[int, ...] = ()
    available_on_reset: bool = True
    available_on_step: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("signal name must not be empty")
        object.__setattr__(self, "dtype", np.dtype(self.dtype))
        object.__setattr__(self, "shape", tuple(int(value) for value in self.shape))


@dataclass(frozen=True)
class ProviderDescriptor:
    provider_id: str
    native_observation_space: gym.Space
    native_action_space: gym.Space
    signal_schema: Mapping[str, SignalSpec] = field(default_factory=dict)
    start_catalog: tuple[str, ...] = ()
    start_probabilities: tuple[float, ...] = ()
    lane_start_ids: tuple[str, ...] = ()
    render_support: tuple[str, ...] = ()
    observation_ownership: str = "unsafe_view"
    # None denotes caller-owned observations; views declare their rotation depth.
    observation_buffer_depth: int | None = 1
    action_mode: str | None = None
    action_preset: str | None = None
    action_table: tuple[Any, ...] | None = None
    action_meanings: tuple[str, ...] | None = None
    action_table_hash: str | None = None
    action_buttons: tuple[str | None, ...] = ()
    action_combos: tuple[tuple[int, ...], ...] = ()
    supports_live_snapshots: bool = False
    live_snapshots_deterministic: bool = False
    snapshot_codec_id: str | None = None
    snapshot_compatibility_id: str | None = None

    def __post_init__(self) -> None:
        if not self.provider_id:
            raise ValueError("provider_id must not be empty")
        if self.observation_ownership not in {"owned", "safe_view", "unsafe_view"}:
            raise ValueError("provider observation_ownership is invalid")
        expected_depth = {
            "owned": None,
            "safe_view": 2,
            "unsafe_view": 1,
        }[self.observation_ownership]
        if self.observation_buffer_depth != expected_depth:
            raise ValueError("provider observation ownership/depth declaration is inconsistent")
        if self.action_table is not None:
            object.__setattr__(self, "action_table", tuple(self.action_table))
        if self.action_meanings is not None:
            object.__setattr__(self, "action_meanings", tuple(self.action_meanings))
        object.__setattr__(self, "action_buttons", tuple(self.action_buttons))
        object.__setattr__(
            self,
            "action_combos",
            tuple(tuple(int(value) for value in combo) for combo in self.action_combos),
        )
        normalized: dict[str, SignalSpec] = {}
        for key, spec in self.signal_schema.items():
            if key != spec.name:
                raise ValueError(f"signal schema key {key!r} does not match {spec.name!r}")
            normalized[key] = spec
        object.__setattr__(
            self,
            "signal_schema",
            MappingProxyType(normalized),
        )
        object.__setattr__(self, "start_catalog", tuple(self.start_catalog))
        probabilities = tuple(float(value) for value in self.start_probabilities)
        if probabilities:
            if len(probabilities) != len(self.start_catalog):
                raise ValueError("start probabilities must match the start catalog")
            if any(not np.isfinite(value) or value < 0.0 for value in probabilities):
                raise ValueError("start probabilities must be finite and non-negative")
            total = float(sum(probabilities))
            if total <= 0.0:
                raise ValueError("start probabilities must have a positive sum")
            probabilities = tuple(value / total for value in probabilities)
        lane_start_ids = tuple(self.lane_start_ids)
        unknown = sorted(set(lane_start_ids) - set(self.start_catalog))
        if unknown:
            raise ValueError(f"lane starts are absent from the start catalog: {unknown}")
        object.__setattr__(self, "start_probabilities", probabilities)
        object.__setattr__(self, "lane_start_ids", lane_start_ids)
        object.__setattr__(self, "render_support", tuple(self.render_support))
        if bool(self.snapshot_codec_id) != bool(self.snapshot_compatibility_id):
            raise ValueError("snapshot codec and compatibility ids must be declared together")


class NativeVectorEnv(Protocol):
    num_envs: int
    single_observation_space: gym.Space
    single_action_space: gym.Space

    def reset(
        self,
        *,
        seed: int | Sequence[int | None] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[Any, Mapping[str, Any]]: ...

    def step(
        self, actions: Any
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, Mapping[str, Any]]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class EpisodeRecord:
    lane: int
    episode_index: int
    start_id: str | None
    episode_return: float
    episode_length: int
    terminated: bool
    truncated: bool
    outcome: Outcome
    events: tuple[str, ...]
    metrics: Mapping[str, Any]
    boundary_reason: str = "natural"
    reset_reason: str | None = None
    start_origin: str = "target"
    provider_start_id: str | None = None
    curriculum_cell_id: str | None = None


@dataclass(frozen=True)
class TaskEventRecord:
    lane: int
    episode_index: int
    start_id: str | None
    events: tuple[str, ...]
    transitions: Mapping[str, tuple[Any, Any]]
    metrics: Mapping[str, Any]


@dataclass(frozen=True)
class BatchMetricRecord:
    num_envs: int
    metrics: Mapping[str, np.ndarray]


@dataclass
class BatchStep:
    observations: Any
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    final_observations: Any | None
    transition_info: Mapping[str, Any]
    reset_info: Mapping[str, Any] | None
    diagnostics: StepDiagnostics | None = None
    curriculum_cell_ids: np.ndarray | None = None
    curriculum_generations: np.ndarray | None = None
    curriculum_episode_indices: np.ndarray | None = None
    curriculum_feedback_dones: np.ndarray | None = None
    control_boundaries: np.ndarray | None = None


@dataclass(frozen=True)
class CurriculumStepAttribution:
    """Owned rollout sidecar; BatchStep itself remains provider-buffer-reused."""

    curriculum_cell_ids: np.ndarray
    curriculum_generations: np.ndarray
    curriculum_episode_indices: np.ndarray
    curriculum_feedback_dones: np.ndarray
    control_boundaries: np.ndarray


@dataclass(frozen=True)
class StepDiagnostics:
    """Owned lane-zero facts for an opt-in interactive debugger step."""

    episode_index: int
    episode_seed: int | None
    start_id: str | None
    policy_action: Any
    effective_policy_action: Any
    native_action: Any
    action_override_rule_id: str | None
    provider_reward: float
    provider_terminated: bool
    provider_truncated: bool
    provider_info: Mapping[str, Any]
    task_reward: float
    task_terminated: bool
    task_truncated: bool
    outcome: Outcome
    events: tuple[str, ...]
    task_metrics: Mapping[str, Any]
    event_transitions: Mapping[str, tuple[Any, Any]]
    reward: float
    terminated: bool
    truncated: bool
    next_episode_seed: int | None
    terminal_frame: np.ndarray | None = None


def _copy_tree(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return type(value)((key, _copy_tree(item)) for key, item in value.items())
    if isinstance(value, tuple):
        return tuple(_copy_tree(item) for item in value)
    if isinstance(value, list):
        return [_copy_tree(item) for item in value]
    return value


def _optional_lane_zero_frame(provider: Any) -> np.ndarray | None:
    """Copy lane zero's rendered frame without making diagnostics mandatory."""

    get_images = getattr(provider, "get_images", None)
    if not callable(get_images):
        return None
    try:
        images = get_images()
        if images is None:
            return None
        if isinstance(images, np.ndarray):
            image = (
                images[0]
                if images.ndim >= 4 and images.shape[0] == int(provider.num_envs)
                else images
            )
        elif isinstance(images, Sequence):
            if not images:
                return None
            image = images[0] if len(images) == int(provider.num_envs) else images
        elif int(provider.num_envs) == 1:
            image = images
        else:
            return None
        frame = np.asarray(image)
        if frame.ndim not in {2, 3}:
            return None
        return frame.copy()
    except AttributeError, IndexError, RuntimeError, TypeError, ValueError:
        return None


def _empty_tree_like(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return np.empty_like(value)
    if isinstance(value, Mapping):
        return type(value)((key, _empty_tree_like(item)) for key, item in value.items())
    if isinstance(value, tuple):
        return tuple(_empty_tree_like(item) for item in value)
    if isinstance(value, list):
        return [_empty_tree_like(item) for item in value]
    raise TypeError(f"unsupported batched observation leaf {type(value).__name__}")


def _copy_tree_into(destination: Any, source: Any) -> None:
    if isinstance(destination, np.ndarray) and isinstance(source, np.ndarray):
        if destination.shape != source.shape:
            raise ValueError(
                f"observation shape changed from {destination.shape} to {source.shape}"
            )
        np.copyto(destination, source)
        return
    if isinstance(destination, Mapping) and isinstance(source, Mapping):
        if destination.keys() != source.keys():
            raise ValueError("observation mapping keys changed during the run")
        for key in destination:
            _copy_tree_into(destination[key], source[key])
        return
    if isinstance(destination, tuple) and isinstance(source, tuple):
        if len(destination) != len(source):
            raise ValueError("observation tuple length changed during the run")
        for target, item in zip(destination, source, strict=True):
            _copy_tree_into(target, item)
        return
    if isinstance(destination, list) and isinstance(source, list):
        if len(destination) != len(source):
            raise ValueError("observation list length changed during the run")
        for target, item in zip(destination, source, strict=True):
            _copy_tree_into(target, item)
        return
    raise TypeError("observation structure changed during the run")


def _copy_tree_lanes(destination: Any, source: Any, mask: np.ndarray) -> None:
    if isinstance(destination, np.ndarray) and isinstance(source, np.ndarray):
        destination[mask] = source[mask]
        return
    if isinstance(destination, Mapping) and isinstance(source, Mapping):
        if destination.keys() != source.keys():
            raise ValueError("reset observation mapping keys differ from step observations")
        for key in destination:
            _copy_tree_lanes(destination[key], source[key], mask)
        return
    if isinstance(destination, tuple) and isinstance(source, tuple):
        if len(destination) != len(source):
            raise ValueError("reset observation tuple differs from step observations")
        for target, item in zip(destination, source, strict=True):
            _copy_tree_lanes(target, item, mask)
        return
    if isinstance(destination, list) and isinstance(source, list):
        if len(destination) != len(source):
            raise ValueError("reset observation list differs from step observations")
        for target, item in zip(destination, source, strict=True):
            _copy_tree_lanes(target, item, mask)
        return
    raise TypeError("reset observation structure differs from step observations")


def _copy_tree_lane(value: Any, lane: int) -> Any:
    if isinstance(value, np.ndarray):
        return _copy_tree(value[lane])
    if isinstance(value, Mapping):
        return type(value)((key, _copy_tree_lane(item, lane)) for key, item in value.items())
    if isinstance(value, tuple):
        return tuple(_copy_tree_lane(item, lane) for item in value)
    if isinstance(value, list):
        return [_copy_tree_lane(item, lane) for item in value]
    raise TypeError(f"unsupported batched observation leaf {type(value).__name__}")


def _tree_equal(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return (
            left.shape == right.shape and left.dtype == right.dtype and np.array_equal(left, right)
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _tree_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            _tree_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _tree_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def _deterministic_action_batch(space: gym.Space, count: int) -> Any:
    if isinstance(space, gym.spaces.Discrete):
        return np.full(count, int(space.start), dtype=np.int64)
    if isinstance(space, gym.spaces.MultiDiscrete):
        start = np.asarray(getattr(space, "start", np.zeros_like(space.nvec)))
        return np.broadcast_to(start, (count, *space.shape)).copy()
    if isinstance(space, gym.spaces.MultiBinary):
        return np.zeros((count, *space.shape), dtype=space.dtype)
    if isinstance(space, gym.spaces.Box):
        value = np.clip(np.zeros(space.shape, dtype=np.float64), space.low, space.high).astype(
            space.dtype
        )
        return np.broadcast_to(value, (count, *space.shape)).copy()
    if isinstance(space, gym.spaces.Dict):
        return {key: _deterministic_action_batch(item, count) for key, item in space.spaces.items()}
    if isinstance(space, gym.spaces.Tuple):
        return tuple(_deterministic_action_batch(item, count) for item in space.spaces)
    raise TypeError(
        f"snapshot preflight cannot construct a deterministic action for {type(space).__name__}"
    )


class _InfoColumns:
    def __init__(self, infos: Any, num_envs: int):
        self.infos = infos
        self.num_envs = num_envs

    def lane(self, lane: int) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in self.infos.items():
            if not isinstance(key, str) or key.startswith("_"):
                continue
            presence = self.infos.get(f"_{key}")
            if presence is not None and not bool(np.asarray(presence, dtype=bool)[lane]):
                continue
            result[key] = self._lane_value(value, lane)
        return result

    def _lane_value(self, value: Any, lane: int) -> Any:
        if isinstance(value, Mapping):
            return _InfoColumns(value, self.num_envs).lane(lane)
        if isinstance(value, np.ndarray):
            item = value[lane]
            if isinstance(item, np.generic):
                return item.item()
            return item.copy() if isinstance(item, np.ndarray) else item
        if isinstance(value, (list, tuple)) and len(value) == self.num_envs:
            return _copy_tree(value[lane])
        return _copy_tree(value)


class BatchRuntime:
    """Own the manual-reset lifecycle between a native provider and task kernel."""

    def __init__(
        self,
        provider: NativeVectorEnv,
        descriptor: ProviderDescriptor,
        kernel: BoundTaskKernel,
        *,
        action_contract: Mapping[str, Any] | None = None,
        run_seed: int = 0,
        global_lane_ids: Sequence[int] | None = None,
        capture_step_diagnostics: bool = False,
        state_archive: Mapping[str, Any] | None = None,
        state_archive_root: str | Path | None = None,
        occupancy: Mapping[str, Any] | None = None,
        occupancy_environment: Mapping[str, Any] | None = None,
    ):
        self.provider = provider
        self.descriptor = descriptor
        self.kernel = kernel
        self.num_envs = int(provider.num_envs)
        if self.num_envs <= 0:
            raise ValueError("provider num_envs must be positive")
        if capture_step_diagnostics and self.num_envs != 1:
            raise ValueError("step diagnostics require exactly one environment")
        if int(kernel.num_envs) != self.num_envs:
            raise ValueError("provider and task kernel num_envs differ")
        provider_obs_space = getattr(
            provider, "single_observation_space", descriptor.native_observation_space
        )
        provider_action_space = getattr(
            provider, "single_action_space", descriptor.native_action_space
        )
        if provider_obs_space != descriptor.native_observation_space:
            raise ValueError("provider observation space differs from its descriptor")
        if provider_action_space != descriptor.native_action_space:
            raise ValueError("provider action space differs from its descriptor")

        self.observation_space = kernel.observation_space
        self.action_space = kernel.action_space
        self.action_contract = (
            None if action_contract is None else MappingProxyType(dict(action_contract))
        )
        self.run_seed = int(run_seed)
        self.global_lane_ids = tuple(
            range(self.num_envs) if global_lane_ids is None else global_lane_ids
        )
        if len(self.global_lane_ids) != self.num_envs:
            raise ValueError("global_lane_ids must contain one id per provider lane")
        if len(set(self.global_lane_ids)) != self.num_envs or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in self.global_lane_ids
        ):
            raise ValueError("global_lane_ids must be unique non-negative integers")
        self.recording = None
        self.capture_step_diagnostics = bool(capture_step_diagnostics)
        self.state_archive_config = normalize_state_archive_config(
            state_archive,
            n_envs=self.num_envs,
        )
        self.state_archive: StateArchive | None = None
        self.archive_cell_detector: ArchiveCellDetector | None = None
        self._policy_cell_detectors: dict[str, ArchiveCellDetector] = {}
        self.archive_curriculum: ArchiveCurriculum | None = None
        if self.state_archive_config is not None:
            if state_archive_root is None:
                raise ValueError("state_archive_root is required when state_archive is enabled")
            if descriptor.snapshot_codec_id is None or descriptor.snapshot_compatibility_id is None:
                raise ValueError(
                    f"provider {descriptor.provider_id!r} has no portable snapshot codec"
                )
            self.state_archive = StateArchive(
                state_archive_root,
                provider_id=descriptor.provider_id,
                codec_id=descriptor.snapshot_codec_id,
                compatibility_id=descriptor.snapshot_compatibility_id,
                persistence=str(self.state_archive_config["persistence"]),
            )
            cell_document = self.state_archive_config["recorder"].get("cell")
            if isinstance(cell_document, Mapping):
                cell_config = ArchiveCellConfig.from_mapping(
                    cell_document,
                    label="state_archive.recorder.cell",
                )
                for signal in cell_config.signals:
                    kernel.validate_archive_signal(signal)
                for source in cell_config.sources:
                    try:
                        spec = descriptor.signal_schema[source]
                    except KeyError as exc:
                        raise ValueError(
                            f"provider {descriptor.provider_id!r} does not expose "
                            f"archive cell source {source!r}"
                        ) from exc
                    if spec.shape:
                        raise ValueError(f"archive cell source {source!r} must be scalar")
                    if not spec.available_on_reset or not spec.available_on_step:
                        raise ValueError(
                            f"archive cell source {source!r} must be available on reset and step"
                        )
                    if not (
                        np.issubdtype(spec.dtype, np.number) or np.issubdtype(spec.dtype, np.bool_)
                    ):
                        raise ValueError(f"archive cell source {source!r} must be numeric")
                self.archive_cell_detector = ArchiveCellDetector(cell_config)
            curriculum_document = self.state_archive_config["curriculum"]
            if curriculum_document is not None:
                curriculum_config = ArchiveCurriculumConfig.from_mapping(
                    self.state_archive_config,
                    n_envs=self.num_envs,
                )
                self.archive_curriculum = ArchiveCurriculum(
                    curriculum_config,
                    n_envs=self.num_envs,
                    run_seed=self.run_seed,
                    global_lane_ids=self.global_lane_ids,
                )
                self.archive_curriculum.recover(self.state_archive)
        if self.state_archive is not None:
            if not descriptor.supports_live_snapshots or not callable(
                getattr(provider, "capture_snapshots", None)
            ):
                raise ValueError(
                    f"provider {descriptor.provider_id!r} does not support live snapshot resets"
                )
            if not descriptor.live_snapshots_deterministic:
                raise ValueError(
                    f"provider {descriptor.provider_id!r} does not declare deterministic "
                    "live snapshot continuation"
                )
        self.curriculum_reports = []
        self.occupancy = None
        if occupancy is not None:
            from gradlab.occupancy import OccupancyCollector

            self.occupancy = OccupancyCollector(
                occupancy,
                n_envs=self.num_envs,
                environment=occupancy_environment
                or {"provider": descriptor.provider_id, "actions": self.action_contract},
            )
            for dimension in self.occupancy.detector.config.dimensions:
                kind, name = dimension.selector
                if kind == "signal":
                    kernel.validate_archive_signal(name)
                else:
                    spec = descriptor.signal_schema.get(name)
                    if (
                        spec is None
                        or spec.shape
                        or not spec.available_on_reset
                        or not spec.available_on_step
                    ):
                        raise ValueError(
                            f"occupancy source {name!r} requires scalar reset/step data"
                        )
        if (
            self.archive_curriculum is not None
            and self.archive_curriculum.config.strategy == "coverage"
        ):
            if (
                self.occupancy is None
                or self.occupancy.detector.config != self.archive_cell_detector.config
            ):
                raise ValueError(
                    "coverage curriculum requires identical occupancy and archive cell definitions"
                )
            self.occupancy.retain_recent_windows(self.archive_curriculum.config.coverage_windows)

        self.reset_infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self._reset_info_dtypes: dict[str, np.dtype[Any]] = {}
        self._episode_returns = np.zeros(self.num_envs, dtype=np.float64)
        self._episode_lengths = np.zeros(self.num_envs, dtype=np.int64)
        self._episode_indices = np.zeros(self.num_envs, dtype=np.int64)
        self._episode_seeds: list[int | None] = [None for _ in range(self.num_envs)]
        self._start_ids: list[str | None] = [None for _ in range(self.num_envs)]
        self._start_origins = np.full(self.num_envs, "target", dtype=object)
        self._curriculum_cell_ids = np.full(self.num_envs, None, dtype=object)
        self._curriculum_generations = np.full(self.num_envs, -1, dtype=np.int64)
        self._curriculum_previous_cells = np.full(self.num_envs, None, dtype=object)
        self._records: list[EpisodeRecord | TaskEventRecord] = []
        self._pending_reset_mask = np.zeros(self.num_envs, dtype=np.bool_)
        self._pending_start_ids = np.full(self.num_envs, None, dtype=object)
        self._pending_reset_reasons = np.full(self.num_envs, None, dtype=object)
        self._has_pending_resets = False
        self._latest_metric_record: BatchMetricRecord | None = None
        self._combined_terminated = [np.zeros(self.num_envs, dtype=bool) for _ in range(2)]
        self._combined_truncated = [np.zeros(self.num_envs, dtype=bool) for _ in range(2)]
        self._combined_dones = [np.zeros(self.num_envs, dtype=bool) for _ in range(2)]
        self._owned_rewards = [np.zeros(self.num_envs, dtype=np.float32) for _ in range(2)]
        self._empty_indices = np.empty(0, dtype=np.int64)
        self._batch_steps = [
            BatchStep(
                None,
                self._owned_rewards[index],
                self._combined_terminated[index],
                self._combined_truncated[index],
                None,
                {},
                None,
            )
            for index in range(2)
        ]
        self._metric_record: BatchMetricRecord | None = None
        _combine_step_outputs(
            self._combined_terminated[0],
            self._combined_truncated[0],
            self._combined_terminated[0],
            self._combined_truncated[0],
            self._owned_rewards[0],
            self._combined_terminated[1],
            self._combined_truncated[1],
            self._combined_dones[1],
            self._owned_rewards[1],
            self._episode_returns,
            self._episode_lengths,
        )
        self._observation_buffers: list[Any] = []
        self._final_observation_buffers: list[Any] = []
        self._current_observation_buffer = 0
        self._reuse_provider_observations = descriptor.observation_ownership in {
            "owned",
            "safe_view",
        } and bool(getattr(kernel, "observation_encoding_is_view", False))
        self._started_at = time.monotonic()
        self._native_step_seconds_total = 0.0
        self._native_step_calls_total = 0
        self._transition_count_total = 0
        self._closed = False

    def request_resets(
        self,
        mask: np.ndarray,
        *,
        start_ids: Sequence[str | None] | np.ndarray | None = None,
        reason: str = "external",
    ) -> None:
        """Queue lane resets for the boundary after the next completed vector step."""

        if not self._observation_buffers:
            raise RuntimeError("BatchRuntime.reset() must be called before request_resets()")
        if not isinstance(mask, np.ndarray):
            raise TypeError("reset request mask must be a NumPy array")
        if mask.shape != (self.num_envs,):
            raise ValueError(f"reset request mask must have shape ({self.num_envs},)")
        if mask.dtype != np.bool_:
            raise TypeError("reset request mask must have dtype np.bool_")
        if not np.any(mask):
            raise ValueError("reset request mask must select at least one lane")
        if np.any(mask & self._pending_reset_mask):
            lanes = np.flatnonzero(mask & self._pending_reset_mask).tolist()
            raise ValueError(f"lanes already have pending reset requests: {lanes}")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reset request reason must be a non-empty string")

        requested_starts = np.full(self.num_envs, None, dtype=object)
        if start_ids is not None:
            requested_starts = np.asarray(start_ids, dtype=object)
            if requested_starts.shape != (self.num_envs,):
                raise ValueError(f"reset request start_ids must have shape ({self.num_envs},)")
            catalog = set(self.descriptor.start_catalog)
            for lane in np.flatnonzero(mask):
                start_id = requested_starts[int(lane)]
                if start_id is None or str(start_id) not in catalog:
                    raise ValueError(
                        f"unknown requested start id {start_id!r} for lane {int(lane)}"
                    )
                requested_starts[int(lane)] = str(start_id)

        self._pending_reset_mask[mask] = True
        self._pending_start_ids[mask] = requested_starts[mask]
        self._pending_reset_reasons[mask] = reason.strip()
        self._has_pending_resets = True

    def _seed_for(self, lane: int, episode_index: int) -> int:
        sequence = np.random.SeedSequence(
            [self.run_seed, self.global_lane_ids[lane], episode_index]
        )
        return int(sequence.generate_state(1, dtype=np.uint32)[0])

    def _start_for(self, lane: int, episode_index: int) -> str | None:
        catalog = self.descriptor.start_catalog
        if not catalog:
            return None
        if self.descriptor.lane_start_ids:
            if len(self.descriptor.lane_start_ids) != self.num_envs:
                raise ValueError("lane_start_ids must contain one start for every lane")
            return self.descriptor.lane_start_ids[lane]
        probabilities = self.descriptor.start_probabilities
        if not probabilities:
            probabilities = tuple(1.0 / len(catalog) for _ in catalog)
        sequence = np.random.SeedSequence(
            [self.run_seed, self.global_lane_ids[lane], episode_index, 0x53544152]
        )
        generator = np.random.default_rng(sequence)
        return catalog[int(generator.choice(len(catalog), p=probabilities))]

    def _normalize_seeds(self, seed: int | Sequence[int | None] | None) -> list[int | None]:
        if seed is None:
            return [self._seed_for(lane, 0) for lane in range(self.num_envs)]
        if isinstance(seed, int):
            return [seed + lane_id for lane_id in self.global_lane_ids]
        seeds = list(seed)
        if len(seeds) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} reset seeds, got {len(seeds)}")
        if all(value is None for value in seeds):
            return [self._seed_for(lane, 0) for lane in range(self.num_envs)]
        return [None if value is None else int(value) for value in seeds]

    @property
    def episode_start_ids(self) -> tuple[str | None, ...]:
        """Resolved start identities for the active episodes."""
        return tuple(self._start_ids)

    @property
    def episode_seeds(self) -> tuple[int | None, ...]:
        """Seeds of the active episode in each vector lane."""

        return tuple(self._episode_seeds)

    def reset(
        self,
        *,
        seed: int | Sequence[int | None] | None = None,
        options_by_lane: Sequence[Mapping[str, Any]] | None = None,
    ) -> Any:
        self._episode_returns.fill(0.0)
        self._episode_lengths.fill(0)
        self._episode_indices.fill(0)
        self._start_origins[:] = "target"
        self._curriculum_cell_ids[:] = None
        self._curriculum_generations.fill(-1)
        mask = np.ones(self.num_envs, dtype=bool)
        starts = [self._start_for(lane, 0) for lane in range(self.num_envs)]
        options = self._reset_options(mask, starts, options_by_lane)
        normalized_seeds = self._normalize_seeds(seed)
        observations, infos = self.provider.reset(seed=normalized_seeds, options=options)
        if not isinstance(infos, Mapping):
            raise TypeError("native provider reset infos must be a columnar mapping")
        self._remember_reset_info_dtypes(infos)
        self.kernel.on_reset(observations, infos, mask)
        encoded = self.kernel.encode_observations(observations)
        if self._reuse_provider_observations:
            self._observation_buffers = [
                _empty_tree_like(encoded),
                _empty_tree_like(encoded),
            ]
            initial_observations = encoded
        else:
            self._observation_buffers = [_copy_tree(encoded), _empty_tree_like(encoded)]
            initial_observations = self._observation_buffers[0]
        self._final_observation_buffers = [
            _empty_tree_like(encoded),
            _empty_tree_like(encoded),
        ]
        self._current_observation_buffer = 0
        info_columns = _InfoColumns(infos, self.num_envs)
        self.reset_infos = [info_columns.lane(lane) for lane in range(self.num_envs)]
        self._start_ids = self._actual_start_ids(infos, starts, mask)
        self._episode_seeds = list(normalized_seeds)
        if self.archive_curriculum is not None:
            self._set_curriculum_reset_baselines(infos, mask)
        self._assign_occupancy(infos, mask=mask, origin="normal")
        if self.recording is not None:
            self.recording.reset(mask)
        return initial_observations

    def _reset_options(
        self,
        mask: np.ndarray,
        starts: Sequence[str | None],
        options_by_lane: Sequence[Mapping[str, Any]] | None = None,
        snapshots: Sequence[Any | None] | None = None,
    ) -> dict[str, Any]:
        if options_by_lane is None:
            lane_options: tuple[dict[str, Any], ...] = tuple({} for _ in range(self.num_envs))
        else:
            if len(options_by_lane) != self.num_envs:
                raise ValueError(
                    f"expected {self.num_envs} lane reset options, got {len(options_by_lane)}"
                )
            lane_options = tuple(dict(value) for value in options_by_lane)
        if any(lane_options):
            raise ValueError(
                "native providers do not support arbitrary per-lane reset options; "
                "use configured start indices"
            )
        options: dict[str, Any] = {"reset_mask": mask.copy()}
        if self.descriptor.start_catalog:
            options["start_ids"] = np.asarray(starts, dtype=object)
        if snapshots is not None:
            if len(snapshots) != self.num_envs:
                raise ValueError(
                    f"expected {self.num_envs} snapshot reset values, got {len(snapshots)}"
                )
            snapshot_values = tuple(snapshots)
            if any(
                snapshot_values[lane] is not None and not bool(mask[lane])
                for lane in range(self.num_envs)
            ):
                raise ValueError("snapshot reset values may only select reset lanes")
            options["snapshots"] = snapshot_values
        return options

    def archive_signal_values(
        self,
        signal: str,
        infos: Mapping[str, Any],
        *,
        mask: np.ndarray | None = None,
        source: str,
    ) -> np.ndarray:
        selected = (
            np.ones(self.num_envs, dtype=np.bool_)
            if mask is None
            else np.asarray(mask, dtype=np.bool_)
        )
        if selected.shape != (self.num_envs,):
            raise ValueError(f"archive signal mask must have shape ({self.num_envs},)")
        try:
            values = np.asarray(self.kernel.archive_signal_values(signal, infos, mask=selected))
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"provider {source} infos cannot resolve archive signal {signal!r}: {exc}"
            ) from exc
        if values.shape != (self.num_envs,):
            raise ValueError(
                f"resolved {source} archive signal {signal!r} must have shape "
                f"({self.num_envs},), "
                f"got {values.shape}"
            )
        return values

    def validate_archive_signal(self, signal: str) -> None:
        self.kernel.validate_archive_signal(signal)

    def state_archive_cell_keys(
        self,
        infos: Mapping[str, Any],
        *,
        mask: np.ndarray | None = None,
        source: str,
    ) -> tuple[bytes, ...]:
        detector = self.archive_cell_detector
        if detector is None:
            raise RuntimeError("state archive cell detector is disabled")
        return self._cell_keys_with_detector(
            detector,
            infos,
            mask=mask,
            source=source,
        )

    def _cell_keys_with_detector(
        self,
        detector: ArchiveCellDetector,
        infos: Mapping[str, Any],
        *,
        mask: np.ndarray | None,
        source: str,
    ) -> tuple[bytes, ...]:
        values = self._cell_values(detector, infos, mask=mask, source=source)
        if mask is None:
            return detector.keys(values, n_envs=self.num_envs)
        keys = iter(
            detector.keys_from_indices(detector.indices(values, n_envs=self.num_envs, mask=mask))
        )
        return tuple(next(keys) if active else b"" for active in mask)

    def _cell_values(self, detector, infos, *, mask, source):
        selected = (
            np.ones(self.num_envs, dtype=np.bool_)
            if mask is None
            else np.asarray(mask, dtype=np.bool_)
        )
        values: dict[tuple[str, str], np.ndarray] = {}
        for selector in detector.selectors:
            selector_kind, selector_name = selector
            if selector_kind == "signal":
                values[selector] = self.archive_signal_values(
                    selector_name,
                    infos,
                    mask=selected,
                    source=source,
                )
                continue
            if selector_name not in infos:
                raise ValueError(
                    f"provider {source} infos cannot resolve archive cell source {selector_name!r}"
                )
            raw_values = np.asarray(infos[selector_name])
            if raw_values.shape != (self.num_envs,):
                raise ValueError(
                    f"archive cell source {selector_name!r} must have shape "
                    f"({self.num_envs},), got {raw_values.shape}"
                )
            presence = infos.get(f"_{selector_name}")
            if presence is not None:
                present = np.asarray(presence, dtype=np.bool_)
                if present.shape != (self.num_envs,) or np.any(selected & ~present):
                    raise ValueError(
                        f"archive cell source {selector_name!r} is absent for active lanes"
                    )
            values[selector] = raw_values
        return values

    def _assign_occupancy(self, infos, *, mask=None, origin=None):
        if self.occupancy is None or (mask is not None and not np.any(mask)):
            return
        values = self._cell_values(self.occupancy.detector, infos, mask=mask, source="occupancy")
        self.occupancy.assign(values, mask=mask, origin=origin)

    def drain_occupancy(self, *, final=False):
        return () if self.occupancy is None else self.occupancy.drain(final=final)

    def occupancy_state(self, *, recovery_cursor):
        if self.occupancy is None:
            raise RuntimeError("occupancy tracking is disabled")
        return self.occupancy.export_state(recovery_cursor=recovery_cursor)

    def restore_occupancy(self, state, *, recovery_cursor, initial_step=0):
        if self.occupancy is None:
            raise RuntimeError("occupancy tracking is disabled")
        return self.occupancy.restore_state(
            state,
            recovery_cursor=recovery_cursor,
            initial_step=initial_step,
        )

    def policy_cell_keys(
        self,
        cell_config: Mapping[str, Any],
        infos: Mapping[str, Any],
        *,
        mask: np.ndarray | None = None,
        source: str,
    ) -> tuple[bytes, ...]:
        """Resolve a declared policy cell detector without enabling snapshots."""

        normalized = normalize_archive_cell_config(
            cell_config,
            label="policy.cell_detector",
        )
        cache_key = canonical_json_sha256(normalized)
        detector = self._policy_cell_detectors.get(cache_key)
        if detector is None:
            config = ArchiveCellConfig.from_mapping(
                normalized,
                label="policy.cell_detector",
            )
            if config.sources:
                raise ValueError("executable policy cell detectors require semantic signals")
            for signal in config.signals:
                self.kernel.validate_archive_signal(signal)
            detector = ArchiveCellDetector(config)
            self._policy_cell_detectors[cache_key] = detector
        return self._cell_keys_with_detector(
            detector,
            infos,
            mask=mask,
            source=source,
        )

    def policy_reset_cell_keys(
        self,
        cell_config: Mapping[str, Any],
    ) -> tuple[bytes, ...]:
        if any(not info for info in self.reset_infos):
            raise RuntimeError("policy reset cell keys require an initialized runtime")
        return self.policy_cell_keys(
            cell_config,
            self._columnar_reset_infos(),
            source="reset",
        )

    def state_archive_reset_cell_keys(self) -> tuple[bytes, ...]:
        if any(not info for info in self.reset_infos):
            raise RuntimeError("state archive reset cell keys require an initialized runtime")
        return self.state_archive_cell_keys(self._columnar_reset_infos(), source="reset")

    def _remember_reset_info_dtypes(self, infos: Mapping[str, Any]) -> None:
        for key, value in infos.items():
            if isinstance(key, str) and not key.startswith("_") and isinstance(value, np.ndarray):
                self._reset_info_dtypes[key] = value.dtype

    def _columnar_reset_infos(self) -> dict[str, np.ndarray]:
        keys = set().union(*(info.keys() for info in self.reset_infos))
        return {
            key: np.asarray(
                [info.get(key) for info in self.reset_infos],
                dtype=self._reset_info_dtypes.get(key),
            )
            for key in keys
            if not key.startswith("_")
        }

    def _set_curriculum_reset_baselines(
        self,
        reset_infos: Mapping[str, Any],
        mask: np.ndarray,
        *,
        selections: Mapping[int, ArchiveSelection] | None = None,
    ) -> None:
        curriculum = self.archive_curriculum
        if curriculum is None:
            return
        detector = self.archive_cell_detector
        if detector is None:
            raise RuntimeError("archive curriculum has no cell detector")
        cell_keys = self.state_archive_cell_keys(
            reset_infos,
            mask=mask,
            source="reset",
        )
        selections = selections or {}
        for lane in np.flatnonzero(mask):
            lane_index = int(lane)
            cell_id = cell_keys[lane_index].decode("ascii")
            selection = selections.get(lane_index)
            if selection is not None and cell_id != selection.cell_id:
                raise ValueError(
                    f"archive lane {lane_index} restored cell {cell_id!r}; "
                    f"expected {selection.cell_id!r}"
                )
            self._curriculum_previous_cells[lane_index] = cell_id

    def _actual_start_ids(
        self,
        reset_infos: Mapping[str, Any],
        requested: Sequence[str | None],
        mask: np.ndarray,
    ) -> list[str | None]:
        values = reset_infos.get("start_id")
        if values is None:
            if self.descriptor.start_catalog and any(
                bool(mask[lane]) and requested[lane] is not None for lane in range(self.num_envs)
            ):
                raise ValueError("provider reset infos must report actual start_id")
            return list(requested)
        values = np.asarray(values, dtype=object)
        if values.shape != (self.num_envs,):
            raise ValueError("reset start_id must contain one value per lane")
        presence = reset_infos.get("_start_id")
        if presence is not None:
            present = np.asarray(presence, dtype=bool)
            if present.shape != (self.num_envs,) or np.any(mask & ~present):
                raise ValueError("provider reset infos omit the actual start for a reset lane")
        return [None if value is None else str(value) for value in values]

    @staticmethod
    def _bool_batch(value: Any, name: str, num_envs: int) -> np.ndarray:
        result = np.asarray(value, dtype=bool)
        if result.shape != (num_envs,):
            raise ValueError(f"{name} must have shape ({num_envs},), got {result.shape}")
        return result

    def _archive_mask(self, mask: np.ndarray) -> np.ndarray:
        if not isinstance(mask, np.ndarray):
            raise TypeError("state archive mask must be a NumPy array")
        if mask.dtype != np.bool_ or mask.shape != (self.num_envs,):
            raise ValueError(
                f"state archive mask must have dtype bool and shape ({self.num_envs},)"
            )
        if not np.any(mask):
            raise ValueError("state archive mask must select at least one lane")
        return mask

    @property
    def supports_live_continuation(self) -> bool:
        return bool(
            self.num_envs == 1
            and self.descriptor.live_snapshots_deterministic
            and self.descriptor.snapshot_codec_id
            and self.descriptor.snapshot_compatibility_id
        )

    def _runtime_lane_state(self, lane: int) -> RuntimeLaneState:
        return RuntimeLaneState(
            episode_index=int(self._episode_indices[lane]),
            episode_return=float(self._episode_returns[lane]),
            episode_length=int(self._episode_lengths[lane]),
            episode_seed=self._episode_seeds[lane],
            start_id=self._start_ids[lane],
            start_origin=str(self._start_origins[lane]),
        )

    def capture_live_continuation(self) -> dict[str, Any]:
        """Capture one initialized lane for local, same-environment debugging."""
        if not self.supports_live_continuation or np.any(self._pending_reset_mask):
            raise ValueError("the active lane cannot be captured for continuation")
        mask = np.ones(1, dtype=bool)
        codec = SNAPSHOT_CODECS.resolve(
            self.descriptor.snapshot_codec_id, provider_id=self.descriptor.provider_id
        )
        payloads, _ = codec.capture(self.provider, mask)
        task_state = self.kernel.capture_lane_states(mask)[0]
        if payloads[0] is None or task_state is None:
            raise ValueError("the active lane did not provide continuation state")
        return {
            "compatibility": self.descriptor.snapshot_compatibility_id,
            "provider_state": np.frombuffer(payloads[0], dtype=np.uint8),
            "task_state": task_state.to_dict(),
            "runtime_state": self._runtime_lane_state(0).to_dict(),
        }

    def restore_live_continuation(self, point: Mapping[str, Any]) -> Any:
        """Restore an internally captured continuation in an initialized lane."""
        if (
            not self.supports_live_continuation
            or point["compatibility"] != self.descriptor.snapshot_compatibility_id
            or np.any(self._pending_reset_mask)
        ):
            raise ValueError("the active environment is incompatible with the recorded state")
        selected = np.ones(1, dtype=bool)
        codec = SNAPSHOT_CODECS.resolve(
            self.descriptor.snapshot_codec_id, provider_id=self.descriptor.provider_id
        )
        handles = codec.restore(self.provider, [point["provider_state"].tobytes()], selected)
        return self._restore_snapshot_lanes(
            selected,
            handles,
            [TaskLaneState.from_dict(point["task_state"])],
            [RuntimeLaneState.from_dict(point["runtime_state"])],
            origin="target",
        )

    def capture_archive_entries(
        self,
        mask: np.ndarray,
        *,
        restore_semantics: str | None = None,
        metadata_by_lane: Mapping[int, Mapping[str, Any]] | None = None,
        created_step: int | None = None,
    ) -> tuple[str | None, ...]:
        archive = self.state_archive
        if archive is None or self.state_archive_config is None:
            raise RuntimeError("state archive is disabled")
        selected = self._archive_mask(mask)
        if np.any(selected & self._pending_reset_mask):
            lanes = np.flatnonzero(selected & self._pending_reset_mask).tolist()
            raise ValueError(f"cannot archive lanes with pending resets: {lanes}")
        semantics = (
            str(restore_semantics)
            if restore_semantics is not None
            else str(self.state_archive_config["restore_semantics"])
        )
        started_at = time.perf_counter()
        payloads, handles = archive.codec.capture(self.provider, selected)
        if len(payloads) != self.num_envs or len(handles) != self.num_envs:
            raise ValueError("snapshot codec capture must return one value per lane")
        task_states = (
            self.kernel.capture_lane_states(selected)
            if semantics == "continuation"
            else tuple(None for _ in range(self.num_envs))
        )
        result: list[str | None] = [None for _ in range(self.num_envs)]
        for lane in np.flatnonzero(selected):
            lane_index = int(lane)
            payload = payloads[lane_index]
            if payload is None:
                raise ValueError(f"snapshot codec returned no payload for lane {lane_index}")
            runtime_state = self._runtime_lane_state(lane_index) if semantics == "continuation" else None
            entry = archive.create_entry(
                payload=payload,
                handle=handles[lane_index],
                task_state=task_states[lane_index],
                runtime_state=runtime_state,
                restore_semantics=semantics,
                created_step=(
                    self._transition_count_total if created_step is None else int(created_step)
                ),
                metadata=(metadata_by_lane or {}).get(lane_index),
            )
            result[lane_index] = entry.entry_id
        curriculum = self.archive_curriculum
        if curriculum is not None:
            curriculum.note_capture(time.perf_counter() - started_at)
        return tuple(result)

    def restore_archive_entries(
        self,
        mask: np.ndarray,
        entry_ids: Sequence[str | None],
        *,
        origin: str = "archive",
    ) -> Any:
        archive = self.state_archive
        if archive is None:
            raise RuntimeError("state archive is disabled")
        selected = self._archive_mask(mask)
        if len(entry_ids) != self.num_envs:
            raise ValueError("archive restore requires one entry id per lane")
        if np.any(selected & self._pending_reset_mask):
            lanes = np.flatnonzero(selected & self._pending_reset_mask).tolist()
            raise ValueError(f"cannot restore lanes with pending resets: {lanes}")
        entries = [None for _ in range(self.num_envs)]
        payloads: list[bytes | None] = [None for _ in range(self.num_envs)]
        handles: list[Any | None] = [None for _ in range(self.num_envs)]
        for lane in np.flatnonzero(selected):
            lane_index = int(lane)
            entry_id = entry_ids[lane_index]
            if entry_id is None:
                raise ValueError(f"archive restore lane {lane_index} has no entry id")
            entry = archive.entry(entry_id)
            entries[lane_index] = entry
            payloads[lane_index] = archive.payload(entry_id)
            handles[lane_index] = archive.live_handle(entry_id)
        if any(handles[int(lane)] is None for lane in np.flatnonzero(selected)):
            handles = list(archive.codec.restore(self.provider, payloads, selected))
        continuation = [
            entry if entry is not None and entry.restore_semantics == "continuation" else None
            for entry in entries
        ]
        return self._restore_snapshot_lanes(
            selected,
            handles,
            [entry.task_state if entry is not None else None for entry in continuation],
            [entry.runtime_state if entry is not None else None for entry in continuation],
            origin=origin,
        )

    def _restore_snapshot_lanes(
        self,
        selected: np.ndarray,
        handles: Sequence[Any | None],
        task_states: Sequence[TaskLaneState | None],
        runtime_states: Sequence[RuntimeLaneState | None],
        *,
        origin: str,
    ) -> Any:
        starts = list(self._start_ids)
        for lane in np.flatnonzero(selected):
            starts[int(lane)] = None
        started_at = time.perf_counter()
        observations, infos = self.provider.reset(
            seed=[None for _ in range(self.num_envs)],
            options=self._reset_options(selected, starts, snapshots=handles),
        )
        reset_seconds = time.perf_counter() - started_at
        if not isinstance(infos, Mapping):
            raise TypeError("archive restore infos must be columnar")
        self.kernel.on_reset(observations, infos, selected)
        continuation_mask = np.asarray(
            [bool(selected[lane]) and runtime_states[lane] is not None for lane in range(self.num_envs)],
            dtype=np.bool_,
        )
        if np.any(continuation_mask):
            self.kernel.restore_lane_states(task_states, continuation_mask)
        encoded = self.kernel.encode_observations(observations)
        _copy_tree_lanes(
            self._observation_buffers[self._current_observation_buffer],
            encoded,
            selected,
        )
        info_columns = _InfoColumns(infos, self.num_envs)
        for lane in np.flatnonzero(selected):
            lane_index = int(lane)
            self.reset_infos[lane_index] = info_columns.lane(lane_index)
            state = runtime_states[lane_index]
            if state is not None:
                self._episode_indices[lane_index] = state.episode_index
                self._episode_returns[lane_index] = state.episode_return
                self._episode_lengths[lane_index] = state.episode_length
                self._episode_seeds[lane_index] = state.episode_seed
                self._start_ids[lane_index] = state.start_id
                self._start_origins[lane_index] = state.start_origin
            else:
                self._episode_returns[lane_index] = 0.0
                self._episode_lengths[lane_index] = 0
                self._episode_seeds[lane_index] = None
                self._start_ids[lane_index] = None
                self._start_origins[lane_index] = "archive"
        if self.archive_curriculum is not None:
            self.archive_curriculum.note_reset(
                int(np.count_nonzero(selected)),
                reset_seconds,
            )
        self._assign_occupancy(infos, mask=selected, origin=origin)
        return self._observation_buffers[self._current_observation_buffer]

    def _capture_curriculum_candidates(
        self,
        infos: Mapping[str, Any],
        dones: np.ndarray,
        pending_reset_mask: np.ndarray,
    ) -> None:
        curriculum = self.archive_curriculum
        if curriculum is None:
            return
        cell_keys = self.state_archive_cell_keys(
            infos,
            source="step",
        )
        cells = np.empty(self.num_envs, dtype=object)
        candidate_mask = np.zeros(self.num_envs, dtype=np.bool_)
        for lane in range(self.num_envs):
            cell_id = cell_keys[lane].decode("ascii")
            cells[lane] = cell_id
            previous = self._curriculum_previous_cells[lane]
            if (
                previous is not None
                and cell_id != previous
                and not bool(dones[lane])
                and not bool(pending_reset_mask[lane])
            ):
                candidate_mask[lane] = True
            self._curriculum_previous_cells[lane] = cell_id
        candidate_count = int(np.count_nonzero(candidate_mask))
        curriculum.note_candidates(candidate_count)
        if candidate_count == 0:
            return
        planned = curriculum.plan_admissions(
            {int(lane): str(cells[int(lane)]) for lane in np.flatnonzero(candidate_mask)}
        )
        candidate_mask[:] = False
        for lane in planned:
            candidate_mask[lane] = True
        if not planned:
            return
        try:
            entry_ids = self.capture_archive_entries(
                candidate_mask,
                metadata_by_lane={lane: {"cell_id": cell} for lane, cell in planned.items()},
            )
        except Exception:
            curriculum.commit_admissions({})
            curriculum.persist(self.state_archive)
            raise
        curriculum.commit_admissions({lane: entry_ids[lane] for lane in planned})
        curriculum.persist(self.state_archive)

    def curriculum_begin_rollout(self) -> None:
        if self.archive_curriculum is not None:
            if self.archive_curriculum.config.strategy == "coverage":
                self.archive_curriculum.update_coverage(self.occupancy.recent_counts())
            self.archive_curriculum.begin_rollout()
            if len(self.curriculum_reports) >= 64:
                raise RuntimeError(
                    "curriculum reports require a logging boundary before further collection"
                )
            self.curriculum_reports.append(
                (self._transition_count_total, self.archive_curriculum.distribution_report())
            )

    def curriculum_complete_rollout(self) -> dict[str, float]:
        curriculum = self.archive_curriculum
        if curriculum is None:
            return {}
        payload = curriculum.complete_rollout()
        curriculum.persist(self.state_archive)
        self.state_archive.seal(step=self._transition_count_total, status="recoverable")
        if curriculum.schedule_activation():
            self.request_resets(
                curriculum.archive_lane_mask,
                reason="archive_curriculum_activation",
            )
        return payload

    def submit_curriculum_feedback(self, cell_id: str, value_error: float) -> None:
        if self.archive_curriculum is None:
            raise RuntimeError("archive curriculum is disabled")
        self.archive_curriculum.submit_feedback(cell_id, value_error)

    def state_archive_summary(self) -> Mapping[str, Any] | None:
        if self.state_archive is None:
            return None
        summary = self.state_archive.summary()
        if self.archive_curriculum is not None:
            summary["curriculum"] = self.archive_curriculum.artifact_summary()
        return summary

    def state_archive_view(self, view_id: str) -> Mapping[str, Any] | None:
        if self.state_archive is None:
            raise RuntimeError("state archive is disabled")
        return self.state_archive.view_document(view_id)

    def write_state_archive_view(
        self,
        view_id: str,
        document: Mapping[str, Any],
        *,
        referenced_entry_ids: Sequence[str],
    ) -> Mapping[str, Any]:
        if self.state_archive is None:
            raise RuntimeError("state archive is disabled")
        return self.state_archive.write_view(
            view_id,
            document,
            referenced_entry_ids=referenced_entry_ids,
        )

    def retain_state_archive_entries(
        self,
        entry_ids: Sequence[str],
    ) -> Mapping[str, int]:
        if self.state_archive is None:
            raise RuntimeError("state archive is disabled")
        return self.state_archive.retain_entries(entry_ids)

    def seal_state_archive(
        self,
        *,
        step: int | None = None,
        status: str = "recoverable",
        referenced_entry_ids: Sequence[str] | None = None,
    ) -> Mapping[str, Any]:
        if self.state_archive is None:
            raise RuntimeError("state archive is disabled")
        return self.state_archive.seal(
            step=self._transition_count_total if step is None else int(step),
            status=status,
            referenced_entry_ids=referenced_entry_ids,
        )

    def preflight_state_archive_round_trip(self, *, seed: int) -> dict[str, Any]:
        """Prove exact portable capture/restore through the runtime boundary."""

        if self.state_archive is None:
            raise RuntimeError("state archive is disabled")
        observations = self.reset(seed=seed)
        lane = 0
        before = _copy_tree_lane(observations, lane)
        mask = np.zeros(self.num_envs, dtype=np.bool_)
        mask[lane] = True
        entry_ids = self.capture_archive_entries(mask)
        entry_id = entry_ids[lane]
        assert entry_id is not None
        probe_entry = self.state_archive.entry(entry_id).to_dict()
        probe_payload = self.state_archive.payload(entry_id)
        policy_actions = _deterministic_action_batch(self.action_space, self.num_envs)
        first_step = self.step(policy_actions)
        first_observation = _copy_tree_lane(first_step.observations, lane)
        first_reward = float(first_step.rewards[lane])
        first_terminated = bool(first_step.terminated[lane])
        first_truncated = bool(first_step.truncated[lane])
        # Curriculum maintenance can prune this probe outside its retained representatives.
        self.state_archive.import_entry(probe_entry, probe_payload)
        restored = self.restore_archive_entries(mask, entry_ids)
        if not _tree_equal(before, _copy_tree_lane(restored, lane)):
            raise ValueError("state archive round trip changed the policy observation")
        second_step = self.step(policy_actions)
        continuation_matches = (
            _tree_equal(first_observation, _copy_tree_lane(second_step.observations, lane))
            and first_reward == float(second_step.rewards[lane])
            and first_terminated == bool(second_step.terminated[lane])
            and first_truncated == bool(second_step.truncated[lane])
        )
        if not continuation_matches:
            raise ValueError("state archive round trip changed deterministic one-step continuation")
        return {
            "schema_version": 1,
            "semantic_id": self.state_archive.summary()["semantic_id"],
            "provider_id": self.descriptor.provider_id,
            "codec_id": self.descriptor.snapshot_codec_id,
            "entry_id": entry_id,
            "preflight_lanes": self.num_envs,
            "restore_entries": True,
            "observation_exact": True,
            "one_step_continuation_exact": True,
            "masked_capture": True,
            "portable_payload": True,
            "deterministic_continuation_declared": True,
        }

    def preflight_state_archive_capture(self, *, seed: int) -> dict[str, Any]:
        """Prove masked portable capture without restoring an entry."""

        if self.state_archive is None:
            raise RuntimeError("state archive is disabled")
        self.reset(seed=seed)
        lane = 0
        mask = np.zeros(self.num_envs, dtype=np.bool_)
        mask[lane] = True
        entry_ids = self.capture_archive_entries(mask)
        entry_id = entry_ids[lane]
        assert entry_id is not None
        return {
            "schema_version": 1,
            "semantic_id": self.state_archive.summary()["semantic_id"],
            "provider_id": self.descriptor.provider_id,
            "codec_id": self.descriptor.snapshot_codec_id,
            "entry_id": entry_id,
            "preflight_lanes": self.num_envs,
            "restore_entries": False,
            "masked_capture": True,
            "portable_payload": True,
            "deterministic_continuation_declared": True,
        }

    def step(self, actions: Any) -> BatchStep:
        if not self._observation_buffers:
            raise RuntimeError("BatchRuntime.reset() must be called before step()")
        if self.occupancy is not None and len(self.occupancy.completed) >= 64:
            raise RuntimeError("drain occupancy summaries before collecting more transitions")
        native_actions = self.kernel.map_actions(actions)
        if self.recording is not None:
            self.recording.before_step(actions, native_actions)
        started_at = time.perf_counter()
        observations, native_rewards, provider_terminated, provider_truncated, infos = (
            self.provider.step(native_actions)
        )
        self._native_step_seconds_total += time.perf_counter() - started_at
        self._native_step_calls_total += 1
        if not isinstance(infos, Mapping):
            raise TypeError("native provider step infos must be a columnar mapping")
        native_rewards = np.asarray(native_rewards)
        if native_rewards.shape != (self.num_envs,):
            raise ValueError(
                f"provider rewards must have shape ({self.num_envs},), got {native_rewards.shape}"
            )
        provider_terminated = self._bool_batch(
            provider_terminated,
            "provider terminated",
            self.num_envs,
        )
        provider_truncated = self._bool_batch(
            provider_truncated,
            "provider truncated",
            self.num_envs,
        )
        task_step = self.kernel.process(
            native_rewards, provider_terminated, provider_truncated, infos
        )
        if task_step.metrics:
            if self._metric_record is None:
                self._metric_record = BatchMetricRecord(
                    num_envs=self.num_envs,
                    metrics=task_step.metrics,
                )
            self._latest_metric_record = self._metric_record
        else:
            self._latest_metric_record = None
        task_terminated = task_step.terminated
        task_truncated = task_step.truncated
        next_buffer_index = 1 - self._current_observation_buffer
        terminated = self._combined_terminated[next_buffer_index]
        truncated = self._combined_truncated[next_buffer_index]
        dones = self._combined_dones[next_buffer_index]
        rewards = self._owned_rewards[next_buffer_index]
        any_done = _combine_step_outputs(
            provider_terminated,
            provider_truncated,
            task_terminated,
            task_truncated,
            task_step.rewards,
            terminated,
            truncated,
            dones,
            rewards,
            self._episode_returns,
            self._episode_lengths,
        )
        if any_done and self._latest_metric_record is not None:
            # Reset hooks may reuse and mutate the task kernel's metric arrays.
            # Preserve the terminal transition before any completed lanes reset.
            self._latest_metric_record = BatchMetricRecord(
                num_envs=self.num_envs,
                metrics=_copy_tree(task_step.metrics),
            )
        if self.occupancy is not None:
            selected = ~dones if any_done else self.occupancy.all_lanes
            values = self._cell_values(self.occupancy.detector, infos, mask=selected, source="step")
            self.occupancy.collect(values, mask=selected if any_done else None)
        forced_reset_mask = self._pending_reset_mask
        forced_only_mask = self._pending_reset_mask
        if self._has_pending_resets:
            forced_reset_mask = self._pending_reset_mask.copy()
            forced_only_mask = forced_reset_mask & ~dones
            if np.any(forced_only_mask):
                terminated[forced_only_mask] = False
                truncated[forced_only_mask] = True
                dones[forced_only_mask] = True
                any_done = True
        done_indices = np.flatnonzero(dones) if any_done else self._empty_indices
        transition_cell_ids = self._curriculum_cell_ids.copy()
        transition_generations = self._curriculum_generations.copy()
        transition_episode_indices = self._episode_indices.copy()
        curriculum_feedback_dones = np.zeros(self.num_envs, dtype=np.bool_)
        control_boundaries = np.zeros(self.num_envs, dtype=np.bool_)
        curriculum = self.archive_curriculum
        if curriculum is not None:
            control_boundaries = forced_only_mask & np.asarray(
                self._pending_reset_reasons == "archive_curriculum_activation",
                dtype=np.bool_,
            )
            self._capture_curriculum_candidates(infos, dones, self._pending_reset_mask)
            old_curriculum = np.asarray(self._start_origins == "curriculum", dtype=np.bool_)
            curriculum_feedback_dones = dones & ~control_boundaries & old_curriculum
            for lane in np.flatnonzero(curriculum_feedback_dones):
                cell_id = transition_cell_ids[int(lane)]
                if cell_id is None:
                    raise RuntimeError("curriculum-origin episode has no snapshot cell id")
                curriculum.close_episode(str(cell_id))
            curriculum.note_transition_batch(int(np.count_nonzero(old_curriculum)))

        diagnostics = None
        if self.capture_step_diagnostics:
            lane = 0
            terminal_frame = _optional_lane_zero_frame(self.provider) if bool(dones[lane]) else None
            outcome = Outcome(int(np.asarray(task_step.outcomes)[lane]))
            if (
                outcome == Outcome.NEUTRAL
                and bool(truncated[lane])
                and not bool(forced_only_mask[lane])
            ):
                outcome = Outcome.TIMEOUT
            event_bits = int(np.asarray(task_step.event_bits, dtype=np.uint64)[lane])
            events = event_names_from_bits(event_bits, self.kernel.event_names)
            event_transitions: dict[str, tuple[Any, Any]] = {}
            for name in events:
                transition = task_step.event_transitions.get(name)
                if transition is None:
                    continue
                source, target = transition
                event_transitions[name] = (
                    _copy_tree_lane(np.asarray(source), lane),
                    _copy_tree_lane(np.asarray(target), lane),
                )
            next_episode_seed = (
                self._seed_for(lane, int(self._episode_indices[lane]) + 1)
                if bool(dones[lane])
                else None
            )
            effective_action = getattr(self.kernel, "effective_action", None)
            override_rule_id = getattr(self.kernel, "action_override_rule_id", None)
            diagnostics = StepDiagnostics(
                episode_index=int(self._episode_indices[lane]),
                episode_seed=self._episode_seeds[lane],
                start_id=self._start_ids[lane],
                policy_action=_copy_tree_lane(actions, lane),
                effective_policy_action=(
                    effective_action(lane)
                    if callable(effective_action)
                    else _copy_tree_lane(actions, lane)
                ),
                native_action=_copy_tree_lane(native_actions, lane),
                action_override_rule_id=(
                    override_rule_id(lane) if callable(override_rule_id) else None
                ),
                provider_reward=float(native_rewards[lane]),
                provider_terminated=bool(provider_terminated[lane]),
                provider_truncated=bool(provider_truncated[lane]),
                provider_info=_InfoColumns(infos, self.num_envs).lane(lane),
                task_reward=float(task_step.rewards[lane]),
                task_terminated=bool(task_terminated[lane]),
                task_truncated=bool(task_truncated[lane]),
                outcome=outcome,
                events=events,
                task_metrics=self._lane_metrics(task_step.metrics, lane),
                event_transitions=event_transitions,
                reward=float(rewards[lane]),
                terminated=bool(terminated[lane]),
                truncated=bool(truncated[lane]),
                next_episode_seed=next_episode_seed,
                terminal_frame=terminal_frame,
            )

        if self.recording is not None:
            self.recording.transition(
                infos, native_rewards, provider_terminated, provider_truncated,
                rewards, terminated, truncated, task_step, forced_only_mask,
            )

        encoded_transition = self.kernel.encode_observations(observations)
        if self._reuse_provider_observations and not any_done:
            next_observations = encoded_transition
        else:
            # Terminal observations must survive the provider's masked reset.
            next_observations = self._observation_buffers[next_buffer_index]
            _copy_tree_into(next_observations, encoded_transition)

        if getattr(self.kernel, "has_events", True):
            self._append_event_records(task_step)
        transition_info: Mapping[str, Any] = infos
        reset_info: Mapping[str, Any] | None = None
        final_observations = None
        if done_indices.size:
            final_observations = self._final_observation_buffers[next_buffer_index]
            _copy_tree_lanes(final_observations, next_observations, dones)
            owned_transition_info = _copy_tree(infos)
            for name, values in (
                ("gradlab_episode_return", self._episode_returns.copy()),
                ("gradlab_episode_length", self._episode_lengths.copy()),
                (
                    "gradlab_episode_elapsed",
                    np.full(
                        self.num_envs,
                        time.monotonic() - self._started_at,
                        dtype=np.float64,
                    ),
                ),
            ):
                owned_transition_info[name] = values
                owned_transition_info[f"_{name}"] = dones.copy()
            boundary_reasons = np.full(self.num_envs, None, dtype=object)
            reset_reasons = np.full(self.num_envs, None, dtype=object)
            for lane in done_indices:
                lane_index = int(lane)
                if bool(forced_only_mask[lane_index]):
                    boundary_reasons[lane_index] = "forced_reset"
                    reset_reasons[lane_index] = self._pending_reset_reasons[lane_index]
                elif bool(terminated[lane_index]):
                    boundary_reasons[lane_index] = "terminated"
                else:
                    boundary_reasons[lane_index] = "truncated"
            owned_transition_info["gradlab_boundary_reason"] = boundary_reasons
            owned_transition_info["_gradlab_boundary_reason"] = dones.copy()
            owned_transition_info["gradlab_reset_reason"] = reset_reasons
            owned_transition_info["_gradlab_reset_reason"] = forced_only_mask.copy()
            owned_transition_info["gradlab_control_boundary"] = control_boundaries.copy()
            owned_transition_info["_gradlab_control_boundary"] = dones.copy()
            transition_info = owned_transition_info
            for lane in done_indices:
                lane_index = int(lane)
                if bool(control_boundaries[lane_index]):
                    continue
                self._append_record(
                    lane_index,
                    bool(terminated[lane_index]),
                    bool(truncated[lane_index]),
                    task_step,
                    forced_reset=bool(forced_only_mask[lane_index]),
                    reset_reason=(
                        str(self._pending_reset_reasons[lane_index])
                        if bool(forced_only_mask[lane_index])
                        else None
                    ),
                )

        if done_indices.size:
            self._episode_indices[dones] += 1
            starts = [
                self._start_for(lane, int(self._episode_indices[lane]))
                for lane in range(self.num_envs)
            ]
            for lane in np.flatnonzero(forced_reset_mask):
                lane_index = int(lane)
                requested_start = self._pending_start_ids[lane_index]
                if requested_start is not None:
                    starts[lane_index] = str(requested_start)
            seeds: list[int | None] = [
                self._seed_for(lane, int(self._episode_indices[lane]))
                if bool(dones[lane])
                else None
                for lane in range(self.num_envs)
            ]
            snapshots: list[Any | None] | None = None
            archive_selections: dict[int, ArchiveSelection] = {}
            archive_entries: dict[int, Any] = {}
            if curriculum is not None:
                archive_reset_mask = (
                    dones
                    & curriculum.archive_lane_mask
                    & bool(curriculum.activated or curriculum.activation_scheduled)
                )
                if np.any(archive_reset_mask):
                    if curriculum.activation_scheduled:
                        curriculum.activate()
                    snapshots = [None for _ in range(self.num_envs)]
                    payloads: list[bytes | None] = [None for _ in range(self.num_envs)]
                    for lane in np.flatnonzero(archive_reset_mask):
                        lane_index = int(lane)
                        selection = curriculum.sample(
                            lane=lane_index,
                            episode_index=int(self._episode_indices[lane_index]),
                        )
                        archive_selections[lane_index] = selection
                        assert self.state_archive is not None
                        entry = self.state_archive.entry(selection.entry_id)
                        archive_entries[lane_index] = entry
                        snapshots[lane_index] = self.state_archive.live_handle(selection.entry_id)
                        payloads[lane_index] = self.state_archive.payload(selection.entry_id)
                        starts[lane_index] = None
                        seeds[lane_index] = None
                    if any(
                        snapshots[int(lane)] is None for lane in np.flatnonzero(archive_reset_mask)
                    ):
                        assert self.state_archive is not None
                        snapshots = list(
                            self.state_archive.codec.restore(
                                self.provider,
                                payloads,
                                archive_reset_mask,
                            )
                        )
            reset_started_at = time.perf_counter()
            reset_observations, reset_infos = self.provider.reset(
                seed=seeds,
                options=self._reset_options(dones, starts, snapshots=snapshots),
            )
            reset_seconds = time.perf_counter() - reset_started_at
            if not isinstance(reset_infos, Mapping):
                raise TypeError("native provider reset infos must be a columnar mapping")
            self._remember_reset_info_dtypes(reset_infos)
            if curriculum is not None and archive_selections:
                curriculum.note_reset(
                    len(archive_selections),
                    reset_seconds,
                    forced_boundaries=int(np.count_nonzero(control_boundaries)),
                )
            reset_info = reset_infos
            self.kernel.on_reset(reset_observations, reset_infos, dones)
            if archive_entries:
                task_states = [None for _ in range(self.num_envs)]
                continuation_mask = np.zeros(self.num_envs, dtype=np.bool_)
                for lane_index, entry in archive_entries.items():
                    if entry.restore_semantics == "continuation":
                        task_states[lane_index] = entry.task_state
                        continuation_mask[lane_index] = True
                if np.any(continuation_mask):
                    self.kernel.restore_lane_states(task_states, continuation_mask)
            encoded_reset = self.kernel.encode_observations(reset_observations)
            _copy_tree_lanes(next_observations, encoded_reset, dones)
            reset_info_columns = _InfoColumns(reset_infos, self.num_envs)
            actual_starts = self._actual_start_ids(reset_infos, starts, dones)
            if curriculum is not None:
                self._set_curriculum_reset_baselines(
                    reset_infos,
                    dones,
                    selections=archive_selections,
                )
            for lane in done_indices:
                lane_index = int(lane)
                lane_reset_info = reset_info_columns.lane(lane_index)
                self.reset_infos[lane_index] = lane_reset_info
                self._start_ids[lane_index] = actual_starts[lane_index]
                self._episode_seeds[lane_index] = seeds[lane_index]
                self._episode_returns[lane_index] = 0.0
                self._episode_lengths[lane_index] = 0
                selection = archive_selections.get(lane_index)
                if selection is None:
                    self._start_origins[lane_index] = "target"
                    self._curriculum_cell_ids[lane_index] = None
                    self._curriculum_generations[lane_index] = -1
                else:
                    entry = archive_entries[lane_index]
                    if entry.restore_semantics == "continuation":
                        runtime_state = entry.runtime_state
                        assert runtime_state is not None
                        self._episode_indices[lane_index] = runtime_state.episode_index
                        self._episode_returns[lane_index] = runtime_state.episode_return
                        self._episode_lengths[lane_index] = runtime_state.episode_length
                        self._episode_seeds[lane_index] = runtime_state.episode_seed
                        self._start_ids[lane_index] = runtime_state.start_id
                    self._start_origins[lane_index] = "curriculum"
                    self._curriculum_cell_ids[lane_index] = selection.cell_id
                    self._curriculum_generations[lane_index] = selection.generation
            self._assign_occupancy(reset_infos, mask=dones, origin="normal")
            if archive_selections and self.occupancy is not None:
                archive_mask = np.zeros(self.num_envs, dtype=np.bool_)
                archive_mask[list(archive_selections)] = True
                self._assign_occupancy(reset_infos, mask=archive_mask, origin="archive")
            self._pending_reset_mask[dones] = False
            self._pending_start_ids[dones] = None
            self._pending_reset_reasons[dones] = None
            self._has_pending_resets = bool(np.any(self._pending_reset_mask))
            if self.recording is not None:
                self.recording.reset(dones, after_step=True)

        self._current_observation_buffer = next_buffer_index
        batch_step = self._batch_steps[next_buffer_index]
        batch_step.observations = next_observations
        batch_step.final_observations = final_observations
        batch_step.transition_info = transition_info
        batch_step.reset_info = reset_info
        batch_step.diagnostics = diagnostics
        batch_step.curriculum_cell_ids = transition_cell_ids
        batch_step.curriculum_generations = transition_generations
        batch_step.curriculum_episode_indices = transition_episode_indices
        batch_step.curriculum_feedback_dones = curriculum_feedback_dones
        batch_step.control_boundaries = control_boundaries
        self._transition_count_total += self.num_envs
        return batch_step

    def _append_record(
        self,
        lane: int,
        terminated: bool,
        truncated: bool,
        task_step: Any,
        *,
        forced_reset: bool = False,
        reset_reason: str | None = None,
    ) -> None:
        outcome = Outcome(int(np.asarray(task_step.outcomes)[lane]))
        if forced_reset:
            outcome = Outcome.NEUTRAL
        elif outcome == Outcome.NEUTRAL and truncated:
            outcome = Outcome.TIMEOUT
        event_bits = int(np.asarray(task_step.event_bits, dtype=np.uint64)[lane])
        metrics = self._lane_metrics(task_step.metrics, lane)
        self._records.append(
            EpisodeRecord(
                lane=self.global_lane_ids[lane],
                episode_index=int(self._episode_indices[lane]),
                start_id=self._start_ids[lane],
                episode_return=float(self._episode_returns[lane]),
                episode_length=int(self._episode_lengths[lane]),
                terminated=terminated,
                truncated=truncated,
                outcome=outcome,
                events=event_names_from_bits(event_bits, self.kernel.event_names),
                metrics=metrics,
                boundary_reason=(
                    "forced_reset" if forced_reset else "terminated" if terminated else "truncated"
                ),
                reset_reason=reset_reason,
                start_origin=str(self._start_origins[lane]),
                provider_start_id=self._start_ids[lane],
                curriculum_cell_id=(
                    None
                    if self._curriculum_cell_ids[lane] is None
                    else str(self._curriculum_cell_ids[lane])
                ),
            )
        )

    @staticmethod
    def _lane_metrics(metrics: Mapping[str, Any], lane: int) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, values in metrics.items():
            value = np.asarray(values)[lane]
            if isinstance(value, np.generic):
                value = value.item()
            elif isinstance(value, np.ndarray):
                value = value.copy()
            result[name] = value
        return result

    def _append_event_records(self, task_step: Any) -> None:
        bits = np.asarray(task_step.event_bits, dtype=np.uint64)
        if not np.bitwise_or.reduce(bits):
            return
        for lane in np.flatnonzero(bits):
            lane_index = int(lane)
            event_names = event_names_from_bits(int(bits[lane_index]), self.kernel.event_names)
            transitions: dict[str, tuple[Any, Any]] = {}
            for name in event_names:
                transition = task_step.event_transitions.get(name)
                if transition is None:
                    continue
                source, target = transition
                source_value = _copy_tree_lane(np.asarray(source), lane_index)
                target_value = _copy_tree_lane(np.asarray(target), lane_index)
                transitions[name] = (source_value, target_value)
            self._records.append(
                TaskEventRecord(
                    lane=self.global_lane_ids[lane_index],
                    episode_index=int(self._episode_indices[lane_index]),
                    start_id=self._start_ids[lane_index],
                    events=event_names,
                    transitions=transitions,
                    metrics=self._lane_metrics(task_step.metrics, lane_index),
                )
            )

    def drain_records(
        self,
    ) -> list[BatchMetricRecord | EpisodeRecord | TaskEventRecord]:
        records = self._records
        self._records = []
        if self._latest_metric_record is not None:
            records.insert(0, self._latest_metric_record)
            self._latest_metric_record = None
        return records

    def native_step_stats(self) -> dict[str, float | int]:
        return {
            "seconds_total": self._native_step_seconds_total,
            "calls_total": self._native_step_calls_total,
            "num_envs": self.num_envs,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.recording is not None:
            self.recording.close()
        if self.archive_curriculum is not None:
            self.archive_curriculum.persist(self.state_archive)
            self.archive_curriculum.close()
        if (
            self.state_archive is not None
            and self.state_archive.persistence == "durable"
            and not self.state_archive.is_closed
        ):
            self.state_archive.seal(
                step=self._transition_count_total,
                status="closed",
            )
        if self.state_archive is not None:
            self.state_archive.close()
        self.provider.close()
