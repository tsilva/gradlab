from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import threading
import tempfile
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from gradlab.clock import (
    Clock,
    SystemClock,
    format_utc_datetime,
    parse_utc_datetime,
)
from gradlab.file_utils import atomic_write_bytes, atomic_write_json, file_sha256
from gradlab.early_stop import EARLY_STOP_OPERATORS, metric_threshold_evidence
from gradlab.json_utils import canonical_json_sha256
from gradlab.r2_store import (
    BucketConfig,
    ConditionalWriteConflict,
    R2Bucket,
    RunStorageConfig,
)
from gradlab.run_contracts import (
    CancelRequest,
    CheckpointManifest,
    CoordinatorBinding,
    EarlyStopReceipt,
    EVAL_INVENTORY_SETTLED_STATUSES,
    EvalIntent,
    EvalResult,
    PromotionReceipt,
    RunManifest,
    SHA256_PATTERN,
    TerminalReceipt,
    checkpoint_id,
)
from gradlab.policy_bundle import (
    RECIPE_FORMAT_VERSION,
    canonical_json_bytes,
    model_document_path,
    recipe_document_path,
    validate_recipe_document,
)
from gradlab.goal_variants import validate_goal_variant_descriptor
from gradlab.goal_catalog import (
    GOAL_CATALOG_EVENT_ROOT,
    GOAL_CATALOG_ROOT,
    build_goal_catalog_event,
    goal_catalog_event_key,
)
from gradlab.goal_catalog_projection import GoalCatalogProjector
from gradlab.recipe_variants import recipe_variant_id
from gradlab.recipe_documents import goal_contract_sha256


LEASE_TTL_SECONDS = 60
LEASE_RENEW_SECONDS = 15
LEASE_MISSES_BEFORE_STOP = 2
MAX_RECIPE_DOCUMENT_BYTES = 2 * 1024 * 1024


class LeaseUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Lease:
    run_id: str
    attempt_id: str
    holder_id: str
    generation: int
    acquired_at: str
    renewed_at: str
    expires_at: str
    etag: str

    @classmethod
    def from_document(cls, value: Mapping[str, Any], *, etag: str) -> Lease:
        return cls(
            run_id=str(value["run_id"]),
            attempt_id=str(value["attempt_id"]),
            holder_id=str(value["holder_id"]),
            generation=int(value["generation"]),
            acquired_at=str(value["acquired_at"]),
            renewed_at=str(value["renewed_at"]),
            expires_at=str(value["expires_at"]),
            etag=etag,
        )

    def document(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "holder_id": self.holder_id,
            "generation": self.generation,
            "acquired_at": self.acquired_at,
            "renewed_at": self.renewed_at,
            "expires_at": self.expires_at,
        }


class RunAuthority:
    def __init__(
        self,
        storage: RunStorageConfig,
        *,
        clock: Clock | None = None,
        bucket_factory: Callable[[BucketConfig], R2Bucket] = R2Bucket,
        scoped_run_id: str | None = None,
    ):
        self.storage = storage
        self.clock = clock or SystemClock()
        self.scoped_run_id = scoped_run_id
        self.control = bucket_factory(storage.control)
        self.evaluation = bucket_factory(storage.evaluation)
        self.models = bucket_factory(storage.models)

    @staticmethod
    def run_prefix(run_id: str) -> str:
        return f"runs/{run_id}"

    @classmethod
    def coordinator_binding_key(cls, run_id: str, attempt_id: str) -> str:
        return f"{cls.run_prefix(run_id)}/attempts/{attempt_id}/coordinator.json"

    def coordinator_binding_for_manifest(self, manifest: RunManifest) -> CoordinatorBinding:
        coordinator_id = str(manifest.compute.get("dstack_coordinator_id") or "").strip()
        project = str(manifest.compute.get("dstack_project") or "").strip()
        if not coordinator_id or not project:
            raise ValueError(
                "new run manifests require compute.dstack_coordinator_id and dstack_project"
            )
        selected = manifest.compute.get("selected")
        request = manifest.compute.get("request")
        target = (
            str(
                (
                    selected.get("target")
                    if isinstance(selected, Mapping) and selected.get("target") is not None
                    else request.get("target")
                    if isinstance(request, Mapping)
                    else ""
                )
                or ""
            ).strip()
            or None
        )
        return CoordinatorBinding(
            run_id=manifest.run_id,
            attempt_id=manifest.attempt_id,
            coordinator_id=coordinator_id,
            project=project,
            target=target,
            manifest_sha256=canonical_json_sha256(manifest.to_dict()),
            basis=str(manifest.compute.get("coordinator_binding_basis") or "launch-selection"),
            bound_at=manifest.created_at,
        )

    def create_coordinator_binding(self, binding: CoordinatorBinding) -> str:
        return self.control.put_json(
            self.coordinator_binding_key(binding.run_id, binding.attempt_id),
            binding.to_dict(),
            create_only=True,
        )

    def coordinator_binding(self, run_id: str, attempt_id: str) -> CoordinatorBinding:
        document = self.control.get_json_optional(self.coordinator_binding_key(run_id, attempt_id))
        if document is None:
            raise RuntimeError(
                f"attempt has no immutable coordinator binding: {run_id}/{attempt_id}"
            )
        binding = CoordinatorBinding.from_dict(document)
        if binding.run_id != run_id or binding.attempt_id != attempt_id:
            raise RuntimeError("coordinator binding identity does not match its R2 key")
        manifest = self.control.get_json_optional(
            f"{self.run_prefix(run_id)}/attempts/{attempt_id}/manifest.json"
        )
        if manifest is not None and canonical_json_sha256(manifest) != binding.manifest_sha256:
            raise RuntimeError("coordinator binding manifest hash does not match attempt manifest")
        return binding

    def create_manifest(self, manifest: RunManifest) -> str:
        manifest.validate()
        if manifest.compute.get("execution_backend") != "local-process":
            self.create_coordinator_binding(self.coordinator_binding_for_manifest(manifest))
        event = self._goal_catalog_event_for_manifest(manifest)
        self._put_goal_catalog_event(event)
        etag = self.control.put_json(
            f"{self.run_prefix(manifest.run_id)}/manifest.json",
            manifest.to_dict(),
            create_only=True,
        )
        self.control.put_json(
            f"{self.run_prefix(manifest.run_id)}/attempts/{manifest.attempt_id}/manifest.json",
            manifest.to_dict(),
            create_only=True,
        )
        self._schedule_goal_catalog_projection(
            manifest.goal_slug,
            event_id=str(event["event_id"]),
        )
        return etag

    def create_attempt_manifest(self, manifest: RunManifest) -> str:
        manifest.validate()
        root_document = self.control.get_json_optional(
            f"{self.run_prefix(manifest.run_id)}/manifest.json"
        )
        if root_document is None:
            raise ValueError("Attempt requires an existing root Run manifest")
        root_manifest = RunManifest.from_dict(root_document)
        if (root_manifest.tracking or {"backend": "wandb", "delivery": "online"}) != (
            manifest.tracking or {"backend": "wandb", "delivery": "online"}
        ):
            raise ValueError("Attempt tracking selection must equal the frozen Run")
        if dict(root_manifest.wandb) != dict(manifest.wandb):
            raise ValueError("Attempt service identity must equal the frozen Run")
        if manifest.compute.get("execution_backend") != "local-process":
            self.create_coordinator_binding(self.coordinator_binding_for_manifest(manifest))
        event = self._goal_catalog_event_for_manifest(manifest)
        self._put_goal_catalog_event(event)
        etag = self.control.put_json(
            f"{self.run_prefix(manifest.run_id)}/attempts/{manifest.attempt_id}/manifest.json",
            manifest.to_dict(),
            create_only=True,
        )
        self._schedule_goal_catalog_projection(
            manifest.goal_slug,
            event_id=str(event["event_id"]),
        )
        return etag

    def manifest(self, run_id: str) -> dict[str, Any] | None:
        return self.control.get_json_optional(f"{self.run_prefix(run_id)}/manifest.json")

    @staticmethod
    def recipe_document_key(recipe_sha256: str) -> str:
        digest = str(recipe_sha256 or "").strip().lower()
        if SHA256_PATTERN.fullmatch(digest) is None:
            raise ValueError("recipe document key requires a lowercase SHA-256")
        return f"recipes/v2/sha256/{digest[:2]}/{digest}.json"

    def put_recipe_document(
        self,
        document: Mapping[str, Any],
        *,
        expected_sha256: str | None = None,
    ) -> str:
        validated = validate_recipe_document(document, source="control recipe document")
        if int(validated["format_version"]) != RECIPE_FORMAT_VERSION:
            raise ValueError("only recipe format v2 may be stored in the resolution catalog")
        payload = canonical_json_bytes(validated)
        if len(payload) > MAX_RECIPE_DOCUMENT_BYTES:
            raise ValueError(f"recipe document exceeds {MAX_RECIPE_DOCUMENT_BYTES} bytes")
        digest = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None and digest != str(expected_sha256).strip().lower():
            raise ValueError("recipe document hash disagrees with the expected run hash")
        key = self.recipe_document_key(digest)
        try:
            self.control.put_bytes(
                key,
                payload,
                content_type="application/json",
                create_only=True,
                metadata={"sha256": digest},
            )
        except ConditionalWriteConflict:
            if self.control.get_bytes(key) != payload:
                raise ValueError("content-addressed recipe document conflicts with storage")
        if self.control.get_bytes(key) != payload:
            raise ValueError("recipe document read-back verification failed")
        return digest

    def scoped_recipe_document_key(self, run_id: str, recipe_sha256: str) -> str:
        name = self.recipe_document_key(recipe_sha256).rsplit("/", 1)[-1]
        return f"{self.run_prefix(run_id)}/recipes/{name}"

    def _active_recipe_document_key(self, recipe_sha256: str) -> str:
        if self.scoped_run_id is not None:
            return self.scoped_recipe_document_key(self.scoped_run_id, recipe_sha256)
        return self.recipe_document_key(recipe_sha256)

    def recipe_document(self, recipe_sha256: str) -> dict[str, Any]:
        digest = str(recipe_sha256 or "").strip().lower()
        payload = self.control.get_bytes(self._active_recipe_document_key(digest))
        if len(payload) > MAX_RECIPE_DOCUMENT_BYTES:
            raise ValueError("stored recipe document exceeds the supported size")
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("stored recipe document hash does not match its key")
        try:
            decoded = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("stored recipe document is not valid JSON") from exc
        if not isinstance(decoded, Mapping):
            raise ValueError("stored recipe document must be an object")
        validated = validate_recipe_document(decoded, source="stored recipe document")
        if int(validated["format_version"]) != RECIPE_FORMAT_VERSION:
            raise ValueError("stored resolution recipe must use format v2")
        return validated

    def recipe_document_optional(self, recipe_sha256: str) -> dict[str, Any] | None:
        key = self._active_recipe_document_key(recipe_sha256)
        if self.control.get_json_optional(key) is None:
            return None
        return self.recipe_document(recipe_sha256)

    def _goal_catalog_projector(self) -> GoalCatalogProjector:
        return GoalCatalogProjector(
            control=self.control,
            evaluation=self.evaluation,
            clock=self.clock,
        )

    def _goal_catalog_event_for_manifest(
        self,
        manifest: RunManifest,
        *,
        source_document: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if manifest.goal_variant is None:
            raise ValueError("run manifest has no goal variant descriptor")
        descriptor = validate_goal_variant_descriptor(manifest.goal_variant)
        resolved_goal = None
        try:
            recipe = self.recipe_document(manifest.recipe_sha256)
            resolved_goal = self._catalog_resolved_goal(recipe, descriptor=descriptor)
        except FileNotFoundError, KeyError, ValueError:
            pass
        source_key = (
            f"{self.run_prefix(manifest.run_id)}/attempts/{manifest.attempt_id}/manifest.json"
        )
        return build_goal_catalog_event(
            phase="manifest",
            goal_slug=manifest.goal_slug,
            run_id=manifest.run_id,
            attempt_id=manifest.attempt_id,
            source_bucket="control",
            source_key=source_key,
            source_document=(manifest.to_dict() if source_document is None else source_document),
            created_at=manifest.created_at,
            variant=descriptor,
            run=self._catalog_run_record(
                manifest,
                descriptor=descriptor,
                state="running",
                updated_at=manifest.created_at,
            ),
            resolved_goal=resolved_goal,
        )

    def _manifest_for_attempt(self, run_id: str, attempt_id: str | None = None) -> RunManifest:
        document = None
        if attempt_id:
            document = self.control.get_json_optional(
                f"{self.run_prefix(run_id)}/attempts/{attempt_id}/manifest.json"
            )
        else:
            candidates = [
                self.control.get_json(key)
                for key in self.control.iter_keys(f"{self.run_prefix(run_id)}/attempts/")
                if key.endswith("/manifest.json")
            ]
            if candidates:
                document = max(
                    candidates,
                    key=lambda item: (
                        str(item.get("created_at") or ""),
                        str(item.get("attempt_id") or ""),
                    ),
                )
        if document is None:
            document = self.manifest(run_id)
        if document is None:
            raise ValueError(f"run has no authoritative manifest: {run_id}")
        return RunManifest.from_dict(document)

    def _goal_catalog_event_for_terminal(
        self,
        manifest: RunManifest,
        receipt: TerminalReceipt,
        *,
        source_key: str,
        metrics: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if manifest.goal_variant is None:
            raise ValueError("run manifest has no goal variant descriptor")
        descriptor = validate_goal_variant_descriptor(manifest.goal_variant)
        return build_goal_catalog_event(
            phase="attempt-terminal",
            goal_slug=manifest.goal_slug,
            run_id=manifest.run_id,
            attempt_id=manifest.attempt_id,
            source_bucket="control",
            source_key=source_key,
            source_document=receipt.to_dict(),
            created_at=receipt.completed_at,
            variant=descriptor,
            run=self._catalog_run_record(
                manifest,
                descriptor=descriptor,
                state=receipt.state,
                updated_at=receipt.completed_at,
                metrics=metrics,
                stop_reason=receipt.stop_reason,
                final_step=receipt.final_step,
                early_stop=receipt.early_stop,
                training_success=receipt.training_success,
            ),
        )

    def _goal_catalog_enrichment_event(
        self,
        *,
        manifest: RunManifest,
        phase: str,
        source_bucket: str,
        source_key: str,
        source_document: Mapping[str, Any],
        created_at: str,
        metrics: Mapping[str, Any] | None = None,
        evaluation: Mapping[str, Any] | None = None,
        promotion: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if manifest.goal_variant is None:
            raise ValueError("run manifest has no goal variant descriptor")
        descriptor = validate_goal_variant_descriptor(manifest.goal_variant)
        run = self._catalog_run_record(
            manifest,
            descriptor=descriptor,
            state="running",
            updated_at=created_at,
            metrics=metrics,
        )
        if evaluation is not None:
            run["evaluation"] = deepcopy(dict(evaluation))
        if promotion is not None:
            run["promotion"] = deepcopy(dict(promotion))
        return build_goal_catalog_event(
            phase=phase,
            goal_slug=manifest.goal_slug,
            run_id=manifest.run_id,
            attempt_id=manifest.attempt_id,
            source_bucket=source_bucket,  # type: ignore[arg-type]
            source_key=source_key,
            source_document=source_document,
            created_at=created_at,
            variant=descriptor,
            run=run,
        )

    def _put_goal_catalog_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        validated = self._goal_catalog_projector().put_event(event)
        if not validated:
            raise RuntimeError("goal catalog event write returned no ETag")
        return dict(event)

    def _schedule_goal_catalog_projection(
        self,
        goal_slug: str,
        *,
        event_id: str,
    ) -> bool:
        if self.scoped_run_id is not None:
            return False
        outcome: dict[str, Any] = {}

        def project() -> None:
            try:
                self._goal_catalog_projector().reconcile(goal_slug)
                outcome["succeeded"] = True
            except Exception as exc:
                outcome["error"] = exc

        worker = threading.Thread(
            target=project,
            name=f"gradlab-immediate-catalog-{event_id[:12]}",
            daemon=True,
        )
        worker.start()
        worker.join(timeout=2.0)
        if outcome.get("succeeded") is True:
            return True

        try:
            from gradlab.catalog_jobs import enqueue_catalog_projection

            enqueue_catalog_projection(
                repo_root=Path(__file__).resolve().parents[2],
                goal_slug=goal_slug,
                request_id=event_id,
            )
        except Exception:
            pass
        return False

    def catalog_generation(self, goal_slug: str | None = None) -> dict[str, Any] | None:
        selected_goal = str(goal_slug or "").strip()
        if not selected_goal:
            pointer_keys = sorted(
                key
                for key in self.control.iter_keys(f"{GOAL_CATALOG_ROOT}/goals/")
                if key.endswith("/current.json")
            )
            if not pointer_keys:
                return None
            if len(pointer_keys) != 1:
                raise ValueError("catalog_generation requires goal_slug when multiple goals exist")
            pointer_document = self.control.get_json(pointer_keys[0])
            selected_goal = str(pointer_document.get("goal_slug") or "")
        return self._goal_catalog_projector().generation(selected_goal)

    @staticmethod
    def _catalog_resolved_goal(
        document: Mapping[str, Any],
        *,
        descriptor: Mapping[str, Any],
    ) -> dict[str, Any]:
        recipe = document.get("recipe")
        resolved_goal = recipe.get("goal") if isinstance(recipe, Mapping) else None
        if not isinstance(resolved_goal, Mapping):
            raise ValueError("stored recipe has no resolved goal contract")
        if goal_contract_sha256(resolved_goal) != descriptor["effective_goal_contract_sha256"]:
            raise ValueError("stored recipe resolved goal disagrees with its variant")
        return deepcopy(dict(resolved_goal))

    @staticmethod
    def _catalog_run_record(
        manifest: RunManifest,
        *,
        descriptor: Mapping[str, Any],
        state: str,
        existing: Mapping[str, Any] | None = None,
        updated_at: str | None = None,
        metrics: Mapping[str, Any] | None = None,
        stop_reason: str | None = None,
        final_step: int | None = None,
        early_stop: Mapping[str, Any] | None = None,
        training_success: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized_metrics = {
            str(name): float(value)
            for name, value in dict(metrics or {}).items()
            if not isinstance(value, bool) and isinstance(value, int | float)
        }
        return {
            "run_id": manifest.run_id,
            "attempt_id": manifest.attempt_id,
            "name": str(manifest.wandb.get("display_name") or manifest.run_id),
            "state": (
                str(existing.get("state") or state)
                if (
                    existing
                    and existing.get("attempt_id") == manifest.attempt_id
                    and existing.get("stop_reason")
                    and state == "running"
                    and stop_reason is None
                )
                else str(state)
            ),
            "goal_slug": manifest.goal_slug,
            "recipe_slug": manifest.recipe_slug,
            "recipe_sha256": manifest.recipe_sha256,
            "recipe_overrides": list(manifest.recipe_overrides),
            "recipe_variant_id": recipe_variant_id(
                recipe_slug=manifest.recipe_slug,
                source_sha=manifest.source_sha,
                recipe_overrides=manifest.recipe_overrides,
            ),
            "goal_contract_sha256": str(descriptor["goal_contract_sha256"]),
            "effective_goal_contract_sha256": str(descriptor["effective_goal_contract_sha256"]),
            "goal_variant_id": str(descriptor["variant_id"]),
            "goal_variant_label": str(descriptor["label"]),
            "description": manifest.run_description,
            "seed": manifest.seed,
            "created_at": (
                str(existing.get("created_at") or manifest.created_at)
                if existing
                else manifest.created_at
            ),
            "attempt_created_at": manifest.created_at,
            "updated_at": (
                str(existing.get("updated_at") or manifest.created_at)
                if (
                    existing
                    and existing.get("attempt_id") == manifest.attempt_id
                    and existing.get("stop_reason")
                    and updated_at is None
                    and stop_reason is None
                )
                else str(updated_at or manifest.created_at)
            ),
            "url": str(manifest.wandb.get("url") or ""),
            "metrics": (
                normalized_metrics
                if metrics is not None
                else dict(existing.get("metrics") or {})
                if existing
                else {}
            ),
            "stop_reason": (
                str(stop_reason)
                if stop_reason is not None
                else str(existing.get("stop_reason") or "")
                if existing and existing.get("attempt_id") == manifest.attempt_id
                else ""
            ),
            "final_step": (
                int(final_step)
                if final_step is not None
                else int(existing["final_step"])
                if (
                    existing
                    and existing.get("attempt_id") == manifest.attempt_id
                    and existing.get("final_step") is not None
                )
                else None
            ),
            "early_stop": (
                dict(early_stop)
                if early_stop is not None
                else dict(existing["early_stop"])
                if (
                    existing
                    and existing.get("attempt_id") == manifest.attempt_id
                    and isinstance(existing.get("early_stop"), Mapping)
                )
                else None
            ),
            "training_success": (
                dict(training_success)
                if training_success is not None
                else dict(existing["training_success"])
                if existing and isinstance(existing.get("training_success"), Mapping)
                else None
            ),
        }

    def replace_goal_variant_catalog(
        self,
        records: Sequence[tuple[RunManifest, TerminalReceipt | None]],
    ) -> dict[str, Any]:
        """Publish a complete immutable generation, then advance one CAS pointer."""

        goal_slugs: set[str] = set()
        for manifest, terminal in records:
            manifest_source_key = (
                f"{self.run_prefix(manifest.run_id)}/attempts/{manifest.attempt_id}/manifest.json"
            )
            manifest_source = self.control.get_json_optional(manifest_source_key)
            manifest_event = self._goal_catalog_event_for_manifest(
                manifest,
                source_document=manifest_source,
            )
            self._put_goal_catalog_event(manifest_event)
            goal_slugs.add(manifest.goal_slug)
            if terminal is not None:
                terminal_key = (
                    f"{self.run_prefix(manifest.run_id)}/attempts/"
                    f"{manifest.attempt_id}/terminal.json"
                )
                terminal_event = self._goal_catalog_event_for_terminal(
                    manifest,
                    terminal,
                    source_key=terminal_key,
                    metrics=None,
                )
                self._put_goal_catalog_event(terminal_event)
            for eval_key in self.evaluation.iter_keys(f"{self.run_prefix(manifest.run_id)}/evals/"):
                if not eval_key.endswith("/verified-result.json"):
                    continue
                result = EvalResult.from_dict(self.evaluation.get_json(eval_key))
                metrics = {
                    str(name): float(value)
                    for name, value in result.aggregates.items()
                    if not isinstance(value, bool) and isinstance(value, int | float)
                }
                eval_event = self._goal_catalog_enrichment_event(
                    manifest=manifest,
                    phase="verified-evaluation",
                    source_bucket="evaluation",
                    source_key=eval_key,
                    source_document=result.to_dict(),
                    created_at=result.completed_at,
                    metrics=metrics,
                    evaluation={
                        "status": result.status,
                        "checkpoint_id": result.checkpoint_id,
                        "idempotency_key": result.idempotency_key,
                        "completed_at": result.completed_at,
                        "metrics": metrics,
                    },
                )
                self._put_goal_catalog_event(eval_event)
            promotion_document = self.control.get_json_optional(
                f"{self.run_prefix(manifest.run_id)}/promotion.json"
            )
            if promotion_document is not None:
                promotion = PromotionReceipt.from_dict(promotion_document)
                promotion_event = self._goal_catalog_enrichment_event(
                    manifest=manifest,
                    phase="promotion",
                    source_bucket="control",
                    source_key=f"{self.run_prefix(manifest.run_id)}/promotion.json",
                    source_document=promotion.to_dict(),
                    created_at=promotion.promoted_at,
                    promotion=promotion.to_dict(),
                )
                self._put_goal_catalog_event(promotion_event)
        results = {
            goal_slug: self._goal_catalog_projector().reconcile(goal_slug).to_dict()
            for goal_slug in sorted(goal_slugs)
        }
        return {"schema_version": 1, "goals": results}

    def register_goal_variant(self, manifest: RunManifest) -> dict[str, Any]:
        event = self._goal_catalog_event_for_manifest(manifest)
        self._put_goal_catalog_event(event)
        self._schedule_goal_catalog_projection(
            manifest.goal_slug,
            event_id=str(event["event_id"]),
        )
        pointer = self._goal_catalog_projector().pointer(manifest.goal_slug)
        return dict(pointer or {"event_key": goal_catalog_event_key(event)})

    def update_goal_variant_run(
        self,
        manifest: RunManifest,
        *,
        state: str,
        updated_at: str | None = None,
        metrics: Mapping[str, Any] | None = None,
        stop_reason: str | None = None,
        final_step: int | None = None,
        early_stop: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if state == "running" and stop_reason is None:
            return self.register_goal_variant(manifest)
        raise ValueError("terminal goal catalog updates require an authoritative terminal receipt")

    def clear_goal_variant_catalog(self) -> dict[str, int]:
        catalog_keys = sorted(self.control.iter_keys(f"{GOAL_CATALOG_ROOT}/"))
        projection_keys = sorted(
            key
            for key in self.control.iter_keys("runs/")
            if re.fullmatch(
                r"runs/gradlab-[0-9a-f]{32}/goal-variant-projection\.json",
                key,
            )
        )
        for key in (*catalog_keys, *projection_keys):
            self.control.delete(key, if_match=str(self.control.head(key)["etag"]))
        return {
            "catalog_objects": len(catalog_keys),
            "projection_receipts": len(projection_keys),
            "source_events_preserved": sum(
                1 for _ in self.control.iter_keys(f"{GOAL_CATALOG_EVENT_ROOT}/goals/")
            ),
        }

    def acquire_lease(
        self,
        *,
        run_id: str,
        attempt_id: str,
        holder_id: str,
        now: datetime | None = None,
    ) -> Lease:
        instant = (now or self.clock.utc_datetime()).astimezone(UTC)
        key = f"{self.run_prefix(run_id)}/writer-lease.json"
        current = self.control.get_json_optional(key)
        current_etag = str(self.control.head(key)["etag"]) if current is not None else None
        if current is not None and parse_utc_datetime(str(current["expires_at"])) > instant:
            if str(current["attempt_id"]) != attempt_id or str(current["holder_id"]) != holder_id:
                raise LeaseUnavailable(
                    f"writer lease is held by {current['attempt_id']}/{current['holder_id']}"
                )
        generation = int(current.get("generation") or 0) + 1 if current is not None else 1
        acquired = (
            str(current["acquired_at"])
            if current is not None
            and str(current["attempt_id"]) == attempt_id
            and str(current["holder_id"]) == holder_id
            else format_utc_datetime(instant)
        )
        renewed = format_utc_datetime(instant)
        document = {
            "schema_version": 1,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "holder_id": holder_id,
            "generation": generation,
            "acquired_at": acquired,
            "renewed_at": renewed,
            "expires_at": (instant + timedelta(seconds=LEASE_TTL_SECONDS))
            .isoformat()
            .replace("+00:00", "Z"),
        }
        try:
            etag = self.control.put_json(
                key,
                document,
                create_only=current is None,
                if_match=current_etag,
            )
        except ConditionalWriteConflict as exc:
            raise LeaseUnavailable("writer lease changed while acquiring it") from exc
        return Lease.from_document(document, etag=etag)

    def renew_lease(self, lease: Lease, *, now: datetime | None = None) -> Lease:
        instant = (now or self.clock.utc_datetime()).astimezone(UTC)
        if parse_utc_datetime(lease.expires_at) <= instant:
            raise LeaseUnavailable("writer lease expired before renewal")
        key = f"{self.run_prefix(lease.run_id)}/writer-lease.json"
        document = {
            **lease.document(),
            "generation": lease.generation + 1,
            "renewed_at": format_utc_datetime(instant),
            "expires_at": (instant + timedelta(seconds=LEASE_TTL_SECONDS))
            .isoformat()
            .replace("+00:00", "Z"),
        }
        try:
            etag = self.control.put_json(
                key,
                document,
                create_only=False,
                if_match=lease.etag,
            )
        except ConditionalWriteConflict as exc:
            raise LeaseUnavailable("writer lease was lost during renewal") from exc
        return Lease.from_document(document, etag=etag)

    def release_lease(self, lease: Lease) -> None:
        key = f"{self.run_prefix(lease.run_id)}/writer-lease.json"
        try:
            self.control.delete(key, if_match=lease.etag)
        except ConditionalWriteConflict as exc:
            raise LeaseUnavailable("writer lease was lost before release") from exc

    def seal_metric_segment(
        self,
        *,
        run_id: str,
        attempt_id: str,
        events: Sequence[Mapping[str, Any]],
    ) -> tuple[str, str]:
        if not events:
            raise ValueError("cannot seal an empty metric segment")
        rows = [dict(event) for event in events]
        sequences = [int(row["event_seq"]) for row in rows]
        if sequences != sorted(set(sequences)):
            raise ValueError("metric segment event_seq values must be strictly increasing")
        payload = b"".join(
            json.dumps(
                row,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
            + b"\n"
            for row in rows
        )
        digest = hashlib.sha256(payload).hexdigest()
        key = (
            f"{self.run_prefix(run_id)}/attempts/{attempt_id}/metric-segments/"
            f"{sequences[0]:020d}-{sequences[-1]:020d}-{digest}.jsonl"
        )
        self.control.put_bytes(
            key,
            payload,
            content_type="application/x-ndjson",
            create_only=True,
            metadata={"sha256": digest},
        )
        return key, digest

    def archive_learner_log(
        self,
        *,
        run_id: str,
        attempt_id: str,
        payload: bytes,
    ) -> dict[str, Any]:
        raw_sha256 = hashlib.sha256(payload).hexdigest()
        compressed = gzip.compress(payload, compresslevel=6, mtime=0)
        compressed_sha256 = hashlib.sha256(compressed).hexdigest()
        object_key = (
            f"{self.run_prefix(run_id)}/attempts/{attempt_id}/evidence/learner-{raw_sha256}.log.gz"
        )
        self.control.put_bytes(
            object_key,
            compressed,
            content_type="application/gzip",
            metadata={
                "content-encoding": "gzip",
                "raw-sha256": raw_sha256,
                "sha256": compressed_sha256,
            },
            create_only=True,
        )
        if self.control.get_bytes(object_key) != compressed:
            raise ValueError("learner log archive read-back verification failed")
        return {
            "state": "complete",
            "object_key": object_key,
            "content_encoding": "gzip",
            "size_bytes": len(compressed),
            "sha256": compressed_sha256,
            "failure": None,
        }

    def archive_metric_journals(
        self,
        *,
        run_id: str,
        heartbeat: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        def beat() -> None:
            if heartbeat is not None:
                heartbeat()

        active_prefix = f"{self.run_prefix(run_id)}/attempts"
        beat()
        active_keys: list[str] = []
        for key in self.control.iter_keys(active_prefix):
            beat()
            if "/metric-segments/" in key and key.endswith(".jsonl"):
                active_keys.append(key)
        active_keys.sort()
        archive_prefix = f"expiring-metric-journals/{run_id}/"
        beat()
        archived_keys: list[str] = []
        for key in self.control.iter_keys(archive_prefix):
            beat()
            if key.endswith(".jsonl"):
                archived_keys.append(key)
        archived_keys.sort()
        for source_key in active_keys:
            beat()
            suffix = source_key.split(f"{active_prefix}/", 1)[1]
            attempt_id, remainder = suffix.split("/", 1)
            if not remainder.startswith("metric-segments/"):
                raise ValueError(f"invalid metric-journal key: {source_key}")
            destination_key = (
                f"expiring-metric-journals/{run_id}/{attempt_id}/"
                f"{remainder.removeprefix('metric-segments/')}"
            )
            source_etag = str(self.control.head(source_key)["etag"])
            self.control.copy_within(source_key, destination_key)
            self.control.delete(source_key, if_match=source_etag)
            beat()
            if destination_key not in archived_keys:
                archived_keys.append(destination_key)
        archived_keys.sort()
        return {
            "prefix": archive_prefix,
            "segment_count": len(archived_keys),
            "keys": archived_keys,
        }

    def retain_metric_journals(
        self,
        *,
        run_id: str,
        heartbeat: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Index immutable journal segments without moving them to an expiring prefix."""
        prefix = f"{self.run_prefix(run_id)}/attempts/"
        keys = []
        for key in self.control.iter_keys(prefix):
            if heartbeat is not None:
                heartbeat()
            if "/metric-segments/" in key and key.endswith(".jsonl"):
                keys.append(key)
        keys.sort()
        inventory_sha256 = hashlib.sha256(
            "\n".join(keys).encode("utf-8")
        ).hexdigest()
        return {
            "prefix": prefix,
            "segment_count": len(keys),
            "first_key": keys[0] if keys else None,
            "last_key": keys[-1] if keys else None,
            "inventory_sha256": inventory_sha256,
            "retention": "durable",
        }

    @staticmethod
    def _archive_document_sha256(value: Mapping[str, Any]) -> str:
        return canonical_json_sha256(value)

    def state_archive_closure(self, *, run_id: str) -> dict[str, Any] | None:
        return self.control.get_json_optional(
            f"{self.run_prefix(run_id)}/state-archive/latest.json"
        )

    def publish_state_archive(
        self,
        *,
        run_id: str,
        attempt_id: str,
        archive_root: Path,
        heartbeat: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        from gradlab.state_archive import archive_lock

        def beat() -> None:
            if heartbeat is not None:
                heartbeat()

        # Snapshot a verified generation while local writers are excluded. Network
        # requests must use this immutable staging area, not hold up the learner.
        beat()
        with tempfile.TemporaryDirectory(
            prefix=".archive-publication-", dir=archive_root.parent
        ) as staging:
            staged_root = Path(staging)
            with archive_lock(archive_root, exclusive=False):
                closure_path = archive_root / "closure.json"
                if not closure_path.is_file():
                    raise FileNotFoundError(f"state archive has no closure: {closure_path}")
                closure_payload = closure_path.read_bytes()
                closure_sha256 = hashlib.sha256(closure_payload).hexdigest()
                closure = json.loads(closure_payload)
                if (
                    not isinstance(closure, Mapping)
                    or closure.get("semantic_id") != "state-archive-v1"
                    or int(closure.get("schema_version", 0)) != 1
                ):
                    raise ValueError("state archive closure schema is unsupported")
                raw_files = closure.get("files")
                if isinstance(raw_files, str | bytes) or not isinstance(raw_files, Sequence):
                    raise ValueError("state archive closure files must be a sequence")
                staged_paths: set[str] = set()
                for raw_file in raw_files:
                    if not isinstance(raw_file, Mapping):
                        raise ValueError("state archive closure file entry must be an object")
                    relative = Path(str(raw_file["path"]))
                    if (
                        relative.is_absolute()
                        or ".." in relative.parts
                        or relative.as_posix() in staged_paths
                    ):
                        raise ValueError("state archive closure contains an unsafe or duplicate path")
                    staged_paths.add(relative.as_posix())
                    source = archive_root / relative
                    destination = staged_root / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    # Entries/blobs are immutable; views use atomic replacement. A
                    # same-filesystem link pins the staged inode through pruning
                    # without duplicating the configured archive byte budget.
                    os.link(source, destination)
                    payload = destination.read_bytes()
                    digest = hashlib.sha256(payload).hexdigest()
                    if digest != str(raw_file["sha256"]) or len(payload) != int(raw_file["size_bytes"]):
                        raise ValueError(f"state archive file failed closure verification: {relative}")
            prior_objects: dict[str, str] = {}
            beat()
            prior = self.state_archive_closure(run_id=run_id)
            if prior is not None:
                beat()
                prior_generation = self.control.get_json(str(prior["generation_key"]))
                for raw_object in prior_generation.get("objects") or []:
                    if isinstance(raw_object, Mapping):
                        prior_objects[str(raw_object["sha256"])] = str(raw_object["object_key"])
            objects: list[dict[str, Any]] = []
            seen_paths: set[str] = set()
            for raw_file in raw_files:
                beat()
                if not isinstance(raw_file, Mapping):
                    raise ValueError("state archive closure file entry must be an object")
                relative = Path(str(raw_file["path"]))
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or relative.as_posix() in seen_paths
                ):
                    raise ValueError("state archive closure contains an unsafe or duplicate path")
                seen_paths.add(relative.as_posix())
                source = staged_root / relative
                payload = source.read_bytes()
                digest = hashlib.sha256(payload).hexdigest()
                if digest != str(raw_file["sha256"]) or len(payload) != int(raw_file["size_bytes"]):
                    raise ValueError(f"state archive file failed closure verification: {relative}")
                object_key = prior_objects.get(digest) or (
                    f"{self.run_prefix(run_id)}/state-archive/objects/{digest[:2]}/{digest[2:]}"
                )
                if digest not in prior_objects:
                    beat()
                    self.control.put_bytes(
                        object_key,
                        payload,
                        create_only=True,
                        metadata={"sha256": digest},
                    )
                objects.append(
                    {
                        "path": relative.as_posix(),
                        "sha256": digest,
                        "size_bytes": len(payload),
                        "object_key": object_key,
                    }
                )
            objects.sort(key=lambda row: str(row["path"]))
            generation = {
                "semantic_id": "state-archive-generation-v1",
                "schema_version": 1,
                "run_id": run_id,
                "attempt_id": attempt_id,
                "step": int(closure["step"]),
                "status": str(closure["status"]),
                "inventory_sha256": str(closure["inventory_sha256"]),
                "archive": dict(closure["archive"]),
                "closure": dict(closure),
                "objects": objects,
            }
            generation_sha256 = self._archive_document_sha256(generation)
            generation_key = (
                f"{self.run_prefix(run_id)}/state-archive/generations/"
                f"{int(closure['step']):020d}-{generation_sha256}.json"
            )
            beat()
            self.control.put_json(generation_key, generation, create_only=True)
            latest = {
                "semantic_id": "state-archive-publication-v1",
                "schema_version": 1,
                "run_id": run_id,
                "attempt_id": attempt_id,
                "step": int(closure["step"]),
                "status": str(closure["status"]),
                "generation_key": generation_key,
                "generation_sha256": generation_sha256,
                "inventory_sha256": str(closure["inventory_sha256"]),
                "closure_sha256": closure_sha256,
                "file_count": len(objects),
                "size_bytes": sum(int(row["size_bytes"]) for row in objects),
                "archive": dict(closure["archive"]),
            }
            beat()
            self.control.put_json(
                f"{self.run_prefix(run_id)}/state-archive/latest.json",
                latest,
                create_only=False,
            )
            beat()
            return latest

    def prune_state_archive(
        self, lease: Lease, *, heartbeat: Callable[[], None] | None = None
    ) -> Lease:
        """Reclaim obsolete recovery bytes under the exclusive Run writer lease.

        Recovery acquires this same lease before reading a generation, so its
        current inventory cannot be retired concurrently. Checkpoint-owned exports
        use other prefixes and are never candidates for this reclamation.
        """
        if heartbeat is None:
            lease = self.renew_lease(lease)
        else:
            heartbeat()
        last_renewal = self.clock.monotonic()

        def beat() -> None:
            nonlocal lease, last_renewal
            if heartbeat is not None:
                heartbeat()
                return
            now = self.clock.monotonic()
            if now - last_renewal >= LEASE_RENEW_SECONDS:
                lease = self.renew_lease(lease)
                last_renewal = now

        publication = self.state_archive_closure(run_id=lease.run_id)
        beat()
        if publication is None:
            return lease
        generation_key = str(publication["generation_key"])
        generation = self.control.get_json(generation_key)
        beat()
        retained = {generation_key, *(str(row["object_key"]) for row in generation["objects"])}
        prefix = f"{self.run_prefix(lease.run_id)}/state-archive"
        obsolete = []
        for directory in ("objects", "generations"):
            beat()
            for key in self.control.iter_keys(f"{prefix}/{directory}"):
                beat()
                if key not in retained:
                    obsolete.append(key)
        beat()
        for key in obsolete:
            beat()
            self.control.delete(key)
            beat()
        return lease

    def restore_state_archive(
        self,
        *,
        run_id: str,
        destination: Path,
    ) -> dict[str, Any] | None:
        latest = self.state_archive_closure(run_id=run_id)
        if latest is None:
            return None
        generation_key = str(latest["generation_key"])
        generation = self.control.get_json(generation_key)
        if self._archive_document_sha256(generation) != str(latest["generation_sha256"]):
            raise ValueError("state archive generation hash mismatch")
        objects = generation.get("objects")
        if isinstance(objects, str | bytes) or not isinstance(objects, Sequence):
            raise ValueError("state archive generation objects must be a sequence")
        destination.mkdir(parents=True, exist_ok=True)
        for raw_object in objects:
            if not isinstance(raw_object, Mapping):
                raise ValueError("state archive generation object must be a mapping")
            relative = Path(str(raw_object["path"]))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("state archive generation contains an unsafe path")
            payload = self.control.get_bytes(str(raw_object["object_key"]))
            digest = hashlib.sha256(payload).hexdigest()
            if digest != str(raw_object["sha256"]) or len(payload) != int(raw_object["size_bytes"]):
                raise ValueError(f"state archive object failed verification: {relative}")
            target = destination / relative
            atomic_write_bytes(target, payload)
        closure = generation.get("closure")
        if not isinstance(closure, Mapping):
            raise ValueError("state archive generation has no closure")
        atomic_write_json(destination / "closure.json", dict(closure))
        return dict(latest)

    def publish_checkpoint(
        self,
        *,
        run_id: str,
        model_path: Path,
        step: int,
        purpose: str,
        contract_hashes: Mapping[str, str],
        recovery_sidecar: Mapping[str, Any],
        created_at: str | None = None,
        heartbeat: Callable[[], None] | None = None,
    ) -> CheckpointManifest:
        def beat() -> None:
            if heartbeat is not None:
                heartbeat()

        beat()
        digest = file_sha256(model_path)
        model_sidecar = model_document_path(model_path)
        recipe_sidecar = recipe_document_path(model_path)
        if not model_sidecar.is_file() or not recipe_sidecar.is_file():
            raise ValueError("checkpoint is missing its immutable model.json or recipe.json")
        model_sidecar_digest = file_sha256(model_sidecar)
        recipe_sidecar_digest = file_sha256(recipe_sidecar)
        identifier = checkpoint_id(step=step, sha256=digest)
        public_prefix = f"{self.run_prefix(run_id)}/checkpoints/{int(step)}-{digest}"
        model_key = f"{public_prefix}/model.zip"
        model_document_key = f"{public_prefix}/model.json"
        recipe_document_key = f"{public_prefix}/recipe.json"
        manifest_key = f"{public_prefix}/manifest.json"
        sidecar_key = f"{self.run_prefix(run_id)}/checkpoints/{identifier}/recovery-sidecar.json"
        beat()
        self.control.put_json(sidecar_key, recovery_sidecar, create_only=True)
        beat()
        self.models.put_file(
            model_key,
            model_path,
            sha256=digest,
            content_type="application/zip",
            cache_control="public, max-age=31536000, immutable",
        )
        beat()
        self.models.put_file(
            model_document_key,
            model_sidecar,
            sha256=model_sidecar_digest,
            content_type="application/json",
            cache_control="public, max-age=31536000, immutable",
        )
        beat()
        self.models.put_file(
            recipe_document_key,
            recipe_sidecar,
            sha256=recipe_sidecar_digest,
            content_type="application/json",
            cache_control="public, max-age=31536000, immutable",
        )
        manifest = CheckpointManifest(
            run_id=run_id,
            checkpoint_id=identifier,
            step=int(step),
            purpose=str(purpose),  # type: ignore[arg-type]
            sha256=digest,
            size_bytes=model_path.stat().st_size,
            public_url=self.models.public_url(model_key),
            model_document_url=self.models.public_url(model_document_key),
            model_document_sha256=model_sidecar_digest,
            recipe_document_url=self.models.public_url(recipe_document_key),
            recipe_document_sha256=recipe_sidecar_digest,
            goal_sha256=str(contract_hashes["goal_sha256"]),
            recipe_sha256=str(contract_hashes["recipe_sha256"]),
            environment_sha256=str(contract_hashes["environment_sha256"]),
            evaluation_contract_sha256=str(contract_hashes["evaluation_contract_sha256"]),
            recovery_sidecar_key=sidecar_key,
            created_at=str(created_at or self.clock.utc_now()),
        )
        beat()
        self.models.put_json(
            manifest_key,
            manifest.to_dict(),
            create_only=True,
            cache_control="public, max-age=31536000, immutable",
        )
        beat()
        self._update_public_index(run_id, checkpoint=manifest, heartbeat=heartbeat)
        beat()
        return manifest

    def _update_public_index(
        self,
        run_id: str,
        *,
        checkpoint: CheckpointManifest | None = None,
        promotion: PromotionReceipt | None = None,
        telemetry: Mapping[str, Any] | None = None,
        heartbeat: Callable[[], None] | None = None,
    ) -> None:
        key = f"{self.run_prefix(run_id)}/index.json"
        for _attempt in range(8):
            if heartbeat is not None:
                heartbeat()
            current = self.models.get_json_optional(key)
            etag = str(self.models.head(key)["etag"]) if current is not None else None
            rows = list((current or {}).get("checkpoints") or [])
            if checkpoint is not None:
                if checkpoint.run_id != run_id:
                    raise ValueError("checkpoint does not belong to the public run index")
                if not any(
                    str(row.get("checkpoint_id") or "") == checkpoint.checkpoint_id
                    for row in rows
                    if isinstance(row, Mapping)
                ):
                    rows.append(checkpoint.to_dict())
            rows.sort(key=lambda row: (int(row["step"]), str(row["sha256"])))
            promoted = (current or {}).get("promotion")
            if promotion is not None:
                if promotion.run_id != run_id:
                    raise ValueError("promotion does not belong to the public run index")
                if not any(
                    str(row.get("checkpoint_id") or "") == promotion.checkpoint_id
                    for row in rows
                    if isinstance(row, Mapping)
                ):
                    raise ValueError("promoted checkpoint is missing from the public run index")
                promoted = {
                    "checkpoint_id": promotion.checkpoint_id,
                    "checkpoint_step": promotion.checkpoint_step,
                    "eval_result_sha256": promotion.eval_result_sha256,
                    "accepted_episode_count": promotion.accepted_episode_count,
                    "promoted_at": promotion.promoted_at,
                }
            document = {
                "schema_version": 1,
                "run_id": run_id,
                "updated_at": self.clock.utc_now(),
                "checkpoints": rows,
                "promotion": promoted,
            }
            if telemetry is not None:
                if str(telemetry.get("run_id") or "") != run_id:
                    raise ValueError("public telemetry belongs to another Run")
                document["telemetry"] = dict(telemetry)
            elif (current or {}).get("telemetry") is not None:
                document["telemetry"] = dict(current["telemetry"])
            try:
                if heartbeat is not None:
                    heartbeat()
                self.models.put_json(
                    key,
                    document,
                    create_only=current is None,
                    if_match=etag,
                    cache_control="no-store",
                )
                return
            except ConditionalWriteConflict:
                continue
        raise RuntimeError("public run index CAS did not converge")

    def publish_run_telemetry(
        self,
        run_id: str,
        *,
        verified_checkpoint_id: str | None = None,
        tracker_sync_status: str | None = None,
    ) -> dict[str, Any]:
        """Publish verified scientific histories only after a successful Run drain."""
        from gradlab.json_utils import canonical_json_bytes
        from gradlab.metric_journal import JournalHistory, read_control_journal

        prefix = self.run_prefix(run_id)
        terminals = [
            self.control.get_json(key)
            for key in self.control.iter_keys(f"{prefix}/attempts/")
            if key.endswith("/terminal.json")
        ]
        complete_run = any(
            row.get("state") in {"succeeded", "complete_local"} for row in terminals
        )
        if not complete_run:
            verified_snapshot = False
            if verified_checkpoint_id is not None:
                for key in self.evaluation.iter_keys(f"{prefix}/evals/"):
                    if not key.endswith("/verified-result.json"):
                        continue
                    result = self.evaluation.get_json(key)
                    if (
                        result.get("checkpoint_id") == verified_checkpoint_id
                        and result.get("status") in {"accepted", "rejected"}
                    ):
                        verified_snapshot = True
                        break
            if not verified_snapshot:
                raise ValueError("public telemetry requires a complete Run or verified snapshot")
        events = read_control_journal(self.control, run_id)
        if not events:
            raise ValueError("public telemetry requires a nonempty verified journal")
        if complete_run:
            terminal_high_water = max(
                int((row.get("drain") or {}).get("metric_segment_high_water") or 0)
                for row in terminals
                if row.get("state") in {"succeeded", "complete_local"}
            )
            if int(events[-1]["event_seq"]) < terminal_high_water:
                raise ValueError("public telemetry journal is shorter than the terminal receipt")
        rows = JournalHistory(events).rows
        media = self._publish_public_journal_media(run_id, events)
        document = {
            "schema_version": 1,
            "run_id": run_id,
            "event_high_water": int(events[-1]["event_seq"]),
            "histories": rows,
            "media": media,
        }
        payload = canonical_json_bytes(document)
        digest = hashlib.sha256(payload).hexdigest()
        key = f"{prefix}/telemetry/{digest}.json"
        self.models.put_bytes(
            key,
            payload,
            content_type="application/json",
            cache_control="public, max-age=31536000, immutable",
            create_only=True,
        )
        if self.models.get_bytes(key) != payload:
            raise ValueError("public telemetry failed read-back verification")
        reference = {
            "run_id": run_id,
            "url": self.models.public_url(key),
            "sha256": digest,
            "history_count": len(rows),
            "event_high_water": int(events[-1]["event_seq"]),
        }
        manifest = self.manifest(run_id)
        tracking = manifest.get("tracking") if isinstance(manifest, Mapping) else None
        if isinstance(tracking, Mapping):
            delivery = str(tracking.get("delivery") or "")
            status = tracker_sync_status or (
                "pending" if delivery == "local_only" else "delivered"
            )
            if status not in {"pending", "delivered"}:
                raise ValueError("public tracker sync status is invalid")
            reference["tracking"] = {
                "backend": tracking["backend"],
                "delivery": delivery,
                "tracker_sync_status": status,
            }
        self._update_public_index(run_id, telemetry=reference)
        return reference

    def _publish_public_journal_media(
        self, run_id: str, events: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        prefix = self.run_prefix(run_id)
        public_index = self.models.get_json_optional(f"{prefix}/index.json") or {}
        checkpoints = {row["checkpoint_id"]: row for row in public_index.get("checkpoints", [])}
        media = []
        for event in events:
            kind = event.get("kind")
            payload = event.get("payload") or {}
            video = (
                payload if kind == "evaluation_video"
                else {**payload["video"], "bucket_uri": payload["bucket_uri"]}
                if kind == "monitoring" and payload.get("video") else None
            )
            if video is None:
                continue
            identifier = payload.get("checkpoint_id")
            if not identifier:
                # Resolve immutable earlier frames through their evaluation evidence,
                # never through a step that distinct Policies may share.
                if kind == "evaluation_video":
                    match = re.fullmatch(r"eval:([0-9a-f]{64}):video", str(event["source"]))
                    if match is None:
                        raise ValueError("public video has no immutable evaluation identity")
                    if not str(video.get("key") or "").startswith(
                        f"{prefix}/evals/{match.group(1)}/"
                    ):
                        raise ValueError("public video disagrees with its evaluation identity")
                    evidence = self.evaluation.get_json(
                        f"{prefix}/evals/{match.group(1)}/intent.json"
                    )
                else:
                    evidence = self.models.get_json(
                        f"monitoring/{run_id}/{payload['evaluation_id']}/result.json"
                    )
                identifier = evidence.get("checkpoint_id")
                if not identifier:
                    raise ValueError("public video evidence has no checkpoint identity")
            if identifier not in checkpoints:
                continue
            if int(checkpoints[identifier]["step"]) != int(event["step"]):
                raise ValueError("public video checkpoint step mismatch")
            source = self.evaluation if kind == "evaluation_video" else self.models
            source_prefix = (
                f"{prefix}/" if kind == "evaluation_video"
                else f"monitoring/{run_id}/{payload['evaluation_id']}/"
            )
            key = str(video.get("key") or "")
            digest = str(video.get("sha256") or "")
            size = video.get("bytes")
            if (
                video.get("bucket_uri") != source.config.uri
                or not key.startswith(source_prefix)
                or SHA256_PATTERN.fullmatch(digest) is None
                or type(size) is not int or not 0 < size <= 512 * 1024**2
            ):
                raise ValueError("public video has an invalid immutable reference")
            public_key = f"{prefix}/media/{digest}.mp4"
            with tempfile.TemporaryDirectory(prefix="gradlab-public-video-") as temporary:
                path = Path(temporary) / "video.mp4"
                try:
                    source.download_verified(key, path, size=size, sha256=digest)
                    self.models.put_file(public_key, path, sha256=digest,
                                         content_type="video/mp4",
                                         cache_control="public, max-age=31536000, immutable")
                    self.models.download_verified(public_key, path, size=size, sha256=digest)
                except ValueError as exc:
                    raise ValueError("public video integrity verification failed") from exc
            media.append({
                "kind": kind, "step": int(event["step"]),
                "checkpoint_id": identifier,
                "event_seq": int(event["event_seq"]),
                "episode_id": str(video.get("episode_id") or ""),
                "url": self.models.public_url(public_key), "sha256": digest, "bytes": size,
            })
        return media

    def _upsert_public_index(self, checkpoint: CheckpointManifest) -> None:
        self._update_public_index(checkpoint.run_id, checkpoint=checkpoint)

    def put_eval_intent(self, intent: EvalIntent) -> str:
        return self.evaluation.put_json(
            f"{self.run_prefix(intent.run_id)}/evals/{intent.idempotency_key}/intent.json",
            intent.to_dict(),
            create_only=True,
        )

    def eval_intent(
        self,
        *,
        run_id: str,
        idempotency_key: str,
    ) -> dict[str, Any] | None:
        return self.evaluation.get_json_optional(
            f"{self.run_prefix(run_id)}/evals/{idempotency_key}/intent.json"
        )

    def put_eval_dispatch(
        self,
        *,
        run_id: str,
        idempotency_key: str,
        attempt: int,
        modal_call_id: str,
    ) -> str:
        return self.evaluation.put_json(
            f"{self.run_prefix(run_id)}/evals/{idempotency_key}/dispatch-{int(attempt)}.json",
            {
                "schema_version": 1,
                "run_id": run_id,
                "idempotency_key": idempotency_key,
                "attempt": int(attempt),
                "modal_call_id": modal_call_id,
                "dispatched_at": self.clock.utc_now(),
            },
            create_only=True,
        )

    def prepare_eval_attempt(
        self,
        *,
        run_id: str,
        idempotency_key: str,
        attempt: int,
        expires_at: float,
    ) -> dict[str, Any]:
        key = f"{self.run_prefix(run_id)}/evals/{idempotency_key}/attempt-{int(attempt)}.json"
        document = {
            "schema_version": 1,
            "run_id": run_id,
            "idempotency_key": idempotency_key,
            "attempt": int(attempt),
            "expires_at": float(expires_at),
        }
        self.evaluation.put_json(key, document, create_only=True)
        return document

    def eval_attempt(
        self,
        *,
        run_id: str,
        idempotency_key: str,
        attempt: int,
    ) -> dict[str, Any] | None:
        return self.evaluation.get_json_optional(
            f"{self.run_prefix(run_id)}/evals/{idempotency_key}/attempt-{int(attempt)}.json"
        )

    def eval_dispatch(
        self,
        *,
        run_id: str,
        idempotency_key: str,
        attempt: int,
    ) -> dict[str, Any] | None:
        return self.evaluation.get_json_optional(
            f"{self.run_prefix(run_id)}/evals/{idempotency_key}/dispatch-{int(attempt)}.json"
        )

    def eval_result(
        self,
        *,
        run_id: str,
        idempotency_key: str,
    ) -> dict[str, Any] | None:
        return self.evaluation.get_json_optional(
            f"{self.run_prefix(run_id)}/evals/{idempotency_key}/result.json"
        )

    def put_verified_eval_result(self, result: EvalResult) -> str:
        key = (
            f"{self.run_prefix(result.run_id)}/evals/{result.idempotency_key}/verified-result.json"
        )
        try:
            manifest = self._manifest_for_attempt(result.run_id)
        except ValueError:
            manifest = None
        aggregate_metrics = {
            str(name): float(value)
            for name, value in result.aggregates.items()
            if not isinstance(value, bool) and isinstance(value, int | float)
        }
        intent_document = self.eval_intent(
            run_id=result.run_id,
            idempotency_key=result.idempotency_key,
        )
        execution_contract = (
            intent_document.get("execution_contract")
            if isinstance(intent_document, Mapping)
            else None
        )
        criteria: list[dict[str, Any]] = []
        for raw_rule in (
            execution_contract.get("acceptance", ())
            if isinstance(execution_contract, Mapping)
            else ()
        ):
            if not isinstance(raw_rule, Mapping):
                continue
            metric = str(raw_rule.get("metric") or "")
            operator = str(raw_rule.get("operator") or "")
            threshold = raw_rule.get("threshold")
            value = aggregate_metrics.get(metric)
            if (
                not metric
                or operator not in EARLY_STOP_OPERATORS
                or isinstance(threshold, bool)
                or not isinstance(threshold, int | float)
            ):
                continue
            criteria.append(metric_threshold_evidence(raw_rule, value))
        event = (
            self._goal_catalog_enrichment_event(
                manifest=manifest,
                phase="verified-evaluation",
                source_bucket="evaluation",
                source_key=key,
                source_document=result.to_dict(),
                created_at=result.completed_at,
                metrics=aggregate_metrics,
                evaluation={
                    "status": result.status,
                    "checkpoint_id": result.checkpoint_id,
                    "idempotency_key": result.idempotency_key,
                    "completed_at": result.completed_at,
                    "metrics": aggregate_metrics,
                    "criteria": criteria,
                    "episodes_planned": (
                        int(execution_contract.get("episodes") or 0)
                        if isinstance(execution_contract, Mapping)
                        else None
                    ),
                    "episodes_completed": int(
                        aggregate_metrics.get("episodes_completed") or len(result.episode_results)
                    ),
                    "failure_count": (
                        int(aggregate_metrics["failure_count"])
                        if "failure_count" in aggregate_metrics
                        else None
                    ),
                    "seed": (
                        int(execution_contract["seed"])
                        if isinstance(execution_contract, Mapping)
                        and isinstance(execution_contract.get("seed"), int)
                        else None
                    ),
                },
            )
            if manifest is not None
            else None
        )
        if event is not None:
            self._put_goal_catalog_event(event)
        etag = self.evaluation.put_json(
            key,
            result.to_dict(),
            create_only=True,
        )
        if manifest is not None and event is not None:
            self._schedule_goal_catalog_projection(
                manifest.goal_slug,
                event_id=str(event["event_id"]),
            )
        return etag

    def create_promotion(self, receipt: PromotionReceipt) -> str:
        key = f"{self.run_prefix(receipt.run_id)}/promotion.json"
        try:
            manifest = self._manifest_for_attempt(receipt.run_id)
        except ValueError:
            manifest = None
        event = (
            self._goal_catalog_enrichment_event(
                manifest=manifest,
                phase="promotion",
                source_bucket="control",
                source_key=key,
                source_document=receipt.to_dict(),
                created_at=receipt.promoted_at,
                promotion=receipt.to_dict(),
            )
            if manifest is not None
            else None
        )
        if event is not None:
            self._put_goal_catalog_event(event)
        etag = self.control.put_json(
            key,
            receipt.to_dict(),
            create_only=True,
        )
        self._update_public_index(receipt.run_id, promotion=receipt)
        if manifest is not None and event is not None:
            self._schedule_goal_catalog_projection(
                manifest.goal_slug,
                event_id=str(event["event_id"]),
            )
        return etag

    def early_stop_receipt(
        self,
        *,
        run_id: str,
        attempt_id: str,
    ) -> dict[str, Any] | None:
        return self.control.get_json_optional(
            f"{self.run_prefix(run_id)}/attempts/{attempt_id}/early-stop.json"
        )

    @staticmethod
    def cancel_request_key(*, run_id: str, attempt_id: str) -> str:
        return f"{RunAuthority.run_prefix(run_id)}/attempts/{attempt_id}/cancel-request.json"

    def cancel_request(
        self,
        *,
        run_id: str,
        attempt_id: str,
    ) -> dict[str, Any] | None:
        document = self.control.get_json_optional(
            self.cancel_request_key(run_id=run_id, attempt_id=attempt_id)
        )
        if document is None:
            return None
        return CancelRequest.from_dict(document).to_dict()

    def request_cancel(self, *, run_id: str, attempt_id: str) -> dict[str, Any]:
        key = self.cancel_request_key(run_id=run_id, attempt_id=attempt_id)
        existing = self.control.get_json_optional(key)
        if existing is not None:
            return CancelRequest.from_dict(existing).to_dict()
        request = CancelRequest(
            run_id=run_id,
            attempt_id=attempt_id,
            requested_at=self.clock.utc_now(),
        )
        try:
            self.control.put_json(key, request.to_dict(), create_only=True)
        except ConditionalWriteConflict:
            existing = self.control.get_json(key)
            return CancelRequest.from_dict(existing).to_dict()
        return request.to_dict()

    def create_early_stop(self, receipt: EarlyStopReceipt) -> str:
        key = f"{self.run_prefix(receipt.run_id)}/attempts/{receipt.attempt_id}/early-stop.json"
        document = receipt.to_dict()
        existing = self.control.get_json_optional(key)
        if existing is not None:
            validated = EarlyStopReceipt.from_dict(existing)
            if validated.to_dict() != document:
                raise ConditionalWriteConflict(
                    f"early-stop receipt already exists with different content: {key}"
                )
            return "existing"
        return self.control.put_json(key, document, create_only=True)

    def create_terminal(self, receipt: TerminalReceipt) -> str:
        receipt.validate()
        if receipt.state not in {"succeeded", "complete_local"}:
            raise ValueError("canonical terminal receipt is reserved for scientific success")
        if receipt.acceptance_required is not True:
            raise ValueError("canonical terminal receipt requires acceptance-backed evaluation")
        drain = dict(receipt.drain)
        if drain.get("complete") is not True:
            raise ValueError("successful terminal receipt requires a complete drain")
        if receipt.tracking is None:
            if int(receipt.wandb_high_water_mark) <= 0:
                raise ValueError("successful terminal receipt requires W&B metric delivery")
            if int(drain.get("metric_segment_high_water") or 0) != int(receipt.wandb_high_water_mark):
                raise ValueError("R2 and W&B delivery high-water marks do not match")
            if int(drain.get("wandb_remote_high_water_mark") or 0) < int(receipt.wandb_high_water_mark):
                raise ValueError("W&B delivery is not remotely visible")
        elif receipt.tracking["delivery"] == "local_only":
            if receipt.state != "complete_local" or int(drain.get("metric_segment_high_water") or 0) <= 0:
                raise ValueError("local-only canonical success requires a complete durable journal")
        elif receipt.state != "succeeded":
            raise ValueError("online canonical success requires succeeded state")
        capacity_ratio = drain.get("publication_capacity_ratio")
        if (
            capacity_ratio is not None
            and (receipt.tracking or {}).get("delivery", "online") == "online"
            and float(capacity_ratio) < 2.0
        ):
            raise ValueError("W&B publication capacity is below twice peak ingress")
        journal_archive = drain.get("journal_archive")
        if not isinstance(journal_archive, Mapping) or int(journal_archive.get("segment_count") or 0) <= 0:
            raise ValueError("delivered metric journal inventory is missing")
        if receipt.tracking is None and not str(drain.get("journal_expires_at") or ""):
            raise ValueError("delivered metric journals are not scheduled for expiry")
        if receipt.tracking is not None and journal_archive.get("retention") != "durable":
            raise ValueError("selected-service metric journals must be retained durably")

        checkpoints = [dict(row) for row in receipt.checkpoint_inventory]
        evals = [dict(row) for row in receipt.eval_inventory]
        if not checkpoints or not evals:
            raise ValueError("successful terminal receipt requires checkpoint and eval inventory")
        checkpoint_ids = {str(row.get("checkpoint_id") or "") for row in checkpoints}
        eval_checkpoint_ids = {str(row.get("checkpoint_id") or "") for row in evals}
        if "" in checkpoint_ids or len(checkpoints) != len(checkpoint_ids):
            raise ValueError("checkpoint inventory contains missing or duplicate identities")
        if "" in eval_checkpoint_ids or not eval_checkpoint_ids.issubset(checkpoint_ids):
            raise ValueError("eval inventory references a checkpoint outside the run inventory")
        if len(evals) != len(eval_checkpoint_ids):
            raise ValueError("eval inventory contains duplicate checkpoint entries")
        if any(
            str(row.get("status") or "") not in EVAL_INVENTORY_SETTLED_STATUSES for row in evals
        ):
            raise ValueError("eval inventory contains an unsettled evaluation")
        if not any(str(row.get("purpose") or "") == "final" for row in checkpoints):
            raise ValueError("successful terminal receipt requires a final checkpoint")
        maximum_step = max(int(row.get("step") or 0) for row in checkpoints)
        if int(receipt.final_step) != maximum_step:
            raise ValueError("terminal final_step does not match checkpoint inventory")
        accepted = [row for row in evals if str(row.get("status") or "") == "accepted"]
        if not accepted:
            raise ValueError("successful terminal receipt requires an accepted evaluation")
        selected = min(
            accepted,
            key=lambda row: (
                int(row.get("checkpoint_step") or 0),
                str(row.get("checkpoint_id") or ""),
            ),
        )
        promotion = self.control.get_json_optional(
            f"{self.run_prefix(receipt.run_id)}/promotion.json"
        )
        if (
            promotion is None
            or str(promotion.get("checkpoint_id") or "") != str(selected.get("checkpoint_id") or "")
            or int(promotion.get("checkpoint_step") or -1)
            != int(selected.get("checkpoint_step") or 0)
        ):
            raise ValueError("promotion is not the lowest-step accepted checkpoint")
        terminal_key = f"{self.run_prefix(receipt.run_id)}/terminal.json"
        attempt_terminal_key = (
            f"{self.run_prefix(receipt.run_id)}/attempts/{receipt.attempt_id}/terminal.json"
        )
        try:
            manifest = self._manifest_for_attempt(receipt.run_id, receipt.attempt_id)
        except ValueError:
            manifest = None
        attempt_terminal_exists = self.control.get_json_optional(attempt_terminal_key) is not None
        self._validate_dataset_terminal(receipt, manifest)
        event = (
            self._goal_catalog_event_for_terminal(
                manifest,
                receipt,
                source_key=terminal_key,
                metrics=None,
            )
            if manifest is not None and not attempt_terminal_exists
            else None
        )
        if event is not None:
            self._put_goal_catalog_event(event)
        etag = self.control.put_json(
            terminal_key,
            receipt.to_dict(),
            create_only=True,
        )
        if manifest is not None:
            self._schedule_goal_catalog_projection(
                manifest.goal_slug,
                event_id=(
                    str(event["event_id"])
                    if event is not None
                    else canonical_json_sha256(receipt.to_dict())
                ),
            )
        return etag

    def _validate_dataset_terminal(self, receipt: TerminalReceipt, manifest: RunManifest | None) -> None:
        if manifest is None or receipt.drain.get("complete") is not True:
            return
        recipe = self.recipe_document_optional(manifest.recipe_sha256)
        settings = ((recipe or {}).get("recipe", {}).get("train_config", {})
                    .get("checkpoint_monitoring") or {})
        if not settings.get("enabled"):
            return
        delivery = receipt.drain.get("checkpoint_monitoring") or {}
        inventory = delivery.get("inventory", [])
        checkpoints = {row["checkpoint_id"] for row in receipt.checkpoint_inventory}
        if len(inventory) != len(checkpoints) or {row["checkpoint_id"] for row in inventory} != checkpoints:
            raise ValueError("monitoring inventory does not cover every unique saved checkpoint")
        if receipt.state == "canceled":
            if delivery.get("workers_quiescent") is not True or any(row.get("status") not in {"complete", "failed", "canceled"} for row in delivery.get("inventory", [])):
                raise ValueError("canceled monitoring requires settled workers and partial inventory")
            return
        if delivery.get("complete") is not True or delivery.get("workers_quiescent") is not True:
            raise ValueError("complete terminal drain requires verified checkpoint monitoring")
        from gradlab.checkpoint_monitoring import episode_manifest, verify_monitoring_inventory
        for row in inventory:
            expected = f"monitoring/{receipt.run_id}/{row['evaluation_id']}/result.json"
            if row["status"] != "complete" or row["result_key"] != expected:
                raise ValueError("monitoring inventory has incomplete delivery")
            result = self.models.get_json(expected)
            if canonical_json_sha256(result) != row["result_sha256"]:
                raise ValueError("monitoring result checksum mismatch")
            if result["checkpoint_id"] != row["checkpoint_id"] or result["evaluation_id"] != row["evaluation_id"]:
                raise ValueError("monitoring terminal identity mismatch")
            verify_monitoring_inventory(self.models, result, episode_manifest(settings["episodes"], settings.get("record_episodes")),
                                        prefix=expected.removesuffix("/result.json"))

    def create_attempt_terminal(
        self,
        receipt: TerminalReceipt,
        *,
        metrics: Mapping[str, Any] | None = None,
        manifest_override: RunManifest | None = None,
    ) -> str:
        terminal_key = (
            f"{self.run_prefix(receipt.run_id)}/attempts/{receipt.attempt_id}/terminal.json"
        )
        manifest = manifest_override
        if manifest is not None and (
            manifest.run_id != receipt.run_id or manifest.attempt_id != receipt.attempt_id
        ):
            raise ValueError("attempt terminal manifest override identity mismatch")
        if manifest is None:
            try:
                manifest = self._manifest_for_attempt(receipt.run_id, receipt.attempt_id)
            except ValueError:
                manifest = None
        self._validate_dataset_terminal(receipt, manifest)
        event = (
            self._goal_catalog_event_for_terminal(
                manifest,
                receipt,
                source_key=terminal_key,
                metrics=metrics,
            )
            if manifest is not None
            else None
        )
        if event is not None:
            self._put_goal_catalog_event(event)
        etag = self.control.put_json(
            terminal_key,
            receipt.to_dict(),
            create_only=True,
        )
        if manifest is not None and event is not None:
            self._schedule_goal_catalog_projection(
                manifest.goal_slug,
                event_id=str(event["event_id"]),
            )
        return etag

    def _update_run_index_from_terminal(
        self,
        receipt: TerminalReceipt,
        *,
        metrics: Mapping[str, Any] | None,
    ) -> None:
        document = self.control.get_json_optional(
            f"{self.run_prefix(receipt.run_id)}/attempts/{receipt.attempt_id}/manifest.json"
        )
        if document is None:
            document = self.manifest(receipt.run_id)
        if document is None:
            return
        try:
            manifest = RunManifest.from_dict(document)
        except TypeError, ValueError:
            return
        if manifest.attempt_id != receipt.attempt_id:
            return
        event = self._goal_catalog_event_for_terminal(
            manifest,
            receipt,
            source_key=(
                f"{self.run_prefix(receipt.run_id)}/attempts/{receipt.attempt_id}/terminal.json"
            ),
            metrics=metrics,
        )
        self._put_goal_catalog_event(event)
        self._schedule_goal_catalog_projection(
            manifest.goal_slug,
            event_id=str(event["event_id"]),
        )

    def has_accepted_eval(self, run_id: str) -> bool:
        prefix = f"{self.run_prefix(run_id)}/evals"
        for key in self.evaluation.iter_keys(prefix):
            if not key.endswith("/verified-result.json"):
                continue
            if str(self.evaluation.get_json(key).get("status") or "") == "accepted":
                return True
        return False

    def semantic_state(self, run_id: str) -> dict[str, Any]:
        prefix = self.run_prefix(run_id)
        manifest = self.control.get_json_optional(f"{prefix}/manifest.json")
        terminal = self.control.get_json_optional(f"{prefix}/terminal.json")
        promotion = self.control.get_json_optional(f"{prefix}/promotion.json")
        public_index = self.models.get_json_optional(f"{prefix}/index.json")
        eval_keys = list(self.evaluation.iter_keys(f"{prefix}/evals"))
        control_keys = list(self.control.iter_keys(f"{prefix}/attempts"))
        attempt_manifests = [
            self.control.get_json(key) for key in control_keys if key.endswith("/manifest.json")
        ]
        attempt_terminals = [
            self.control.get_json(key) for key in control_keys if key.endswith("/terminal.json")
        ]
        cancel_requests = [
            self.control.get_json(key)
            for key in control_keys
            if key.endswith("/cancel-request.json")
        ]
        coordinator_bindings = [
            self.control.get_json(key) for key in control_keys if key.endswith("/coordinator.json")
        ]
        attempt_manifests.sort(key=lambda row: str(row.get("created_at") or ""))
        attempt_terminals.sort(key=lambda row: str(row.get("completed_at") or ""))
        cancel_requests.sort(key=lambda row: str(row.get("requested_at") or ""))
        coordinator_bindings.sort(key=lambda row: str(row.get("bound_at") or ""))
        return {
            "run_id": run_id,
            "manifest": manifest,
            "terminal": terminal,
            "promotion": promotion,
            "public_index": public_index,
            "eval_intents": sum(key.endswith("/intent.json") for key in eval_keys),
            "eval_results": sum(key.endswith("/result.json") for key in eval_keys),
            "verified_eval_results": sum(
                key.endswith("/verified-result.json") for key in eval_keys
            ),
            "attempts": attempt_manifests,
            "coordinator_bindings": coordinator_bindings,
            "attempt_terminals": attempt_terminals,
            "cancel_requests": cancel_requests,
            "observed_at": self.clock.time(),
        }
