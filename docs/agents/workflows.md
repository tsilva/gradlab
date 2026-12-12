# Workflow Ownership

Use the owning source when a rule changes. Skills provide operating guidance;
they do not create a second scientific contract or replace command validation.

| Concern | Authoritative source |
| --- | --- |
| Essential product commitments | Root [`SPECS.md`](../../SPECS.md) |
| Detailed capability commitments | [`docs/specs/README.md`](../specs/README.md) and its indexed specifications |
| Domain vocabulary and architectural decisions | [`CONTEXT.md`](../../CONTEXT.md) and [`docs/adr/`](../adr/) |
| Compute policy and operator-local fleet/access facts | [`COMPUTE.md`](../../COMPUTE.md) and `~/.config/gradlab/instances.md` |
| Metric names and scientific meaning | [`METRICS.md`](../../METRICS.md) |
| Runtime versions and dependency resolution | [`pyproject.toml`](../../pyproject.toml) and `uv.lock` |
| Workflow selection, authorization boundaries, and evidence interpretation | The matching `.agents/skills/<name>/SKILL.md` |
| Detailed command procedures and unusual recovery cases | The selected skill's `references/` files |
| Autoresearch search contract | [`search-policy.md`](../../.agents/skills/gradlab_autoresearch/references/search-policy.md) |
| Model-preview editorial and provider policy | [`release-metadata.md`](../../.agents/skills/gradlab_upload-youtube-video/references/release-metadata.md) |
| Reservation, admission, identity, and integrity enforcement | Maintained controller/service code and its behavior tests |

Apply root specification review at the task boundary; skill composition does not
start another task or require rereading unchanged documents. Review stakeholder
intent again before finishing as required by the specification policy.

## Training conventions

- Read the owning goal's `_goal.yaml` before selecting recipes, caps, metrics, or Promotion criteria. Current Mario Level1-1 uses `experiments/goals/SuperMarioBros-Nes-v0/Level1-1/_goal.yaml`. Seed ranges belong to `gradlab.seeds`.
- Launchable recipes live in their active goal's `recipes/`; reusable defaults live in `experiments/recipes/_presets/`.
- Every Run needs a specific description. `gradlab experiment launch` derives one from the goal, recipe, and seed when omitted.
- Training tasks are profileless and locked to exact-source immutable runtime images. V1 assigns one single-GPU host per task; explicitly configured CPU-only execution follows its scoped contract.
- Logical Run IDs are `gradlab-<32 lowercase hex>`; Attempt IDs are `attempt-<16 lowercase hex>`. Retries retain the Run and create an Attempt. Numeric database or batch IDs do not replace them.
- Route W&B projects by canonical game family; retain provider identity and `environment_hash` in configuration. The W&B Run ID and group equal the immutable GradLab Run ID.
- The lease-holding supervisor is the sole selected-service writer. Modal workers receive no selected-service or control-private credentials. Checkpoints, evidence, replays, ROMs, and recovery bytes stay in their designated R2 buckets.
- Store generated Runs under `~/.config/gradlab/runs/`; use ignored `logs/` and `models/` for other generated outputs. Keep machine-specific access facts in the private inventory.

## Routing examples

| Request | Workflow |
| --- | --- |
| Launch or follow this recipe/Run | `gradlab_launch-experiment`, launch/monitor path |
| Fix or finish this failed workflow | `gradlab_launch-experiment`, repair mode within the request's bounds |
| Evaluate these selected published Checkpoints | `gradlab_launch-experiment`, manual-evaluation path and requested list/result completion gate |
| Evaluate a completed local source-overlay Run on its own host | `gradlab evaluate-local` with the recorded baseline and overlay receipts, exact checkpoint digest, and a private queue directory |
| Tune this recipe's numeric PPO/A2C hyperparameters | `gradlab_autoresearch`, fixed training-only protocol |
| Optimize architecture, rollout size, rewards, or another backend | Explicit experiment plan covering the requested axes |
| Distill pinned categorical teachers | Compile a `gradlab.distill` recipe and verify the input snapshot before the normal local launch path |
| Import a completed supervised distillation | Use `gradlab import-supervised-run` with its closed evidence directory, corrected Hub bundle and expected Checkpoint SHA-256 |
| Publish this unevaluated Checkpoint | `gradlab_upload-checkpoint`, Checkpoint Publication path |
| Publish this accepted Policy to HF/YouTube | `gradlab_publish-policy-release`, with the accepted-release draft approval |
| Create or refresh this game's public dashboard | `gradlab_upload-checkpoint`, [dashboard procedure](../../.agents/skills/gradlab_upload-checkpoint/references/dashboard.md) |
| Update this existing YouTube description | `gradlab_upload-youtube-video`, existing-video path |
| Publish the next Python package release | `gradlab_build-release`, publication path |
| Build a release candidate locally | `gradlab_build-release`, local-candidate path |
| Certify or debug the orchestration lifecycle | `gradlab_certify-lifecycle` |

## Agent service access

### Distillation inputs

Stage each verified teacher's `model.zip`, `model.json`, and bound recipe under
`teachers/<start-id>/`. To reuse recordings, also stage `dataset/dataset.json`,
`dataset/shards.json` and the indexed per-start recordings. The shard index maps
relative file paths to SHA-256 digests. The recipe pins both manifest and index.
For fresh collection the backend writes the resulting manifests to the Run directory.

For a local dstack launch an operator exposes the exact snapshot through a
kernel read-only bind mount at `/var/lib/gradlab/distillation-cache/<input-id>`.
The input ID is the pinned shard index digest for reuse or the canonical teacher
list digest for fresh collection. GradLab attaches the snapshot only on the
selected local fleet and verifies that `/distillation-input` is read-only inside
the task. For a supervised local process, `GRADLAB_DISTILLATION_INPUT` points to
the staged directory. Preserve the snapshot until the Run is terminal.

The [Mario reproduction recipe](../../experiments/goals/SuperMarioBros-Nes-v0/DistillAllLevels/recipes/offline-distill.yaml)
uses an explicit comparison protocol with Checkpoint Acceptance disabled. Its
budget and progress steps count optimizer updates.

### Finished Run archives

Run the commands below from a checkout that provides `gradlab archive-run`.

Use `gradlab archive-run collect-r2 --run RUN --destination SNAPSHOT` through
an approved read-only storage route after checking that the allocation has
released. This captures the Checkpoint bundles and verifies their coverage
against the terminal receipts. Stage the retained metric journal in the
snapshot and verify its segment inventory and event sequence against the
terminal receipts. Then use `gradlab archive-run build --snapshot
SNAPSHOT --mlflow-uri URI --output ARCHIVE` on the approved MLflow route to
add the full tracking export. The archive is a Zstandard-compressed tar file
with a SHA-256 manifest. The build preserves the original model ZIPs and their
optimizer states.

Upload a reviewed archive through an approved Hub transport to a private
dataset repository. Pin the resulting Hub revision. Download from that revision
and run `gradlab archive-run restore --archive ARCHIVE --destination NEW_DIR`.
The restore verifies all archive files, reconstructs the original Checkpoints,
and rebuilds and checks the tracking run in a fresh local SQLite store. Verify
the retained journal's inventory and sequence again after restore. The receipt
records the original and restored MLflow IDs. Runs with linked
MLflow datasets or models need a separate restore contract. The archive workflow
performs no R2 deletion.

For a verified Run that never logged to MLflow, use the closed GradLab journal
as the tracking record. Package it with the original Checkpoint bundles and
Run provenance in a lossless `.tar.zst` with a SHA-256 member manifest. After
downloading from the pinned Hub revision, verify every member and Checkpoint
digest, check SQLite integrity or validate the retained segment inventory, and
replay or read the complete metric journal. Record the absence of an original
MLflow Run in the receipt. An inaccessible MLflow Run still requires its export.

### Credential-backed services

The Hub domain client uses the actual publication credential resolver and installed
SDK. It accepts identity, repository-file listing and explicit small-file/folder
upload operations, returning sanitized summaries. Follow the applicable outbound
approval policy for upload content and destination. Private notes, credential
files and repository internals are excluded. Prepared private payloads stay
within the explicitly selected payload scope. LFS/Xet transfers remain
unsupported. No raw keys or cached-login fallback.

The [worker-access contract](training-vault.md) separates operator and
supervisor capabilities. Supervisors survive client exit, own bounded sessions and
never pass credentials or capabilities to offline learners. Other service modes
need separate reviewed transport; standalone Hub maintenance does not qualify
YouTube, Modal or durable Publication.

Run the domain tests with `pytest tests/test_huggingface_vault.py
tests/test_publication_credentials.py tests/test_training_access.py
tests/test_training_vault.py` in the existing locked development environment.
