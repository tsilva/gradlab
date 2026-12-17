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
| Find stories from a Mario dashboard level or saved results | [`gradlab_discover-stories`](../../.agents/skills/gradlab_discover-stories/SKILL.md), read-only story selection |
| Turn a dashboard level or selected replays into a private Short or preview frame | [`gradlab_create-social-video`](../../.agents/skills/gradlab_create-social-video/SKILL.md), local draft only |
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
terminal receipts. For Checkpoint publication include [saved evaluation
evidence](../../.agents/skills/gradlab_upload-checkpoint/references/operations.md#evaluation-evidence)
in the private staging copy and verify it after restore. Then use `gradlab archive-run build --snapshot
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

### Private Hugging Face downloads

For a dashboard-only request or a fresh HF-only social video, start with
the discovery helper's `--pin-only` mode. Read the model card and locate the
private archive URL for that exact Run. When linked, fetch it through the
dedicated Runbox read service documented in the operator's access guide.
Derive the dataset ID, file and commit from the pinned link. Use a fresh
private staging directory and retain the download receipt.

```sh
service="$HOME/.config/runbox/huggingface-download"
runbox --repo "$service" --profile huggingface-download check
runbox --repo "$service" --profile huggingface-download run \
  --workspace "$service/.internal/downloads/$JOB" -- hf download \
  "$DATASET" "$FILE" --repo-type dataset --revision "$COMMIT"
```

Use a new job name and a clean, private edit directory. Verify the archive
digest against the receipt. Inspect its manifest and check all members
with the matching archive reader before using the evidence. Keep private
weights, training journals and report data private. For a dashboard
comparison pass `--root "$EDIT"` to discovery to isolate the fresh evidence.
If the archive predates saved evaluation panels, inspect the verified Run
history and public results. Distinguish training records from evaluation
and never invent missing cases, actions or footage. For a video, follow
[the fresh playback procedure](../../.agents/skills/gradlab_create-social-video/references/dashboard.md)
even when a published replay is available. Record new episodes from one
or more pinned checkpoints with local playback tools. Keep these separate
from historical evaluation and publication. Do not fetch a ROM.
Only use source material and tools authorized for the current edit.
Report access or verification failures without credential fallbacks.
Clean up disposable downloads after preserving pinned references and
verification receipts. Never upload as part of story discovery.

### Credential-backed services

The standalone Hub profile uses Runvault with the actual publication credential
resolver and installed SDK. It accepts identity, repository-file listing and explicit small-file/folder
upload operations, returning sanitized summaries. Follow the applicable outbound
approval policy for upload content and destination. Private notes, credential
files and repository internals are excluded. Prepared private payloads stay
within the explicitly selected payload scope. LFS/Xet transfers remain
unsupported for this profile. No raw keys or cached-login fallback.

The [worker-access contract](training-vault.md) separates operator and
supervisor capabilities. Supervisors survive client exit, own bounded sessions and
never pass credentials or capabilities to offline learners. Other service modes
need separate reviewed transport; standalone Hub maintenance does not qualify
YouTube, Modal or durable Publication.

Run the domain tests with `pytest tests/test_huggingface_vault.py
tests/test_publication_credentials.py tests/test_training_access.py
tests/test_training_vault.py` in the existing locked development environment.

## Modal delivery credentials

The owner dispatch uses the pinned shared GradLab Modal workflow. The dedicated
Infisical project `gradlab-modal-deploy` owns `MODAL_TOKEN_ID` and
`MODAL_TOKEN_SECRET` in Production at the root. Only the trusted delivery
job can read the pair. Do not copy it into repository secrets, build inputs,
the evaluator image or readiness receipts. Dispatch **Verify Modal delivery
access** from current main to confirm read access without deploying or
starting a worker.

The shared repository records normalized caller digests, the locked provider
client, resource settings, worker entry points and lifecycle rules. Coordinate
changes to these contracts and the caller files with a reviewed shared revision.
The train image receipt still precedes the separate readiness receipt.
