# Experiment batches

`python -m gradlab.experiment_batch enqueue --file BATCH.json` schedules finite
training intents in the existing durable job queue.

The data-only batch names its exact clean pushed source, local target, admission
deadline, optional predecessor Run and ordered intents. Each intent records a
stable submission key, recipe path, seed, overrides, purpose and whole-task bound.
The worker performs recipe-aware preflight and exact-source admission only when
the preceding Run is terminal. It creates no worker capability while waiting.

Inspect the resulting job with `gradlab jobs show JOB_ID`. Its subjects retain
admission identities and terminal receipts. Sequential batches use one
lock-protected long-lived observer for each admitted Run. These observers
request `experiment follow --pretty` so large
immutable snapshots pass line-bounded output redaction intact without changing
its limits. An interrupted observer can reconnect without resubmission. Failed
access, source drift, operational failures and uncertain admissions stop the
batch for review. Never retry an uncertain admission without reconciling its
immutable manifests.

For a terminal compute task missing its Attempt receipt, `experiment reconcile`
seals truthful operational-failure evidence under the writer lease. It projects
to the Run's frozen metrics backend; MLflow requires the existing binding and a
matching GradLab Run tag. Local-only reconciliation makes no service calls.
Reconciliation does not claim complete drain or successful training. If service
projection fails, repeating reconciliation preserves the original receipt.

Before expanding beyond the first GPU Run, preserve its container assignment,
CUDA tensor operation and actual learner CUDA log. Record that reviewed evidence
in the job work directory's `startup-verified.json` with `run_id`, `image_digest`,
`gpu_assigned`, `cuda_tensor_verified` and `learner_cuda_verified`. All three checks
must be true. This acknowledgement never replaces the underlying evidence.

Batch cancellation stops future admissions. Already admitted Runs keep their
finite bounds. Review the scientific receipts for Acceptance or recipe
qualification after the queue records terminal processing.

Batch enqueue starts a worker restricted to `experiment-batch` jobs. It preserves
other queued job types without claiming or recovering them. For explicit scoped
recovery use `gradlab jobs flush --job-type experiment-batch`; the default flush
still processes all job types. A worker with a different active selection must
finish before a new selection can acquire the shared queue lock.

## Shared local GPU allocation

The default batch admits one Run at a time. To opt in to one fixed group
sharing a GPU, add this object to the batch document and provide two or more
intents within its configured limit. The example reserves 8 GiB of RAM,
3 GiB of VRAM and 2 GiB of scratch per Run.

```json
{
  "shared_training": {
    "max_concurrent_runs": 2,
    "member_ram_mib": 8192,
    "member_vram_mib": 3072,
    "member_disk_mib": 2048
  }
}
```

Shared members require the same exact runtime image, a compatible read-only
ROM mount, a local one-GPU fleet, and one brokered worker session per Attempt.
Each intent can set `checkpoint_eval_backend` to `none` (the default) or
`training-container`. Shared allocations do not yet support Checkpoint
Monitoring calibration, Modal evaluation or distillation input mounts.
CPU affinity is partitioned. RAM, VRAM and scratch reservations gate startup
and leave headroom on the shared device and task. Use a resource profile
measured for the workload, including Checkpoint and evaluation drain.

The queue records each staged Run ID before submitting one dstack task. Use
`gradlab experiment cancel --run RUN_ID` for one Attempt. An individual Run
cannot hard-abort a shared container. Status exposes `attempt_finalized`,
which can become true while sibling Runs drain or train. The usual
`completed` and `wait --until terminal` still wait for dstack resource release.
The allocation remains active until all member process trees are gone.

After shared admission, the batch checks one Run at a time through the standard
short-lived experiment command. A temporary access failure delays observation.
Three consecutive unavailable observations for a Run block the batch for
review and retain its admission evidence. After restoring access, retry the
queue job to resume observation of the same allocation. Once the allocation
has ended and the Attempt receipts are present, the queue records each outcome,
including an individual cooperative cancellation with a complete drain.

An uncertain admission requires read-only reconciliation of the allocation
and its member manifests before any further admission. After verified task
termination, reconcile missing Attempt receipts independently. Eligible
Retries use a fresh Attempt and a single-Run allocation.
