# Experiment batches

`python -m gradlab.experiment_batch enqueue --file BATCH.json` schedules finite
training intents in the existing durable job queue.

The data-only batch names its exact clean pushed source, local target, admission
deadline, optional predecessor Run and ordered intents. Each intent records a
stable submission key, recipe path, seed, overrides, purpose and any explicit task time limit.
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

The default batch admits one Run at a time. For a rolling batch, add this
object and supply 2 to 31 ordered intents. The example reserves 8 GiB of
RAM and 3 GiB of VRAM per active slot and 2 GiB of scratch per intent.

```json
{
  "shared_training": {
    "max_concurrent_runs": 3,
    "member_ram_mib": 8192,
    "member_vram_mib": 3072,
    "member_disk_mib": 2048
  }
}
```

With four intents and three slots, the container starts the first three.
As soon as any supervisor finishes and its children exit, the fourth starts
on the freed CPU partition with its own workspace, identity and access.
Refill happens inside the container, independently of operator polling.
An individual failure counts against the batch outcome and frees its slot.
The task exits once all members have finished. Shutting down the allocation
stops refills. Cancel an individual admitted Run by its ID, even while it waits.

All members are bound at submission. Include time waiting for a slot, training
and final delivery in each member's finite whole-task limit. For example, allow
two waves of training for four similar Runs on three slots. Waiting does not
restart the clock or extend the session. Reserve disk for every member because
the container retains their workspaces until teardown.

Shared members require the same exact runtime image, a compatible read-only
ROM mount, a local one-GPU fleet, and one brokered worker session per Attempt.
Each intent can set `checkpoint_eval_backend` to `none` (the default) or
`training-container`. Shared allocations do not yet support Checkpoint
Monitoring, Modal evaluation or distillation input mounts.

A shared batch can set `worker_access` to `direct-r2`. Each intent must use
`checkpoint_eval_backend: none` and a finite duration below 24 hours with at
least five minutes for delivery. Network-authenticated MLflow and local-only
tracking are supported. The Mac issues credentials at shared submission. Each
supervisor then connects directly to R2. See [worker access](training-vault.md#direct-r2-workers)
for the issuer and cleanup requirements.
CPU affinity is partitioned. RAM, VRAM and scratch reservations gate startup
and leave headroom on the shared device and task. Use a resource profile
measured for the workload, including Checkpoint and evaluation drain.

Start with two independent Runs when the time to finish both is the priority.
On the measured Mario PPO workload, two simultaneous Runs delivered 34% more
aggregate transitions per second and finished about 26% sooner than two
sequential Runs. Each individual Run took about 49% longer.

1. Use a clean, pushed checkout and verify its immutable training image.
   Run `gradlab experiment operator-preflight` for each intent with its actual
   recipe, fleet, overrides, and evaluation mode.
2. Set `repo_root` and `queue_root` to absolute paths, `source_sha` to the
   full revision, `target` to the configured fleet, and `deadline` to a
   future UNIX timestamp in seconds. Choose a unique `batch_id` and, if the
   batch must wait for another Run, set `after_run` to its ID.
3. Give each entry in `intents` a unique `key`, a repository-relative
   `recipe` path, an integer `seed`, and a `description`. Enqueue checks the
   training seed range (0 to 9,999). Launch checks that the last environment
   slot, `seed + n_envs - 1`, also fits before admission. The
   `max_duration_seconds` field sets an optional task limit. The current shared GPU route uses fixed
   worker sessions and requires a task limit that fits the session and its
   delivery margin. Use `overrides` for the
   intent's list of `key=value` strings. Set each intent's evaluation mode
   explicitly and keep it consistent with the experiment's evaluation plan.
4. Enqueue with `python -m gradlab.experiment_batch enqueue --file BATCH.json`
   and inspect the returned job ID with `gradlab jobs show JOB_ID`. If the
   batch uses a nondefault queue directory, pass
   `gradlab jobs --queue-dir QUEUE_ROOT show JOB_ID`.

The batch worker uses the operator's approved experiment executor. For an
external executor, supply its nonsecret command prefix as a JSON argv array
in `GRADLAB_EXPERIMENT_COMMAND` before starting the worker. Use an absolute
executable as the first entry. The worker appends the `experiment` subcommand
and its arguments. Keep access credentials out of the batch and the argv.

The queue records each staged Run ID before submitting one dstack task. Use
`gradlab experiment cancel --run RUN_ID` for one Attempt. An individual Run
cannot hard-abort a shared container. Status exposes `attempt_finalized`,
which can become true while sibling Runs drain or train. The usual
`completed` and `wait --until terminal` still wait for dstack resource release.
The allocation remains active until all member process trees are gone.

By default, the batch checks one Run at a time through the standard short-lived
experiment command. For a new bounded shared batch with `worker_access: direct-r2`,
set `status_access: direct-r2` to use the [direct observer](training-vault.md#direct-r2-batch-observation).
The queue reads the writer lease and, when needed, the Attempt terminal receipt
directly from R2. It backs off unavailable reads and checks dstack for the shared
allocation when evidence changes or liveness is unavailable. Direct observation
requires the dedicated issuer and allocation-reader commands. For
[Runvault scheduling](training-vault.md#runvault-scheduling), configure
separate worker and observer issuers. Supply the observer command to the
queue and the worker command only to the admission operator. Reuse the
same executor settings when restarting a queue worker.

When access is interrupted, the worker keeps polling the same allocation with
backoff and resumes observation automatically when access returns. After the R2
observer grant window ends, the worker uses the configured coordinator reader
to verify release, then uses the existing terminal status and retirement route.
The batch holds its reservation until release and member outcomes are verified.
A batch already blocked by an older worker can resume through a queue job retry
after verifying its original submission.

An uncertain admission requires read-only reconciliation of the allocation
and its member manifests before any further admission. After verified task
termination, reconcile missing Attempt receipts independently. Eligible
Retries use a fresh Attempt and a single-Run allocation.
