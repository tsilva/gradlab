# Compute operations

This file defines GradLab's portable compute policy. Machine names, fleet
names, hostnames, SSH identities, operator endpoints, enrollment state, and
host-specific capacity belong in the operator-local inventory at
`~/.config/gradlab/instances.md`.

## Operator configuration

Copy `ops/operator.example.toml` to
`~/.config/gradlab/operator.toml`. Its schema-v3 `[dstack]` section names the
default coordinator and fleet. Each coordinator records an immutable ID,
project, private endpoint, Keychain token reference, and optional SSH tunnel
metadata; each fleet records its owning coordinator and task resources.

The file may contain non-sensitive metadata and Keychain references only.
Secrets remain in the referenced credential store or an explicit process
environment. Verify the resolved project, fleet, source, and storage access
before launching:

```bash
gradlab experiment operator-preflight --json
```

Preflight resolves the checked-in project metrics default. To check a launch's
recipe, inherited evaluation mode, and overrides, use `--recipe-file <recipe>`
and repeat the launch's `--set <key=value>` arguments. It never selects another
metrics backend when the selected service is unavailable.

An explicit `--target` overrides `dstack.default_fleet`. Local or automatic
compute fails closed when the selected fleet is not configured.

## Launch and follow a queued run

After preflight, launch a checked-in recipe and follow it through terminal drain:

```bash
gradlab experiment launch \
  --recipe-file experiments/goals/SuperMarioBros-Nes-v0/Level1-1/recipes/ppo_sil.yaml \
  --follow
```

The recipe path resolves the goal. Launch defaults to seed 12 and automatic
compute. On local compute the recipe's step budget and early-stop rules
govern training by default. Pass `--max-duration` for an explicit local task
limit. Routes with a fixed worker session currently require that option.
Add `--json` for JSON Lines launch, status, and
terminal events. Interrupting `--follow` detaches the client while the run
continues. Launch without `--follow` to submit asynchronously. Use
`gradlab experiment follow --run ID` to reattach or
`gradlab experiment status --run ID` for a snapshot.

When the coordinator declares `ssh_tunnel`, GradLab reuses an existing local
endpoint or opens a temporary tunnel for the command. It closes only the
tunnel it created. A destination that multiplexes over an existing SSH master
hands the forward to that master; GradLab cancels exactly that forward on exit.

When `operator.toml` declares `[mlflow] ssh_tunnel`, operator commands first
try `MLFLOW_TRACKING_URI` directly. If the service is unreachable, the first
MLflow connection opens a process-scoped SSH forward through the listed
destinations, and only connections to the URI's exact host and port use it.
The URI, its TLS verification, and Run manifests are unchanged; the forward
closes when the command exits. Training workers never use this route.
`operator-preflight` reports the result under `tracking.connection`.

### Architecture

dstack places a training container, its supervisor coordinates the learner and
checkpoint evaluation, and R2 stores run state and artifacts. The Run
Configuration records the tracking backend and evaluation mode. The terminal
receipt captures checkpoint publication, evaluation drain, promotion state, and
metric delivery.

![Queued training with Modal evaluation and W&B tracking](architecture.png)

This diagram shows the Modal and W&B configuration. The checked-in tracking
default is MLflow.

## Selection policy

| Need | Request |
| --- | --- |
| Use the configured local fleet, otherwise wait | `--compute auto` |
| Require the configured local fleet | `--compute local` |
| Override the local fleet for one launch | `--compute local --target <fleet>` |
| Prefer local, then permit bounded spot | `--compute auto --max-price … --max-cost-usd …` |
| Permit bounded spot compute | `--compute spot --max-price … --max-cost-usd …` |
| Permit on-demand compute | `--compute on-demand --allow-on-demand --max-cost-usd …` |
| Short CPU evaluation | Modal, dispatched by the training supervisor |

`auto` never enters paid cloud compute without finite hourly-price and
total-cost bounds. Paid compute uses the earlier of its cost ceiling and its
time ceiling, which defaults to 48 hours. On-demand remains opt-in even
with a budget.

GradLab schedules one training container per single-GPU host or explicitly
configured CPU-only local worker. The generic GPU workload floor remains
12 CPU, 40 GiB memory, one GPU, and 50 GiB disk; local
inventory records whether a particular host satisfies it. An explicitly
authorized host-specific exception may declare a different task request under
`[dstack.fleets.<fleet>]` in private `operator.toml`; the resolved CPU, memory,
GPU, and disk request is frozen into the run manifest and applies only to that
fleet.

An opt-in [shared experiment batch](docs/agents/experiment-batches.md#shared-local-gpu-allocation)
can place multiple independently supervised Runs inside that one local GPU
container. Admission freezes the ordered group and resource reservations.
Each finished Run frees its slot for the next member once its processes exit.
The host remains allocated until dstack reports the whole task terminal.

CPU-only local workers declare `gpu = "0"` and explicit CPU, memory, and disk
requests in private fleet configuration. They use the same exact-source image
receipt, supervisor, storage, evaluation policy, and terminal drain as GPU
workers. Select a CPU-compatible recipe or record an explicit device override;
target selection does not rewrite learning parameters.

GPU allocations are checked inside the training container before materialization
or learner startup. Missing CUDA produces a startup-failure receipt and no
training. Explicit `device: cuda` also rejects CPU fallback. Visual PPO presets
select CUDA; CPU recipes and explicit `gpu = "0"` workers retain their CPU path.
Operator preflight and coordinator fleet metadata alone do not prove current
worker GPU inventory or container device assignment; use the launch skill's
host-inventory and first-Run CUDA checks before expanding a campaign.

The current training image is `linux/amd64`. An Apple silicon worker using that
exact image needs verified x86-64 emulation inside a Linux worker with Docker,
SSH, and systemd. Installing Docker Desktop alone does not enroll such a
worker. Verify image import, a CPU learning update, and provider compatibility
before enrollment is recorded as ready. Capacity must account for the expanded
image, VM storage, checkpoints, and space left for the operator workstation.

## dstack control plane

GradLab pins dstack CLI and server `0.20.28`. A deployment must keep its API
private, its state host-owned, and its secrets outside source control. Operators
normally reach the endpoint through SSH destinations recorded under the
coordinator's `ssh_tunnel` entry in private `operator.toml`.

Every dstack-backed lifecycle command reuses a reachable loopback endpoint when
one already exists. Otherwise, GradLab opens a process-scoped SSH tunnel,
trying that coordinator's destinations in order, and keeps it alive through
submission and `--follow`. Command exit or interruption closes only a tunnel
started by that GradLab process; an existing operator-owned tunnel is left
alone. Destination fallback is transport fallback to the same coordinator,
never coordinator or fleet failover. GradLab does not upgrade dstack or install
a persistent tunnel service.

`gradlab experiment launch` refreshes encrypted project-scoped dstack secrets
from the operator's private environment. Submitted tasks contain secret
references, never credential values. Use `gradlab experiment status`, `follow`,
`logs`, and `cancel` instead of treating raw dstack inventory as the run
authority.

Each attempt has a create-only `coordinator.json` beside its immutable manifest.
It binds the coordinator ID, project, target, manifest hash, basis, and binding
time before dstack submission. Every lifecycle command resolves only that
coordinator and never probes another server. Retries retain the coordinator,
fleet, and resources without failover. Read-only status can report an
unreachable coordinator alongside authoritative R2 state; dstack mutations fail
closed.

Automatic retries are limited to dstack `no-capacity` and genuine
`interruption`. Generic errors require an evidence-backed manual retry. The CLI
requires the previous task to be terminal, the R2 writer lease to expire, and a
quiescence interval. A finished learner retries in drain-only mode.

## Local fleet templates

Portable examples live under `ops/dstack/`. Copy and specialize them outside
the repository, for example beneath `~/.config/gradlab/dstack/`. Never check in
real hostnames, SSH users, identity paths, or fleet names.

Online MLflow Runs require an operator-declared private HTTPS route and an exact
`MLFLOW_ALLOWED_FLEETS` allowlist. The selected fleet must be enrolled in the
operator-local inventory and must pass service authentication preflight before
runtime preparation or dstack submission. The private-service pilot procedure is in
`ops/mlflow/README.md`.

`MLFLOW_AUTH_MODE=basic` is the default and requires writer credentials.
Explicit `network` mode requires private HTTPS and operator-enforced private
network access controls, with no basic credentials. Its resolved authentication
mode is frozen in the Run and required on retries. Private CA configuration is
used for both operator preflight and the training task.

## Modal evaluation

Modal is the default evaluation backend for short CPU acceptance jobs. An
explicit training-container option runs the same frozen evaluation contract
in bounded CPU work alongside training; evaluation may also be disabled.
Modal receives
no metrics-service or control-private credentials and writes only evaluation-private
results/evidence. The lease-holding training supervisor projects evaluation
metrics into the Run's selected online service and retains them in its journal.

A native Modal hard budget must be configured before a final acceptance launch.
Per-run forecasts or alerts are not distributed reservations.

## Host image cleanup

dstack does not safely prune all unused runtime images. Enrolled local hosts
may install the root-owned timer and script under `ops/dstack/`.

`/etc/gradlab/dstack/server.env` must explicitly provide
`DSTACK_SERVER_ADMIN_TOKEN`, `DSTACK_PROJECT`, and
`GRADLAB_IMAGE_REPOSITORY`. Cleanup fails closed when any is absent or dstack
inventory is invalid. It preserves:

- images used by running containers;
- immutable images demanded by pending, submitted, provisioning, running, or
  terminating dstack tasks.

It never removes unrelated images, containers, volumes, or build cache. Use
`GRADLAB_IMAGE_CLEANUP_DRY_RUN=1` to audit a host before enabling deletion.

## Runtime-image pipeline

Training starts only after the exact source SHA has a verified immutable image
receipt. The runtime combines a CUDA/PyTorch foundation, a disjoint non-GPU
dependency environment, and an exact-source application overlay. Generic
runtime history belongs in release or experiment reports; machine-specific
benchmark and access facts belong in the operator-local inventory.

## Operational checklist

Before launch:

1. Read this file and, for local compute, `~/.config/gradlab/instances.md`.
2. Confirm the selected goal and recipe.
3. Confirm the Git revision is clean and pushed.
4. Run `gradlab experiment operator-preflight --json`.
5. Confirm exact-source runtime and evaluation deployment receipts.
6. Confirm budget bounds and a finite maximum duration.

After terminal state, verify the private R2 terminal receipt, dstack resource
release, public checkpoint/index access, and credential-free playback. A
successful dstack task without the terminal receipt is an operational failure.

## Checkpoint Monitoring

Opt-in monitoring uses a separate CPU process on the training host. Freeze the
scientific episode contract, episode count and checkpoint cadence before launch.
Bound inference, provider, encoding and delivery concurrency together while the
learner is active; preserve training memory and scratch headroom. After learner
exit, use the task's full allocated CPU capacity for multiple Checkpoints within
shared finite RAM, local-spool, cumulative R2 contribution and whole-task time
limits. Local reclamation never replenishes the retained-data allowance.

After learning, spare process slots also evaluate independent episodes from the
same Checkpoint. Atomic Attempt-local claims assign immutable manifest ordinals;
each process loads the saved Policy and owns its episode RNG. Main and helper
processes share the task CPU count and each reserves one worker memory/spool
allowance. Recovery reuses verified R2 episodes, and cancellation joins every
owned process before reporting quiescence.

Each episode process keeps Policy inference sequential and overlaps at most
two R2 operations, with at most three pending delivery jobs. Pending chunk bytes
remain within the worker's existing memory and spool limits. An episode manifest
is published only after every chunk and reconstruction reference is remotely
verified. Integrity checks also use two bounded I/O slots; size accounting uses
paginated object listings. These bounds are part of the source-bound calibration.

An explicit calibration must measure representative early, intermediate and
stronger compatible Policies, including long episodes, capture, encoding, upload,
video delivery and concurrent learner throughput. Bind reuse to recipe/Policy
architecture, provider, source/runtime, episode contract, schema/encoder, hardware
allocation and worker settings. Reject infeasible 400-episode budgets; never
silently lower the count, change scientific conditions, raise limits or allocate
remote compute. Missing representative inputs mean incomplete calibration.

Calibrated enablement of the FirstWall PPO recipe requires repeated matched
monitoring-off/on measurements at the same cadence supporting at most 2%
training-throughput loss. An explicit Run override may admit uncalibrated
monitoring while preserving compatibility, resource and deadline checks; it
does not establish throughput support.
Report uncertainty, resources, retained bytes, upload backlog, total completion
time and GPU idle finalization separately. Uncertain evidence leaves support
unproven. Calibration and live campaigns need separate compute authorization.
