# Worker access and trusted administration

Operators and supervisors use separate finite capabilities. Never pass them to
offline learners. Launch and retry create fresh seven-hour worker sessions with
unique admission contexts. Once child startup is attempted, retain its capability
even when acknowledgement is lost: admission may have succeeded. The supervisor
or expiry owns cleanup. Failures before child startup revoke an unused session.
Resume uses the admitted reference; retry receives a fresh capability.

The current fixed-session route requires an explicit `--max-duration` that
fits the session with room for delivery. An uncapped route must keep session
issuance in the trusted broker. Only that broker may create a replacement,
using the original GradLab worker bundle and its seven-hour lifetime.

Renewal must use a broker-owned admission record that binds the Run, Attempt,
coordinator, task and original worker bundle. Require fresh coordinator state
and member-specific liveness for a shared task. Worker-writable Run records
can supply cancellation, terminal or lease evidence, but cannot establish
admission or activity on their own. An expired session or inconclusive check
cannot authorize a replacement. Stop issuing on cancellation, completion or
lost liveness and retire outstanding sessions. Deliver replacements only to
the bound supervisor through an authenticated, memory-only handoff. Verify
that the actual storage and metrics clients adopt the replacement before
retiring the old session. Keep session IDs and expiry metadata for auditing,
and keep all issuing and worker tokens out of receipts.

Keep the fixed coordinator, original storage buckets, role separation,
conditional-object semantics and publication guards. Missing access fails closed.
Each R2 gateway permits two upstream requests. Up to four additional requests
can wait for eight seconds before receiving HTTP 503. Requests wait before the
gateway reads their bodies, which keeps buffering bounded under contention.
`inventory` is read-only; `check` performs synthetic conditional storage writes and
cleanup and needs explicit authorization. Neither should start training merely
to verify access.

The operator lifecycle adapter includes `experiment reconcile` for a terminal
compute task missing its Attempt receipt. It validates the existing operator
session and preserves the CLI's evidence hashes and failure reason. It creates
no worker capability or training task. Adopting changed protected adapter source
requires a fresh explicit Runbox consumer review.

Use `runbox --profile training-study-read run -- gradlab-study-read` for
autoresearch `reconcile` and `collect-training-evidence`. These commands
read existing Run evidence through the read-only Runvault broker and update
only the local study. The operator lease retains the 45-minute duration.

Before reserving another study wave, query the study's pinned fleet with
`runbox --profile training-study-read run -- gradlab-study-read reservations --study <study>`.
The command returns the fleet and its active GradLab reservation count. An
incomplete listing or an unresolved fleet target stops the count. Resolve
effective capacity separately from the configured fleet inventory.

For an agent-operated player that needs the private catalog, set
`GRADLAB_CATALOG_EXECUTOR` to a JSON argument array containing an absolute
Runbox executable, `--repo` and the canonical checkout,
`--profile playback-catalog`, and `run -- gradlab-catalog --socket`. The
player appends a private socket path and the helper performs only bounded
catalog reads. The Runvault profile signs reads for catalog pages, Run
manifests, recipes and Checkpoint Monitoring state in the control bucket.
Each player closes its own connection on exit. The playback lease grants
neither storage writes nor coordinator or worker operations.

GradLab accepts `GRADLAB_ACTIONS_READ_EXECUTOR` for GitHub Actions run listings
and runtime artifact downloads, and `GRADLAB_ACTIONS_DISPATCH_EXECUTOR` for
workflow dispatch. Each takes a JSON array starting with an absolute executable.
GradLab appends the GitHub CLI arguments and expects the same JSON or ZIP output.
Set the read executor alone for read-only access. With either executor configured,
an operation whose executor is missing or fails stops. When both are unset,
GradLab uses the operator's GitHub CLI as usual.

If an external dispatch needs to protect nonterminal Modal evaluators, select
`GRADLAB_MODAL_PROTECTION_EXECUTOR` with an absolute command array. Use the
reviewed read-only control-storage route for
`python -m gradlab.modal_protection`. It requires a scoped
Training Vault session and returns `complete: true` with the protected app
names only after reading the full inventory. Missing or incomplete inventory
blocks dispatch before the operator's storage credentials are read. Ordinary
operator dispatch can still use its configured storage directly.

Installation, bootstrap and rotation are trusted administrative operations,
separate from application startup. The administrative helper validates source
scope and current native fake-credential proof. Runtime refresh prepares a
metadata-only candidate for explicit review; it never overwrites an active run's
profile or approves drift automatically. Preserve existing broker processes and
immutable published-source snapshots during maintenance.

`GRADLAB_DSTACK_EXECUTABLE` selects a reviewed absolute coordinator CLI. Explicit
backend constructor arguments take precedence; otherwise the default is `dstack`.

## Direct R2 workers

The canonical `training-follow` profile uses a read-only Runvault lease of
up to eight hours. It reads dstack status through the managed coordinator
connection and reads Run state from the registered R2 buckets. A follow
session has no coordinator secret or admission authority. The read-only online
check requests one coordinator listing and at most one key from each R2
bucket. It works independently of individual Run retention.

The operator uses a reviewed training profile with no delegated Vault worker
session configured. The explicitly selected
`direct-r2` mode delegates storage access at shared submission, after the
immutable member manifests have been staged. The Mac runs a trusted issuer
through an explicitly selected broker. Each member receives a separate 24-hour R2
grant through its encrypted dstack secret reference. The supervisor uses it
through the HTTPS S3 endpoint and strips storage credentials from the learner
environment. Shared goal catalog projection stays with the operator.
The Mac preflights network-authenticated MLflow over its configured managed
SSH route. The workers use the private HTTPS URI frozen for the fleet.

Set `GRADLAB_DIRECT_R2_ISSUER_COMMAND` to a reviewed JSON argv array beginning
with an absolute executable. The issuer consumes a single JSON request on a
private pipe and returns its grant on a private pipe. The reference adapter is
`python -m gradlab.direct_r2_issuer --config PATH`. The owner-only policy file
contains `account_id` and `buckets`. The latter maps `control`, `evaluation`
and `models` to `name`, `parent_access_key_id` and `key_prefix`. A nonempty
`key_prefix` ends with `/`. Review the account and all three parent IDs. The
issuer sends only the account-specific
`POST /client/v4/accounts/<account>/r2/temp-access-credentials` request.
Treat the response as a credential. Never invoke the issuer against a
terminal or save its response.

### Runvault scheduling

Use four reviewed profiles for the bounded shared scheduling route. The
trusted broker reads the registered dstack and bucket keys through the
existing Infisical CLI login. It signs the operator's S3 requests and mints
the temporary R2 credentials locally. The queue, operator and workers do
not contact Infisical Cloud Agent Vault. The compatible proxy discovery
path and transport marker are retained. The broker fails closed on a
missing login, mismatched registration or unavailable managed SSH master.

Set `GRADLAB_DIRECT_R2_SCHEDULING=1` on the dedicated operator profile and
pin `GRADLAB_DIRECT_R2_RUNTIME_RECEIPT` to the verified image descriptor for
the clean checkout. Use a fresh shared batch with at least two members,
explicit finite durations below 86,100 seconds, no Checkpoint evaluation
and local-only delivery or network-authenticated MLflow. The operator
accepts the batch launch vocabulary and supplies the image descriptor
itself. It has access to the registered buckets, so keep its session out of
the queue and training processes. The delegated worker grants use a
separate bundle with run-specific scope.

The direct R2 operator checks the staged recipe against the manifest digest
before shared admission. Its pinned dstack SDK plans and applies the image
task using the existing virtual repository. No repository initialization
permission is required. A missing repository or an existing task stops admission.

For final queue checks, the dedicated operator returns only the Run,
Attempt, coordinator, allocation and completion evidence, including the
drain outcome. This keeps JSON receipts within the launcher's line limit
even for long histories. The ordinary status command retains full details.

Set `GRADLAB_R2_ISSUER_BUNDLE` independently on each issuer profile and
pin its CA and proxy address. Use `--check-scope` to verify discovery for
the worker issuer and add `--observer-only` for the observer issuer.
Verify the exact account path, role and local signing capability before
minting. Keep the approved launcher configuration outside application
code. Never retry a failed request through another provider.

The batch removes each coordinator secret once the task has released. After
manual cancellation of the batch observer, or when terminal receipt reconciliation
is needed, run `gradlab experiment retire-direct-r2 --run RUN_ID` using the
reviewed operator route after the shared task becomes terminal. This operation
is safe to repeat and queues catalog projection when needed. Cloudflare enforces
the 24-hour expiry even if a copy of the temporary credential survives cleanup.

### Dedicated direct R2 admission

The dedicated operator requires a separate Runvault admission registration,
`GRADLAB_DIRECT_R2_DEDICATED=1`, and the verified worker image receipt. It
admits one local GPU, with Checkpoint evaluation disabled and a duration
below 85,800 seconds to leave time for admission and delivery. Delivery is
local or uses network-authenticated MLflow. The dedicated supervisor validates
the Run and Attempt before using its temporary R2 grant.

A create-only record reserves submission for an Attempt. If the coordinator
acknowledgement is lost, check its task and reconcile the Attempt before any
further admission. Retry requires release of the previous task and expiry
of its writer lease. The retry uses the original image with a fresh Attempt
and grant. Use `retire-direct-r2` after release to remove the coordinator's
copy of the grant.

### Direct R2 batch observation

Set `status_access: direct-r2` on a new bounded shared batch that already uses
`worker_access: direct-r2`. Configure these nonsecret JSON argv prefixes in the
queue worker's launch environment. Each begins with an absolute executable.

| Environment setting | Reviewed Runbox profile and command |
| --- | --- |
| `GRADLAB_EXPERIMENT_COMMAND` | `training-direct-r2` runs `gradlab-training-direct-r2` for admission, final verification and retirement. Omit `session.worker`. Inside the operator only, set the issuer command to `direct-r2-issuer` running `gradlab-direct-r2-issuer` without arguments. |
| `GRADLAB_DIRECT_R2_ISSUER_COMMAND` | The queue uses `direct-r2-observer` running `gradlab-direct-r2-observer`. It appends `--observer-only`. Both the issuer client and broker enforce this role. |
| `GRADLAB_ALLOCATION_STATUS_COMMAND` | `training-allocation-read` runs `gradlab-allocation-status`. Its bundle may POST only to the pinned coordinator's `/api/project/<project>/runs/get` path. Pin the operator config and the status client. |

The issuer derives the object scope from the admitted Run and Attempt and mints
one short-lived read-only grant per observer. Its scope is the private control
bucket's `runs/<run-id>/writer-lease.json` and
`runs/<run-id>/attempts/<attempt-id>/terminal.json`. The queue keeps the grant
in memory and reads those objects directly. A restarted queue can recover the
recorded admission and mint a replacement within its original expiry bound.
Cloudflare enforces expiry. Keep capability values out of the operator config,
queue, process environment, logs and argument lists.

For Runvault, select the isolated `training-allocation-read` launcher
through `GRADLAB_ALLOCATION_STATUS_COMMAND`. The same status client accepts
a five-minute local session. Its `--check-scope` probe checks the public CA,
expected bundle (`GRADLAB_ALLOCATION_READ_BUNDLE`), single coordinator,
method and exact read path through authenticated discovery. It does not read
a service secret or verify dstack availability. Follow with one authorized
read of a known allocation before pointing a queue at the new launcher.
The status bundle cannot admit workers or issue R2 grants.

A fresh writer lease avoids a coordinator probe. The queue shares dstack probes
across members and backs off when status is unavailable. A terminal receipt
still needs verified allocation release before the queue runs the usual
per-Attempt final checks and removes coordinator copies of worker grants.
Existing batch intents without `status_access: direct-r2` keep their original
observation path.
