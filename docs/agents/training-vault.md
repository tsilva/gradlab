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

The same operator adapter accepts `autoresearch reconcile` and
`autoresearch collect-training-evidence`. These commands read existing Run
evidence through the selected training transport and update only the local study.
The agent command starts with
`runbox --profile training run -- gradlab-training autoresearch`.
A missing or incompatible agent session fails before reading operator
credential sources.

Before reserving another study wave, query the study's pinned fleet with
`runbox --profile training run -- gradlab-training reservations --study <study>`.
The command returns the fleet and its active GradLab reservation count. An
incomplete listing or an unresolved fleet target stops the count. Resolve
effective capacity separately from the configured fleet inventory.

For an agent-operated player that needs the private catalog, set
`GRADLAB_CATALOG_EXECUTOR` to a JSON argument array containing an absolute
Runbox executable, `--repo` and the canonical checkout,
`--profile playback-catalog`, and `run -- gradlab-catalog --socket`. The
player appends a private socket path and the helper performs only bounded
catalog reads. Its reviewed runtime enables Runbox's shared forwarding on a
dedicated local port. Each player closes its own connection on exit. Runbox
keeps the forward available until the last catalog helper exits.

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

The operator uses a reviewed training profile with no delegated Vault worker
session configured. The explicitly selected
`direct-r2` mode delegates storage access at shared submission, after the
immutable member manifests have been staged. The Mac runs a trusted issuer
through the shared Vault proxy. Each member receives a separate 24-hour R2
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
issuer needs a scoped Agent Vault binding on the existing Mac proxy for only
`POST /client/v4/accounts/<account>/r2/temp-access-credentials`. Its provisioned
Cloudflare token stays in Vault. Treat the response as a credential. Never
invoke the issuer against a terminal or save its response.

The batch removes each coordinator secret once the task has released. After
manual cancellation of the batch observer, or when terminal receipt reconciliation
is needed, run `gradlab experiment retire-direct-r2 --run RUN_ID` using the
reviewed operator route after the shared task becomes terminal. This operation
is safe to repeat and queues catalog projection when needed. Cloudflare enforces
the 24-hour expiry even if a copy of the temporary credential survives cleanup.

### Direct R2 batch observation

Set `status_access: direct-r2` on a new bounded shared batch that already uses
`worker_access: direct-r2`. Configure these nonsecret JSON argv prefixes in the
queue worker's launch environment. Each begins with an absolute executable.

| Environment setting | Reviewed Runbox profile and command |
| --- | --- |
| `GRADLAB_EXPERIMENT_COMMAND` | `training-direct-r2` runs `gradlab-training-direct-r2` for admission and final verification. Use the existing operator bundle on the shared Mac proxy without `session.worker`. |
| `GRADLAB_DIRECT_R2_ISSUER_COMMAND` | `direct-r2-issuer` runs `gradlab-direct-r2-issuer` through the existing exact Cloudflare mint route. The queue appends `--observer-only` and the issuer rejects worker requests in that mode. The operator profile points to the same issuer through its approved launcher or pinned argv. |
| `GRADLAB_ALLOCATION_STATUS_COMMAND` | `training-allocation-read` runs `gradlab-allocation-status`. Its Vault bundle may POST only to the pinned coordinator's `/api/project/<project>/runs/get` path. Pin the operator config and the status client. |

The issuer derives the object scope from the admitted Run and Attempt and mints
one short-lived read-only grant per observer. Its scope is the private control
bucket's `runs/<run-id>/writer-lease.json` and
`runs/<run-id>/attempts/<attempt-id>/terminal.json`. The queue keeps the grant
in memory and reads those objects directly. A restarted queue can recover the
recorded admission and mint a replacement within its original expiry bound.
Cloudflare enforces expiry. Keep capability values out of the operator config,
queue, process environment, logs and argument lists.

A fresh writer lease avoids a coordinator probe. The queue shares dstack probes
across members and backs off when status is unavailable. A terminal receipt
still needs verified allocation release before the queue runs the usual
per-Attempt final checks and removes coordinator copies of worker grants.
Existing batch intents without `status_access: direct-r2` keep their original
observation path.
