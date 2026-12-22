# MLflow pilot

This template prepares a single-host, version-pinned MLflow 3.18.0 service. It does not enroll a compute fleet or authorize a live training campaign. Hostnames, credentials, endpoints, capacity, and enrollment evidence belong in the operator-local inventory.

MLflow 3.18.0 is pinned exactly and follows the same 24-hour release-age
window as every other package, with no per-package exceptions. Updating these files does not upgrade a running
operator service; use a separately authorized service-maintenance procedure.

## Installation and route

Install the checked-in `mlflow-server` dependency group from a pinned source revision with `uv sync --frozen --only-group mlflow-server --no-install-project`. The group includes the S3 client needed for proxied R2 artifact storage. Place that environment under `/opt/gradlab/mlflow/.venv` and install the sample systemd unit after adapting its paths. Give the service user exclusive access to `/var/lib/gradlab/mlflow`. The service binds only to host loopback; expose its writer API to approved operators and training containers through a private authenticated TLS route. Keep the writer route inaccessible from the public Internet. Do not put its credentials in a recipe, Run manifest, image, or Modal worker.

Use MLflow's `basic-auth` app with a private server environment file (`0600`). It needs `MLFLOW_FLASK_SERVER_SECRET_KEY`, a one-time `MLFLOW_AUTH_ADMIN_PASSWORD` of at least 12 characters for initial setup, `GRADLAB_MLFLOW_ARTIFACTS_DESTINATION=s3://<separate-private-bucket>/gradlab`, `MLFLOW_S3_ENDPOINT_URL`, and server-side `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`. Remove the bootstrap admin password after the first start and issue a dedicated writer account with only the necessary experiment permissions. Keep the auth SQLite database and tracking SQLite database on persistent host storage and back up both. MLflow's proxied artifact mode keeps R2 credentials on the server; clients need only `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, and `MLFLOW_TRACKING_PASSWORD`.

Before enabling a compute fleet, verify its private route and exact credentials from inside that fleet's training image, and perform an artifact upload/download round trip through the MLflow server. Set `MLFLOW_OPERATOR_PROFILE` to one logical destination name and `MLFLOW_ALLOWED_FLEETS` to the comma-separated exact dstack fleet IDs verified for that route. Launch preflight rejects other compute targets and records the profile in the immutable Run manifest. An unreachable or unauthenticated selected service also fails preflight. Keep the MLflow artifact bucket distinct from GradLab's control, evaluation, and public-model buckets. The GradLab journal remains the scientific authority if MLflow disagrees.

Application authentication is the default (`MLFLOW_AUTH_MODE=basic`). An operator
may explicitly select `MLFLOW_AUTH_MODE=network` for a service whose writer route
is protected by private network enrollment and firewall rules. In this mode,
omit both username and password entries; never supply placeholder credentials.
The endpoint must use HTTPS and resolve exclusively to non-loopback private
addresses, including private VPN address space. Permit only the approved
operator connector and training-container sources at the host boundary, retain
MLflow's Host and Origin allowlists, and keep public routes separately protected.
GradLab cannot prove those external network controls; verify them before fleet
enrollment. The Run freezes this explicit mode so retries cannot silently change
it. Anonymous public inspection below still requires the separate authenticated
reader/writer setup described there.

For a private CA, place its single PEM certificate in operator configuration as base64 `GRADLAB_MLFLOW_TLS_CA_B64`. Operator preflight temporarily extends its trust bundle without consuming the CA binding. The queued task receives the CA through dstack secrets, appends it to the system trust bundle, and passes that bundle to MLflow's HTTP client. The Run manifest records that a private CA is required so retries cannot silently omit it. The CA certificate is public material; keep its private signing key only on the operator-controlled host.

## Optional public inspection

Anonymous inspection is opt-in. Keep MLflow basic authentication enabled on the
writer service. Create a separate reader account with `NO_PERMISSIONS` by
default and explicit `READ` grants only for experiments approved for public
inspection. All tags, parameters, histories, and artifacts in those experiments
become public, so keep credentials and operator-only data out of them.

Install `public_gateway.py` under `/opt/gradlab/mlflow/public` and adapt
`gradlab-mlflow-public.service.example`. Run it with Gunicorn from the pinned
server environment. Put `GRADLAB_MLFLOW_READER_UPSTREAM=http://127.0.0.1:5001`,
`GRADLAB_MLFLOW_READER_USERNAME`, and `GRADLAB_MLFLOW_READER_PASSWORD` in
`/etc/gradlab/mlflow/reader.env`, readable only by root and the service group.
The gateway accepts only loopback upstreams, replaces visitor credentials with
the reader identity, and permits explicit UI, history, artifact-download, and
search routes. GraphQL is limited to approved read query roots; mutations and
unrecognized routes are rejected before reaching MLflow. The upstream reader
ACL also restricts which experiments are visible. MLflow's edit controls may
remain visible but their requests are denied.

Expose only gateway port 5003 through the public HTTPS route. A Cloudflare Quick
Tunnel can provide a temporary pilot URL without an account-owned hostname;
it has no availability guarantee and obtains a new random URL after restart.
Use a managed tunnel with a stable hostname for ongoing service. Never expose
port 5001 or the private writer TLS route through either tunnel. Verify anonymous
charts and video in a browser, public write rejection, and rejection of a Run
outside the reader's grants before publishing the URL.

Published Checkpoint videos also have a durable, hash-verified projection in the
public model bucket. GradLab's catalog links those recordings from the journal
telemetry, so their access does not depend on this optional gateway or tunnel.

## Backup and recovery

Back up both SQLite files using `python ops/mlflow/sqlite_snapshot.py backup <database> <snapshot>` while the service is running. The script uses SQLite's online backup API, verifies integrity, and writes a SHA-256 receipt beside the snapshot. Copy snapshots and receipts to an operator-controlled durable location, along with a versioned inventory of the artifact bucket. Test restoration into an isolated private service and verify Run IDs, metric histories, media, and permissions before replacing a failed service. Stop the service before replacing a live database; preserve the failed bytes and receipts. Do not rewrite GradLab terminal receipts. If restoration is impossible, point private operator configuration at the replacement service and run `gradlab rebind-mlflow <run-id> --operator <name> --reason <incident> --confirm-irrecoverable`. It replays the verified journal and media, confirms remote visibility, and appends an audit record before atomically replacing the mutable service binding. Preserve incident evidence alongside backup receipts.

## Pilot gate

The bounded live pilot requires separate compute authorization. Compare matched W&B and MLflow Runs, measure metric ingest rate, remote-visibility latency, database and artifact growth, representative-video access, server CPU/memory, and learner throughput. Verify GradLab public views, private-R2 journal integrity, restore, and resource release. Keep MLflow unavailable as a selectable production target on other fleets until private route and capacity checks pass there.

## License

[MIT License](../../LICENSE).

## Debugging training

MLflow's native Run status describes execution. `completed`, `succeeded`, `stopped`, and
`complete_local` project to `FINISHED`; `canceled` and `interrupted` project to
`KILLED`; `failed` and `resumable_failure` project to `FAILED`. The `ops/state` and
`ops/reason` tags preserve the GradLab outcome. A `FINISHED` training budget
can still contain zero clears and no accepted policy. Check success metrics and
the authoritative Acceptance evidence separately. Older projections may label
intentional cancellations `FAILED`; retain the terminal receipt as authority and
perform any projection repair through the lease-owned delivery workflow.

GradLab logs the retained journal event time as each metric's UTC millisecond
timestamp. Retries and explicit sync preserve that time. Use scientific steps
for training/evaluation comparisons and wall time to correlate host diagnostics.
Operational and hardware metrics use the event sequence on step charts.

The Overview shows the Run description and searchable parameters. For example,
search `params.seed = '12' AND params.\`training_backend.id\` = 'sb3.ppo'`.
Nested backend settings use `training_backend.config.*`; goal/recipe hashes,
overrides, provider, source and runtime identify the compared workload.

Artifacts under `gradlab/` contain configuration and JSON references to public
checkpoints and representative assets. Model/media bytes remain in canonical R2.
An operator can use a private persistent local directory (for example,
`--artifacts-destination /var/lib/gradlab/mlflow/artifact-metadata`) instead of a
separate private S3 metadata bucket. Back up that directory with the database.
Do not switch destinations while writers are active. Preserve the old destination
and its contents when recovering an inaccessible metadata store. Verify native
artifact upload, listing, and download after the switch; changing the destination
does not migrate old contents.

In Model metrics, add a **Debugging** section and collapse automatic groups. Add
one line chart per metric, with no smoothing or outlier suppression:

| Focus | Metrics | X-axis |
| --- | --- | --- |
| Learning | `train/success/min`, `train/return/mean` | Step |
| PPO stability | `train/kl/mean`, `train/clip/fraction`, `train/entropy/mean`, `train/value_loss/mean`, `train/explained_variance` | Step |
| Performance | `train/throughput/rate`, `train/between_rollouts/seconds` | Step |
| Delivery | `ops/outbox/count`, `ops/visibility/seconds` | Time (wall) |
| Hardware | CPU/RAM and available `system/gpu/{device}/*` in System metrics | Time (wall) |

The native chart layout is saved in the browser workspace. The artifact
`gradlab/debugging-dashboard.json` records this profile portably. Hardware is
sampled at the 15-second health cadence without a second MLflow writer. Unsupported
sensors and historical Runs without samples have no fabricated zero series.

For affected historical scalar-only Runs, `repair_timestamps.py` corrects the
projection without changing Run identity, values, scientific steps, journals, or
terminal receipts. Hold the GradLab writer lease, verify terminal journal
high-water evidence, make a verified `sqlite_snapshot.py` backup, and stop the
MLflow service before invoking it. Supply an evidence JSON containing the
immutable `manifest`, exact `service_run_id`, and hash-verified `events` from
`read_control_journal`. The script refuses unexpected rows and active targets,
rebuilds latest-value ordering, checks integrity, and is idempotent. Restart the
service and verify histories before releasing the lease. Retain the evidence,
script output and snapshot receipt in the private operations record.

## Production host bindings

Infisical owns the separate tracking and recovery bindings. Keep the existing
service files as restricted runtime copies. Keep inactive recovery credentials
separate and leave disabled services disabled.

For verification, the owner dispatches `host-bindings.yml` on current main
after Python CI succeeds. Trusted administration temporarily grants the
pinned reader Viewer access to the four registered Production sources and
registers a short-lived host public key and challenge for that exact run.
The private key stays in memory on the host. Verify the run and artifact
digest, then decrypt once on the host and compare every binding in memory.
Reject any difference. Remove the registration, ciphertext and temporary
access on every exit. The workflow never restarts services or writes host
files. Rotation and applying changed values require separate authorization.
