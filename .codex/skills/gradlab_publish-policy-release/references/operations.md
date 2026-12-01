# Accepted Policy Release operations

`PlayerPublicationService` and `PlayerPublicationJobHandler` own admission,
immutable snapshots, generated metadata, resumable uploads, expected-parent
commits, tags, and recovery. Keep the existing durable route.

## Prepare catalog inputs

For a source-overlay Run accepted through `gradlab evaluate-local`, use
`gradlab publish-local <run-directory> --acceptance-queue <private-queue-directory>`
on the host holding the original Run and its private evaluation. This imports
the original checkpoint and recipe bytes and the verified Acceptance evidence.
The import records the original and relocated evidence digests when it moves
the evaluation video into the configured store. A Release still uses the
player's representative capture and the normal Publication controls.

## Admit one release

1. Resolve the exact Run and Checkpoint from the public catalog. For local-only
   input, complete its authorized durable artifact Publication first. Open
   `gradlab play --run <run-id>` and select the requested Checkpoint.
2. Capture a representative completed episode and render its replay. Use the
   current episode only; beginning another episode invalidates the old capture
   for a new request. The Policy and evaluation identities must agree.
3. In the player's Publication controls, run credential preflight and preview
   the generated metadata. Confirm the requested privacy and optional editorial
   settings. The code resolves the goal repository, immutable next `vN` tag,
   environment collection/playlist, dashboard destination, evidence, and hashes.
   The durable publisher identifies a renamed collection by its canonical dashboard,
   or reuses a unique match under the current or legacy title.
4. After the required public draft approval, admit once and retain the returned
   job ID and request fingerprint. Reconcile a conflict or uncertain response
   against the existing capture/job before submitting again.

The Mario Level 1-3 repository can take its first v4 Release when `main` is
the reviewed legacy checkpoint and `sft-20261102` points to that same commit.
The publisher uses the expected parent for the new commit and leaves the SFT
tag available as the legacy checkpoint's immutable reference.

The authenticated player routes are `/api/publication/current`, `/render`,
`/preflight`, `/preview`, `/admit`, and `/jobs/{job_id}` under the same prefix.
Use its existing session controls and authority checks; do not extract or print
session capabilities. `PlayerPublicationService` provides the same operations
for application code. There is no standalone headless HF-release CLI; do not
invent one or substitute `prepare_huggingface_release.py`, which only stages
and validates a bundle.

## Follow and recover

```bash
gradlab jobs show <job-id>
gradlab jobs list --state blocked --state failed
```

Keep following until the admitted job succeeds or reports an evidence-backed
failure requiring action. The worker persists resumable YouTube sessions,
verifies processing while unlisted before HF mutation, commits the exact bundle
and immutable tag, verifies environment containers, sets final privacy, and
refreshes the dashboard for newly admitted Releases. Confirm that the approved
Hub route supports Space commits and positioning collection items.
Do not upload a duplicate to resolve an uncertain YouTube result. Use the
player's existing-job retry or verified video-ID resolution; cancellation and
cleanup require the corresponding request. Cleanup cannot remove active work.

## Verify and report

Require job `succeeded`, the immutable HF commit/tag and standardized bundle,
the same root `replay.mp4`, successfully processed YouTube video, requested
privacy, verified thumbnail, environment collection/playlist, dashboard row and
collection position, and cross-links.
Use `scripts/audit_huggingface_release.py <repo-id> --revision <vN>` when an
independent Hub audit is needed. Preserve historical tags and R2 sources.

Report Run/Checkpoint identity, job/fingerprint, HF tag and commit links,
YouTube, dashboard, and environment-container links, and staging/evidence paths. State
Checkpoint Publication and accepted Release outcomes separately.
