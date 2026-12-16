---
name: gradlab_upload-checkpoint
description: Publish GradLab Checkpoints to Hugging Face with a verified compressed source Run archive, or create or refresh a game dashboard. Use the policy-release skill for accepted Policy Releases.
---

# Upload Checkpoint

## When to use

Use this skill for explicit Checkpoint Publication. A Checkpoint can be
published before evaluation. Route an explicitly requested accepted Policy
Release to [$gradlab_publish-policy-release](../gradlab_publish-policy-release/SKILL.md).
If the user only asks for a combined-model upload and the publication type is
unclear, resolve whether they mean a Checkpoint or an accepted Release before
public writes. Requested evaluation uses `$gradlab_launch-experiment`.

For standalone game dashboard creation or maintenance, use the
[dashboard procedure](references/dashboard.md).

## Prepare

Apply the repository specification review once for this task. Read
`docs/specs/publication.md`, `docs/specs/queued-execution.md`, and `CONTEXT.md`.
Read the requested path in [operations.md](references/operations.md).
For Hugging Face model cards, use `$private-skills_model-card-author` for the
compact Results, Quick start, and Provenance layout. Check generated cards
against that guidance through the renderer and verified inputs.

## Act

For completed direct local-only Runs, use `gradlab publish-local <run-directory>`.
For queued Runs, inspect their supervisor-owned public inventory. Tracker sync
requires its own request and preserves the original `complete_local` outcome.

Before publishing a new Checkpoint to Hugging Face, upload or reuse a private,
lossless archive of its complete source Run and verify its restore from the
pinned Hub revision. Preserve available evaluation reports, protocol, ordered
seeds, input traces and replay evidence in the private archive and check them
after restore. Follow the [Run archive procedure](references/operations.md#archive-the-source-run).

For a visual or interactive Checkpoint going to a Hugging Face model
repo, include a representative episode from the exact Policy as root `replay.mp4`
in the verified bundle. For game uploads, add the model repo to the owner's
canonical environment collection, creating it if absent.
Use the [dashboard procedure](references/dashboard.md) to refresh the game
dashboard after verifying a Checkpoint upload.
Follow the [model upload procedure](references/operations.md#publish-a-model-on-hugging-face)
for authorization, transport, and verification. When the applicable outbound
policy authorizes the selected Checkpoint upload from the owner's explicit
request, proceed after verification without a separate draft approval.

## Recover

Use `gradlab jobs show <job-id>` and existing-job recovery controls. Reconcile
uncertain uploads with persisted sessions/markers before any repeat submission.
Use the durable publisher rather than ad hoc HF commits or duplicate uploads.
Report unsupported input or missing evidence; cancellation/cleanup needs its own request.

## Finish

For Hugging Face model uploads, verify the published revision, the loaded Video
Preview on the model page, and game collection membership where applicable.
Verify that the model card links to the pinned Run archive and report both
links with the restore result.
For game uploads, verify the dashboard row and the Space's first position in the
collection. Report a verified model publication and any blocked dashboard update
separately so a retry can reconcile the existing model.
Report the verified Checkpoint identity, immutable revision, and public links.
