---
name: gradlab_publish-policy-release
description: Publish an explicitly requested, accepted GradLab Policy Release to Hugging Face and YouTube through the durable player publisher. Verify exact goal-owned Acceptance evidence and obtain public draft approval before admission.
---

# Publish an Accepted Policy Release

Use this skill for an explicitly requested accepted Policy Release. Verify the
Evaluated Goal enables HF Release and that the exact catalog Checkpoint and
Policy have the required goal-owned Acceptance evidence. Playback supplies a
representative replay. Requests for Checkpoint Publication use
[$gradlab_upload-checkpoint](../gradlab_upload-checkpoint/SKILL.md). Requests for
evaluation use `$gradlab_launch-experiment`.

## Prepare and publish

Apply the repository specification review once. Read
[publication](../../../docs/specs/publication.md),
[queued execution](../../../docs/specs/queued-execution.md), and
[project context](../../../CONTEXT.md). Follow the
[accepted-release operations](references/operations.md) and
[preview contract](../gradlab_upload-youtube-video/references/release-metadata.md).

Use `$private-skills_model-card-author` to review the generated Results, Quick
start, and Provenance layout. Fix defects in the shared renderer or verified
inputs. Reuse the existing [dashboard contract](../gradlab_upload-checkpoint/references/dashboard.md).
For a visual or interactive Release, verify the exact Policy replay and root
`replay.mp4` in the bundle.

After preflight, show the exact public draft with the resolved audiences and
destinations, including the model repository, YouTube metadata and privacy,
and dashboard destination. Await explicit draft approval before admitting one
job. The Checkpoint Publication exception does not apply to an accepted Release.

## Verify and recover

Keep the job ID and fingerprint. Resume the existing durable job after
reconciling uncertain writes. Verify the immutable Hub revision and tag,
processed replay, required collection and playlist links, dashboard, and job
receipt. Keep blocked dashboard refreshes separate from a verified Release
and resume without publishing the Release again.
