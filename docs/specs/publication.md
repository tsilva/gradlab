# Publication

This specification applies to GradLab's current publication providers and public research indexes.

## Requirements

- Hugging Face must remain the current Policy and Release publication provider.
- YouTube must remain the current representative-replay publication provider.
- Hugging Face must use one stable model repository for each Research Goal identity.
- Goal Revisions, Goal Variants, and Policy Lineages must remain explicit within immutable Release tags instead of creating one repository for each lineage.
- Name environment-scoped YouTube playlists `GradLab — <canonical environment ID>`. For new Hugging Face game collections, default to `Policies - <canonical environment ID>` with the description `Policies that play <canonical environment ID>.` Reuse the verified collection when the owner chooses different metadata.
- Only a curated index that spans environments may use a name that is not an environment name.
- Each publication-enabled Run must declare a Publication Policy that selects its publishable periodic and final Checkpoints.
- Checkpoint Publication must remain independent of evaluation status and must not imply Acceptance, Promotion, or Release.
- A checkpoint saved by an interrupted local Run may be imported for Checkpoint Publication. Verify the Run and Attempt identity, original checkpoint and recipe digests, closed journal, and learner interruption or scoped operator stop evidence. When the learner receipt is missing, permit only a verified periodic checkpoint and keep the final transition count unknown. Preserve the Run's original evidence and status without creating a public Run, tracker delivery, or Acceptance receipt.
- A completed supervised distillation with a single unevaluated final Checkpoint may be imported for Checkpoint Publication. Preserve the learner result, original configuration and recipe, byte-identical Checkpoint, and closed journal. Record a playback-only correction as a separately bound export without manufacturing a Run completion, tracking delivery, or public Run receipt.
- Publication of an accepted source-overlay Run must preserve its original checkpoint and recipe bytes, record the base commit and overlay separately, and retain the verified evaluation's scientific evidence when relocating its video.
- A visual or interactive Checkpoint or Release published to a Hugging Face model repository must include a representative replay of the exact Policy as root `replay.mp4` and have a working Video Preview.
- New Hugging Face Checkpoint and accepted Release bundles publish the resolved recipe as `recipe.yaml`. The model manifest binds the YAML file and the unchanged canonical Run recipe digest so the original JSON bytes remain recoverable. GradLab must continue to read existing JSON bundles.
- Game model uploads must appear in the owner's Hugging Face collection for the canonical environment. Reuse the existing collection or create it if absent.
- Game model uploads must also update a single environment dashboard in that collection. Create the dashboard if absent and place it first. Every update to a model's default Checkpoint in a collection with a dashboard must refresh the affected rows in the same publication workflow. Preserve the game's stage order by default. Link the verified model revision, its exact recipe and representative replay, and show only metrics verified for that Checkpoint with their measurement protocol. Verify the refreshed dashboard before closing the publication task. When separate approval is required, prepare the exact dashboard draft and track the refresh as pending.
- The durable accepted Release publisher must refresh the dashboard after verifying the immutable Release, using the same layout as Checkpoint Publication. A blocked refresh must preserve the verified Release and resume without publishing it again.
- Public model, video, source, and telemetry surfaces for one result must link to each other and use the same stable result identity.
- New-schema public telemetry must come from the verified GradLab journal and remain readable without private metrics-service access. Before a direct local-only Run is published, its required journal and Checkpoint artifacts must be uploaded durably; tracker sync is optional and cannot change the original `complete_local` receipt.
- Dataset Publication remains an explicit durable local operation on finalized verified Run inventories; training requires no HF target or credentials.
- Checkpoint-evaluation dataset Publication must filter lightweight indexes before image transfer, preserve complete multi-chunk episodes and Run/training-seed/Checkpoint/evaluation/episode grouping, and leave split assignment to consumers unless they explicitly request a derived split view.
- Publication must append immutable contributions with expected-parent protection, idempotence, conflict rejection and bounded temporary space; it must preserve R2 sources and historical dataset meaning.
