# Upload Checkpoint

Use the [checkpoint entry skill](../SKILL.md) for prerequisite reads, card
quality, and route selection. Keep the exact Run and Checkpoint identity for
every publication or dashboard refresh.

## Select the requested outcome

- **Checkpoint Publication:** periodic/final artifacts can be public without
  Acceptance. For a completed direct local-only Run, use
  `gradlab publish-local <run-directory>` to upload its Checkpoints and journal
  and generate public telemetry. It preserves `complete_local`; tracker sync
  is optional and needs its own request. Queued Runs already publish through
  their supervisor; inspect their durable public inventory.
- **Selected Checkpoint on Hugging Face:** a separately requested model upload
  includes the Run archive, replay, and game collection steps below. Preserve
  its Run and Checkpoint identity and qualify reported results as training or
  playback.
- **Accepted policy Release:** use
  [$gradlab_publish-policy-release](../../gradlab_publish-policy-release/SKILL.md).
- **Promotion:** determine whether the requested Checkpoint has accepted
  goal-owned evidence and use the owning evaluation workflow. Publication
  cannot confer Promotion. If evaluation is requested, use `$gradlab_launch-experiment`.

A Training-Only or unevaluated Checkpoint remains eligible for Checkpoint
Publication, but cannot enter the accepted-release path. Report a missing
prerequisite or unsupported input rather than bypassing admission or inventing
evidence. Local files must first enter a supported public Run workflow or pass
one of the checkpoint imports below. The player publisher admits verified
catalog Checkpoints.

## Import a checkpoint from an interrupted local Run

Use the checkpoint ZIP's original relative path in a closed snapshot containing
`local-run.json`, the checkpoint and its sidecars, and `gradlab.sqlite`. Take
the SQLite snapshot with the backup API after verifying compute has stopped.
Keep the original `training-result.json` if present. If the launcher stopped
before the learner recorded its result, supply `--stop-evidence <file>` for a
periodic checkpoint. The operator's JSON records `document_type:
gradlab.operator-stop`, `format_version: 1`, `status: stopped`,
`compute_exited: true`, `observed_at`, `run_id`, `attempt_id`, and
`checkpoint_sha256`. Derive it from observed backend exit evidence.

```sh
gradlab import-interrupted-checkpoint <run-snapshot> --checkpoint <relative.zip> \
  --checkpoint-sha256 <expected-digest> --hub-export <verified-hub-bundle> \
  --destination <private-import-directory>
```

Verify the replay against the selected Checkpoint before import. Before
publishing the verified `export/` directory through an approved exact-bundle
transport, [archive the source Run](#archive-the-source-run).
Retain `import.json` and the original evidence privately. Import leaves the
source Run's state intact and creates no public Run or Acceptance receipt.

## Import a supervised distillation Checkpoint

Use `gradlab import-supervised-run <evidence-directory> --playback-export
<verified-hub-bundle> --destination <private-import-directory>
--checkpoint-sha256 <expected-digest>` for one successfully exited supervised
distillation with one unevaluated final Checkpoint. The evidence directory
contains the captured start, exit, selection, training configuration and recipe
JSON files and `runs/<run-id>/` with the learner result, final bundle and closed
SQLite journal. The import retains those bytes verbatim. It validates the
separate max-pooling playback correction and records its recipe digest and the
publishable bundle's file hashes in `import.json`.

Before publishing the verified `export/` directory through a reviewed
exact-bundle Hub transport, [archive the source Run](#archive-the-source-run).
Retain the import and original evidence privately. A supervised
checkpoint import does not enroll the source Run in the public Run catalog or
assert tracker delivery. Verify the replay and its checkpoint binding before
publication.

## Archive the source Run

1. Resolve the exact source Run and verify its closed checkpoint inventory.
   Wait for active Runs to finish. For imported Runs, use the verified closed
   source snapshot. Confirm that the archive includes the Checkpoint selected
   for publication by its original SHA-256.
2. Follow the [Run archive workflow](../../../../docs/agents/workflows.md#finished-run-archives).
   Preserve every original Checkpoint ZIP and its optimizer state, Run
   provenance, the retained journal, and the complete recoverable MLflow export
   when a source MLflow Run exists. Use the journal restore path only after
   verifying that the Run never had an MLflow record.
   Before building, [stage existing evaluation evidence](#evaluation-evidence)
   in the disposable archive copy. Never edit immutable source snapshots.
3. Use an approved private Hugging Face dataset repository and a transport
   approved for the full archive size. Follow the applicable outbound approval
   policy for the archive, including its private destination. Reuse an existing
   archive only when its pinned revision is reachable and its restore receipt
   covers the exact Run and complete inventory, including the selected
   Checkpoint and the available evaluation evidence. Record any legacy
   omissions and preserve pinned revisions. Otherwise upload the lossless `.tar.zst`, pin its Hub commit,
   download that revision, and verify a clean restore. Record the archive URL,
   revision, SHA-256, Checkpoint inventory, and restore receipt.
4. Require the verified archive before the first public model write. If the
   source inventory, tracking export, private upload, or restore is blocked,
   keep the publication pending and preserve the source copies. Any later R2
   cleanup requires its own authorization.

## Evaluation evidence

For each compatible scored cohort keep the original reports, ordered action
and reset seeds, delays, protocol, runtime and sampling settings, selection
or held-out purpose, and any existing recordings, input traces and receipts.
Review each file for private archive suitability. Keep secrets, ROMs and
unrelated files out. Use the matched panel helper from the repo root before
building, then compare its manifest and hashes after clean restore.

```sh
helper=.agents/skills/gradlab_discover-stories/scripts/evidence.py
.venv/bin/python "$helper" "$SNAPSHOT" --scores "$SCORES" --deck "$DECK" \
  --protocol "$PROTOCOL" --artifact "$REPLAY" --artifact "$TRACE"
.venv/bin/python "$helper" "$RESTORE/gradlab" --verify
```

Repeat or omit --artifact according to the actual inventory. Keep the
original association between file names, cases, checkpoints and hashes in
the protocol or accompanying receipts. Record missing items explicitly.
For other schemas retain native files and a SHA-256 inventory under a
separate private snapshot directory and verify the restored inventory.
A run without evaluations needs no fabricated panel or new evaluation.
Keep evaluation evidence out of the public bundle by default.

## Publish a model on Hugging Face

1. Resolve the exact Checkpoint, its immutable identity, and the public model
   repository in the approved owner namespace. Ask if the Checkpoint or
   repository is ambiguous. Complete the
   [Run archive procedure](#archive-the-source-run) before publishing. For
   visual or interactive environments, record a
   representative completed episode in Faithful Playback or reuse a verified
   recording of that Policy under the recorded execution rules. Render it as
   root `replay.mp4` and verify it decodes. Treat the episode as a preview.
2. Stage the complete public bundle. Prepare the Hugging Face representation
   with `python scripts/prepare_huggingface_checkpoint.py SOURCE OUTPUT` from
   the verified source bundle. This writes `recipe.yaml` and updates its
   binding in `model.json` while preserving the original Run recipe digest.
   Use the resulting directory for draft review and publication, and name
   `recipe.yaml` in the model card's file list. For a selected Checkpoint, use
   `gradlab play 'hf://<owner>/<model-repo>'` in the card's Quick start, with
   any required environment arguments. Use the exact destination and omit
   `@revision` so playback follows the current Hugging Face `main` branch.
   Reject a staged Quick start that uses a pinned revision or an R2 manifest.
   Keep the exact Run and Checkpoint identity and link the verified, pinned
   private Hub Run archive in Provenance. Use that archive for durable Run
   data links. Then record the exact destination, publishable
   filenames and hashes, evidence for the card's claims, and the collection
   addition where applicable. Use the owner's explicit publish request as
   authorization only when the applicable outbound policy permits it. If draft
   review is required or requested, show that exact bundle and await approval.
   Keep ROMs, credentials, and private supporting files out of the upload.
3. Before the first public write, verify the staged bytes and approved transport
   for the whole bundle and applicable collection step. Stop on missing inputs,
   transport gaps, or conflicting destination content. Create or use the exact
   model repository and protect the expected parent on commit. Reconcile an
   uncertain write against the published revision before retrying. Resume a
   collection addition after verifying an exact published bundle match. Never
   write to a legacy redirect target.
   For games, resolve the owner's canonical collection for the environment and
   add the model once. Reuse its verified ID even after an owner-approved rename.
   When creating a collection, default to `Policies - <canonical environment ID>`
   as the title and `Policies that play <canonical environment ID>.` as the
   description. Use owner-specified metadata when provided. Preserve existing
   entries and metadata during ordinary uploads.
4. Verify the published files against the staged hashes at the immutable
   revision and confirm the live card. For a selected Checkpoint, verify its
   Quick start uses the unpinned model ID and that GradLab resolves it
   anonymously to the published Checkpoint. Confirm the Video Preview and exact
   game collection membership where applicable. For a game, complete the
   [dashboard update](dashboard.md) for the verified revision. Return the immutable
   revision and public links.
