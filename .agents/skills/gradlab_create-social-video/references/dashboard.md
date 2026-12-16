# Dashboard to private draft

## Fresh footage by default

A dashboard URL and level are sufficient. Keep the edit private under a new Git-ignored `.internal/evidence/social-video` directory. Set `EDIT` to its absolute path. Start with [the pinned HF read procedure](../../../../docs/agents/workflows.md#private-hugging-face-downloads). Run the [story helper](../../gradlab_discover-stories/SKILL.md) with `--pin-only` into `$EDIT/pin.json`, then retrieve the linked archive into fresh staging and save the download receipt. Use only this run's HF evidence. Local code, the verified user-provided ROM, matching installed runtimes and narration tools are playback dependencies. Do not fetch a ROM, use prior edits or download the dashboard MP4 by default.

Match the download receipt’s repository, revision and file to the exact archive link, including for shared Mario datasets. Verify the archive SHA-256 against the receipt and use `gradlab.run_archive.unpack_archive(archive_path, new_directory)` with pathlib Paths. Check the returned manifest's run_id against the pin and preserve the manifest. Set `ROOT` to the extracted gradlab directory. Inspect the checkpoint inventory, training history and saved results. If the original deck and reports exist, use discovery with `--root "$EDIT" --snapshot "$ROOT"` for historical leads. If absent, continue directly to fresh capture. For a model-only source with no archive link, use the verified pinned bundle directory containing model.zip, model.json and recipe.yaml. Never bypass an access or integrity failure.

## Run one or several checkpoints

For supported stochastic Mario PPO checkpoints, set `EMU` to the matching installed wheel directory determined by model.json provenance.training_metadata.versions.supermariobrosnes_turbo. An existing uv archive cache entry containing the matching dist-info and native module works. Keep project dependencies unchanged. Run from the repository root.

```sh
PYTHONPATH="$EMU:$PWD/src" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python .agents/skills/gradlab_create-social-video/scripts/capture.py \
  "$EDIT/pin.json" "$ROOT" "$EDIT/shoot"
```

By default the helper tries the earliest, middle and published weights up to the pinned step, deduplicating steps. Pass `--steps STEP [STEP ...]` for specific checkpoints in ascending order, including a single policy. Use compatible bundles only. Preserve the recorded playback environment, action semantics and stochastic policy. Each batch runs 31 fresh starts per checkpoint, with matching seeds, lanes and actual delays. The default stops after finding two distinct misses and a clear or six batches. The same seeds permit repeatable QA. Use `--seed` to vary the takes. Do not change the game or force actions to manufacture failures.

Only use a completed shoot with capture.json. It records every candidate, hashes and outcomes. Chosen episodes are played again with identical starts, actions and results checked across the batch. Each source supplies a video, reset and submitted input CSV, and event data (event zero maps to source frame one). Check native frames and events to choose actual visible misses and a contrasting clear. Favor matched starts and different attempts, avoid counting rewinds as new failures. If no suitable contrast exists, choose another supported angle and disclose the gap. If capture is blocked, report the exact missing prerequisite rather than using an old movie.

## Edit and verify

Put the [plan](edit-plan.md) inside the shoot directory using the selected entries from capture.json sources verbatim. Omit report for fresh footage. Never invent evaluation reports. Use the SMB NES v2 renderer with `"continuousPlayfield": true` and the live controller throughout. Give each miss enough lead-in and hold the consequence long enough to read. Let the viewer see what changes in the winning attempt. Present these as new playbacks, never as the original scored cases. Attribute historical counts to their original panel separately. Do not estimate reliability from selected clips.

Use [Michael](narration.md), check the encoded output and compare the entire frame-map.csv with the corresponding source trace rows including repeats and rewinds. Run `.venv/bin/python .agents/skills/gradlab_create-social-video/scripts/verify_controls.py "$DRAFT" "$EDIT/shoot/capture.json"` on the completed draft. It checks all four button indicators in every decoded frame against the submitted inputs. Retain the pin, receipts, capture.json, event files, selected media and traces, plan, captions and video. Record a private story.json next to the finished MP4 with a stable story ID, hook, run, attempt, level, shown steps and digests, capture digest and output digest. Keep fresh history separate from saved-panel history. Release temporary archive staging and extracted weights after verification. Return the playable MP4 inline.

## Explicit historical reconstruction only

For the historical pooled Mario PPO selection study only, use the following adapter from the repo root. It expects seven actions, four-frame skip, stochastic sampling, maximum pooling, 31 ordered delays from 0 to 30, the original emulator 0.7.4 and a local ROM matching the recipe. Check the original protocol first. Use an existing verified matching runtime (e.g. the installed wheel directory containing env_supermariobrosnes_turbo_emu-0.7.4.dist-info in the local uv archive cache, set as EMU). Do not change project dependencies. Use the exact action_seed and delay from the chosen example and the listed steps, not the training seed. The two steps can be replaced with any verified shot list for this case.

```sh
PYTHONPATH="$EMU:$PWD/src" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python .agents/skills/gradlab_create-social-video/scripts/reconstruct.py \
  "$EDIT/stories.json" "$EDIT/replays" --action-seed "$SEED" --delay "$DELAY" --steps "$EARLY" "$LATE"
```

The helper checks actual weights, seeds, reset delays and every outcome in the original batch. It reproduces the CUDA sampling sequence with Philox on CPU, records each submitted action with its resulting frame and saves a per-step MP4, CSV, events and JSON receipt. Use only a successful run with all receipts and 31 matched outcomes per step. Inspect the event positions and frames before picking cuts. Seeded reconstructions can differ from original pixels or actions even if outcomes agree. Label them as reconstructed in provenance. Stop on mismatch. Use each receipt in the [edit plan](edit-plan.md) with relative video and trace paths. Keep clips in temporal order within a shot unless a rewind or freeze is intentional. Make the decisive moment legible at phone size.

For a saved-panel edit with an archived discovery report, run `.venv/bin/python .agents/skills/gradlab_discover-stories/scripts/remember.py "$DRAFT" "$STORY_ID"` after QA. Skip for previews and fresh captures.
