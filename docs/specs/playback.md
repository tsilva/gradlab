# Playback

This specification applies to the public checkpoint browser and interactive web player.

## Stop-condition reference

![Reference design for expression-based Stop conditions in Playback settings](https://github.com/user-attachments/assets/ef32bfe2-1571-442d-8215-08ba8221c984)

The stop-condition editor belongs as the final section of the existing Playback settings modal, using one multiline expression field with contextual suggestions rather than a separate dialog or Run-until workflow.

## Discovery

- Game dashboards must offer **Play in GradLab** and **Copy command** for each published Checkpoint. Both paths must open that row's immutable model revision in the desktop Player, paused. The command must remain available when desktop links or clipboard access are unavailable.
- `gradlab play --latest` must open the highest-step published Checkpoint from the newest Run by creation time that has a published Checkpoint directly in the player, paused; skip Runs without published Checkpoints and report when none are available.
- Discovery must provide a searchable Environment → Research Goal → Goal Revision or Goal Variant → Run → public Checkpoint flow.
- Discovery must preserve browser history for each navigable screen; selecting a Run from a Goal Revision or Goal Variant must open its public Checkpoints directly without an intermediate Run-selection screen or route.
- Discovery must use a rebuildable precomputed catalog and must not perform synchronous storage scans.
- Discovery must show only available Acceptance evidence and must resolve CLI references progressively.
- Goal selection must distinguish the current Goal Revision, current Goal Variants, and historical Goal Revisions in plain language.
- Each Goal Variant entry must show its normalized scientific difference and Run count; show first-used and last-activity dates when it has Runs, or “No runs yet...” in their place when it has none.
- Run selection must distinguish checked-in recipes from launch-time overrides without requiring a new recipe.
- Playback must expose the resolved Research Goal and Run Configuration as YAML.
- Goal Variants and overridden Run Configurations must show their proven differences from their authoritative bases.
- A selected Run's Checkpoint list must show its authoritative current Run state and make unavailable state explicit.
- Revisiting any Discovery table must restore results cached within the current player session without a new table request; Refresh must request current results and update the cache when successful.

## Evidence and Inspection

- Default Playback must open only the player window, with the game on the left and Input above Action decision on the right. A visible Stats button must open a separate synchronized stats tab or focus that tab if it is already open, without requesting a popup window. In the desktop viewer, Stats opens or focuses a separate synchronized GradLab window; browser mode retains the existing tab behavior. The stats tab must provide a Player button with the same open-or-focus behavior for the player tab. The stats window shows Step reward and Reward table in its first row, Value estimate and Episode return in its second row, and Reward analysis beside PPO Inspector, with Events and Live signals below the inspector. Controls, Transition inspector, Attribution, and CNN feature explorer remain available to add manually but are hidden by default.

- Launching gradplay or loading a Policy must leave Playback and inference paused until the user presses Play in the player.
- In the desktop viewer, closing Stats must leave Player and Playback running. Closing Player must close Stats and terminate the desktop Playback application, including when Stats closes as a consequence; no desktop application process may remain after its windows close.
- Checkpoint lists must show the exact Goal Variant's Acceptance and ranking measures with applicable Training Success proxies.
- Training Success proxies must remain visibly distinct from authoritative checkpoint-evaluation evidence.
- Checkpoint tables must group Train and Eval measures under metric names without their redundant `train/` and `eval/` prefixes, identify each Checkpoint by step with a Final badge where applicable, show evaluation status, and leave unavailable evaluation values visibly empty.
- Checkpoint table Status must show evaluation execution state; completed Acceptance evaluations show Finished regardless of whether they satisfy Acceptance.
- Breakout checkpoint tables must pair Train and Eval measures by the same metric suffix and display brick progress in normalized units, including equivalent normalized views of historical raw-brick ranks.
- Interactive Playback must provide independently arranged and synchronized views of frames, Policy inputs and decisions, transition facts, and bounded histories.
- The PPO Inspector in Stats must compare the selected decision's pre-action critic prediction with its discounted return and explain raw generalized advantage estimation and the critic target. Distinguish provisional estimates and truncated returns from terminal outcomes. Its probability control must show the effect of PPO clipping and the single-sample loss calculation as a simulation, separate from recorded evidence and the original training update. Inspection must preserve playback and policy state.
- For four-frame Policy inputs, the Input panel must switch between a compact strip and an inline 2×2 grid ordered oldest to newest, synchronized with the selected step. In the default Player layout, expanding Input must move Action decision down while keeping it scrollable and preserving the game size and playback controls. The Player must remember the view across sessions when preference storage is available.
- Reward analysis must align a per-step net reward line and signed gain and penalty bars with independently scaled component tracks. The 41-step control must focus the shared chart range around the Playback cursor within episode bounds. Sampled views must be identified, and totals must use recorded evidence independent of chart sampling. Users must retain access to inactive sources and step or episode-to-cursor accounting.
- Selecting a step in the reward panel, Events panel, or playbar must move the shared Playback cursor and synchronize the frame and matching row highlights; Events must highlight only an event at the exact cursor step.
- The reference step for discounted reward inspection must remain separate from the Playback cursor and change only through an explicit user action, so users can scrub without changing the calculation reference. Its default must be the first decision at step one, with its immediate reward undiscounted. Reward panels must show the reference step and discount. Provider reward and its weighted native-reward contribution must have distinct labels, and tiny nonzero reward-component percentages must remain visibly nonzero.
- Users must be able to change the active Policy’s supported action-selection mode at any point, taking effect on the next Policy decision without resetting or otherwise altering the existing trajectory.
- History charts must show the full recorded episode by default. Dragging with the primary mouse button selects a shared step window across history panels; the playbar must show the selected window offsets, and users must be able to reset to the full episode. Seeking must preserve the selected chart window.
- Action frequencies must cover the selected episode from its first decision through the Playback cursor, exclude future decisions when scrubbing, and display their step range and sample counts.
- Inspection must not alter the active trajectory or Policy randomness.
- The Player must provide an explicit **Run to failure** control that pauses after life loss or an unsuccessful episode boundary, while respecting storage and execution limits.
- Where the provider supports deterministic live snapshots and the Policy's action-sampling state is restorable, a paused user can take control from a retained step before its episode boundary. The takeover must restore the post-action environment state and Policy input at that step, start a counterfactual timeline, and step once per game-key press. While a live branch is under human control, Play hands control back to the same Policy and runs from the live state without resetting the environment. Return to policy hands back control and stays paused.
- An edit must preserve every retained step through the selected state and replace the later steps only. While correcting under human control, the user must be able to scrub farther back, including to steps before the first edit, and apply a new action at the displayed state.
- The Player must expose a counterfactual reset with a seeded, uniformly sampled one to 30 raw no-op frames by default when the provider supports that setting. Users can choose a maximum or restore the recorded setting. Ordinary Playback keeps its resolved reset settings. Debug playback must identify reset overrides and human takeovers, and must remain separate from faithful publication evidence.
- Pause must stop both Playback and Policy inference. Play must advance recorded Playback from the selected cursor and resume unfinished Policy inference from the live head, even when the cursor is behind it; scrubbing while paused must not run either.
- Live Playback settings must expose one safely parsed stop-condition expression with context-aware autocomplete over event counters, episode counters, and numeric signals, supporting comparisons, `and`, `or`, and parentheses. Play must continue across episode boundaries until that expression matches; storage limits, execution errors, configured episode limits, and human-control safety must still stop execution. Pause must suspend Playback and Policy inference without clearing the active stop-condition counters.
- The stop-condition editor must syntax-highlight supported expression tokens and make parse failures local: underline the authoritative error range and outline the expression field in red. Its autocomplete must escape the settings modal's scrolling container and selecting or scrolling suggestions must not dismiss Playback settings.
- Recorded episodes must remain seekable from their first captured step as they grow, with bounded memory, synchronized recorded frames and diagnostics, and step navigation through the playbar. Reaching the episode storage limit must pause Playback and preserve captured steps until the user replaces the episode.
- Full episode recording must be off by default and start only when the user chooses Record; ordinary Playback must retain a smaller temporary step store for seeking and inspection.
- Leaving Player through Back or closing its window must remove that session's temporary step store, recording, and prepared downloads from disk.
- Trajectory archives may contain exact Checkpoints as opaque, hash-verified attachments. Imported Playback must never load or execute them.
- Playback must expose only actor, critic, action-value, program, attribution, and calibration diagnostics that apply to the selected Policy and recorded contract.
- Unsupported, missing, and scientifically incomparable diagnostics must remain visibly distinct without fabricated values.
- Live-Policy attribution must be disabled by default and must be switchable from the web player without restarting or changing the shared trajectory.
- Value calibration may compare predicted values with realized returns only when environment, reward, discount, action-selection, and episode-boundary rules match.

## Chart History

- History charts must match the active Playback Session, episode, and selected range. Changing any of these must immediately replace obsolete plots with loading; refreshing the same selection must retain valid data without a refresh-status indicator.
- Episode replacement must reset the chart window to the full episode. Seeking and chart navigation must preserve the independent reward reference and must not advance Playback or Policy inference.
- Closing or hiding Stats must not discard the episode facts needed by its scalar diagnostics. Opening Stats later, including after episode completion, must reconstruct applicable metrics from recorded history without advancing Playback or Policy inference.
- Recorded history must preserve its annotations and sampling. Eligible live points may extend only its tail, without duplicates or backfilling sampled gaps; the inspection cursor must limit only the live tail.
- Transient chart failures must retry three times after delays of 1, 2, and 4 seconds, including while paused. An unusable revision must receive one full-history recovery attempt without its unusable base; reconstruction failures must not create an unbounded loop.
- Exhausted recovery and permanent failures must leave a persistent error and Retry action inside affected panels, without repeated toasts. Live updates must not restart exhausted recovery; explicit Retry, a changed selection, or returning chart visibility may start a fresh attempt.
- Affected panels in one window must share data and recovery state. Retry in one panel must update every affected panel without duplicate requests.
- Hiding, disabling, or suspending the last eligible chart panel must cancel requests and timers; restoring demand must refresh automatically while paused. Cancelled, replaced, or disposed work must not publish obsolete data or errors or interfere with current work.
- Windows must share the selected zoom range with session and episode isolation while independently managing chart requests and retaining only their current selection's cached history.
