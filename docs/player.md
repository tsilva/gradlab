# GradLab Player

Open a locally trained policy by recipe or start the Player without a selection
to browse available checkpoints:

```bash
gradlab play --recipe gradlab__bandit/ppo
gradlab play
```

`gradlab play --latest` selects the highest-step published checkpoint from the
newest run with a published checkpoint. It opens paused. Select **Play** to start
inference.

## Open a checkpoint from a dashboard

On macOS or Linux, register a persistent GradLab installation once for your
user account. Linux requires `xdg-utils` and a desktop session.

```bash
gradlab play --register-links
```

Choose **Play in GradLab** beside a published checkpoint and allow the browser
to open GradLab. The Player loads the exact Hugging Face commit shown on that
row and starts paused. Usual game prerequisites still apply, including a
[local ROM for NES games](../experiments/README.md).

**Copy command** works independently of registration. Paste the command into
a terminal with GradLab installed. If the browser blocks clipboard access,
the dashboard selects the command for you to copy manually.

The launcher uses the Python environment that registered it. Repeat registration
after moving or replacing that environment. No background service is needed.
Only open links from publishers you trust. Any website can offer a
`gradlab://play/<owner>/<model>/<commit>` link. The handler accepts only
a repository and a full commit ID and uses the normal Player bundle checks.

## Desktop and browser

The player serves compiled assets and prints its loopback URL. The installed
package needs no Node.js or frontend build. On Linux, install GTK 3 and WebKitGTK
4.1 for the desktop viewer. Pass `--no-open` to skip the desktop runtime download
and open the printed URL yourself.

The desktop viewer caches its pinned, checksum-verified Neutralinojs runtime in
`~/.cache/gradlab/neutralino` or under `$XDG_CACHE_HOME`. Player and Stats use
separate window and app identities. **Stats** opens or focuses the synchronized
companion window. Closing the last viewer stops the session. Press Ctrl+C in the
terminal to stop the server and close its viewer windows.

## Inspect or save an episode

For a four-frame policy input, select **Expand frame stack** in the **Input**
header to switch from the strip to a 2×2 grid beside the game. Read left to
right, top to bottom, from **t−3** to **t**. The highlighted **t** is the newest
frame the policy saw before the selected action. The game shows the result of
that action. Play or scrub to update both views together.

**Action decision** moves down and stays scrollable. Select **Collapse frame
stack** to restore the strip. The Player remembers this choice across launches
in the same browser profile when cookies are enabled.

### Inspect a PPO decision

Open a PPO checkpoint in stochastic mode. Choose **Run to failure** to pause
at a life loss or episode boundary, then scrub back to a jump. Open **Stats** to find
**PPO Inspector** beside **Reward analysis**. Use **Panels** to add
it to a customized layout. You can scroll or resize the panel.

Compare **Critic prediction** with **Actual return** from the selected step
onward. A positive immediate reward can still lead to a negative advantage
when the future turns out worse than expected. Select **Show calculation** to
trace the one-step error, generalized advantage estimate (GAE), critic target
and losses. See [the calculation conventions](../METRICS.md#ppo-inspector-in-playback).

For an unfinished episode, pause and select an earlier step. The estimate
uses the latest pre-action value as a provisional endpoint. At the live
cursor there is no later prediction yet. A truncated episode needs a
recorded bootstrap. Human edits, incompatible action selection and missing
data can make comparisons unavailable. Imported recordings do not carry the
live inspector.

For a categorical decision, drag **Simulated probability** past the purple
clip band. With positive raw advantage, raising the probability past the
upper limit stops improving this sample's objective. With negative advantage,
try lowering it past the lower limit. **Reset** restores the original
probability. The slider changes only the calculation displayed in the panel.

### Inspect rewards

Reward panels show the return reference step and discount. The initial reference
is step one. Choose **Set return reference to cursor** to move it and keep that
reference while scrubbing. **Provider reward** is the environment output.
**Native reward contribution** is the weighted task component.

In **Stats → Reward analysis**, the purple line shows net reward per step.
The bars above and below zero show gains and penalties. Each source has its
own scale so small time penalties stay visible alongside larger rewards.
Hover to inspect a sample, click to seek, or use the slider to select an exact
step. **41 steps** centers the shared chart window on the cursor where possible.
Drag across the tracks to zoom to a custom range. Choose **Full episode** to
reset. Long overviews marked **Sampled** show selected steps. The episode
total comes from the recording, independent of the visible window.

Expand the inactive sources to check which factors are off. **Accounting
details** shows raw values, scaled impacts, clipping and contribution shares
for the selected step or the episode through the cursor.

Use **Record** and **Download episode** to save a self-contained trajectory.
Use **Import episode** or `gradlab play --recording episode.trj` to inspect its
frames and policy inputs without running the environment. See the
[trajectory guide](player-trajectories.md) for controls, limits, and file format.

## Debug a failed episode

1. For a varied start, open **Playback settings** and choose **Reset with
   no-ops**. The default maximum is 30. The episode seed picks a uniform count
   from 1 to the maximum, in raw game frames before the first Policy decision.
   Set the maximum to 0 for no wait, or choose **Restore recorded reset** to restore
   the Checkpoint's reset settings.
2. Choose **Run to failure** (double chevron with an exclamation mark beside
   Play). Playback pauses at a lost life, a failed episode,
   or a clear.
3. Scrub to a step before the mistake and choose **Take control here** (gamepad). The
   Player keeps the timeline through that frame and replaces what follows. A
   step shows the state after its action, so choose step 49 to replace the
   action at step 50. To keep the original future, record and download it first.
4. While paused, tap an arrow to move for one decision, **X** to jump, or
   **Z** to run. Press **.** to step once with the inputs you are holding.
   The Action decision panel shows **Human input** for each manual step,
   including when you revisit it later. Choose **Play** to hand control back
   to the policy and run it from the current live state. **Return to policy**
   (brain icon) hands back control and stays paused.
5. While correcting the game, scrub back as often as you like. Click the game
   and tap a key to replace the next action at the displayed step, or choose
   **Take control here** to restore that step before entering an action.

The Player labels these runs **Counterfactual**. Takeover is available for
compatible live environments with deterministic snapshots and supported CPU
policies. Imported trajectories support frame inspection.

For frontend changes, see [source development](development.md#player-development).
