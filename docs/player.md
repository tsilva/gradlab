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

Reward panels show the return reference step and discount. The initial reference
is step one. Choose **Set return reference to cursor** to move it and keep that
reference while scrubbing. **Provider reward** is the environment output.
**Native reward contribution** is the weighted task component.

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
2. Choose **Run to failure**. Playback pauses at a lost life, a failed episode,
   or a clear.
3. Scrub to a step before the mistake and choose **Take control here**. The
   Player keeps the timeline through that frame and replaces what follows. A
   step shows the state after its action, so choose step 49 to replace the
   action at step 50. To keep the original future, record and download it first.
4. While paused, tap an arrow to move for one decision, **X** to jump, or
   **Z** to run. Press **.** to step once with the inputs you are holding.
   Choose **Play** to hand control back to the policy and run it from the
   current live state. **Return to policy** hands back control and stays paused.
5. While correcting the game, scrub back as often as you like. Click the game
   and tap a key to replace the next action at the displayed step, or choose
   **Take control here** to restore that step before entering an action.

The Player labels these runs **Counterfactual**. Takeover is available for
compatible live environments with deterministic snapshots and supported CPU
policies. Imported trajectories support frame inspection.

For frontend changes, see [source development](development.md#player-development).
