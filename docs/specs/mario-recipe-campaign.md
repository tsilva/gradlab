# Mario per-level training recipe qualification

This campaign qualifies current launchable recipes independently for ordinary
Super Mario Bros. Levels 1-1 through 8-3. The active Mario catalog keeps one
goal and one current launchable recipe per ordinary level. Historical campaign,
mixed-level, and end-to-end recipes remain available in Git history.

- New Mario per-level training and evaluation configurations default to
  max-pooling the last two emulator frames in each action repeat. Resolved
  Checkpoints retain their recorded observation preprocessing.
- Levels 1-1, 1-2, 1-3, 1-4, and 2-1 share one fresh pooled PPO+SIL preset.
  Their goals select the stage start. Training samples uniformly over zero
  through 30 raw no-op frames, and the 100/100 early-stop rule opens at
  29,360,128 transitions. The separate checkpoint-selection panel uses ten
  episodes per delay and reports the zero-no-op subset. Historical campaign
  checkpoints retain their original recipes and evidence.
- A recipe qualifies only after fresh training reaches at least 80 genuine
  level clears in a full latest rolling window of 100 completed target-origin
  episodes from that level's canonical start. Historical checkpoints and results
  guide ordering but do not qualify the current recipe.
- Warm-up windows, archive or curriculum starts, imported replay successes,
  shaped returns and progress measures cannot satisfy this criterion. Actor-only
  SIL may reuse this learner's own episodes for learning; replay updates do not
  add completed episodes to the success window.
- Prefer a 100/100 window when the training trajectory supports further progress.
  Preserve qualifying checkpoints from 80/100 onward so continued learning cannot
  lose the fallback. Continue within the existing finite bounds while the best
  mature window improves; stop at 100/100 or a declared plateau after qualification.
  An 80/100 checkpoint remains acceptable when stuck or when the original bound
  is reached. Preserve metric observation and checkpoint steps separately.
- Record the window's episode and clear counts, cumulative episode count,
  qualifying training step, seed, initialization, recipe and resolved-config
  hashes, exact source/runtime and hash-verifiable checkpoint identity.
- Use the selected local GPU sequentially, one learner and one target level at
  a time. Freeze finite transition, time and attempt bounds before admission.
  When a level exhausts those bounds, retain its best evidence and unresolved
  status and proceed to the next level; campaign completion requires every
  included level to qualify.
- PPO is the baseline. Existing actor-only SIL evidence may guide fresh
  attempts on levels where PPO has struggled; prior Level1-3 success does not
  establish that SIL transfers to another level.
- Log every admitted Run online to MLflow and preserve checkpoints and receipts
  in the configured Cloudflare R2 stores through approved access routes. Require
  exact-source execution and verified CUDA use and resource release. Missing
  prerequisites block admission; they do not authorize credential bypasses or
  alternative paid compute.
- Disable automatic and post-training checkpoint evaluation for campaign Runs.
  This online training criterion is separate from frozen-checkpoint evaluation,
  across-seed reliability, formal Acceptance, Promotion and Release. Preserve
  those contracts for later explicitly requested work. Do not publish to
  Hugging Face or YouTube as part of this campaign.
- After selecting a published campaign checkpoint, keep one canonical working
  launchable recipe YAML for that stage. Remove unused launchable recipes after
  repairing references and verifying the retained recipe loads. The retained
  World 4-4 checkpoint gives that unresolved stage a launchable starting point.
  Preserve used shared presets, resolved historical configurations,
  initialization assets, checkpoints, datasets and research evidence.

## Final-stage experiment

Level8-4 uses the same canonical-start training qualification criterion. A clear
requires the game-completion event at the final castle. It has two fresh recipes
with Down available for entering pipes and the same completion reward. Run PPO
first and use PPO with actor-only SIL if the baseline ends without qualifying.
Follow-up recipes may reward ordered route milestones once per episode using
provider signals. Use those signals only for rewards. The policy still receives
pixels, and qualification still requires the final game-completion event.
Select `sft-ppo-8-4-route-v1` as a reward override on the PPO+SIL recipe to
use the 8-4 route milestones. Both baseline recipes keep `sft-ppo-v1`.

## Rolling metric interpretation

`train/success/min` is the minimum of the mature per-start success fractions.
For one configured canonical start, it is the fraction of clears among that
start's latest 100 genuine completed target-origin episodes. Its minimum is
across starts, not across the binary episode outcomes. Threshold `0.8` therefore
means at least 80/100; threshold `1.0` requires 100 consecutive clears. The
campaign recipes with the 80-clear fallback stop at `clear_100`, observe
`clear_80`, and permit a neutral
plateau stop only after reaching 80/100. The plateau requires 1,048,576
transitions without a 0.01 improvement in the best mature fraction. Checkpoint
thresholds retain 80/100, 90/100, 95/100 and 100/100 fallbacks within the declared
candidate budget. The separate 100/100 Acceptance rule remains unchanged.
