# Mario per-level training recipe qualification

The Mario catalog keeps one goal and one launchable `ppo_sil.yaml` per stage
from 1-1 through 8-4. Qualification is assessed independently for each stage.
Historical campaign recipes remain available in Git history.

- New Mario per-level training and evaluation configurations default to
  max-pooling the last two emulator frames in each action repeat. Resolved
  Checkpoints retain their recorded observation preprocessing.
- Every stage recipe inherits the Level1-1 pooled PPO+SIL preset. The goal
  supplies the stage start. Training samples uniformly over zero through 30 raw
  no-op frames and saves periodic checkpoints within a 33,554,432-transition
  budget. Training stops at the first rollout report where all 100 episodes in
  the target-origin window are clears. The preset preserves the former
  29,360,128-transition gate as a comment. Historical checkpoints retain their
  original recipes and evidence.
- A recipe qualifies only after fresh training reaches at least 80 genuine
  level clears in a full latest rolling window of 100 completed target-origin
  episodes from that level's canonical start. Historical checkpoints and results
  guide ordering but do not qualify the current recipe.
- Warm-up windows, archive or curriculum starts, imported replay successes,
  shaped returns and progress measures cannot satisfy this criterion. Actor-only
  SIL may reuse this learner's own episodes for learning; replay updates do not
  add completed episodes to the success window.
- Prefer a 100/100 window when the training trajectory supports further progress.
  An 80/100 checkpoint remains acceptable when progress stalls or the original
  bound is reached. Preserve metric observation and checkpoint steps separately.
- Record the window's episode and clear counts, cumulative episode count,
  qualifying training step, seed, initialization, recipe and resolved-config
  hashes, exact source/runtime and hash-verifiable checkpoint identity.
- Use the selected local GPU sequentially by default. An explicitly requested
  shared batch can train independent levels concurrently up to its slot limit.
  Each learner trains one target level. Refill released slots in batch order.
  Freeze finite transition, time and attempt bounds before admission.
  When a level exhausts those bounds, retain its best evidence and unresolved
  status and proceed to the next level; campaign completion requires every
  included level to qualify.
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
- Keep one canonical launchable recipe YAML per stage. Preserve used shared
  presets, resolved historical configurations, initialization assets,
  checkpoints, datasets and research evidence.

## Published checkpoint evaluation

Evaluate each current published Mario checkpoint at its supported canonical
stage starts. Run 310 episodes per stage using the same fixed reset-seed and
action-seed panel for all policies, with ten episodes at every initial delay
from zero through 30 raw emulator no-op frames. Preserve each checkpoint's
observation preprocessing and controller mapping. For a multi-stage policy,
run the panel separately at every supported stage.

Record successful clears, policy steps for every successful clear, and the
zero-no-op subset. State the evaluation protocol at the top of the dashboard.
Retain previous evaluation evidence with its original protocol. This public
comparison does not change the separate formal Acceptance contract.

## Final-stage goal

Level8-4 uses the same canonical-start training qualification criterion. A clear
requires the game-completion event at the final castle. The goal provides Down
for pipe entry. Select `sft-ppo-8-4-route-v1` as a reward override on the shared
recipe to reward ordered route milestones once per episode. The policy receives
pixels and qualification still requires the final game-completion event.

## Rolling metric interpretation

`train/success/min` is the minimum of the mature per-start success fractions.
For one configured canonical start, it is the fraction of clears among that
start's latest 100 genuine completed target-origin episodes. Its minimum is
across starts, not across the binary episode outcomes. Threshold `0.8` therefore
means at least 80/100; threshold `1.0` requires 100 consecutive clears. The
historical campaign recipes with the 80-clear fallback stop at `clear_100`, observe
`clear_80`, and permit a neutral
plateau stop only after reaching 80/100. The plateau requires 1,048,576
transitions without a 0.01 improvement in the best mature fraction. Checkpoint
thresholds retain 80/100, 90/100, 95/100 and 100/100 fallbacks within the declared
candidate budget. The separate 100/100 Acceptance rule remains unchanged.
