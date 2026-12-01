export function workspaceIsEditable(preset) {
  return preset === "all";
}

export function playbackSourceTitle(route = {}) {
  const rawEnvironment = String(route.environment_id || "Environment").trim();
  const environment = rawEnvironment
    .replace(/-v\d+$/i, "")
    .replace(/-(nes|snes|genesis|atari\d*)$/i, "")
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replaceAll("-", " ")
    .replace(/^Vizdoom\b/i, "ViZDoom");
  const checkpoint = String(route.checkpoint_id || "").trim();
  const match = checkpoint.match(/^checkpoint-(\d+)-/);
  if (!match) return environment;
  return `${environment} · ${Number(match[1]).toLocaleString()} steps`;
}

export function timelineProgress(index, count) {
  const retainedCount = Math.max(0, Number(count) || 0);
  if (retainedCount === 0) return 0;
  if (retainedCount === 1) return 100;
  const selectedIndex = Math.min(
    retainedCount - 1,
    Math.max(0, Number(index) || 0),
  );
  return (selectedIndex / (retainedCount - 1)) * 100;
}

export function selectedHumanEdit({ liveSnapshot, snapshot, seekingStep }) {
  if (seekingStep != null || liveSnapshot?.driver !== "human") return null;
  const debug = liveSnapshot.session?.debug;
  const step = snapshot?.transition?.step ?? snapshot?.session?.step;
  const head = liveSnapshot.transition?.step ?? liveSnapshot.session?.step;
  return debug?.rewind_available && Number.isInteger(step)
    && step < head && step >= debug.first_step && step <= debug.last_step ? step : null;
}

export function statusMessageShouldToast({ status_message: statusMessage = "", session = {} } = {}) {
  const message = String(statusMessage || "").trim();
  if (!message) return false;
  if (/^playing next episode$/i.test(message)) return false;
  if (!session.awaiting_next_episode) return true;
  return /error|expired|unsupported|no configured|stop condition matched|^failure reached|^episode cleared$/i.test(message);
}

export function transportPresentation({
  running = false,
  hasControl = false,
  canReplay = false,
  replaying = false,
  independentInference = false,
  session = {},
  recording = false,
  resumePolicy = false,
} = {}) {
  if (running) {
    return {
      action: "pause",
      label: replaying && !independentInference ? "Pause replay" : "Pause",
      icon: "player-pause",
      disabled: !hasControl,
      reason: !hasControl ? "Another window has control"
        : independentInference ? "Pause playback and policy inference"
          : "Pause after the current transition",
    };
  }
  if (canReplay && !resumePolicy) {
    return {
      action: "replay",
      label: "Replay",
      icon: "player-play",
      disabled: !hasControl,
      reason: hasControl ? "Replay from the selected step" : "Another window has control",
    };
  }
  const conditionValid = session.stop_condition?.valid !== false;
  const limitReached = session.awaiting_next_episode && !session.can_start_next_episode;
  const branchEnded = resumePolicy && session.awaiting_next_episode;
  const disabled = !hasControl || !conditionValid || limitReached || recording || branchEnded;
  return {
    action: "play",
    label: "Play",
    icon: "player-play",
    disabled,
    reason: !hasControl ? "Another window has control"
      : !conditionValid ? "Fix the stop condition before playing"
        : branchEnded ? "The episode ended. Rewind or reset to resume the policy."
          : limitReached ? "The configured episode limit has been reached"
            : recording ? "The recorded episode is complete"
              : resumePolicy ? "Resume the policy from the live game state"
                : session.awaiting_next_episode ? "Start the next episode"
                  : "Play the current episode",
  };
}
