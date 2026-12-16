import { discreteActionLabels, formatActionValue } from "./action-contract.js";

const finite = Number.isFinite;
const clamp = (x, min, max) => Math.max(min, Math.min(max, x));

export function number(x, signed = false) {
  if (!finite(x)) return "Unavailable";
  const size = Math.abs(x);
  const magnitude = size > 0 && (size < 0.001 || size >= 1e7)
    ? size.toExponential(2)
    : String(Number(size.toFixed(3)));
  return (x < 0 ? "−" : signed && x > 0 ? "+" : "") + magnitude;
}

export function percent(p) {
  if (Math.abs(1 - p) < Number.EPSILON) return "100%";
  if (p > 0.99999 && p < 1) return ">99.999%";
  return number(100 * p) + "%";
}

// Both comparisons use a common zero, even when the return is negative.
export function compareValues(predicted, actual) {
  const low = Math.min(0, predicted, actual);
  const span = Math.max(0, predicted, actual) - low || 1;
  return [predicted, actual].map(value => ({
    value,
    left: 100 * (Math.min(0, value) - low) / span,
    width: 100 * Math.abs(value) / span,
  }));
}

export function ppoDecision(snapshot) {
  const t = snapshot?.transition;
  if (!t) return { message: "Play to inspect a policy decision." };
  const p = snapshot.ppo;
  if (!p || p.step !== t.step) {
    return { message: snapshot.trajectory?.imported
      ? "PPO diagnostics are unavailable for imported recordings."
      : "Requires a live PPO checkpoint with recorded diagnostics." };
  }
  if (p.reason) return { message: (p.status === "incomparable" ? "Incomparable · " : "Unavailable · ") + p.reason };
  const d = t.decision;
  if (t.action_source !== "policy" || d?.sampled !== true) {
    return { message: "Requires a sampled policy decision." };
  }
  const value = d.value, reward = t.reward?.shaped;
  if (![value, reward].every(finite)) return { message: "Missing critic prediction or reward." };
  const action = Array.isArray(d.probabilities) && Number.isInteger(d.selected_action)
    ? discreteActionLabels(snapshot, d.probabilities.length)[d.selected_action]
    : null;
  const label = action || formatActionValue(d.raw_action, snapshot);
  const common = { step: t.step, value, reward, action: label, probability: d.selected_probability };
  if (p.status === "pending") return { ...common, pending: true };
  if (!["terminal", "estimated", "truncated"].includes(p.status) ||
      ![p.return_to_go, p.next_value, p.next_advantage, p.next_return,
        p.advantage, p.gamma, p.gae_lambda].every(finite)) {
    return { message: "Incomplete PPO diagnostics for this decision." };
  }
  return {
    ...common, ...p,
    bars: compareValues(value, p.return_to_go),
    gap: p.return_to_go - value,
    delta: reward + p.gamma * p.next_value - value,
    target: value + p.advantage,
    returnLabel: p.status === "estimated" ? "Estimated return"
      : p.status === "truncated" ? "Bootstrapped return" : "Actual return",
  };
}

// A single sample of the surrogate before minibatch normalization. Moving
// probability inside [0, 1] must remain possible outside the clip interval.
export function simulation(old, epsilon, advantage, trialRatio = 1) {
  if (![old, epsilon, advantage, trialRatio].every(finite) ||
      old <= 0 || old > 1 || epsilon <= 0) return null;
  const max = Math.min(1 / old, 1 + Math.max(0.5, 2 * epsilon));
  const ratio = clamp(trialRatio, 0, max);
  const clipped = clamp(ratio, 1 - epsilon, 1 + epsilon);
  const raw = ratio * advantage, limited = clipped * advantage;
  const objective = Math.min(raw, limited);
  const lower = Math.max(0, 1 - epsilon), upper = Math.min(max, 1 + epsilon);
  const plateau = advantage > 0 ? ratio >= 1 + epsilon : advantage < 0 && ratio <= 1 - epsilon;
  return {
    ratio, max, probability: Math.min(1, old * ratio), clipped, raw, limited,
    lower, upper, objective, loss: -objective, plateau,
    effect: advantage === 0 ? "No policy signal"
      : plateau ? (advantage > 0 ? "No extra gain from increasing" : "No extra gain from decreasing")
      : advantage > 0 ? (ratio === max && max === 1 / old ? "At maximum probability" : "Higher probability helps")
      : "Lower probability helps",
  };
}
