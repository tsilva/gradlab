import assert from "node:assert/strict";
import test from "node:test";

import {
  magnitudeShareLabel,
  rewardBreakdownPresentation,
  signedContributionLabel,
} from "../../src/gradlab/web_player/panels/reward-breakdown.js";

function snapshot({ scale = 1, clip = null, protocol = 8, status = "available" } = {}) {
  return {
    protocol,
    session: {
      reward_accounting: status === "available"
        ? {
          status,
          reason: null,
          reward_scale: scale,
          clip_bounds: clip,
        }
        : {
          status,
          reason: "recording does not contain raw reward",
          reward_scale: null,
          clip_bounds: null,
        },
    },
  };
}

function point({
  sequence = 1,
  step = sequence,
  raw,
  final,
  total = final,
  components = {},
  error = null,
} = {}) {
  return {
    sequence,
    episode: 1,
    step,
    reward_raw: raw,
    reward_shaped: final,
    reward_accounting_error: error,
    return: total,
    components,
  };
}

function rowById(presentation, id) {
  return presentation.rows.find((row) => row.id === id);
}

test("mixed bonuses, penalties, unattributed reward, and clipping reconcile exactly", () => {
  const history = [point({
    raw: 5,
    final: 1,
    components: {
      progress_reward: 6,
      death_penalty: -2,
    },
  })];
  const result = rewardBreakdownPresentation({
    snapshot: snapshot({ scale: 0.5, clip: [-1, 1] }),
    history,
    view: { selectedSequence: 1 },
    scope: "step",
  });

  assert.equal(result.status, "available");
  assert.equal(result.raw, 5);
  assert.equal(result.preclip, 2.5);
  assert.equal(result.final, 1);
  assert.equal(result.positive, 3.5);
  assert.equal(result.negative, -2.5);
  assert.equal(rowById(result, "progress_reward").impact, 3);
  assert.equal(rowById(result, "progress_reward").signedContribution, 300);
  assert.equal(rowById(result, "death_penalty").signedContribution, -100);
  assert.equal(rowById(result, "unattributed").impact, 0.5);
  assert.equal(rowById(result, "clip_adjustment").impact, -1.5);
  assert.equal(
    result.rows.reduce((sum, row) => sum + row.signedContribution, 0),
    100,
  );
  assert.equal(
    result.rows.reduce((sum, row) => sum + row.magnitudeShare, 0),
    100,
  );
});

test("negative final rewards retain negative signed contribution totals", () => {
  const history = [point({
    raw: -2,
    final: -2,
    components: { death_penalty: -3, progress_reward: 1 },
  })];
  const result = rewardBreakdownPresentation({
    snapshot: snapshot(),
    history,
    view: { selectedSequence: 1 },
  });

  assert.equal(result.status, "available");
  assert.equal(
    result.rows.reduce((sum, row) => sum + row.signedContribution, 0),
    -100,
  );
  assert.equal(rowById(result, "death_penalty").signedContribution, -150);
  assert.equal(rowById(result, "progress_reward").signedContribution, 50);
});

test("zero-net steps omit signed percentages but preserve gross activity", () => {
  const history = [point({
    raw: 0,
    final: 0,
    components: { progress_reward: 2, death_penalty: -2 },
  })];
  const result = rewardBreakdownPresentation({
    snapshot: snapshot(),
    history,
    view: { selectedSequence: 1 },
  });

  assert.equal(result.signedAvailable, false);
  assert.equal(rowById(result, "progress_reward").signedContribution, null);
  assert.equal(rowById(result, "progress_reward").magnitudeShare, 50);
  assert.equal(rowById(result, "death_penalty").magnitudeShare, 50);
  assert.equal(signedContributionLabel(null), "N/A");
  assert.equal(magnitudeShareLabel(null), "N/A");
});

test("reward scale accepts zero and rejects values above one", () => {
  const muted = rewardBreakdownPresentation({
    snapshot: snapshot({ scale: 0 }),
    history: [point({ raw: 4, final: 0, components: { progress_reward: 4 } })],
    view: { selectedSequence: 1 },
  });
  assert.equal(muted.status, "available");
  assert.equal(muted.preclip, 0);

  const invalid = rewardBreakdownPresentation({
    snapshot: snapshot({ scale: 2 }),
    history: [point({ raw: 1, final: 2 })],
    view: { selectedSequence: 1 },
  });
  assert.equal(invalid.status, "protocol-error");
  assert.match(invalid.message, /scale is invalid/);
});

test("episode activity sums absolute per-transition impacts through cancellation", () => {
  const history = [
    point({ sequence: 1, raw: 1, final: 1, total: 1, components: { progress_reward: 1 } }),
    point({ sequence: 2, raw: -1, final: -1, total: 0, components: { progress_reward: -1 } }),
  ];
  const result = rewardBreakdownPresentation({
    snapshot: snapshot(),
    history,
    view: { selectedSequence: 2 },
    scope: "episode",
  });

  assert.equal(result.status, "available");
  assert.equal(result.final, 0);
  assert.equal(result.positive, 1);
  assert.equal(result.negative, -1);
  assert.equal(rowById(result, "progress_reward").impact, 0);
  assert.equal(rowById(result, "progress_reward").magnitude, 2);
  assert.equal(rowById(result, "progress_reward").magnitudeShare, 100);
});

test("episode-to-cursor is the default reward breakdown scope", () => {
  const history = [
    point({ sequence: 1, raw: 1, final: 1, total: 1 }),
    point({ sequence: 2, raw: 2, final: 2, total: 3 }),
  ];
  const result = rewardBreakdownPresentation({
    snapshot: snapshot(),
    history,
    view: { selectedSequence: 2 },
  });

  assert.equal(result.scope, "episode");
  assert.equal(result.count, 2);
  assert.equal(result.final, 3);
});

test("episode clipping is accounted per transition rather than on the aggregate", () => {
  const history = [
    point({ sequence: 1, raw: 4, final: 1, total: 1 }),
    point({ sequence: 2, raw: -4, final: -1, total: 0 }),
  ];
  const result = rewardBreakdownPresentation({
    snapshot: snapshot({ scale: 0.5, clip: [-1, 1] }),
    history,
    view: { selectedSequence: 2 },
    scope: "episode",
  });

  assert.equal(result.status, "available");
  assert.equal(result.raw, 0);
  assert.equal(result.preclip, 0);
  assert.equal(result.final, 0);
  assert.equal(rowById(result, "clip_adjustment").impact, 0);
  assert.equal(rowById(result, "clip_adjustment").magnitude, 2);
});

test("episode accounting fails closed when bounded history has lost its beginning", () => {
  const history = [point({ sequence: 9, step: 4, raw: 1, final: 1, total: 4 })];
  const result = rewardBreakdownPresentation({
    snapshot: snapshot(),
    history,
    view: { selectedSequence: 9 },
    scope: "episode",
  });

  assert.equal(result.status, "partial-history");
  assert.match(result.message, /step 1/);
});

test("selected-step accounting remains available without complete episode history", () => {
  const history = [point({ sequence: 9, step: 4, raw: 1, final: 1, total: 4 })];
  const result = rewardBreakdownPresentation({
    snapshot: snapshot(),
    history,
    view: { selectedSequence: 9 },
    scope: "step",
  });

  assert.equal(result.status, "available");
  assert.equal(result.step, 4);
});

test("unavailable, old, missing, malformed, and inconsistent accounting stay distinct", () => {
  assert.equal(
    rewardBreakdownPresentation({ snapshot: snapshot({ status: "unavailable" }) }).status,
    "unavailable",
  );
  assert.equal(
    rewardBreakdownPresentation({ snapshot: snapshot({ protocol: 7 }) }).status,
    "protocol-error",
  );
  assert.equal(
    rewardBreakdownPresentation({ snapshot: snapshot(), history: [] }).status,
    "not-yet-observed",
  );
  const malformed = point({ raw: 1, final: 1, error: "raw_reward is malformed" });
  assert.equal(
    rewardBreakdownPresentation({
      snapshot: snapshot(),
      history: [malformed],
      view: { selectedSequence: 1 },
    }).status,
    "protocol-error",
  );
  const inconsistent = point({ raw: 2, final: 1 });
  assert.match(
    rewardBreakdownPresentation({
      snapshot: snapshot(),
      history: [inconsistent],
      view: { selectedSequence: 1 },
    }).message,
    /does not match/,
  );
});

test("episode shaped sum must match the authoritative selected return", () => {
  const history = [point({ raw: 1, final: 1, total: 2 })];
  const result = rewardBreakdownPresentation({
    snapshot: snapshot(),
    history,
    view: { selectedSequence: 1 },
    scope: "episode",
  });

  assert.equal(result.status, "protocol-error");
  assert.match(result.message, /authoritative episode return/);
});

test("recorded prefixes survive history eviction and preserve cancelling activity", () => {
  const selected = point({ sequence: 5000, raw: -6, final: -1, total: 0 });
  const source = snapshot({ scale: 0.5, clip: [-1, 1] });
  source.episode_rewards = {
    status: "available", episode: 1, step: 5000, sequence: 5000,
    raw: 0, preclip: 0, final: 0,
    entries: {
      native_reward: { raw: 0, impact: 0, magnitude: 6 },
      clip_adjustment: { raw: null, impact: 0, magnitude: 4 },
    },
  };
  const render = (history) => rewardBreakdownPresentation({ snapshot: source, history, view: { selectedSequence: 5000 } });
  const first = render([selected]);
  assert.equal(first.status, "available");
  assert.equal(first.count, 5000);
  assert.equal(first.final, 0);
  assert.equal(first.positive, 5);
  assert.equal(first.negative, -5);
  assert.equal(rowById(first, "native_reward").magnitudeShare, 60);
  assert.equal(rowById(first, "clip_adjustment").magnitudeShare, 40);
  assert.deepEqual(render([point({ sequence: 4999 }), selected, point({ sequence: 5001 })]), first);
  const step = rewardBreakdownPresentation({ snapshot: source, history: [selected], view: { selectedSequence: 5000 }, scope: "step" });
  assert.equal(step.final, -1);
  source.episode_rewards.sequence = 5001;
  assert.equal(render([selected]).status, "protocol-error");
});


test("tiny nonzero shares retain their sign and useful precision", () => {
  const timePenaltyPercent = 100 * (-.000488) / 3.367512;
  assert.equal(signedContributionLabel(timePenaltyPercent), "-0.0145%");
  assert.equal(magnitudeShareLabel(Math.abs(timePenaltyPercent)), "0.0145%");
  assert.equal(signedContributionLabel(.000001234), "+0.00000123%");
  assert.equal(signedContributionLabel(-1e-12), "-1e-12%");
  assert.equal(signedContributionLabel(0), "+0.0%");
  assert.equal(signedContributionLabel(-0), "+0.0%");
  assert.equal(signedContributionLabel(70.32), "+70.3%");
  assert.equal(magnitudeShareLabel(100), "100.0%");
  assert.equal(signedContributionLabel(NaN), "N/A");
});

test("native component label and description distinguish a zero weighted contribution", () => {
  const result = rewardBreakdownPresentation({snapshot: snapshot(),
    history: [point({raw: 2,final: 2,components: {native_reward: 0,progress_reward: 2}})],
    view: {selectedSequence: 1}});
  const native = rowById(result, "native_reward");
  assert.equal(native.label, "Native reward contribution");
  assert.match(native.description, /recipe's native-reward weight/);
  assert.equal(native.impact, 0);
});

test("late Stats uses an exact recorded reward when the live cursor omitted it", () => {
  const recorded = point({ sequence: 4, raw: 6, final: 6, components: { progress_reward: 6 } });
  const retained = { ...recorded, reward_raw: null, reward_shaped: null, components: {} };
  const render = (chartHistory) => rewardBreakdownPresentation({
    snapshot: snapshot(), scope: "step", history: [retained],
    view: { selectedSequence: 4, chartHistory },
  });
  assert.equal(render([recorded]).final, 6);
  assert.equal(render([{ ...recorded, sequence: 5 }]).status, "protocol-error");
  retained.reward_accounting_error = "Invalid reward";
  assert.match(render([recorded]).message, /Invalid reward/);
});
