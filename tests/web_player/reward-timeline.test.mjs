import assert from "node:assert/strict";
import test from "node:test";

import { rewardHint, rewardNumber, rewardOutcome, rewardPlot, rewardWindow } from "../../frontend/reward-timeline.js";
import { rewardTimeline } from "../../src/gradlab/web_player/panels/reward-breakdown.js";
import { usesChartHistory } from "../../src/gradlab/web_player/panels/chart-status.js";
import { telemetryPanelProcessing } from "../../src/gradlab/web_player/panels/catalog.js";

const contract = {
  reward_scale: 1, clip_bounds: null,
  mario: { native_reward: false, score_reward: false, progress_reward: 1,
    time_penalty: 0.001, death_penalty: 25, completion_reward: 0 },
};
function sample(step, progress, death = 0) {
  const net = progress - 0.001 + death;
  return { step, reward_raw: Math.fround(net), reward_shaped: Math.fround(net),
    components: { progress_reward: progress, time_penalty: Math.fround(-0.001),
      death_penalty: death, native_reward: 0, score_reward: 0, completion_reward: 0 } };
}

test("SMB keeps a configured death track, separates inactive sources and ignores float32 noise", () => {
  const timeline = rewardTimeline([sample(1, 0), sample(2, 6)], contract);
  assert.deepEqual(timeline.lanes.map(lane => lane.id), ["net", "progress_reward", "time_penalty", "death_penalty"]);
  assert.deepEqual(timeline.inactive.map(lane => lane.id), ["native_reward", "score_reward", "completion_reward"]);
  assert.deepEqual(timeline.lanes.map(rewardHint), ["Per step", "+1 per new pixel", "Every step", "−25 per life lost"]);
  assert.equal(rewardNumber(timeline.samples[1].values.net), "+5.999");
  assert.equal(rewardNumber(timeline.samples[1].cost), "−0.001");
  const plot = rewardPlot(timeline, 410);
  assert.deepEqual(plot.lanes[3].ticks, [0, -25]);
  assert.ok(plot.lanes[2].y(-0.001) > plot.lanes[2].y(0));
  assert.equal(plot.sampled, false);
});

test("signed bars reconcile transformed impacts, residuals and clipping at every sample", () => {
  const timeline = rewardTimeline([{
    step: 7, reward_raw: 5, reward_shaped: 1, components: { progress_reward: 6, death_penalty: -2 },
  }], { reward_scale: 0.5, clip_bounds: [-1, 1] });
  const { values, gain, cost } = timeline.samples[0];
  assert.deepEqual(values, { net: 1, progress_reward: 3, death_penalty: -1, unattributed: 0.5, clip_adjustment: -1.5 });
  assert.equal(gain + cost, values.net);
  assert.equal(gain, 3.5);
  assert.equal(rewardPlot(timeline, 300).x(7), 150);
  assert.match(rewardTimeline([{...sample(3, 5), reward_shaped: 123}], contract).error, /Step 3/);
});

test("overview preserves actual step positions and uses complete evidence for outcome", () => {
  const timeline = rewardTimeline([sample(1, 5), sample(9, 0), sample(41, 0, -25)], contract);
  const plot = rewardPlot(timeline, 410);
  assert.equal(plot.x(9), 85);
  assert.equal(plot.sampled, true);
  assert.equal(plot.lanes[3].empty, false);
  assert.equal(rewardOutcome({events:["level_change"]}, {status:"available",entries:{death_penalty:{raw:0}}}, contract), "Level cleared · 0 lives lost");
  assert.equal(rewardOutcome({}, null, contract), "");
  assert.equal(rewardNumber(-0.000001), "−0.000001");
});

test("focus clamps to episode edges and either details scope requests shared history", () => {
  assert.deepEqual(rewardWindow(566, 1, 806), {first:546,last:586});
  assert.deepEqual(rewardWindow(1, 1, 806), {first:1,last:41});
  assert.deepEqual(rewardWindow(806, 1, 806), {first:766,last:806});
  for (const scope of ["step","episode"]) {
    const config = { blocks: [{ kind:"reward-breakdown", scope }] };
    assert.ok(usesChartHistory({type:"telemetry",config}));
    assert.deepEqual(new Set(telemetryPanelProcessing(config)),new Set(["history","reward-accounting"]));
  }
});
