import assert from "node:assert/strict";
import test from "node:test";
import { ppoDecision, percent, compareValues, simulation } from "../../src/gradlab/web_player/panels/ppo.js";
import { renderComponent } from "./helpers/svelte-render.mjs";

const snapshot = {
  session: {action_names: ["wait", "jump"]},
  transition: {
    step: 1, action_source: "policy", reward: {shaped: 2},
    decision: {value: 10, sampled: true, probabilities: [0.75, 0.25], selected_probability: 0.25, selected_action: 1},
  },
  ppo: {step: 1, status: "terminal", gamma: 1, gae_lambda: 0.95, clip_range: 0.2,
    return_to_go: 16, advantage: 5.7, next_value: 8, next_advantage: 6, next_return: 14, last_reward_step: 2},
};
const render = (source) => renderComponent(new URL("../../frontend/components/PpoDecision.svelte", import.meta.url),
  {data: ppoDecision(source), episode: "episode"});

test("prediction gap differs from raw GAE and the critic target differs from return", async () => {
  const data = ppoDecision(snapshot);
  assert.equal(data.action, "jump");
  assert.equal(data.gap, 6);
  assert.equal(data.delta, 0);
  assert.equal(data.target, 15.7);
  const html = await render(snapshot);
  for (const label of ["jump", "Actual return", "+5.7", "15.7", "Simulated probability",
    "25%", "20%", "30%", "Policy loss", "32.49", "Show calculation"]) assert.ok(html.includes(label), label);
});

test("only complete terminal data is presented as actual return", async () => {
  for (const [status, label] of [["pending","Pause and rewind"],["estimated","Provisional"],["truncated","Bootstrapped return"]]) {
    const html = await render({...snapshot, ppo:{...snapshot.ppo, status, bootstrap:8}});
    assert.ok(html.includes(label));
    assert.ok(!html.includes("Actual return"));
    assert.equal(html.includes("Simulated probability"), status !== "pending");
  }
  for (const ppo of [null, {...snapshot.ppo, step:2}, {...snapshot.ppo, reason:"Human"}, {...snapshot.ppo, next_value:null}]) {
    assert.ok(ppoDecision({...snapshot, ppo}).message);
  }
  const human = {...snapshot, transition:{...snapshot.transition, action_source:"human"}};
  assert.ok(ppoDecision(human).message);
});

test("only the favorable side of the ratio is capped for either advantage sign", () => {
  for (const [advantage, ratio, objective, plateau] of [
    [10, 1, 10, false], [10, 1.4, 12, true], [10, 0.5, 5, false],
    [-10, 1.4, -14, false], [-10, 0.5, -8, true], [0, 0.5, 0, false],
  ]) {
    const result = simulation(0.25, 0.2, advantage, ratio);
    assert.equal(result.objective, objective);
    assert.equal(result.loss, -objective);
    assert.equal(result.plateau, plateau);
    assert.equal(result.probability, ratio * 0.25);
  }
  assert.equal(simulation(1, 0.1, 5, 1.8).probability, 1);
  assert.equal(simulation(1, 0.1, 5, 1.8).plateau, false);
  assert.equal(simulation(0.01, 0.1, -3, 0).loss, 2.7);
  for (const p of [undefined, null, 0, -0.5, NaN, 1.1]) assert.equal(simulation(p, 0.1, 5), null);
  assert.notEqual(percent(0.00000003), "0%");
});

test("signed bars share zero when a negative return follows a positive prediction", () => {
  const [prediction, actual] = compareValues(6, -2);
  assert.deepEqual([prediction.left, prediction.width, actual.left, actual.width], [25,75,0,25]);
  assert.equal(compareValues(0,0)[0].width,0);
});
