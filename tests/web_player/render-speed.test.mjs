import assert from "node:assert/strict";
import test from "node:test";

import { createRenderSpeed } from "../../src/gradlab/web_player/panels/render-speed.js";
import { createGameSurface } from "../../frontend/game-surface.js";
const displaySpeed = element => value => {
  element.querySelector('[data-fps-value]').textContent = value.value;
  element.querySelector('[data-fps-area]').setAttribute('d', value.path);
  element.title = value.title;
};
const mountRenderSpeed = element => createRenderSpeed(displaySpeed(element));
const mount = ({services}) => {
  const element = document.createElement('div');
  return createGameSurface(element, services, () => {}, () => {}, displaySpeed(element.querySelector('[data-render-speed]')));
};

function browserClock(t) {
  let now = 0;
  let id = 0;
  const frames = new Map();
  const timers = new Map();
  const listeners = new Map();
  const nodes = new Map();
  const node = () => ({
    dataset: {}, style: { setProperty(key, value) { this[key] = value; } }, classList: { toggle() {} },
    clientWidth: 800, clientHeight: 600,
    querySelector(selector) {
      if (!nodes.has(selector)) nodes.set(selector, node());
      return nodes.get(selector);
    },
    attributes: {},
    handlers: new Map(),
    addEventListener(name, fn) { this.handlers.set(name, fn); },
    setAttribute(key, value) { this.attributes[key] = value; },
    getContext: () => ({ drawImage() { now += 2; } }),
  });
  const doc = {
    hidden: false,
    createElement: node,
    addEventListener(name, fn) {
      if (!listeners.has(name)) listeners.set(name, new Set());
      listeners.get(name).add(fn);
    },
    removeEventListener(name, fn) { listeners.get(name)?.delete(fn); },
  };
  const globals = {
    document: doc,
    ResizeObserver: class { observe() {} disconnect() {} },
    requestAnimationFrame: (fn) => { frames.set(++id, fn); return id; },
    cancelAnimationFrame: (key) => frames.delete(key),
    setInterval: (fn) => { timers.set(++id, fn); return id; },
    clearInterval: (key) => timers.delete(key),
    createImageBitmap: async () => {
      now += 4;
      return { width: 160, height: 210, close() {} };
    },
  };
  for (const [key, value] of Object.entries(globals)) {
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, writable: true, value });
    t.after(() => {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    });
  }
  t.mock.method(performance, "now", () => now);
  return {
    nodes, frames, timers,
    at(value) { now = value; },
    refresh() {
      const callbacks = [...frames.values()];
      frames.clear();
      callbacks.forEach((fn) => fn(now));
    },
    tick() { [...timers.values()].forEach((fn) => fn()); },
    visibility(hidden) {
      doc.hidden = hidden;
      listeners.get("visibilitychange")?.forEach((fn) => fn());
    },
  };
}

test("each new game-key press steps a paused human branch without starting play", (t) => {
  const clock = browserClock(t);
  const liveSnapshot = { driver: "human", run_state: "paused", session: { debug: { branch_step: 0 } } };
  const state = { hasControl: true, liveSnapshot };
  const events = [];
  const surface = mount({ services: {
    getState: () => state,
    send: (input) => events.push(input),
    command: (name, payload) => events.push({ name, payload }),
  } });
  try {
    const canvas = clock.nodes.get("canvas");
    const key = { key: "ArrowRight", code: "ArrowRight", preventDefault() {} };
    canvas.handlers.get("keydown")(key);
    canvas.handlers.get("keydown")({ ...key, repeat: true });
    assert.deepEqual(events, [
      { type: "input", pressed: ["right"], focused: true },
      { name: "step", payload: { count: 1, human_input: ["right"] } },
      { type: "input", pressed: ["right"], focused: true },
    ]);

    canvas.handlers.get("keyup")(key);
    liveSnapshot.transition = { step: 1 };
    events.length = 0;
    canvas.handlers.get("keydown")(key);
    canvas.handlers.get("keydown")({ ...key, key: ".", code: "Period" });
    assert.deepEqual(events, [
      { type: "input", pressed: ["right"], focused: true },
      { name: "step", payload: { count: 1, human_input: ["right"] } },
      { type: "input", pressed: ["right"], focused: true },
      { name: "step", payload: { count: 1, human_input: ["right"] } },
    ]);

    liveSnapshot.run_state = "playing";
    events.length = 0;
    canvas.handlers.get("keydown")({ ...key, key: "x", code: "KeyX" });
    assert.deepEqual(events, [{ type: "input", pressed: ["right", "a"], focused: true }]);

    liveSnapshot.run_state = "paused";
    liveSnapshot.trajectory = { episode_id: "active-branch" };
    Object.assign(liveSnapshot.session.debug, { rewind_available: true, first_step: 0, last_step: 1 });
    state.snapshot = { session: { step: 0 } };
    state.inspectionSequence = 0;
    canvas.handlers.get("keyup")(key);
    events.length = 0;
    canvas.handlers.get("keydown")(key);
    assert.deepEqual(events.at(-1), {
      name: "step",
      payload: { count: 1, human_input: ["a", "right"], from_step: 0, episode_id: "active-branch" },
    });
  } finally {
    surface.destroy();
  }
});

test("render speed counts refreshes, measures actual elapsed time, and expires idle readings", (t) => {
  const clock = browserClock(t);
  const element = document.createElement("div");
  const meter = mountRenderSpeed(element);
  assert.equal(element.querySelector("[data-fps-value]").textContent, "— FPS");
  meter.record(4, 2);
  meter.record(8, 4);
  assert.equal(clock.frames.size, 1);
  clock.refresh();
  clock.at(500);
  meter.record(6, 3);
  clock.refresh();
  clock.at(2000); // Delayed UI/timer: use two seconds, not the requested interval.
  clock.tick();
  assert.equal(element.querySelector("[data-fps-value]").textContent, "1.0 FPS (1–1)");
  clock.at(3000);
  clock.tick();
  assert.equal(element.querySelector("[data-fps-value]").textContent, "0.0 FPS (0–1)");
  meter.destroy();
  assert.equal(clock.timers.size, 0);
});

test("visibility and reset discard pending refreshes and old timings", (t) => {
  const clock = browserClock(t);
  const element = document.createElement("div");
  const meter = mountRenderSpeed(element);
  meter.record(5, 1);
  clock.visibility(true);
  assert.equal(clock.frames.size, 0);
  meter.record(10, 10);
  assert.equal(clock.frames.size, 0);
  clock.at(5000);
  clock.visibility(false);
  meter.record(2, 1);
  clock.refresh();
  clock.at(6000);
  clock.tick();
  assert.equal(element.querySelector("[data-fps-value]").textContent, "1.0 FPS (1–1)");
  meter.reset();
  assert.equal(element.querySelector("[data-fps-value]").textContent, "— FPS");
  meter.record(2, 1);
  meter.destroy();
  assert.equal(clock.frames.size, 0);
});

test("game panel measures only committed bitmaps, not repeated snapshots or missing frames", async (t) => {
  const clock = browserClock(t);
  const originalObserver = globalThis.ResizeObserver;
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  t.after(() => {
    if (originalObserver) globalThis.ResizeObserver = originalObserver;
    else delete globalThis.ResizeObserver;
  });
  const panel = mount({ definition: { id: "game" }, services: { getState: () => ({}) } });
  const element = clock.nodes.get("[data-render-speed]");
  await panel.prepareFrame(1, {}, { sequence: 1 });
  panel.render({ sequence: 1 });
  clock.refresh();
  panel.render({ sequence: 1 });
  await panel.renderFrame(1, {}, { sequence: 1 });
  assert.equal(clock.frames.size, 0);
  clock.at(1006);
  clock.tick();
  assert.equal(element.querySelector("[data-fps-value]").textContent, "1.0 FPS (1–1)");
  await panel.prepareFrame(1, null, { sequence: 2 });
  panel.render({ sequence: 2 });
  assert.equal(element.querySelector("[data-fps-value]").textContent, "— FPS");
  await panel.prepareFrame(1, {}, { sequence: 3 });
  panel.render({ sequence: 3 });
  panel.resetFrames();
  assert.equal(clock.frames.size, 0);
  assert.equal(element.querySelector("[data-fps-value]").textContent, "— FPS");
  panel.destroy();
  assert.equal(clock.timers.size, 0);
});

test("FPS chart bounds its history and clears it on reset", (t) => {
  const clock = browserClock(t);
  const element = document.createElement("div");
  const meter = mountRenderSpeed(element);
  meter.record(4, 2);
  clock.refresh();
  clock.at(1000);
  clock.tick();
  assert.match(element.title, /Decode 4.0 ms · Draw 2.0 ms/);
  assert.match(element.querySelector("[data-fps-area]").attributes.d, /^M118,32 L118,/);
  for (let second = 2; second <= 61; second += 1) {
    clock.at(second * 1000);
    clock.tick();
  }
  assert.equal(element.querySelector("[data-fps-value]").textContent, "0.0 FPS (0–0)");
  assert.equal((element.querySelector("[data-fps-area]").attributes.d.match(/L/g) || []).length, 121);
  meter.reset();
  assert.equal(element.querySelector("[data-fps-area]").attributes.d, "");
  meter.destroy();
});

test("RGB-off chart counts playback progress without decoding frames", async (t) => {
  const clock = browserClock(t);
  const state = { rgbEnabled: false, hasControl: true };
  const panel = mount({ definition: { id: "game" }, services: { getState: () => state } });
  const snapshot = (step, run_state = "playing", episode = 1) => ({
    session_epoch: 1, sequence: step, run_state, session: { step, episode },
  });
  panel.render(snapshot(10));
  clock.at(500);
  panel.render(snapshot(210));
  panel.render(snapshot(210)); // Repeated UI renders must not inflate the rate.
  await panel.prepareFrame(1, {}, { sequence: 210 });
  assert.equal(clock.frames.size, 0);
  clock.at(1000);
  clock.tick();
  const element = clock.nodes.get("[data-render-speed]");
  assert.equal(element.querySelector("[data-fps-value]").textContent, "200.0 FPS (200–200)");
  assert.match(element.title, /Playback steps per second/);
  assert.doesNotMatch(element.title, /Decode .*ms/);
  assert.notEqual(element.querySelector("[data-fps-area]").attributes.d, "");
  panel.render(snapshot(210, "paused"));
  panel.render(snapshot(250, "paused")); // Paused scrubbing is not playback.
  clock.at(2000);
  clock.tick();
  assert.equal(element.querySelector("[data-fps-value]").textContent, "0.0 FPS (0–200)");
  panel.render(snapshot(0, "paused", 2));
  assert.equal(element.querySelector("[data-fps-value]").textContent, "— FPS");
  state.rgbEnabled = true;
  panel.render(snapshot(0, "paused", 2));
  assert.match(element.title, /Changed game frames/);
  panel.destroy();
});

test("RGB-off FPS follows recorded replay even with paused stored snapshots", (t) => {
  const clock = browserClock(t);
  const state = { rgbEnabled: false, replayingInspection: true, inspectionSequence: 10 };
  const panel = mount({ definition: { id: "game" }, services: { getState: () => state } });
  panel.render({ sequence: 10, session: { step: 10 }, run_state: "paused" });
  panel.render({ sequence: 90, session: { step: 90 }, run_state: "paused" });
  clock.at(1000);
  clock.tick();
  const element = clock.nodes.get("[data-render-speed]");
  assert.equal(element.querySelector("[data-fps-value]").textContent, "80.0 FPS (80–80)");
  panel.destroy();
});
