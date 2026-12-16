import assert from "node:assert/strict";
import test from "node:test";
import {
  createObservationSurface,
  drawInputTile,
  readInputGrid,
  saveInputGrid,
} from "../../frontend/observation-surface.js";

test("grid crops the four input frames and matching overlays in order at native resolution", () => {
  const base = { width: 336, height: 84 };
  const overlay = { hidden: false, style: { opacity: "0.45" } };
  const draws = [];
  const context = {
    globalAlpha: 1,
    drawImage(...args) {
      draws.push([this.globalAlpha, ...args]);
    },
  };
  const tile = { getContext: () => context };
  for (let index = 0; index < 4; index++) {
    drawInputTile(tile, index, base, overlay);
    const region = [index * 84, 0, 84, 84, 0, 0, 84, 84];
    assert.deepEqual(draws.splice(0), [
      [1, base, ...region],
      [0.45, overlay, ...region],
    ]);
  }
  assert.equal(tile.width, 84);
  assert.equal(tile.height, 84);
  assert.equal(context.imageSmoothingEnabled, false);
  overlay.hidden = true;
  drawInputTile(tile, 3, base, overlay);
  assert.deepEqual(draws, [[1, base, 252, 0, 84, 84, 0, 0, 84, 84]]);
});

test("the frame stack preference survives port changes and tolerates blocked cookies", () => {
  const host = { cookie: "" };
  assert.equal(readInputGrid(host), false);
  saveInputGrid(true, host);
  assert.match(host.cookie, /Path=\/; Max-Age=\d+; SameSite=Strict/);
  assert.equal(readInputGrid({ cookie: "other=1; " + host.cookie }), true);
  saveInputGrid(false, host);
  assert.equal(readInputGrid(host), false);
  const blocked = {
    get cookie() { throw new Error("blocked"); },
    set cookie(_) { throw new Error("blocked"); },
  };
  assert.doesNotThrow(() => saveInputGrid(true, blocked));
  assert.equal(readInputGrid(blocked), false);
});

test("exact overlay restores after a missing base without repeatedly decoding unchanged frames", async (t) => {
  let decodes = 0,
    overlayDraws = 0;
  const previous = globalThis.createImageBitmap;
  globalThis.createImageBitmap = async () => {
    decodes++;
    return { width: 4, height: 4, close() {} };
  };
  t.after(() => {
    if (previous) globalThis.createImageBitmap = previous;
    else delete globalThis.createImageBitmap;
  });
  const canvas = (overlay) => ({
    width: 4,
    height: 4,
    hidden: false,
    style: {},
    getContext: () => ({
      drawImage() {
        if (overlay) overlayDraws++;
      },
      clearRect() {},
    }),
  });
  const base = canvas(false),
    overlay = canvas(true),
    stage = { hidden: true };
  const nodes = {
    "[data-observation-canvas]": base,
    "[data-diagnostic-canvas]": overlay,
    ".observation-stage": stage,
  };
  let view;
  const surface = createObservationSurface(
    { querySelector: (name) => nodes[name] },
    (next) => (view = next),
  );
  const snapshot = (sequence) => ({
    sequence,
    policy: { attribution: { supported_modes: ["gradcam"] } },
    session: { attribution: { mode: "gradcam" } },
    transition: {
      sequence,
      before: { observation_frames: 4 },
      attribution: { status: "available", generation: 1 },
    },
  });
  const exact = async () => {
    surface.render(snapshot(1));
    await surface.renderFrame(2, {}, { sequence: 1 });
    await surface.renderFrame(3, {}, { sequence: 1, generation: 1 });
  };
  await exact();
  assert.equal(view.fourFrames, true);
  assert.equal(stage.hidden, true, "frame delivery must not unhide the compact strip in grid mode");
  const firstKey = view.imageKey;
  assert.equal(overlay.hidden, false);
  assert.equal(overlayDraws, 1);
  await exact();
  assert.equal(decodes, 2);
  assert.equal(overlayDraws, 1);
  surface.render(snapshot(2));
  await surface.renderFrame(2, null, { sequence: 2 });
  assert.equal(view.fourFrames, false);
  assert.equal(overlay.hidden, true);
  await exact();
  assert.equal(overlay.hidden, false);
  assert.equal(overlayDraws, 2);
  surface.render(snapshot(3));
  await surface.renderFrame(2, {}, { sequence: 3 });
  assert.notEqual(view.imageKey, firstKey);
  assert.equal(stage.hidden, true);
  const single = snapshot(4);
  single.transition.before.observation_frames = 1;
  surface.render(single);
  await surface.renderFrame(2, {}, { sequence: 4 });
  assert.equal(view.exact, true);
  assert.equal(view.fourFrames, false);
  surface.resetFrames();
  assert.equal(view.exact, false);
  surface.destroy();
});
