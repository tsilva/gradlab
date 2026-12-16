import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_GRID_CELL_HEIGHT,
  expandedInputRows,
  viewportGridCellHeight,
} from "../../src/gradlab/web_player/panels/layout-sizing.js";
import { defaultPanelInstances, PANEL_TYPES } from "../../src/gradlab/web_player/panels/catalog.js";

test("the expanded Input grid borrows only the spare rows above Action decision's minimum", () => {
  const { observation, policy, game, ppo } = defaultPanelInstances({ paired: true });
  const input = observation.placement;
  const decision = policy.placement;
  const minimum = PANEL_TYPES[policy.type].minimum.h;
  const rows = expandedInputRows(input, decision, minimum, ppo.placement);
  assert.deepEqual(rows, { height: 11, policyTop: 11, policyHeight: 4 });
  assert.equal(rows.policyTop + rows.policyHeight, game.placement.h);
  assert.equal(input.h, 4);
  assert.equal(decision.y, 4);
  assert.equal(decision.h, 11);
  assert.equal(ppo.placement.window, "stats");
});

test("custom or detached panels can only share rows when vertically adjacent and aligned", () => {
  const input = { x: 2, y: 3, w: 5, h: 6 };
  const decision = { x: 2, y: 9, w: 5, h: 7 };
  assert.deepEqual(expandedInputRows(input, decision, 4), {
    height: 9, policyTop: 12, policyHeight: 4,
  });
  for (const change of [{ x: 1 }, { y: 10 }, { w: 4 }, { h: 4 }]) {
    assert.equal(expandedInputRows(input, { ...decision, ...change }, 4), null);
  }
  assert.equal(expandedInputRows(input, undefined, 4), null);
  assert.equal(expandedInputRows(undefined, decision, 4), null);
});

test("compact workspaces expand to use the available viewport height", () => {
  assert.equal(viewportGridCellHeight({
    viewportHeight: 1024,
    dashboardTop: 60,
    timelineHeight: 84,
    rows: 15,
  }), 57);
});

test("multi-row workspaces retain the normal scrollable grid sizing", () => {
  assert.equal(viewportGridCellHeight({
    viewportHeight: 1024,
    dashboardTop: 60,
    timelineHeight: 84,
    rows: 24,
  }), DEFAULT_GRID_CELL_HEIGHT);
});

test("small viewports never shrink panels below the default row height", () => {
  assert.equal(viewportGridCellHeight({
    viewportHeight: 400,
    dashboardTop: 60,
    timelineHeight: 84,
    rows: 15,
  }), DEFAULT_GRID_CELL_HEIGHT);
});

test("the three-row Stats workspace fills taller windows and fits again after resizing", () => {
  const workspace = { dashboardTop: 60, timelineHeight: 0, rows: 23, maxFillRows: 23 };
  assert.equal(viewportGridCellHeight({ ...workspace, viewportHeight: 1440 }), 59);
  assert.equal(viewportGridCellHeight({ ...workspace, viewportHeight: 1024 }), 41);
  assert.equal(viewportGridCellHeight({ ...workspace, viewportHeight: 600 }), DEFAULT_GRID_CELL_HEIGHT);
  assert.equal(viewportGridCellHeight({ ...workspace, viewportHeight: 1440, rows: 30 }), DEFAULT_GRID_CELL_HEIGHT);
});
