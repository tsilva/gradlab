import {
  BUILTIN_PANEL_PRESETS,
  PANEL_TYPES,
  defaultPanelInstances,
} from "./catalog.js";

export const WORKSPACE_VERSION = 8;
export const CUSTOM_PANEL_ID = /^panel-[0-9a-f]{8}-[0-9a-f-]{27}$/;
const BLOCK_KINDS = new Set([
  "stats",
  "line",
  "histogram",
  "distribution",
  "namespace-explorer",
  "reward-breakdown",
  "reward-table",
]);
const LEGACY_BUILTIN_TITLES = Object.freeze({
  observation: "Observation",
  policy: "Policy decision",
});

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

function clamp(value, minimum, maximum, fallback) {
  const numeric = Number(value);
  return Math.max(
    minimum,
    Math.min(maximum, Number.isFinite(numeric) ? numeric : fallback),
  );
}

function cleanTitle(value, fallback) {
  const title = String(value || "").replace(/[\u0000-\u001f\u007f]/g, " ").trim();
  return title ? title.slice(0, 80) : fallback;
}

function cleanMetric(value) {
  const metric = String(value || "").trim();
  return metric && metric.length <= 240 ? metric : null;
}

function normalizeBlock(value) {
  if (!value || typeof value !== "object" || !BLOCK_KINDS.has(value.kind)) return null;
  const block = { kind: value.kind };
  if (value.title) block.title = cleanTitle(value.title, "");
  if (value.foot) block.foot = String(value.foot).slice(0, 320);
  if (value.kind === "stats" || value.kind === "line") {
    const metrics = [...new Set(
      (Array.isArray(value.metrics) ? value.metrics : [])
        .map(cleanMetric)
        .filter(Boolean),
    )].slice(0, 12);
    if (!metrics.length) return null;
    block.metrics = metrics;
  } else if (value.kind === "histogram" || value.kind === "distribution") {
    const metric = cleanMetric(value.metric);
    if (!metric) return null;
    block.metric = metric;
  } else if (value.kind === "namespace-explorer") {
    const namespace = String(value.namespace || "").trim();
    if (!["signal", "reward-component"].includes(namespace)) return null;
    block.namespace = namespace;
    block.metric = cleanMetric(value.metric) || "";
  } else if (value.kind === "reward-breakdown") {
    block.scope = value.scope === "step" ? "step" : "episode";
  }
  return block;
}

export function normalizePanelConfig(value) {
  const blocks = (Array.isArray(value?.blocks) ? value.blocks : [])
    .map(normalizeBlock)
    .filter(Boolean)
    .slice(0, 12);
  return { blocks };
}

function normalizePlacement(value, minimum, fallback) {
  const w = clamp(value?.w, minimum.w, 12, fallback.w);
  const h = clamp(value?.h, minimum.h, 40, fallback.h);
  return {
    x: clamp(value?.x, 0, 12 - w, fallback.x),
    y: clamp(value?.y, 0, 199, fallback.y),
    w,
    h,
    visible: value?.visible === undefined
      ? fallback.visible
      : Boolean(value.visible),
    window: typeof value?.window === "string" && value.window.trim()
      ? value.window.trim().slice(0, 80)
      : fallback.window,
  };
}

function normalizePanel(id, value, fallback) {
  if (!value || typeof value !== "object") return clone(fallback);
  const requestedType = String(value.type || fallback?.type || "");
  const type = PANEL_TYPES[requestedType];
  if (!type) return fallback ? clone(fallback) : null;
  const builtin = Object.hasOwn(BUILTIN_PANEL_PRESETS, id);
  if (!builtin && (!CUSTOM_PANEL_ID.test(id) || requestedType !== "telemetry")) return null;
  if (builtin && requestedType !== BUILTIN_PANEL_PRESETS[id].type) return clone(fallback);
  const defaultPlacement = fallback?.placement || {
    x: 0,
    y: 0,
    w: Math.max(3, type.minimum.w),
    h: Math.max(6, type.minimum.h),
    visible: true,
    window: "main",
  };
  const requestedTitle = cleanTitle(value.title, fallback?.title || "Telemetry");
  return {
    type: requestedType,
    title: builtin && requestedTitle === LEGACY_BUILTIN_TITLES[id]
      ? fallback.title
      : requestedTitle,
    enabled: value.enabled === undefined
      ? fallback?.enabled !== false
      : Boolean(value.enabled),
    config: requestedType === "telemetry"
      ? normalizePanelConfig(value.config)
      : {},
    builtin,
    placement: normalizePlacement(value.placement, type.minimum, defaultPlacement),
  };
}

function migratePanelConfig(id, value, version) {
  if (version !== 7 || id !== "value") return value;
  const blocks = value?.config?.blocks;
  if (!Array.isArray(blocks) || blocks.length !== 1) return value;
  const [block] = blocks;
  if (
    block?.kind !== "line"
    || !Array.isArray(block.metrics)
    || block.metrics.length !== 2
    || block.metrics[0] !== "policy/value"
    || block.metrics[1] !== "policy/realized-return"
  ) return value;
  return {
    ...value,
    config: {
      ...value.config,
      blocks: [{
        ...block,
        metrics: [...block.metrics, "policy/value-error"],
      }],
    },
  };
}

export function createDefaultWorkspace({ paired = false, writer = "" } = {}) {
  return {
    version: WORKSPACE_VERSION,
    revision: { counter: 0, writer: String(writer) },
    name: "All panels",
    preset: "all",
    panels: defaultPanelInstances({ paired }),
  };
}

export function normalizeWorkspace(value, { paired = false, writer = "" } = {}) {
  const fallback = createDefaultWorkspace({ paired, writer });
  if (
    !value
    || typeof value !== "object"
    || ![7, WORKSPACE_VERSION].includes(value.version)
  ) {
    return fallback;
  }
  const panels = {};
  const legacyFixedView = ["watch", "explain", "debug"].includes(value.preset);
  Object.entries(fallback.panels).forEach(([id, panel]) => {
    const saved = legacyFixedView && id !== "controls"
      ? { ...value.panels?.[id], placement: panel.placement }
      : value.panels?.[id];
    const source = migratePanelConfig(id, saved, value.version);
    panels[id] = normalizePanel(
      id,
      source,
      panel,
    );
    if (
      !legacyFixedView
      && ["reward-analysis", "attribution", "cnn"].includes(id)
      && value.panels?.[id] === undefined
    ) {
      panels[id].placement.visible = false;
    }
  });
  Object.entries(value.panels || {}).forEach(([id, panel]) => {
    if (Object.hasOwn(panels, id)) return;
    const normalized = normalizePanel(id, panel, null);
    if (normalized) panels[id] = normalized;
  });
  if (!legacyFixedView && !paired && !value.panels?.ppo) {
    const policy = panels.policy.placement;
    if (policy.window === "main" && policy.visible && policy.x === 8 &&
        policy.y === 0 && policy.w === 4 && policy.h === 15) {
      policy.h = fallback.panels.policy.placement.h;
    } else {
      panels.ppo.placement.visible = false;
    }
  }
  if (paired && !legacyFixedView) {
    const policy = panels.policy.placement;
    const inspector = panels.ppo.placement;
    const oldSidebar = inspector.window === "main" && inspector.x === 8 &&
      inspector.y === 9 && inspector.w === 4 && inspector.h === 6;
    if (oldSidebar || !value.panels?.ppo) {
      if (policy.window === "main" && policy.x === 8 && policy.y === 4 &&
          policy.w === 4 && policy.h === 5 && oldSidebar) {
        policy.h = fallback.panels.policy.placement.h;
      }
      const lower = ["events", "signals"];
      const bottom = Math.max(0, ...Object.entries(panels)
        .filter(([id, p]) => id !== "ppo" && p.placement.visible && p.placement.window === "stats")
        .map(([, p]) => p.placement.y + p.placement.h));
      const height = panels.events.placement.h;
      const standard = [8, 17].includes(height) && bottom <= 15 + height &&
        ["reward-analysis", ...lower].every(id => {
          const p = panels[id].placement;
          const target = fallback.panels[id].placement;
          return p.window === "stats" && p.visible && p.y === 15 &&
            p.x === target.x && p.w === target.w && p.h === height;
        });
      panels.ppo.placement = { ...fallback.panels.ppo.placement, visible: inspector.visible };
      if (standard && inspector.visible) {
        for (const id of ["reward-analysis", ...lower]) {
          panels[id].placement = clone(fallback.panels[id].placement);
        }
      } else {
        // Leave custom Stats panels in place.
        panels.ppo.placement.y = bottom;
      }
    }
  }
  if (!legacyFixedView && !value.panels?.["reward-table"] && value.panels?.["step-reward"]) {
    const chart = panels["step-reward"].placement;
    const table = panels["reward-table"].placement;
    Object.assign(table, { x: 0, y: chart.y + chart.h, w: 12,
      window: chart.window, visible: chart.visible });
    Object.entries(panels).forEach(([id, panel]) => {
      if (table.visible && id !== "reward-table" && panel.placement.window === table.window
          && panel.placement.y >= table.y) panel.placement.y += table.h;
    });
  }
  return {
    version: WORKSPACE_VERSION,
    revision: {
      counter: Math.max(0, Number(value.revision?.counter) || 0),
      writer: String(value.revision?.writer || writer).slice(0, 80),
    },
    name: legacyFixedView ? fallback.name : cleanTitle(value.name, fallback.name).slice(0, 48),
    preset: "all",
    panels,
  };
}

export function compareWorkspaceRevisions(left, right) {
  const counter = Number(left?.counter || 0) - Number(right?.counter || 0);
  if (counter) return counter;
  return String(left?.writer || "").localeCompare(String(right?.writer || ""));
}

export function bumpWorkspaceRevision(workspace, writer) {
  workspace.revision = {
    counter: Number(workspace.revision?.counter || 0) + 1,
    writer: String(writer),
  };
  return workspace.revision;
}

export function createTelemetryInstance({
  id,
  title = "Telemetry",
  config = {
    blocks: [{ kind: "line", metrics: ["reward/shaped"] }],
  },
  window = "main",
  y = 0,
} = {}) {
  return normalizePanel(id, {
    type: "telemetry",
    title,
    config,
    placement: { x: 0, y, w: 4, h: 8, visible: true, window },
  }, null);
}
