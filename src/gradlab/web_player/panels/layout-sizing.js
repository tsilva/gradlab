export const DEFAULT_GRID_CELL_HEIGHT = 32;
export const VIEWPORT_FILL_MAX_ROWS = 15;
const VIEWPORT_BOTTOM_GAP = 16;
const GRID_MIN_ROWS = 8;

// Only borrow aligned rows below Input. The caller can move the Inspector
// below the original footprint when it is the last panel in the sidebar.
export function expandedInputRows(input, policy, minimumPolicyRows, inspector = null) {
  if (!input || !policy || input.x !== policy.x || input.w !== policy.w
    || input.y + input.h !== policy.y || policy.h <= minimumPolicyRows) return null;
  const stacked = inspector && inspector.x === policy.x && inspector.w === policy.w
    && inspector.y === policy.y + policy.h;
  const height = input.h + policy.h + (stacked ? inspector.h : 0) - minimumPolicyRows;
  return { height, policyTop: input.y + height, policyHeight: minimumPolicyRows };
}

export function viewportGridCellHeight({
  viewportHeight,
  dashboardTop,
  timelineHeight,
  rows,
  maxFillRows = VIEWPORT_FILL_MAX_ROWS,
}) {
  const visibleRows = Math.max(0, Number(rows) || 0);
  if (!visibleRows || visibleRows > maxFillRows) {
    return DEFAULT_GRID_CELL_HEIGHT;
  }
  const availableHeight = (
    Math.max(0, Number(viewportHeight) || 0)
    - Math.max(0, Number(dashboardTop) || 0)
    - Math.max(0, Number(timelineHeight) || 0)
    - VIEWPORT_BOTTOM_GAP
  );
  const fittedHeight = Math.floor(
    availableHeight / Math.max(GRID_MIN_ROWS, visibleRows),
  );
  return Math.max(DEFAULT_GRID_CELL_HEIGHT, fittedHeight);
}
