<script lang="ts">
  import { onMount } from "svelte";
  import Panel from "./Panel.svelte";
  import {
    createObservationSurface,
    drawInputTile,
    readInputGrid,
    saveInputGrid,
  } from "../observation-surface.js";
  let { definition } = $props();
  let element: HTMLDivElement;
  let base: HTMLCanvasElement;
  let overlay: HTMLCanvasElement;
  let grid = $state<HTMLDivElement>();
  let view = $state.raw<any>({
    exact: false,
    overlay: "none",
    status: {},
    explanation: "",
    legend: [],
    lines: [],
  });
  let expanded = $state(readInputGrid());
  let showGrid = $derived(expanded && view.fourFrames && definition.enabled);
  let imageKey = $derived(view.imageKey);
  let toggleLabel = $derived(
    expanded ? "Collapse frame stack" : "Expand frame stack",
  );
  function toggleGrid() {
    expanded = !expanded;
    saveInputGrid(expanded);
  }
  let surface: ReturnType<typeof createObservationSurface>;
  $effect(() => {
    if (!showGrid || !imageKey) return;
    grid?.querySelectorAll("canvas").forEach((tile, index) => {
      drawInputTile(tile, index, base, overlay);
    });
  });
  onMount(() => {
    surface = createObservationSurface(element, (value: any) => (view = value));
    return () => surface.destroy();
  });
  export const render = (snapshot: any) => surface?.render(snapshot);
  export const prepareFrame = (
    ...args: Parameters<typeof surface.prepareFrame>
  ) => surface?.prepareFrame(...args);
  export const renderFrame = (
    ...args: Parameters<typeof surface.renderFrame>
  ) => surface?.renderFrame(...args);
  export const resetFrames = () => surface?.resetFrames();
</script>

<Panel {definition} className="observation-panel">
  {#snippet headerAction()}
    {#if view.fourFrames && definition.enabled}
      <button
        type="button"
        class="icon-button icon-only input-expand"
        title="Toggle frame stack grid"
        aria-label={toggleLabel}
        aria-expanded={expanded}
        onclick={toggleGrid}
      >
        <svg
          class="icon"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linecap="round"
          stroke-linejoin="round"
          aria-hidden="true"
        >
          <path
            d={expanded
              ? "M21 3l-7 7m0-6v6h6M3 21l7-7m0 6v-6H4"
              : "M14 10l7-7m-6 0h6v6M10 14l-7 7m0-6v6h6"}
          />
        </svg>
      </button>
    {/if}
  {/snippet}
  <div bind:this={element} style="display:contents">
    <div
      class="diagnostic-state"
      data-diagnostic-state
      data-kind={view.status.kind}
      hidden={view.overlay === "none"}
    >
      <strong data-diagnostic-label>{view.status.label || ""}</strong><span
        data-diagnostic-detail>{view.status.detail || ""}</span
      >
    </div>
    <div class="observation-stage" hidden={!view.exact || showGrid}>
      <canvas bind:this={base} data-observation-canvas></canvas><canvas
        bind:this={overlay}
        data-diagnostic-canvas
        class="diagnostic-overlay-canvas"
      ></canvas>
    </div>
    {#if showGrid}
      <div class="input-grid-stage">
        <div class="input-grid" bind:this={grid}>
          {#each ["t−3", "t−2", "t−1", "t"] as label}
            <div class="input-tile">
              <span aria-hidden="true">{label}</span>
              <canvas aria-label={`Policy input ${label}`}></canvas>
            </div>
          {/each}
        </div>
      </div>
    {/if}
    <div
      class="diagnostic-context"
      data-diagnostic-context
      hidden={view.overlay === "none"}
    >
      <span data-diagnostic-explanation>{view.explanation}</span>
      <div
        class="cnn-winner-legend"
        data-cnn-winner-legend
        aria-label="CNN winner-map filters"
      >
        {#each view.legend as item (item.index)}<span
            class="cnn-winner-legend-item"
            ><span
              class="cnn-filter-swatch"
              style:--filter-color={item.color}
              aria-hidden="true"
            ></span><span>Filter {item.index}</span></span
          >{/each}
      </div>
    </div>
    <pre
      data-input
      class="compact-pre"
      class:widget-empty={!view.lines.length}>{view.lines.join("\n") ||
        "No data available yet"}</pre>
  </div>
</Panel>
