<script lang="ts">
  import { onMount } from "svelte";
  import { createGameSurface } from "../game-surface.js";
  import { selectedHumanEdit } from "../../src/gradlab/web_player/player-presentation.js";
  let { definition, services } = $props();
  let element: HTMLElement;
  let speed = $state({ value: "— FPS", path: "", title: "" });
  let frame = $state({
    phase: "Initial observation",
    boundaryKind: "",
    detail: "",
    tone: "",
  });
  let rgbEnabled = $state(true),
    hasControl = $state(false);
  let humanHint = $state("");
  let recordingAvailable = $state(false),
    recordingEnabled = $state(false);
  let recordingLabel = $derived(
    recordingEnabled ? "Stop recording episode" : "Start recording episode",
  );
  let rgbLabel = $derived(
    rgbEnabled
      ? "Hide RGB and play at maximum speed"
      : "Show RGB and restore configured speed",
  );
  let surface: ReturnType<typeof createGameSurface>;
  onMount(() => {
    surface = createGameSurface(
      element,
      services,
      (value: typeof frame) => (frame = value),
      (value: { rgbEnabled: boolean; hasControl: boolean }) => {
        rgbEnabled = value.rgbEnabled;
        hasControl = value.hasControl;
      },
      (value: typeof speed) => {
        speed = value;
      },
    );
    return () => surface.destroy();
  });
  export const render = (snapshot: unknown) => {
    surface?.render(snapshot);
    const state = services.getState();
    const trajectory = (state.liveSnapshot || state.snapshot)?.trajectory || {};
    recordingAvailable = Boolean(trajectory.available) && !trajectory.imported;
    recordingEnabled = Boolean(trajectory.enabled);
    hasControl = Boolean(state.hasControl);
    const live = state.liveSnapshot;
    const editStep = selectedHumanEdit(state);
    humanHint = hasControl && live?.run_state === "paused" && editStep !== null
      ? `Tap a game key to edit from step ${editStep}.`
      : hasControl && live?.driver === "human" &&
      live.run_state === "paused" && !live.session?.awaiting_next_episode
      ? Number.isInteger(live.session?.debug?.branch_step)
        ? "Tap a game key to step. Press Play to resume the policy."
        : "Press . to step once, or Play for continuous control."
      : "";
  };
  export const prepareFrame = (
    ...args: Parameters<typeof surface.prepareFrame>
  ) => surface?.prepareFrame(...args);
  export const renderFrame = (
    ...args: Parameters<typeof surface.renderFrame>
  ) => surface?.renderFrame(...args);
  export const resetFrames = () => surface?.resetFrames();
  export const resize = () => surface?.resize();
</script>

<section
  class="panel game-panel"
  data-panel={definition.id}
  bind:this={element}
>
  <div id="game-stage" class="game-stage">
    <div class="game-display">
      <div class="game-viewport">
        <div id="game-frame" class="game-frame">
          <canvas
            id="game-canvas"
            tabindex="0"
            hidden={!rgbEnabled}
            aria-label={`${frame.phase}.${frame.boundaryKind ? ` ${frame.boundaryKind}.` : ""}${frame.detail ? ` ${frame.detail}.` : ""} Human controls. Arrows move. Z is B, X is A, Enter is Start, Shift is Select, and period steps once while paused.`}
          ></canvas>
        </div>
        <div id="game-empty" class="game-empty empty-state">
          This environment has no RGB renderer.
        </div>
      </div>
      <div class="game-frame-status">
        <div class="game-frame-phase" data-frame-phase>{frame.phase}</div>
        <div
          class="game-frame-boundary"
          data-frame-boundary
          hidden={!frame.boundaryKind}
        >
          {frame.boundaryKind}
        </div>
        <div
          class="game-frame-detail"
          data-frame-detail
          hidden={!frame.detail}
          title={frame.detail}
          class:outcome-success={frame.tone === "success"}
          class:outcome-failure={frame.tone === "failure"}
          class:outcome-timeout={frame.tone === "timeout"}
        >
          {frame.detail}
        </div>
        {#if humanHint}
          <div class="game-frame-phase">{humanHint}</div>
        {/if}
      </div>
      <div class="game-overlay-tools">
        <div class="game-actions panel-actions">
          <button
            data-drag-handle
            class="icon-button icon-only panel-drag"
            type="button"
            aria-label="Move game panel"
            title="Move game panel"
            ><svg class="icon" aria-hidden="true"
              ><use href="/assets/tabler-icons.svg#ti-grip-vertical"></use></svg
            ></button
          >
          <button
            id="trajectory-record"
            class="icon-button icon-only"
            class:recording={recordingEnabled}
            type="button"
            aria-label={recordingLabel}
            title={recordingLabel}
            aria-pressed={recordingEnabled}
            hidden={!recordingAvailable}
            disabled={!hasControl}
            onclick={() =>
              services.command("set_recording", { enabled: !recordingEnabled })}
            ><svg class="icon" viewBox="0 0 24 24" aria-hidden="true"
              ><circle cx="12" cy="12" r="7" fill="currentColor" /></svg
            ></button
          >
          <button
            data-rgb-toggle
            class="icon-button icon-only"
            type="button"
            aria-label={rgbLabel}
            title={rgbLabel}
            aria-pressed={rgbEnabled}
            disabled={!hasControl}
            ><svg class="icon" aria-hidden="true"
              ><use
                href={`/assets/tabler-icons.svg#ti-${rgbEnabled ? "eye" : "eye-off"}`}
              ></use></svg
            ></button
          >
          <button
            data-fullscreen
            class="icon-button icon-only"
            type="button"
            aria-label="Fullscreen game"
            title="Fullscreen game"
            ><svg class="icon" aria-hidden="true"
              ><use href="/assets/tabler-icons.svg#ti-maximize"></use></svg
            ></button
          >
          <button
            data-panel-menu="game"
            class="icon-button icon-only"
            type="button"
            aria-label="Game panel options"
            title="Game panel options"
            ><svg class="icon" aria-hidden="true"
              ><use href="/assets/tabler-icons.svg#ti-dots-vertical"></use></svg
            ></button
          >
        </div>
        <div class="game-render-speed" data-render-speed title={speed.title}>
          <div data-fps-value>{speed.value}</div>
          <svg viewBox="0 0 120 32" preserveAspectRatio="none" aria-hidden="true"
            ><path data-fps-area d={speed.path}></path></svg
          >
        </div>
      </div>
    </div>
  </div>
</section>
