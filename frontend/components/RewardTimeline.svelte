<script lang="ts">
  import { chartPoints } from "../../src/gradlab/web_player/panels/chart-status.js";
  import { rewardTimeline } from "../../src/gradlab/web_player/panels/reward-breakdown.js";
  import { rewardReferenceLabel } from "../../src/gradlab/web_player/panels/reward-reference.js";
  import { selectedRange } from "../../src/gradlab/web_player/chart-range.js";
  import {
    rewardNumber,
    rewardOutcome,
    rewardPlot,
    rewardWindow,
  } from "../reward-timeline.js";

  let { context, services }: { context: any; services: any } = $props();
  let snapshot = $derived(context.snapshot);
  let head = $derived(context.view.rewardHead ?? snapshot);
  let playback = $derived(snapshot.session.playback_contract);
  // Recorded steps carry a fresh copy of the same session contract. Keep the
  // plotted paths stable when only the inspection cursor is moving.
  let contract = $derived(head.session.reward_accounting);
  let range = $derived(context.view.chartRange);
  let cursor = $derived(snapshot.transition.step);
  let recorded = $derived(!!snapshot.trajectory?.episode_id);
  let points = $derived(
    recorded ? chartPoints(context.history, context.view) : context.history,
  );
  let timeline = $derived<any>(rewardTimeline(points, contract));
  let width = $state(0);
  let plot = $derived(
    points.length && !timeline.error ? rewardPlot(timeline, width) : null,
  );
  let first = $derived(
    Math.max(
      1,
      (recorded ? head.trajectory?.first_step : null) ?? points[0]?.step ?? 1,
    ),
  );
  let last = $derived(
    (recorded ? head.trajectory?.last_step : null) ??
      points.at(-1)?.step ??
      cursor,
  );
  let hover = $derived(context.view.chartHoverStep);
  let sample = $derived.by(() => {
    if (!plot) return null;
    if (Number.isFinite(hover) && hover >= plot.first && hover <= plot.last) {
      return timeline.samples.reduce((a: any, b: any) =>
        Math.abs(b.step - hover) < Math.abs(a.step - hover) ? b : a,
      );
    }
    return (
      timeline.samples.find((s: any) => s.step === cursor) ??
      rewardTimeline(
        [
          {
            step: cursor,
            reward_shaped: snapshot.transition.reward.shaped,
            reward_raw: snapshot.transition.reward.raw,
            components: snapshot.transition.reward.components,
            reward_accounting_error:
              snapshot.transition.reward.accounting_error,
          },
        ],
        contract,
      ).samples?.[0]
    );
  });
  let step = $derived(sample?.step ?? cursor);
  let inView = $derived(plot && step >= plot.first && step <= plot.last);
  let summary = $derived(head.episode_rewards);
  let atEnd = $derived(head.transition?.step === last);
  let end = $derived(
    atEnd
      ? head.transition
      : points.at(-1)?.step === last
        ? points.at(-1)
        : null,
  );
  let total = $derived(
    atEnd
      ? (head.transition.reward?.return ?? head.session.total_reward)
      : end?.return,
  );
  let reference = $derived(
    rewardReferenceLabel(
      context.view.rewardReference?.step,
      snapshot.session.value_discount ??
        snapshot.session.critic_comparison?.discount,
    ),
  );
  let drag = $state.raw<any>(null);
  let dragX = $state(0);
  let axis = $state<HTMLDivElement>(null!);

  function localX(event: PointerEvent) {
    const rect = axis.getBoundingClientRect();
    return ((event.clientX - rect.left) * width) / rect.width;
  }
  function down(event: PointerEvent) {
    const x = localX(event);
    if (!plot || event.button !== 0 || x < 0 || x > width) return;
    drag = {
      x,
      id: event.pointerId,
      first: plot.first,
      last: plot.last,
      spacing: plot.spacing,
    };
    dragX = x;
    (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
  }
  function move(event: PointerEvent) {
    if (!plot || !width) return;
    const x = localX(event);
    if (drag) dragX = Math.max(0, Math.min(width, x));
    services.setChartHoverStep(
      x < 0 || x > width
        ? null
        : Math.min(plot.last, plot.first + Math.floor(x / plot.spacing)),
    );
  }
  function up(event: PointerEvent) {
    if (!drag || drag.id !== event.pointerId) return;
    const { x, first, last, spacing } = drag;
    drag = null;
    const to = localX(event);
    services.setChartHoverStep(null);
    if (Math.abs(to - x) < 5) {
      services.inspectStep(Math.min(last, first + Math.floor(x / spacing)));
    } else if (recorded) {
      const next = selectedRange(
        { left: spacing / 2, right: width - spacing / 2 },
        x,
        to,
        first,
        last,
      );
      if (next) services.setChartRange(next);
    }
  }
  function seek(event: Event) {
    services.setChartHoverStep(null);
    services.inspectStep(
      (event.currentTarget as HTMLInputElement).valueAsNumber,
    );
  }
</script>

{#if timeline.error}
  <p class="reward-analysis-state protocol-error">{timeline.error}</p>
{:else if plot}
  <div class="reward-timeline">
    <div class="reward-range">
      <span
        >{[
          snapshot.transition.start_id,
          playback?.reward_shape,
          Number.isInteger(playback?.checkpoint_step)
            ? playback.checkpoint_step.toLocaleString() + " steps"
            : null,
          plot.sampled ? "Sampled" : null,
        ]
          .filter(Boolean)
          .join(" · ")}</span
      >
      {#if recorded}<div role="group" aria-label="Visible steps">
          <button
            type="button"
            aria-pressed={!!range && range.last - range.first === 40}
            disabled={last - first < 40}
            onclick={() =>
              services.setChartRange(rewardWindow(cursor, first, last))}
            >41 steps</button
          >
          <button
            type="button"
            aria-pressed={!range}
            onclick={() => services.setChartRange(null)}>Full episode</button
          >
        </div>{/if}
    </div>
    <div
      class="reward-board"
      role="group"
      aria-label="Reward over time"
      onpointerdown={down}
      onpointermove={move}
      onpointerup={up}
      onpointercancel={() => {
        drag = null;
        services.setChartHoverStep(null);
      }}
      onpointerleave={() => services.setChartHoverStep(null)}
    >
      {#each plot.lanes as lane (lane.id)}
        {@const value = sample ? (sample.values[lane.id] ?? 0) : null}
        {@const net = lane.id === "net"}
        <div
          class="reward-lane"
          class:net
          style:--lane-color={net
            ? "var(--color-series-violet)"
            : value < 0 ||
                (!value && (lane.min < 0 || lane.id === "death_penalty"))
              ? "var(--color-series-coral)"
              : "var(--color-evaluation-text)"}
        >
          <div class="reward-label">
            {lane.label}
            <strong>{rewardNumber(value)}</strong>
            {#if lane.hint}<small>{lane.hint}</small>{/if}
          </div>
          <svg
            width="100%"
            height={lane.height}
            role="img"
            aria-label={`${lane.label}, steps ${plot.first} to ${plot.last}`}
          >
            {#each lane.ticks as tick}
              <line
                x1="0"
                x2={width}
                y1={lane.y(tick)}
                y2={lane.y(tick)}
                class:zero={tick === 0}
              />
              <text x="-6" y={lane.y(tick) + 4} text-anchor="end"
                >{rewardNumber(tick, false)}</text
              >
            {/each}
            <g
              stroke-width={Math.max(
                1,
                plot.spacing * (plot.spacing > 6 ? 0.76 : 0.95),
              )}
            >
              <path
                d={lane.gains}
                stroke="var(--color-evaluation-text)"
                opacity={net ? 0.54 : 0.91}
              />
              <path
                d={lane.costs}
                stroke="var(--color-series-coral)"
                opacity="0.91"
              />
            </g>
            {#if net}<path
                d={lane.line}
                stroke="var(--lane-color)"
                stroke-width={plot.spacing > 6 ? 2.5 : 1.45}
                fill="none"
                stroke-linejoin="round"
              />{/if}
            {#if lane.empty && !net}
              <text
                x={width / 2}
                y={lane.y(0) < 20 ? 42 : 20}
                text-anchor="middle"
                >{lane.id === "death_penalty" && lane.unit > 0
                  ? "No life lost"
                  : "No impact"}</text
              >
            {/if}
            {#if inView && value != null}
              <circle
                r="4"
                cx={plot.x(step)}
                cy={lane.y(value)}
                fill="var(--lane-color)"
                stroke="var(--color-chart-surface)"
                stroke-width="1.5"
              />
            {/if}
          </svg>
        </div>
      {/each}
      <div class="reward-axis" bind:this={axis} bind:clientWidth={width}>
        {#each plot.steps as tick}<span style:left={plot.x(tick) + "px"}
            >{tick}</span
          >{/each}
        {#if inView}<i style:left={plot.x(step) + "px"}></i>{/if}
        {#if drag}<div
            class="chart-drag-selection"
            style:left={Math.min(drag.x, dragX) + "px"}
            style:width={Math.abs(dragX - drag.x) + "px"}
          ></div>{/if}
      </div>
    </div>
    <div class="reward-scrub">
      <span>Step {step}{inView ? "" : " (outside zoom)"}</span>
      <input
        type="range"
        min={first}
        max={last}
        step="1"
        value={step}
        oninput={seek}
        aria-label="Replay step"
        aria-valuetext={`Step ${step}, net reward ${rewardNumber(sample?.values.net)}`}
      />
      <small>{last}</small>
    </div>
    <div class="reward-total">
      <span
        >{end ? "Episode total" : "Return to cursor"}
        <strong
          >{rewardNumber(
            end ? total : snapshot.transition.reward.return,
          )}</strong
        ></span
      >
      <small>{rewardOutcome(end, atEnd ? summary : null, contract)}</small>
    </div>
    {#if timeline.inactive.length}
      <details>
        <summary
          >{timeline.inactive.length}
          {timeline.inactive.every((item: any) => item.enabled === false)
            ? "inactive"
            : "zero-impact"}
          {timeline.inactive.length === 1 ? "source" : "sources"}</summary
        >
        <div class="reward-inactive">
          {#each timeline.inactive as item}<span
              >{item.label} · {item.enabled === false ? "Off" : "0"}</span
            >{/each}
        </div>
      </details>
    {/if}
    <small class="reward-reference">{reference}</small>
  </div>
{/if}
