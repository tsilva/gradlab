<script lang="ts">
  import {
    number as n,
    percent,
    simulation,
  } from "../../src/gradlab/web_player/panels/ppo.js";
  let { data, episode }: { data: any; episode: string } = $props();
  let trial = $state<{ episode: string; step: number; ratio: number } | null>(
    null,
  );
  let sim = $derived(
    simulation(
      data.probability,
      data.clip_range,
      data.advantage,
      trial && trial.step === data.step && trial.episode === episode
        ? trial.ratio
        : 1,
    ),
  );
  let estimated = $derived(data.status === "estimated");
  let sign = $derived(
    data.advantage > 0 ? "up" : data.advantage < 0 ? "down" : "",
  );
</script>

<div class="ppo {sign}">
  <div class="row meta">
    <strong
      >{data.action}
      {#if Number.isFinite(data.probability)}· {percent(
          data.probability,
        )}{/if}</strong
    >
    <span>Step {data.step} · Reward {n(data.reward, true)}</span>
  </div>
  {#if data.pending}
    <div class="row">Critic prediction <b>{n(data.value)}</b></div>
    <div class="meta">
      Pause and rewind to estimate advantage. Use Run to failure to stop
      at a failure or the end of the episode.
    </div>
  {:else}
    <div class="comparison">
      {#each data.bars as bar, i}
        <span>{i ? data.returnLabel : "Critic prediction"}</span>
        <div class="track">
          <i
            class:actual={i === 1}
            style:left={bar.left + "%"}
            style:width={bar.width + "%"}
          ></i>
        </div>
        <b>{n(bar.value)}</b>
      {/each}
    </div>
    <div class="row meta">
      <span
        >{data.gap > 0
          ? "Above prediction"
          : data.gap < 0
            ? "Below prediction"
            : "Matched prediction"}</span
      >
      <b>{n(data.gap, true)}</b>
    </div>
    <div class="row signal">
      <strong>{estimated ? "Estimated GAE" : "Raw advantage · GAE"}</strong>
      <b>{n(data.advantage, true)}</b>
    </div>
    <div class="row meta">
      <span class="direction"
        >{data.advantage > 0
          ? "↑ Favor action"
          : data.advantage < 0
            ? "↓ Discourage action"
            : "Neutral"}</span
      >
      <span>Critic target <b>{n(data.target)}</b></span>
    </div>
    {#if estimated}
      <div class="meta">
        Provisional · uses V at step {data.last_reward_step + 1}.
      </div>
    {:else if data.status === "truncated"}
      <div class="meta">Truncated · final bootstrap {n(data.bootstrap)}.</div>
    {/if}

    {#if sim}
      <div class="experiment">
        <label class="row">
          <span>Simulated probability</span>
          <b>{percent(sim.probability)} · {n(sim.ratio)}×</b>
          <input
            type="range"
            min="0"
            max={sim.max}
            step="any"
            aria-label="Simulated action probability"
            aria-valuetext={percent(sim.probability)}
            value={sim.ratio}
            oninput={(event) =>
              (trial = {
                episode,
                step: data.step,
                ratio: event.currentTarget.valueAsNumber,
              })}
          />
        </label>
        <div class="band" aria-hidden="true">
          <i
            style:left={(100 * sim.lower) / sim.max + "%"}
            style:width={(100 * (sim.upper - sim.lower)) / sim.max + "%"}
          ></i>
          <span style:left={100 / sim.max + "%"}></span>
        </div>
        <div class="row meta">
          <span
            >Clip band {percent(sim.lower * data.probability)} to {percent(
              Math.min(1, sim.upper * data.probability),
            )}</span
          >
          <button
            type="button"
            disabled={sim.ratio === 1}
            onclick={() => (trial = null)}>Reset</button
          >
        </div>
        <div class="row">
          <span>{sim.effect}</span><b aria-live="polite"
            >Objective {n(sim.objective, true)}</b
          >
        </div>
      </div>
    {:else}
      <div class="meta">
        {data.clip_range == null
          ? "Clip range unavailable."
          : "Simulation requires a recorded categorical action probability."}
      </div>
    {/if}
    <details>
      <summary>Show calculation</summary>
      <div class="calc">
        <div class="meta">
          γ {n(data.gamma)} · λ {n(data.gae_lambda)} · Steps {data.step} to {data.last_reward_step}
        </div>
        <div class="row">
          Return <b
            >{n(data.reward)} + {n(data.gamma)} × ({n(data.next_return)}) ≈ {n(
              data.return_to_go,
            )}</b
          >
        </div>
        <div class="row">
          One-step error δ <b
            >{n(data.reward)} + {n(data.gamma)} × ({n(data.next_value)}) − ({n(
              data.value,
            )}) ≈ {n(data.delta)}</b
          >
        </div>
        <div class="row">
          Advantage <b
            >{n(data.delta)} + {n(data.gamma)} × {n(data.gae_lambda)} × ({n(
              data.next_advantage,
            )}) ≈ {n(data.advantage)}</b
          >
        </div>
        <div class="row">
          Critic target <b
            >{n(data.value)} + ({n(data.advantage)}) ≈ {n(data.target)}</b
          >
        </div>
        <div class="row">
          Value loss at original prediction <b
            >({n(data.target)} − {n(data.value)})² ≈ {n(data.advantage ** 2)}</b
          >
        </div>
        {#if sim}
          <div class="meta">
            Simulated update · ε {n(data.clip_range)} · Single sample
          </div>
          <div class="row">
            Ratio <b
              >{percent(sim.probability)} ÷ {percent(data.probability)} ≈ {n(
                sim.ratio,
              )}</b
            >
          </div>
          <div class="row">
            Unclipped <b
              >{n(sim.ratio)} × ({n(data.advantage)}) ≈ {n(sim.raw)}</b
            >
          </div>
          <div class="row">
            Clipped <b
              >{n(sim.clipped)} × ({n(data.advantage)}) ≈ {n(sim.limited)}</b
            >
          </div>
          <div class="row">
            Objective · lower term <b>{n(sim.objective, true)}</b>
          </div>
          <div class="row">Policy loss <b>{n(sim.loss, true)}</b></div>
        {/if}
        <div class="meta">
          Uses the recorded episode and raw GAE. Training can use shorter
          rollouts and normalize advantages across samples. The original
          optimizer update is unavailable.
        </div>
      </div>
    </details>
  {/if}
</div>
