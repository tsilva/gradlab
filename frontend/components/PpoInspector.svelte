<script lang="ts">
  import Panel from "./Panel.svelte";
  import PpoDecision from "./PpoDecision.svelte";
  import { ppoDecision } from "../../src/gradlab/web_player/panels/ppo.js";

  let { definition } = $props();
  let snapshot = $state.raw<any>(null);
  let data = $derived<any>(ppoDecision(snapshot));

  export function render(next: any) {
    snapshot = next;
  }
</script>

<Panel {definition} className="ppo-panel">
  {#if data.message}
    <div class="widget-empty">{data.message}</div>
  {:else}
    <PpoDecision {data} episode={snapshot.trajectory?.episode_id} />
  {/if}
</Panel>
