const format = new Intl.NumberFormat(undefined, { maximumFractionDigits: 4 });

export function rewardNumber(value, signed = true) {
  if (!Number.isFinite(value)) return "—";
  if (!value) return "0";
  const absolute = Math.abs(value);
  return (value < 0 ? "−" : signed ? "+" : "") +
    (absolute < 0.001 ? Number(absolute.toPrecision(3)).toString() : format.format(absolute));
}

export function rewardWindow(step, first, last) {
  const start = Math.max(first, Math.min(last - 40, step - 20));
  return { first: start, last: Math.min(last, start + 40) };
}

export function rewardHint(lane) {
  if (lane.id === "net") return "Per step";
  if (lane.id === "time_penalty") return "Every step";
  if (lane.unit && lane.id === "death_penalty") return rewardNumber(-lane.unit) + " per life lost";
  if (lane.unit && lane.id === "progress_reward") return rewardNumber(lane.unit) + " per new pixel";
  if (lane.id === "clip_adjustment") return "After scaling";
  return "";
}

export function rewardOutcome(point, summary, contract) {
  const labels = [];
  if (point?.events?.includes("level_change")) labels.push("Level cleared");
  else if (point?.outcome === "success") labels.push("Success");
  else if (point?.outcome === "failure") labels.push("Failure");
  const rate = contract?.mario?.death_penalty;
  const raw = summary?.entries?.death_penalty?.raw;
  if (rate > 0 && summary?.status === "available" && Number.isFinite(raw)) {
    const count = -raw / rate;
    if (count >= 0 && Math.abs(count - Math.round(count)) < 1e-5) {
      labels.push(Math.round(count) === 1 ? "1 life lost" : Math.round(count) + " lives lost");
    }
  }
  return labels.join(" · ");
}

// Keep the real step coordinates, including when a long overview only contains
// extrema. Two paths per lane avoid mounting thousands of SVG elements.
export function rewardPlot(timeline, width) {
  const { samples } = timeline;
  const first = samples[0].step, last = samples.at(-1).step;
  const spacing = width / (last - first + 1);
  const x = step => (step - first + 0.5) * spacing;
  const ticks = Math.min(width > 330 ? 5 : width > 150 ? 3 : 2, last - first + 1);
  const steps = Array.from({ length: ticks }, (_, i) =>
    first + Math.round(i * (last - first) / Math.max(1, ticks - 1)));
  const lanes = timeline.lanes.map(lane => {
    const net = lane.id === "net";
    const height = net ? 100 : 66;
    const empty = !lane.min && !lane.max;
    let { min, max } = lane;
    if (empty && lane.id === "death_penalty" && lane.unit > 0) min = -lane.unit;
    // Keep near-zero penalties visible in their own lane without colliding
    // with the zero tick on the composite axis.
    const span = max - min;
    const y = value => span ? height - 12 - (value - min) * (height - 24) / span : height / 2;
    const zero = y(0);
    const ticks = [0, ...[min, max].filter(v => Math.abs(y(v) - zero) >= 14)];
    if (net && max > 0 && zero - y(max) >= 48) ticks.push(max / 2);
    let gains = "", costs = "", line = "";
    for (const sample of samples) {
      const px = x(sample.step);
      const value = sample.values[lane.id] ?? 0;
      const gain = net ? sample.gain : value;
      const cost = net ? sample.cost : value;
      if (gain > 0) gains += `M${px} ${zero}V${y(gain)}`;
      if (cost < 0) costs += `M${px} ${zero}V${y(cost)}`;
      if (net) line += `${line ? "L" : "M"}${px} ${y(value)}`;
    }
    return { ...lane, height, ticks, y, empty, gains, costs, line, hint: rewardHint(lane) };
  });
  return { first, last, steps, x, spacing, lanes, sampled: samples.length < last - first + 1 };
}
