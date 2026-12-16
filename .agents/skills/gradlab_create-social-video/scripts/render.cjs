const fs = require("node:fs"),
  path = require("node:path");
const { createHash } = require("node:crypto");
const { execFileSync, spawn } = require("node:child_process");
const { pipeline } = require("node:stream/promises");
const layout = require("./layout.cjs");
const assert = require("node:assert/strict");
const [file, dir, flag, frame, ...extra] = process.argv.slice(2);
const natural = (n) => Number.isSafeInteger(n) && n >= 0;
const hash = (data) => createHash("sha256").update(data).digest("hex");
const read = (p) => fs.readFileSync(p);
const json = (p) => JSON.parse(read(p));
const limit = 256 * 1024 * 1024;
function resolve(name) {
  const p = path.resolve(path.dirname(file), name);
  assert(
    fs.statSync(p).isFile() && fs.statSync(p).size <= limit,
    "Expected local file up to 256 MiB",
  );
  return p;
}
function probe(p) {
  const metadata = execFileSync("ffprobe", [
    "-v",
    "error",
    "-protocol_whitelist",
    "file",
    "-select_streams",
    "v:0",
    "-show_entries",
    "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate",
    "-of",
    "json",
    p,
  ]);
  return JSON.parse(metadata).streams[0];
}
function parseInputs(src, n, fps) {
  if (!src.trace) {
    assert(!src.origin && !src.trace_sha256, "Missing trace");
    return null;
  }
  assert(
    ["recorded", "reconstructed"].includes(src.origin),
    "Specify input provenance",
  );
  const raw = read(resolve(src.trace));
  assert.equal(hash(raw), src.trace_sha256, "Input digest");
  const [header, ...lines] = raw.toString().trim().split(/\r?\n/);
  assert.equal(header, "source_frame,seconds,action_id,buttons");
  assert.equal(lines.length, n, "Trace length");
  const actions = new Map();
  return lines.map((line, i) => {
    const fields = line.split(",");
    const [index, time, id, label] = fields;
    assert(
      fields.length === 4 &&
        index === String(i) &&
        time !== "" &&
        Math.abs(Number(time) - i / fps) < 0.0001,
      "Trace timing at frame " + i,
    );
    if (i === 0)
      assert(id === "" && label === "reset", "Expected reset at frame zero");
    else {
      assert(
        /^\d+$/.test(id) &&
          /^(noop|left|right|a|b|a b|left a|left b|left a b|right a|right b|right a b)$/.test(
            label,
          ),
        "Unsupported action at " + i,
      );
      if (actions.has(id))
        assert.equal(label, actions.get(id), "Inconsistent action map");
      actions.set(id, label);
    }
    return { id, label };
  });
}
function timestamp(frames) {
  return new Date(Math.round((frames * 1000) / 60))
    .toISOString()
    .slice(11, 23)
    .replace(".", ",");
}
async function main() {
  assert(
    file &&
      dir &&
      (!flag || (flag === "--frame" && natural(Number(frame)))) &&
      !extra.length,
    "render.cjs PLAN NEW_DIRECTORY [--frame N]",
  );
  const planBytes = read(file),
    plan = JSON.parse(planBytes),
    { theme, clips } = plan;
  assert(
    ["smb-nes-v2", "pixel-v1"].includes(theme) &&
      Array.isArray(clips) &&
      clips.length,
    "Invalid theme or clips",
  );
  assert(
    plan.continuousPlayfield === undefined || typeof plan.continuousPlayfield === "boolean",
    "Invalid continuousPlayfield",
  );
  const report = plan.report ? json(resolve(plan.report)) : null;
  const points = report?.eval ?? [];
  if (plan.report) {
    assert(
      report?.schema === "gradlab.stories.v1" && points.length,
      "Need evaluation rows",
    );
    for (const k of ["run_id", "attempt_id", "level", "deck_sha256"])
      assert(plan[k] && plan[k] === report[k], "Mismatched " + k);
    points.forEach((p, i) =>
      assert(
        natural(p.step) &&
          (!i || p.step > points[i - 1].step) &&
          natural(p.clears) &&
          p.clears <= p.episodes &&
          natural(p.episodes) &&
          p.episodes > 0 &&
          p.episodes === points[0].episodes,
        "Invalid series",
      ),
    );
  }
  const sources = new Map();
  const timeline = [],
    subtitles = [];
  for (const clip of clips) {
    const { source, first, last, frames, title } = clip;
    assert(
      /^[a-zA-Z0-9_-]+$/.test(source) && Object.hasOwn(plan.sources, source),
      "Unknown source",
    );
    const src = plan.sources[source];
    if (!sources.has(source)) {
      assert(
        natural(src.step) &&
          /^[a-f0-9]{64}$/.test(src.checkpoint_sha256) &&
          typeof src.episode === "string" &&
          src.episode.trim(),
        "Missing source provenance",
      );
      if (report)
        assert(
          points.some(
            (p) =>
              p.step === src.step &&
              p.checkpoint_sha256 === src.checkpoint_sha256,
          ),
          "Checkpoint not in report",
        );
      const video = resolve(src.video);
      assert.equal(hash(read(video)), src.video_sha256, "Replay digest");
      const info = probe(video),
        n = Number(info.nb_frames),
        size = info.width * info.height * 3;
      assert(
        natural(n) && n && size * n <= limit && size > 0,
        "Expected short native replay with frame count",
      );
      if (theme === "smb-nes-v2")
        assert(
          info.width === 240 && info.height === 224,
          "Expected 240x224 SMB footage",
        );
      assert(
        ["30/1", "60/1"].includes(info.avg_frame_rate) &&
          info.avg_frame_rate === info.r_frame_rate,
        "Use a constant 30 or 60 fps replay",
      );
      const trace = parseInputs(src, n, parseInt(info.avg_frame_rate, 10));
      sources.set(source, { video, n, size, info, trace });
    }
    assert(
      natural(first) &&
        natural(last) &&
        Math.max(first, last) < sources.get(source).n &&
        natural(frames) &&
        frames > 0 &&
        timeline.length + frames <= 10800,
      "Invalid range or over 180 seconds",
    );
    assert(
      Array.isArray(title) &&
        title.length === 2 &&
        title.every((t) => typeof t === "string"),
      "Need two title lines",
    );
    const start = timeline.length;
    subtitles.push(
      [
        subtitles.length + 1,
        timestamp(start) + " --> " + timestamp(start + frames),
        ...title,
        "",
      ].join("\n"),
    );
    for (let i = 0; i < frames; i++) {
      const span = Math.abs(last - first);
      const offset =
        frames === 1
          ? 0
          : frames <= span
            ? Math.round((i * span) / (frames - 1))
            : Math.floor((i * (span + 1)) / frames);
      const index = first + Math.sign(last - first) * offset;
      timeline.push({ source, index, title });
    }
  }
  if (flag) assert(Number(frame) < timeline.length, "Frame out of bounds");
  const audio = plan.audio ? resolve(plan.audio) : null;
  if (audio) assert.equal(hash(read(audio)), plan.audio_sha256, "Audio digest");
  fs.mkdirSync(dir);
  const save = (name, data) =>
    fs.writeFileSync(path.join(dir, name), data, { flag: "wx" });
  // Keep the copied plan runnable relative to its own directory.
  const archived = structuredClone(plan);
  const relative = (name) => path.relative(dir, resolve(name));
  for (const source of sources.keys()) {
    const src = archived.sources[source];
    src.video = relative(src.video);
    if (src.trace) src.trace = relative(src.trace);
  }
  if (audio) archived.audio = relative(plan.audio);
  if (report) {
    archived.report = "stories.json";
    save(archived.report, JSON.stringify(report, null, 2) + "\n");
  }
  const archivedBytes = JSON.stringify(archived, null, 2) + "\n";
  save("plan.json", archivedBytes);
  save("titles.srt", subtitles.join("\n"));
  save(
    "frame-map.csv",
    "frame,source,source_frame,action_id,buttons\n" +
      timeline
        .map(({ source, index }, i) => {
          const input = sources.get(source).trace?.[index];
          return [i, source, index, input?.id, input?.label].join(",");
        })
        .join("\n") +
      "\n",
  );
  function* frames() {
    let current, rgb;
    for (const { source, index, title } of flag
      ? [timeline[+frame]]
      : timeline) {
      const { video, info, n, size, trace } = sources.get(source);
      if (current !== source) {
        rgb = execFileSync(
          "ffmpeg",
          [
            "-v",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "file",
            "-noautorotate",
            "-i",
            video,
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
          ],
          { maxBuffer: limit },
        );
        assert.equal(rgb.length, size * n, "Decoded frame count");
        current = source;
      }
      const src = plan.sources[source];
      const pixels = rgb.subarray(index * size, (index + 1) * size);
      yield Buffer.from(
        layout(
          pixels,
          info.width,
          info.height,
          title,
          trace?.[index].label ?? null,
          theme,
          src.step,
          points,
          theme === "smb-nes-v2" && (plan.continuousPlayfield ?? !!src.actions_sha256),
        ),
      );
    }
  }
  const output = path.resolve(dir, flag ? "frame.png" : "draft.mp4");
  const args = [
    "-v",
    "error",
    "-n",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgb24",
    "-s",
    "1080x1920",
    "-r",
    "60",
    "-i",
    "pipe:0",
  ];
  if (flag) args.push("-frames:v", "1", "-update", "1");
  else {
    if (audio)
      args.push(
        "-protocol_whitelist",
        "file",
        "-i",
        audio,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-af",
        "apad",
        "-shortest",
        "-c:a",
        "aac",
      );
    args.push(
      "-c:v",
      "libx264",
      "-threads",
      "3",
      "-preset",
      "veryfast",
      "-crf",
      "17",
      "-pix_fmt",
      "yuv420p",
      "-movflags",
      "+faststart",
    );
  }
  const proc = spawn("ffmpeg", [...args, output], {
    stdio: ["pipe", "ignore", "inherit"],
  });
  const done = new Promise((res, rej) => {
    proc.on("error", rej);
    proc.on("close", (code) =>
      code === 0 ? res() : rej(Error("Encoder failed " + code)),
    );
  });
  try {
    await Promise.all([done, pipeline(frames(), proc.stdin)]);
  } finally {
    proc.stdin.destroy();
    await done.catch(() => {});
  }
  const info = probe(output);
  assert(info.width === 1080 && info.height === 1920, "Output dimensions");
  if (!flag)
    assert(
      info.avg_frame_rate === "60/1" &&
        Number(info.nb_frames) === timeline.length,
      "Output timing",
    );
  const receipt = {
    private_draft: true,
    preview_frame: flag ? Number(frame) : null,
    info,
    sha256: hash(read(output)),
    plan_sha256: hash(archivedBytes),
    source_plan_sha256: hash(planBytes),
    plan_source: path.resolve(file),
    renderer_sha256: hash(
      Buffer.concat([read(__filename), read(require.resolve("./layout.cjs"))]),
    ),
  };
  save("receipt.json", JSON.stringify(receipt, null, 2) + "\n");
  console.log(output);
}
main().catch((e) => {
  console.error(e.message);
  process.exitCode = 1;
});
