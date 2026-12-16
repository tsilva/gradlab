# Edit plan v1

Use Node.js 20 or later with FFmpeg (libx264) and ffprobe on PATH. The renderer needs no npm packages. For new narrated drafts, [prepare Michael's soundtrack](narration.md) first. The renderer only plays the audio supplied in the plan. Run from the repository root with an existing plan and a fresh output directory per invocation.

```sh
renderer=.agents/skills/gradlab_create-social-video/scripts/render.cjs
node "$renderer" plan.json frame-v1 --frame 30
node "$renderer" plan.json draft-v1
```

An example plan with placeholder hashes follows. Replace them using verified SHA-256 digests of the local files and checkpoint. Paths resolve relative to each plan file. The draft copy adjusts references to the original media and keeps the report alongside it. Preserve sources and relative paths when archiving.

```json
{
  "theme": "smb-nes-v2",
  "sources": {
    "early": {
      "video": "early.mp4",
      "video_sha256": "<replay digest>",
      "checkpoint_sha256": "<checkpoint digest>",
      "step": 8000000,
      "episode": "episode-01",
      "origin": "recorded",
      "trace": "early.csv",
      "trace_sha256": "<trace digest>"
    }
  },
  "clips": [
    {"source":"early","first":30,"last":89,"frames":120,"title":["THE FIRST","ATTEMPT"]},
    {"source":"early","first":89,"last":30,"frames":60,"title":["WATCH","AGAIN!"]},
    {"source":"early","first":30,"last":89,"frames":240,"title":["HALF","SPEED"]}
  ]
}
```

- Add a source per episode and switch source keys in the clip list. For a measured progress display add top-level `report` pointing to the discovery JSON and copy its `run_id`, `attempt_id`, `level` and `deck_sha256` into the plan. Each source step and checkpoint digest must match. The footer shows the clip's checkpoint, panel count and measured clear fractions through that checkpoint, positioned by training step. It never interpolates. Keep key results in the titles too if the footer may be covered by app controls.
- `smb-nes-v2` expects native 240 × 224 footage. `pixel-v1` fits other aspect ratios, without a controller. Use short constant-rate local 30 or 60 fps clips with known frame counts. Each input and each decoded RGB video must fit 256 MiB. Use short, provenance-preserving extracts for larger material. Source audio is muted. Optional `audio` and `audio_sha256` specify an approved pre-mixed local soundtrack, padded or cut to length.
- For fresh NES captures, set top-level `"continuousPlayfield": true` so both title lines stay above the HUD and high jumps remain intact throughout the edit. The renderer defaults to this layout for captures with `actions_sha256`. Older sources retain the split layout unless explicitly enabled.
- Clip bounds are inclusive zero-based source frames. Descending bounds rewind and equal bounds freeze. Output `frames` counts 60 fps frames, up to 10,800 per draft. Two uppercase title lines support letters, digits, spaces and `!?.-,+%/`. Aim for 12 characters per line. The exported SRT mirrors titles, not a speech transcript.
- Omit trace, trace_sha256 and origin together without reliable controls. Otherwise origin is `recorded` or `reconstructed`. Supply simple unquoted CSV with header `source_frame,seconds,action_id,buttons`, then `0,0,,reset`, then one row per resulting source frame such as `1,0.033333,4,right a b`. Use the actual submitted ID. Supported labels are `noop` or space-separated lowercase horizontal direction, a, b in that order. Validate the mapping against the recipe before use. The renderer checks continuity and consistency, not that the recording came from the claimed policy.
- Each fresh folder receives a plan copy, optional report copy, titles.srt, frame-map.csv, and either frame.png or a 1080 × 1920 60 fps draft.mp4. Only a successful encode and probe writes receipt.json. Treat a directory without a receipt as incomplete.
