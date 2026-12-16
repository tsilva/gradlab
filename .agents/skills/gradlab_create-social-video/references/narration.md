# Narration

Use local Kokoro v1.0 Michael (`am_michael`, `en-us`) by default. Write conversational lines around the action. Speak numbers in words and let the picture carry most of the stats. Keep reactions after the event. Give the viewer time to hear a pause. Check how the voice pronounces button names. For example, say “jump button” if it reads “A” as an article, and keep the literal button label on screen.

## Prepare the mix

1. In a private working directory, write a cue sheet like the example below. Use seconds. Set `duration` to total edit frames divided by 60. Keep the cues ordered and non-overlapping. Optional `caption` gives the displayed wording. Optional `align` places the phrase within the available slack from 0 (early) to 1 (late). Start at normal speed. The helper retries up to 1.13×. If speech still runs long, shorten the line or widen the window.
2. Reuse verified `kokoro-v1.0.onnx` and `voices-v1.0.bin`, or fetch those two data files from the [model release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) into a scratch directory. Set `ASSETS` to that directory. The helper checks both SHA-256 digests before loading. Keep weights out of the repo and media package.
3. Run the command below from the repository root with `EDIT` set to the private edit directory. Omit `--music` for voice only. Otherwise use a music and effects bed of the same duration without prior speech. For a requested alternate Kokoro voice, pass `--voice` and the matching `--lang`. No hosted voice service is needed.

```json
{
  "duration": 7,
  "cues": [
    {"start": 0.1, "end": 2.9, "text": "Watch that last jump."},
    {"start": 3.2, "end": 6.8, "text": "Three attempts. Three different landings.", "align": 0.6}
  ]
}
```

```sh
uv run --no-project --python 3.12 --exclude-newer '24 hours' --no-build \
  .agents/skills/gradlab_create-social-video/scripts/narrate.py \
  "$EDIT/cues.json" "$EDIT/audio-v1" --assets "$ASSETS" --music "$EDIT/music-effects.wav"
```

4. Copy the printed `audio` and `audio_sha256` fields into the [render plan](edit-plan.md). Prefer a path relative to the plan when archiving. Keep `mix.wav`, the isolated `voice.flac`, `voice.srt`, the cue sheet and `timing.json`. Deliver speech captions separately from the renderer's title captions.
5. Listen to the finished mix. Check pronunciation, speech timing at each cut, and whether music obscures the words. Verify the voice ID and language in the timing record. Identify synthetic narration in the handoff.
