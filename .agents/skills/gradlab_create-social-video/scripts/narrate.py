# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "kokoro-onnx==0.6.1", "onnxruntime==1.32.0",
#   "numpy==2.5.5", "scipy==1.18.1", "soundfile==0.14.0",
# ]
# ///
"""Prepare a local Kokoro soundtrack and speech captions for a GradLab edit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample_poly, sosfilt

DEFAULT_VOICE = "am_michael"
MODEL = "kokoro-v1.0.onnx"
VOICES = "voices-v1.0.bin"
DIGESTS = {
    MODEL: "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    VOICES: "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
RATE = 48000


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def engine(directory):
    for name, expected in DIGESTS.items():
        if digest(directory / name) != expected:
            raise ValueError(f"Wrong SHA-256 for {name}")

    import onnxruntime as rt
    from kokoro_onnx import Kokoro

    options = rt.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = rt.InferenceSession(
        str(directory / MODEL), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return Kokoro.from_session(session, str(directory / VOICES))


def stamp(sample):
    seconds, ms = divmod(round(sample * 1000 / RATE), 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"00:{minutes:02d}:{seconds:02d},{ms:03d}"


def synthesize(tts, cue, voice, lang):
    text = cue["text"].strip()
    speed = cue.get("speed", 1.0)
    window = cue["end"] - cue["start"]
    if not text or not 0.5 <= speed <= 1.13 or not 0 <= cue.get("align", 0.25) <= 1:
        raise ValueError(f"Check text, speed and alignment at {cue['start']}s")
    for _ in range(3):
        x, rate = tts.create(text, voice=voice, lang=lang, speed=speed)
        if rate != 24000 or len(x) < 480 or not np.isfinite(x).all():
            raise ValueError("Invalid Kokoro audio")
        x = sosfilt(butter(2, 72, "highpass", fs=rate, output="sos"), x)
        active = np.flatnonzero(abs(x) > np.max(abs(x)) * 0.012)
        if not active.size:
            raise ValueError("Empty narration")
        x = x[max(0, active[0] - 720) : active[-1] + 2300]
        ratio = len(x) / rate / window
        if ratio <= 1:
            break
        speed = min(1.13, speed * ratio * 1.03)
    else:
        raise ValueError(f"Shorten the line at {cue['start']}s or widen its window")
    x[:240] *= np.linspace(0, 1, 240)
    x[-460:] *= np.linspace(1, 0, 460)
    x = resample_poly(x.astype(np.float32).astype(float), 2, 1)
    # Match the audition's level using active 20 ms blocks, preserving pauses.
    blocks = x[: len(x) // 960 * 960].reshape(-1, 960)
    rms = np.sqrt((blocks**2).mean(axis=-1))
    x *= 0.143 / np.sqrt((rms[rms > rms.max() * 0.08] ** 2).mean())
    return 0.82 * np.tanh(x / 0.82), speed


def narrate(tts, cues, duration, voice=DEFAULT_VOICE, lang="en-us"):
    if not cues or not 0 < duration <= 180:
        raise ValueError("Expected speech cues for a draft up to 180 seconds")
    solo = np.zeros(round(RATE * duration))
    gain = np.ones_like(solo)
    events = []
    captions = []
    previous = 0
    for i, cue in enumerate(cues):
        start, end = cue["start"], cue["end"]
        if not previous <= start < end <= duration:
            raise ValueError(f"Invalid or overlapping cue {i + 1}")
        x, speed = synthesize(tts, cue, voice, lang)
        a = round(RATE * (start + (end - start - len(x) / RATE) * cue.get("align", 0.25)))
        b = a + len(x)
        solo[a:b] = x
        gain[max(0, a - 3840) : b + 5280] = 0.51
        events.append({**cue, "speed": speed, "actual_start": a / RATE, "actual_end": b / RATE})
        captions.append(f"{i + 1}\n{stamp(a)} --> {stamp(b)}\n{cue.get('caption', cue['text'])}\n")
        previous = end
    return solo, uniform_filter1d(gain, size=8640), events, "\n".join(captions)


def main():
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cues", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--lang", default="en-us")
    parser.add_argument("--music", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh narration directory")
    spec = json.loads(args.cues.read_text())
    solo, gain, events, captions = narrate(
        engine(args.assets), spec["cues"], spec["duration"], args.voice, args.lang
    )
    mix = solo[:, None]
    if args.music:
        music, rate = sf.read(args.music, always_2d=True)
        if music.shape[1] > 2 or abs(len(music) / rate - spec["duration"]) > 1 / RATE:
            parser.error("Use a mono or stereo music bed matching the draft duration")
        music = resample_poly(music, RATE, rate, axis=0)[: len(solo)]
        if len(music) != len(solo):
            parser.error("Music bed is too short")
        mix = mix + music * gain[:, None] * 1.18
    args.output.mkdir()
    sf.write(args.output / "voice.flac", solo, RATE, subtype="PCM_24")
    (args.output / "voice.srt").write_text(captions)
    audio = args.output / "mix.wav"
    sf.write(audio, 0.95 * np.tanh(mix * 1.24 / 0.95), RATE, subtype="PCM_24")
    receipt = dict(
        voice=args.voice,
        lang=args.lang,
        assets=DIGESTS,
        cues=events,
        music_sha256=digest(args.music) if args.music else None,
        audio_sha256=digest(audio),
    )
    (args.output / "timing.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"audio": str(audio.resolve()), "audio_sha256": receipt["audio_sha256"]}))


if __name__ == "__main__":
    main()
