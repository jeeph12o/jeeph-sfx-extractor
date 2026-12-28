---
name: jeeph-sfx-extractor
description: Copy sound effects from a supplied local video or recording. Find candidate impacts, footsteps and whooshes, reduce overlapping dialogue or sustained background sound, cut WAV samples, build a searchable cue sheet and audition library, or retime extracted effects to animation frames offline.
---

# Extract recorded effects

Use a local source the user provides or selects from an authorized library. Keep media offline. Preserve originals. Ask for the source if missing. Use Python 3.10+, NumPy, FFmpeg and FFprobe on PATH. Resolve `scripts/extract.py` relative to this skill folder; write output in the user's project, outside the skill.

1. Inspect audio streams with `ffprobe -v error -show_streams -of json INPUT`. Prefer a dedicated effects track. `--track` counts audio streams from zero. For long recordings, use `--start 60 --end 90` to analyze only that span in seconds. Keep cut times on the original timeline. Decoding counts samples from the beginning for precision, so late scenes take longer to reach.
2. Run `python -B scripts/extract.py INPUT library/scene-scan --fps 24` with the target animation rate (including fractions like `24000/1001`). Omit fps to use average video fps or 24 for audio. Each run needs a fresh folder. For known timestamps go directly to step 3. Automatic detection finds energy rises; it can miss soft sounds, split a long effect or catch speech. Inspect the action near each candidate before naming it. Use `--help` to tune detection.
3. Copy `cues.csv` to a working CSV or create one with the four columns below. Keep only wanted events. Use seconds relative to the first video frame, or the audio start for audio-only files. Set the exclusive end after the decay. Anchor hits to contact, footsteps to the plant and whooshes to peak motion. Use simple descriptive labels. If the action is uncertain, keep the candidate label.

```csv
start_s,sync_s,end_s,label
0.48,0.501,0.75,footstep
1.23,1.36216667,1.50,whoosh
1.98,2.00,2.40,punch
```

4. Run `python -B scripts/extract.py INPUT library/scene-raw --cuts cuts.csv --fps 24`. For overlapping sound, repeat with the same cuts in a separate directory and add one mode:
   - `--mode surround`: drop center and LFE from labelled 5.1/7.1 tracks to reduce dialogue.
   - `--mode side`: subtract right from left in stereo to cancel centered material. Centered effects also disappear. Check for silence.
   - `--mode transient`: suppress sustained frequencies around sharp attacks. Try this for impacts over background music. It can shorten tails or damage soft sweeps.

5. Open the generated `index.html` offline. Search by label or `Frame 33`. The orange marker shows the sync point. Compare the WAVs against the source. Verify cue count, boundaries, peak levels and any bleed. Report what was measured and whether anyone listened. These are signal filters; overlapping sources can remain. Deliver the best takes, raw alternatives, `cues.csv` and the local audition page. Keep each folder intact. WAV output is 48 kHz, 24-bit mono or stereo; raw multichannel input is downmixed. Gain is reduced only for peaks above full scale.

For animation sync, `sync_frame` is zero-based and rounded. Use `sync_sample` for exact source timing, especially with variable frame rates. Place the WAV at `round(target_frame * 48000 / fps) - anchor_in_wav` samples relative to frame zero. Trim any negative pre-roll. Keep the decays and check the final render against picture.

For regression checks run `python -B scripts/test_extract.py` with the same interpreter.
