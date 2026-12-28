# Jeeph SFX Extractor

Offline sound-effect extraction for animation and video. This is an optional add-on to [Jeeph Packs](https://github.com/jeeph12o/jeeph-packs). It does not modify the core animation skills.

## Install

Copy `skills/jeeph-sfx-extractor/` into a project `.opencode/skills/` folder, or into `~/.config/opencode/skills/` for all projects. Keep `scripts/` and `references/` inside the skill folder. Reload OpenCode.

The skill requires Python 3.10+, NumPy, FFmpeg and FFprobe. It reads supplied local media, preserves originals, creates WAV cues and an offline audition page. It does not upload media.

```text
@jeeph-sfx-extractor Extract footsteps and impact sounds from this local video.
Keep the source audio unchanged. My animation is 24 fps.
```

Run the synthetic regression tests from the skill folder:

```text
python -B scripts/test_extract.py
```

See [`SKILL.md`](skills/jeeph-sfx-extractor/SKILL.md) for the complete workflow and privacy limits.
