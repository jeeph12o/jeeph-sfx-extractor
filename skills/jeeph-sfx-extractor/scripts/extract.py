"""Offline sound effect cuts and cue sheets. All positions use 48 kHz samples."""
import argparse
import csv
from fractions import Fraction
from html import escape
import json
from pathlib import Path
import re
import subprocess
import sys
import wave

import numpy as np

RATE = 48000
HOP = 480


def run(*args):
    return subprocess.check_output(args, stdin=subprocess.DEVNULL)


def decode(source, track, mode, start=None, end=None):
    path = str(source.resolve(strict=True))
    info = json.loads(run('ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe',
                          '-show_streams', '-show_format', '-of', 'json', path))
    audio = [s for s in info['streams'] if s['codec_type'] == 'audio']
    if not 0 <= track < len(audio):
        raise ValueError(f'Audio track {track} unavailable ({len(audio)} found)')
    stream = audio[track]
    video = next((s for s in info['streams'] if s['codec_type'] == 'video'
                  and not s.get('disposition', {}).get('attached_pic')), {})
    origin = info['format'].get('start_time', '0')
    offset = round((Fraction(stream.get('start_time', origin)) -
                    Fraction(video.get('start_time', origin))) * RATE) if video else 0
    channels = min(stream['channels'], 2)
    # Count decoded samples after resampling. Seeking by container timestamps can
    # shift cuts on files with codec priming or a delayed audio stream.
    first = max(0, round(start * RATE) - offset) if start is not None else 0
    stop = round(end * RATE) - offset if end is not None else None
    if stop is not None and stop <= first:
        raise ValueError('Scene ends before the selected audio starts')
    filters = []
    if mode == 'surround':
        layout = stream.get('channel_layout', '')
        if layout not in ('5.1', '5.1(side)', '7.1'):
            raise ValueError('surround requires a labelled 5.1 or 7.1 mix')
        back = 'BL' if layout == '5.1' else 'SL'
        left = 'FL+' + back + ('+BL' if layout == '7.1' else '')
        filters.append('pan=stereo|FL<' + left + '|FR<' + left.replace('L', 'R'))
    if mode == 'side' and stream['channels'] != 2:
        raise ValueError('side requires stereo')
    if first or stop is not None:
        filters.extend([f'aresample={RATE}', f'atrim=start_sample={first}' +
                        (f':end_sample={stop}' if stop is not None else '')])
        offset += first
    options = ['-af', ','.join(filters)] if filters else []
    raw = run('ffmpeg', '-v', 'error', '-nostdin', '-xerror', '-protocol_whitelist', 'file,pipe',
              '-i', path, '-map', f'0:a:{track}', *options, '-ac', str(channels),
              '-ar', str(RATE), '-f', 'f32le', 'pipe:1')
    x = np.frombuffer(raw, '<f4').reshape(-1, channels)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('No usable audio samples')
    if mode == 'side':
        x = (x[:, :1] - x[:, 1:]) * .5
    if mode == 'transient':
        x = transient(x)
    return x, offset, video.get('avg_frame_rate', '0/0')


def transient(x):
    # Rolling median per frequency estimates sustained content around each attack.
    n, hop = 2048, 512
    window = np.hanning(n).astype('f')
    padded = np.pad(x, ((n, n), (0, 0)))
    out = np.zeros_like(padded)
    frames = np.lib.stride_tricks.sliding_window_view(padded, n, axis=0)[::hop]
    for start in range(0, len(frames), 128):
        a, b = max(0, start-15), min(len(frames), start+128+15)
        spec = np.fft.rfft(frames[a:b] * window)
        power = np.mean(abs(spec)**2, axis=1)
        bands = np.lib.stride_tricks.sliding_window_view(np.pad(power, ((15,15),(0,0)), 'edge'), 31, axis=0)
        background = np.median(bands, axis=-1)
        mask = .06 + .94 * np.clip(1 - 1.7*background/(power+1e-12), 0, 1)
        blocks = np.fft.irfft(spec * mask[:, None, :]) * window / 1.5
        for i in range(start, min(start+128, b)):
            out[i*hop:i*hop+n] += blocks[i-a].T
    return out[n:n+len(x)]


def detect(x, threshold, gap):
    # 10 ms blocks. Compare each rise with its preceding 120 ms of room tone.
    blocks = np.pad(x, ((0, -len(x) % HOP), (0, 0))).reshape(-1, HOP, x.shape[1])
    db = 10*np.log10(np.mean(blocks**2, axis=(1,2)) + 1e-12)
    history = np.lib.stride_tricks.sliding_window_view(np.pad(db, (12,0), constant_values=-120), 13)
    floor = max(-78, float(db.max())-44)
    rises = db - np.median(history[:, :-1], axis=1)
    hits = []
    for i in np.flatnonzero((db > floor) & (rises >= threshold)):
        if hits and i < hits[-1] + gap:
            continue
        if i and db[i] < db[i-1]+1:
            continue
        hits.append(int(i))
    for k, i in enumerate(hits):
        limit = hits[k+1]*HOP if k+1 < len(hits) else len(x)
        end = min(limit, (i+80)*HOP)
        # Stop after a quiet tail so a soft lead-in to the next cue stays separate.
        for j in range(i+5, end//HOP-4):
            if db[j:j+5].max() < floor:
                end = (j+3)*HOP
                break
        peak = np.max(abs(blocks[i]))
        sync = i*HOP + int(np.argmax(np.max(abs(blocks[i]), axis=1) >= peak*.15))
        yield max(0, (i-8)*HOP), sync, end, 'candidate'


def read_cuts(path, offset, length):
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            a, s, b = [round(Fraction(row[key])*RATE)-offset for key in ('start_s','sync_s','end_s')]
            if not 0 <= a <= s < b <= length:
                raise ValueError(f'Invalid or out-of-range cut: {row}')
            yield a, s, b, row['label'].strip() or 'effect'


def write_wav(path, data):
    samples = np.clip(np.rint(data.astype('d') * 8388608), -8388608, 8388607).astype('<i4')
    with wave.open(str(path), 'wb') as f:
        f.setparams((data.shape[1], 3, RATE, 0, 'NONE', ''))
        f.writeframes(samples.view('u1').reshape(-1,4)[:, :3].tobytes())
    with wave.open(str(path)) as f:
        if f.getnframes() != len(data):
            raise ValueError('Truncated WAV: ' + str(path))


def preview(row, clip):
    # Draw the actual waveform envelope with a vertical line at the sync sample.
    signal = np.max(np.abs(clip), axis=1)
    edges = np.linspace(0, len(signal), min(len(signal), 192), endpoint=False, dtype=int)
    heights = np.maximum.reduceat(signal, edges)
    heights *= 23 / max(float(heights.max()), 1e-8)
    bars = ''.join(f'M{i+.5} {24-h:.1f}V{24+h:.1f}' for i, h in enumerate(heights))
    anchor = row['anchor_in_wav'] * len(heights) / len(signal)
    label = escape(row['label'])
    name = row['file']
    return f'''<article>
      <div><strong>{label}</strong>
      <small>Frame {row['sync_frame']} &middot; {float(row['sync_s']):.4f} s</small></div>
      <div><svg viewBox="0 0 {len(heights)} 48" preserveAspectRatio="none" aria-hidden="true">
        <path stroke="#69d8c4" stroke-width=".72" d="{bars}"/>
        <path stroke="#ffb462" stroke-width="1.5" d="M{anchor:.3f} 0V48"/></svg>
      <small>{len(clip)/RATE:.3f} s &middot; {row['peak_dbfs']:.2f} dBFS</small></div>
      <audio controls preload="none" aria-label="Play {label}" src="{name}"></audio>
      <a href="{name}" download aria-label="Save {label} as WAV">WAV &darr;</a>
    </article>'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path, help='new library folder')
    p.add_argument('--cuts', type=Path, help='CSV: start_s,sync_s,end_s,label; video-relative seconds')
    p.add_argument('--mode', choices=['raw','side','surround','transient'], default='raw')
    p.add_argument('--track', type=int, default=0, help='zero-based audio stream')
    p.add_argument('--fps', type=Fraction, help='target timeline fps, e.g. 24000/1001')
    p.add_argument('--start', type=Fraction, help='scene start in seconds on the source timeline')
    p.add_argument('--end', type=Fraction, help='exclusive scene end in source seconds')
    p.add_argument('--rise-db', type=float, default=9, help='automatic detection threshold')
    p.add_argument('--gap-ms', type=int, default=160, help='minimum interval between detections')
    args = p.parse_args()
    if args.output.exists() or args.gap_ms < 10 or not 0 < args.rise_db < 120:
        p.error('Choose a new output directory, gap >= 10 ms and rise between 0 and 120 dB')
    x, offset, rate = decode(args.source, args.track, args.mode, args.start, args.end)
    fps = args.fps if args.fps is not None else Fraction(rate if rate not in ('0/0','0/1') else '24')
    if fps <= 0:
        p.error('Choose a positive frame rate')
    cuts = list(read_cuts(args.cuts, offset, len(x)) if args.cuts else
                detect(x, args.rise_db, (args.gap_ms+9)//10))
    if not cuts:
        p.error('No cues found. Check the track, lower --rise-db or supply --cuts.')
    rows = []
    html = [f'<h1>{escape(args.source.name)}</h1>',
            f'<p>Track {args.track} &middot; {args.mode} &middot; {fps} fps &middot; 48 kHz / 24-bit</p>',
            '<div class="tools"><input type="search" aria-label="Filter clips" placeholder="Search by label or frame">'
            f'<output aria-live="polite">{len(cuts)} of {len(cuts)}</output>'
            '<a href="cues.csv" download>Cue sheet &darr;</a></div>']
    template = Path(__file__).with_name('library.html').read_text(encoding='utf8')
    args.output.mkdir(parents=True)
    for i, (a,s,b,label) in enumerate(cuts,1):
        slug = re.sub('[^a-z0-9_-]+','-',label.lower()).strip('-')[:48] or 'effect'
        name = f'{i:04}_{slug}.wav'
        clip = x[a:b]
        peak = float(np.max(abs(clip)))
        gain = 1 if peak <= 1 else .98/peak
        write_wav(args.output/name, clip*gain)
        frame = round(Fraction(s+offset, RATE)*fps)
        def seconds(j): return f'{(j+offset)/RATE:.8f}'
        rows.append(dict(start_s=seconds(a),sync_s=seconds(s),end_s=seconds(b),label=label,
                         file=name,source=args.source.name,track=args.track,mode=args.mode,
                         fps=str(fps),sync_frame=frame,sync_sample=s+offset,anchor_in_wav=s-a,
                         samples=b-a,gain=gain,peak_dbfs=round(20*np.log10(max(1e-8,peak*gain)),2)))
        html.append(preview(rows[-1], clip))
    with (args.output/'cues.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output/'index.html').write_text(template.replace('<!-- library -->', '\n'.join(html)), encoding='utf8')
    print(f'{len(rows)} WAVs in {args.output}; {fps} fps; first sample {offset}; mode {args.mode}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Extraction failed: {exc}')
