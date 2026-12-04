"""Which audio Keysh listens to: the same excerpts it was trained on.

Keysh was trained on (and is scored with) up to four 30-second excerpts per song: the first 30 s and the last 30 s of
the music, plus two 30-second excerpts centred at one third and two thirds of the way through, with overlapping
excerpts merged (a song of 60 s or less is one excerpt). "The music" starts at the first sample and ends at the last
sample louder than -60 dBFS, found in 5-second steps, so leading and trailing silence is skipped. Excerpts are mono:
the mean of the first two channels (a mono file is used as is).

This is a port of the lpm analyzer (speed_options.read_audio with k = 2), kept identical so Keysh's published scores
apply; tests/check_equivalence.py checks it against the analyzer.
"""
import numpy as np

SILENCE_DB = -60.0
STEP_S = 5
EXCERPT_S = 30
MIDDLE = 2            # excerpts between the opening and the close


def spans(start, end, k=MIDDLE):
    """Excerpt intervals in seconds, overlaps merged (short songs are never read twice)."""
    length = end - start
    if length <= 2 * EXCERPT_S:
        return [(start, end)]
    out = [(start, start + EXCERPT_S), (end - EXCERPT_S, end)]
    for i in range(1, k + 1):
        centre = start + EXCERPT_S + (length - 2 * EXCERPT_S) * i / (k + 1)
        out.append((max(start, centre - EXCERPT_S / 2), min(end, centre + EXCERPT_S / 2)))
    merged = []
    for a, b in sorted(out):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def decodable_frames(f):
    """Frames a soundfile handle really decodes. libsndfile estimates the length of a constant-bitrate MP3 without a
    length header from the file size, so a large embedded cover image can count as audio. The count is trusted when
    its last second decodes in full; otherwise the file is decoded once to count. The handle is left at frame 0."""
    n, sr = len(f), f.samplerate
    if n <= 0:
        return n
    probe = min(n, sr)
    try:
        f.seek(n - probe)
        if len(f.read(probe, dtype='float32', always_2d=True)) == probe:
            f.seek(0)
            return n
    except (RuntimeError, ValueError):
        pass
    f.seek(0)
    count = 0
    while True:
        b = f.read(1 << 17, dtype='float32', always_2d=True)
        if not len(b):
            break
        count += len(b)
    f.seek(0)
    return count


def excerpts(path):
    """-> (list of mono float32 excerpts in file order, sample rate). Raises ValueError for an empty file."""
    import soundfile as sf
    with sf.SoundFile(str(path)) as f:
        sr, frames = f.samplerate, decodable_frames(f)
        if frames == 0:
            raise ValueError('empty audio')

        def read(a, b):
            f.seek(a)
            return f.read(b - a, dtype='float32', always_2d=True)

        thr = 10 ** (SILENCE_DB / 20)
        step = STEP_S * sr
        start = end = None
        for a in range(0, frames, step):
            x = read(a, min(frames, a + step))[:, :2].mean(1)
            nz = np.flatnonzero(np.abs(x) > thr)
            if len(nz):
                start = (a + int(nz[0])) / sr
                break
        if start is None:                                  # all silent: use the whole file
            start, end = 0.0, frames / sr
        else:
            for b in range(frames, 0, -step):
                a = max(0, b - step)
                x = read(a, b)[:, :2].mean(1)
                nz = np.flatnonzero(np.abs(x) > thr)
                if len(nz):
                    end = (a + int(nz[-1]) + 1) / sr
                    break
        out = []
        for a, b in spans(start, end):
            x = read(round(a * sr), round(b * sr))
            x = np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]
            out.append(x.mean(1))
    return out, sr
