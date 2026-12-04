"""One audio pass for both electronic-music experiments (Claude 2026-11-28; user: "let's start the electronic gauge and the
bigger time-aware model so we can compare the two"). Per song, on the analyzer's audio (keysh.audio.excerpts: up to four
30 s excerpts) or, for the 30 s test clips, the clip itself:
  frames  log-compressed constant-Q over time for the time-aware model: 144 bins (24 per octave, 6 octaves from E1 = 41.2 Hz
          to 2.64 kHz, the range key CNNs use), hop 4096 at 22.05 kHz (~5.4 frames/s), float16, excerpts back to back
  gauge   cheap "is this electronic?" clues:
          tempo steadiness (straight-line fit residual of the beat times / beat period, beat-period spread), tempo
          agreement between the two excerpts, kick-on-beat ratio (30-120 Hz onset energy on beats vs half-way between),
          sub-bass share (30-90 Hz), percussive share (HPSS), bar repetition (beat-synced chroma, 1 and 4 bars apart),
          beat regularity (onset autocorrelation at the beat period), spectral flatness, loudness range, tempo
Shards: SHARD=i/n (no process pool: a spawn pool hung with librosa/numba on 2026-11-28).
    keysh_frames.py LABELS.jsonl OUT.npz      LABELS rows: key, path, seconds|null (+ kept as meta)"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                  # the keysh package next to training/
SR, HOP_C, NB, BPO, FMIN = 22050, 4096, 144, 24, 41.2
GAUGE = ['beat_jitter', 'ibi_spread', 'tempo_disagree', 'kick_on_beat', 'sub_bass', 'percussive', 'bar_rep1', 'bar_rep4',
         'beat_regularity', 'flatness', 'loudness_range', 'tempo', 'n_beats_per_min']


def excerpts(row):
    import soundfile as sf
    if row.get('seconds'):
        x, sr = sf.read(row['path'], dtype='float32', always_2d=True)
        return [x[:int(row['seconds'] * sr)].mean(1)], sr
    from keysh.audio import excerpts as keysh_excerpts   # the analyzer's excerpt rule, ported 1:1 (tests/check_equivalence.py)
    return keysh_excerpts(row['path'])


def gauge_one(y):
    import librosa
    hop = 512
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    P = S ** 2; tot = P.sum() + 1e-12
    H, Pc = librosa.decompose.hpss(S)
    onset = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S, ref=np.max), sr=SR, hop_length=hop)
    tempo, bt = librosa.beat.beat_track(onset_envelope=onset, sr=SR, hop_length=hop)
    tempo = float(np.atleast_1d(tempo)[0])
    f = dict.fromkeys(GAUGE, np.nan)
    f['sub_bass'] = float(P[(freqs >= 30) & (freqs < 90)].sum() / tot)
    f['percussive'] = float((Pc ** 2).sum() / ((H ** 2).sum() + (Pc ** 2).sum() + 1e-12))
    f['flatness'] = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    rms = librosa.feature.rms(S=S)[0]; db = 20 * np.log10(rms + 1e-9)
    f['loudness_range'] = float(np.percentile(db, 95) - np.percentile(db, 10))
    f['tempo'] = tempo
    if len(bt) >= 8:
        t = bt * hop / SR; k = np.arange(len(t))
        a, b = np.polyfit(k, t, 1); per = a
        f['beat_jitter'] = float(np.std(t - (a * k + b)) / per)
        ibi = np.diff(t); f['ibi_spread'] = float(np.std(ibi) / np.mean(ibi))
        f['n_beats_per_min'] = float(len(t) / (len(y) / SR / 60))
        low = (freqs >= 30) & (freqs < 120)
        lo = np.diff(S[low].sum(0), prepend=0).clip(0)
        on = np.array([lo[max(0, x - 1):x + 2].max() for x in bt if x + 2 < len(lo)])
        mid = ((bt[:-1] + bt[1:]) // 2)
        off = np.array([lo[max(0, x - 1):x + 2].max() for x in mid if x + 2 < len(lo)])
        f['kick_on_beat'] = float(np.log((on.mean() + 1e-9) / (off.mean() + 1e-9)))
        C = librosa.feature.chroma_stft(S=H, sr=SR)
        Bc = librosa.util.sync(C, bt, aggregate=np.median)
        Bc = Bc / (np.linalg.norm(Bc, axis=0, keepdims=True) + 1e-9)
        for lag, name in ((4, 'bar_rep1'), (16, 'bar_rep4')):
            if Bc.shape[1] > lag + 2:
                f[name] = float(np.mean(np.sum(Bc[:, lag:] * Bc[:, :-lag], 0)))
        lagf = int(round(np.median(np.diff(bt))))
        o = onset - onset.mean()
        ac = np.correlate(o, o, 'full')[len(o) - 1:]; ac = ac / (ac[0] + 1e-9)
        if lagf < len(ac):
            f['beat_regularity'] = float(ac[max(1, lagf - 1):lagf + 2].max())
    return f


def _one(row):
    import librosa, soxr
    try:
        ys, sr = excerpts(row)
        frames, gs = [], []
        for y in ys:
            y = soxr.resample(y, sr, SR).astype(np.float32) if sr != SR else y.astype(np.float32)
            C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP_C, fmin=FMIN, n_bins=NB, bins_per_octave=BPO))
            frames.append(np.log1p(C).astype(np.float16))
            gs.append(gauge_one(y))
        g = {k: float(np.nanmean([x[k] for x in gs])) if any(np.isfinite(x[k]) for x in gs) else np.nan for k in GAUGE}
        tp = [x['tempo'] for x in gs if np.isfinite(x['tempo']) and x['tempo'] > 0]
        if len(tp) >= 2:                      # spread of the pieces' tempos (octave errors folded), in octaves
            lt = np.log2(tp); lt = (lt - lt[0] + 0.5) % 1.0 - 0.5
            g['tempo_disagree'] = float(lt.max() - lt.min())
        return dict(row, frames=np.concatenate(frames, 1), gauge=np.array([g[k] for k in GAUGE], np.float32))
    except Exception as e:   # noqa: BLE001
        return dict(row, error=f'{type(e).__name__}: {e}'[:200])


def main():
    labels, out = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(labels) if l.strip()]
    i, n = (int(v) for v in os.environ.get('SHARD', '0/1').split('/'))
    rows = rows[i::n]
    res, errs = [], []
    for k, row in enumerate(rows, 1):
        r = _one(row)
        (errs if 'error' in r else res).append(r)
        if k % 100 == 0:
            print(json.dumps(dict(done=k, of=len(rows), errors=len(errs))), flush=True)
    meta = [{k: v for k, v in r.items() if k not in ('frames', 'gauge')} for r in res]
    lens = np.array([r['frames'].shape[1] for r in res])
    np.savez(out, meta=np.array([json.dumps(m) for m in meta]), gauge=np.stack([r['gauge'] for r in res]),
             gauge_names=np.array(GAUGE), frames=np.concatenate([r['frames'] for r in res], 1), lens=lens)
    print(json.dumps(dict(songs=len(res), errors=len(errs), first_errors=[e['error'] for e in errs[:3]])), flush=True)


if __name__ == '__main__':
    main()
