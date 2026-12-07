"""Keysh's network, its input and the tuning estimate.

  input    the natural log of 1 + a constant-Q spectrogram (librosa.cqt): mono audio at 22,050 Hz, 144 bins at 24 per
           octave from 41.2 Hz, hop 4,096 samples (about 5.4 frames a second). Not tuning-corrected (correcting it
           lowered the score).
  network  keysh-162k.onnx: pitch-equivariant convolutions (the same weights look at every key), about 162,000 weights,
           input [1, 1, 144, T]; outputs 24 key logits (C major .. B major, C minor .. B minor), divided by TEMPERATURE
           (calibrated on held-out songs), and 12 note shares (how much of the music is on each note, C .. B). Song =
           the network over all excerpts back to back; opening / closing = the first / last 30 s of the music.
  tuning   a separate peak-based step: 8,192-point STFT, spectral peaks 100-2,000 Hz at least 20 dB over the frame
           median, parabolic interpolation, circular mean of their offsets from A440 (+ = sharp).
  runtimes ONNX Runtime (default) or OpenVINO on the CPU; both float32, identical keys.
"""
import inspect
import threading
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent / 'keysh-162k.onnx'
MODEL_ID = 'keysh-162k-20261207'
SR, HOP, NB, BPO, FMIN = 22050, 4096, 144, 24, 41.2
TEMPERATURE = 0.9                # the bundled model's calibration (key logits / 0.9); a custom model uses 1.0
T_NFFT, T_HOP = 8192, 4096


MODEL_SHA16 = 'b3dc1a9780f796c1'          # first 16 hex of keysh-162k.onnx's sha256


def model_id(sha16):
    """MODEL_ID for the bundled network's bytes; 'custom-<sha16>' for any other model."""
    return MODEL_ID if sha16 == MODEL_SHA16 else 'custom-' + sha16


def tuning_cents(ys, sr=SR, fmin=100.0, fmax=2000.0, rel_db=20.0):
    """Mono float arrays at sr -> offset from A440 in cents (-50 .. 50, + = sharp); 0.0 when no peaks are found."""
    win = np.hanning(T_NFFT).astype(np.float32)
    freqs = np.fft.rfftfreq(T_NFFT, 1 / sr)
    lo, hi = np.searchsorted(freqs, [fmin, fmax])
    acc, wsum = 0j, 0.0
    for y in ys:
        if len(y) < T_NFFT:
            continue
        fr = np.lib.stride_tricks.sliding_window_view(y, T_NFFT)[::T_HOP] * win
        S = np.abs(np.fft.rfft(fr, axis=1))[:, lo - 1:hi + 1] + 1e-9
        L = np.log(S)
        c, l, r = L[:, 1:-1], L[:, :-2], L[:, 2:]
        pk = (c > l) & (c > r) & (c > np.median(c, 1, keepdims=True) + rel_db / 20 * np.log(10))
        t, k = np.nonzero(pk)
        if not len(k):
            continue
        a, b, g = l[t, k], c[t, k], r[t, k]
        den = a - 2 * b + g
        d = np.where(den != 0, 0.5 * (a - g) / np.where(den != 0, den, 1), 0.0)
        f = freqs[lo + k] + d * (freqs[1] - freqs[0])
        dev = (1200 * np.log2(f / 440.0) + 50) % 100 - 50
        w = S[t, k + 1]
        acc += np.sum(w * np.exp(2j * np.pi * dev / 100))
        wsum += float(w.sum())
    return float(np.angle(acc) / (2 * np.pi) * 100) if wsum > 0 else 0.0


# librosa (0.11) rebuilds the constant-Q filter bank on every cqt() call, about 75% of the spectrogram's time. The
# filters are memoized by their arguments; a copy is handed out because librosa scales it in place. The output is
# bit-identical. If librosa renames or changes the private function, nothing is patched and cqt() runs as usual.
_CQT_LOCK = threading.Lock()
_CQT_CACHE = {}
_CQT_STATE = {'patched': None}
_CQT_PARAMS = ('sr', 'freqs', 'filter_scale', 'norm', 'sparsity', 'hop_length', 'window', 'gamma', 'dtype', 'alpha')


def _cache_cqt_filters():
    with _CQT_LOCK:
        if _CQT_STATE['patched'] is not None:
            return
        import librosa.core.constantq as CQ
        orig = getattr(CQ, '__vqt_filter_fft', None)
        try:
            ok = orig is not None and tuple(inspect.signature(orig).parameters) == _CQT_PARAMS
        except (TypeError, ValueError):
            ok = False
        if not ok:
            _CQT_STATE['patched'] = False
            return
        sig = inspect.signature(orig)

        def part(v):
            if isinstance(v, np.ndarray):
                return ('nd', v.dtype.str, v.shape, v.tobytes())
            if v is None or isinstance(v, (bool, int, float, str, complex, np.generic)):
                return (type(v).__name__, repr(v))
            if isinstance(v, np.dtype):
                return ('dtype', v.str)
            if isinstance(v, type) and issubclass(v, np.generic):
                return ('dtype', np.dtype(v).str)
            if isinstance(v, (tuple, list)):
                return (type(v).__name__, tuple(part(x) for x in v))
            raise TypeError

        def cached(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            try:
                key = tuple((k, part(v)) for k, v in bound.arguments.items())
            except TypeError:
                return orig(*args, **kwargs)
            with _CQT_LOCK:
                hit = _CQT_CACHE.get(key)
            if hit is None:
                hit = orig(*args, **kwargs)
                with _CQT_LOCK:
                    if len(_CQT_CACHE) < 64:
                        _CQT_CACHE[key] = hit
            basis, n_fft, lengths = hit
            return basis.copy(), n_fft, (lengths.copy() if hasattr(lengths, 'copy') else lengths)
        setattr(CQ, '__vqt_filter_fft', cached)
        _CQT_STATE['patched'] = True


def frames(y):
    """Mono audio at 22,050 Hz -> [144, T] float32 log1p constant-Q (the network's input)."""
    import librosa
    _cache_cqt_filters()
    return np.log1p(np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=FMIN, n_bins=NB, bins_per_octave=BPO))).astype(np.float32)


def softmax(z):
    z = np.asarray(z, np.float64).ravel()
    e = np.exp(z - z.max())
    return e / e.sum()


class Network:
    """The ONNX network on the CPU. runtime: 'onnxruntime' (default) or 'openvino'; threads per inference."""

    def __init__(self, runtime='onnxruntime', model=MODEL, threads=1):
        import hashlib
        self.runtime, self.model = runtime, Path(model)
        data = self.model.read_bytes()                    # read ONCE: the network loaded and the name reported come from
        self.sha16 = hashlib.sha256(data).hexdigest()[:16]   # the same bytes (a file could be replaced mid-load)
        if runtime == 'openvino':
            import os
            import tempfile
            import openvino as ov
            core = ov.Core()
            fd, tmp = tempfile.mkstemp(suffix='.onnx')
            try:
                with os.fdopen(fd, 'wb') as f:
                    f.write(data)
                c = core.compile_model(core.read_model(tmp), 'CPU',
                                       {'INFERENCE_PRECISION_HINT': 'f32', 'INFERENCE_NUM_THREADS': str(threads),
                                        'ENABLE_CPU_PINNING': False})
            finally:
                os.unlink(tmp)
            local = threading.local()                     # one infer request per thread

            def run(x):
                rq = getattr(local, 'rq', None)
                if rq is None:
                    rq = local.rq = c.create_infer_request()
                r = rq.infer([x])
                return [r[o] for o in c.outputs]
            self._run = run
        elif runtime == 'onnxruntime':
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            s = ort.InferenceSession(data, so, providers=['CPUExecutionProvider'])
            name = s.get_inputs()[0].name                 # 'x' in keysh-162k.onnx, 'frames' in the older model
            self._run = lambda x: s.run(None, {name: x})
        else:
            raise ValueError(f'unknown runtime {runtime!r} (onnxruntime or openvino)')
        self.temperature = TEMPERATURE if self.sha16 == MODEL_SHA16 else 1.0
        self.has_notes = len(self._run(np.zeros((1, 1, NB, 64), np.float32))) >= 4   # load / compile once

    def outputs(self, fr):
        """[144, T] frames -> (24 key probabilities, 12 note shares C .. B or None for a key-only model)."""
        out = self._run(np.ascontiguousarray(fr[None, None], np.float32))
        keys = softmax(np.asarray(out[0], np.float64).ravel() / self.temperature)
        return keys, (softmax(out[3]) if self.has_notes else None)   # outputs: key, home, notes, note shares

    def probabilities(self, fr):
        """[144, T] frames -> 24 key probabilities."""
        return self.outputs(fr)[0]
