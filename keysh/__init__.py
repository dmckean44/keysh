"""Keysh: the musical key of a song, with how sure it is.

    import keysh
    k = keysh.Keysh()                 # load once (a few seconds), then reuse
    r = k.analyze('song.flac')
    r.key, r.camelot, r.confidence    # 'A minor', '8A', 0.71
    r.runner_up, r.opening, r.closing, r.tuning_cents

Probabilities cover the 24 major and minor keys for the whole song, its opening and its close. Code: MIT. Model
weights (keysh-128k.onnx): CC BY-NC-SA 4.0; see MODEL_CARD.md.
"""
from typing import Optional
from dataclasses import dataclass, field

import numpy as np

from . import audio, model

__version__ = '1.1.0'

TONICS = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']           # major-key spelling
MINOR_TONICS = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B']      # minor-key spelling
KEYS = [f'{t} major' for t in TONICS] + [f'{t} minor' for t in MINOR_TONICS]       # the network's 24 outputs, in order
SHORT = TONICS + [f'{t}m' for t in MINOR_TONICS]                                      # INITIALKEY style: 'Ab', 'G#m'
_MAJOR_CAMELOT = {0: 8, 7: 9, 2: 10, 9: 11, 4: 12, 11: 1, 6: 2, 1: 3, 8: 4, 3: 5, 10: 6, 5: 7}
CAMELOT = [f'{_MAJOR_CAMELOT[i]}B' for i in range(12)] + [f'{_MAJOR_CAMELOT[(i + 3) % 12]}A' for i in range(12)]


@dataclass
class KeyEstimate:
    key: str                  # 'A minor'
    short: str                # 'Am'
    camelot: str              # '8A'
    confidence: float         # probability of this key (0..1)
    probabilities: list = field(repr=False)   # 24 values in KEYS order

    @classmethod
    def from_probs(cls, p):
        # chosen from the 5-decimal probabilities, exactly as the lpm analyzer stores and reads them (a near-tie
        # could otherwise pick differently); ties go to the first key in KEYS order
        q = [round(float(x), 5) for x in p]
        i = int(np.argmax(q))
        return cls(KEYS[i], SHORT[i], CAMELOT[i], round(q[i], 4), q)   # confidences from the same rounded values


def related(i):
    """Index of key i's relative key (same notes: C major <-> A minor) and parallel key (same tonic, other mode)."""
    if i < 12:
        return 12 + (i + 9) % 12, 12 + i
    return (i - 12 + 3) % 12, i - 12


@dataclass
class Result:
    path: str
    key: str
    short: str
    camelot: str
    confidence: float
    runner_up: KeyEstimate
    relative: KeyEstimate     # same notes, other mode (A minor <-> C major), with its probability
    parallel: KeyEstimate     # same tonic, other mode (A minor <-> A major), with its probability
    major_probability: float  # total probability of the 12 major keys: ~0.5 = genuinely between major and minor
    opening: KeyEstimate      # None when the first excerpt is under 1 s
    closing: KeyEstimate
    tuning_cents: Optional[float]   # offset from A440 in cents, + = sharp; None when analyzed with tuning=False
    song: KeyEstimate = field(repr=False)
    model: str = model.MODEL_ID

    def as_dict(self, probabilities=False):
        def est(e):
            if e is None:
                return None
            d = dict(key=e.key, short=e.short, camelot=e.camelot, confidence=e.confidence)
            if probabilities:
                d['probabilities'] = dict(zip(KEYS, e.probabilities))
            return d
        def brief(e):                                  # the song's own probabilities are printed once, at the top
            return dict(key=e.key, short=e.short, camelot=e.camelot, confidence=e.confidence)
        d = dict(path=self.path, key=self.key, short=self.short, camelot=self.camelot, confidence=self.confidence,
                 runner_up=brief(self.runner_up), relative=brief(self.relative), parallel=brief(self.parallel),
                 major_probability=self.major_probability, opening=est(self.opening), closing=est(self.closing),
                 tuning_cents=self.tuning_cents, model=self.model)
        if probabilities:
            d['probabilities'] = dict(zip(KEYS, self.song.probabilities))
        return d


class Keysh:
    """runtime: 'onnxruntime' (default) or 'openvino' (pip install keysh[openvino]); threads per network call."""

    def __init__(self, runtime='onnxruntime', threads=1, model_path=model.MODEL):
        self.net = model.Network(runtime, model_path, threads)
        self.model_id = model.model_id(self.net.sha16)  # a retrained model is named by its bytes' hash
        model.frames(np.zeros(model.SR * 2, np.float32))       # build the constant-Q filters once, up front

    def from_excerpts(self, monos, sr, tuning=True):
        """Probabilities for excerpts you already have (mono float arrays at sr, in song order) -> dict(song, open,
        close: 24 probabilities or None, cents: float, or None with tuning=False). The tuning step never changes the
        key; skipping it saves about a tenth of the time per song."""
        import soxr
        ys = [soxr.resample(np.asarray(m, np.float32), sr, model.SR).astype(np.float32) if sr != model.SR
              else np.asarray(m, np.float32) for m in monos]
        F = [model.frames(y) if len(y) >= model.SR else None for y in ys]    # an excerpt under 1 s is unusable
        good = [f for f in F if f is not None]
        if not good:
            raise ValueError('keysh: no excerpt of at least 1 s')
        return dict(song=self.net.probabilities(np.concatenate(good, 1)),
                    open=self.net.probabilities(F[0]) if F[0] is not None else None,
                    close=self.net.probabilities(F[-1]) if F[-1] is not None else None,
                    cents=round(model.tuning_cents([y for y in ys if len(y) >= model.SR]), 2) if tuning else None)

    def analyze(self, path, tuning=True):
        """tuning=False skips the tuning step (tuning_cents is None); the key and every probability are unchanged."""
        monos, sr = audio.excerpts(path)
        r = self.from_excerpts(monos, sr, tuning=tuning)
        song = KeyEstimate.from_probs(r['song'])
        p = r['song']
        q = np.asarray(song.probabilities)
        order = np.argsort(-q, kind='stable')           # order[0] is the chosen key; order[1] never repeats it (ties)

        def at(j):
            return KeyEstimate(KEYS[j], SHORT[j], CAMELOT[j], round(float(q[j]), 4), song.probabilities)
        rel, par = related(int(order[0]))
        return Result(str(path), song.key, song.short, song.camelot, song.confidence, at(int(order[1])),
                      at(rel), at(par), round(float(np.sum(p[:12])), 4),
                      KeyEstimate.from_probs(r['open']) if r['open'] is not None else None,
                      KeyEstimate.from_probs(r['close']) if r['close'] is not None else None,
                      r['cents'], song, self.model_id)


tuning_cents = model.tuning_cents


def analyze(path, tuning=True, **kw):
    """One-off convenience: loads the model, analyzes one file. For many files, make one Keysh() and reuse it."""
    return Keysh(**kw).analyze(path, tuning=tuning)
