#!/usr/bin/env python3
"""The network in keysh-162k.onnx (Keysh 1.2): a pitch-equivariant key and note net, written by Claude Fable 5.2
(Anthropic). forward(x [B, 1, 144, T]) ->
(key24, home12, notes12, amount12) logits, index 0 = C, key24 = 12 major then 12 minor. Trains from scratch (no Keysh 2
weights). Why: Keysh 2's trunk pools to 36 bins (a minor third each) and flattens into one Linear, so every key / home /
note output is learned on its own and transposition is only taught by augmentation. Here moving the input up a semitone
rotates every per-pitch-class answer by one step by construction, so each example teaches all 12 pitch classes.
Design (one pass per excerpt):
  f     5x5 convolution on the 144 bins, pool 2 bins -> 1 semitone straight away (the costly 144-bin 3x3 of Keysh 2 is
        gone), two 3x3 on 72 semitone bins, never coarser; 16 / 24 channels (Keysh 2: 16 / 32 / 64). Convolutions along
        frequency: a semitone shift of the input is a one-bin shift here.
  fold  72 semitones -> 12 pitch classes x registers kept as channels, then a learned 1x1 register mix.
        fold='soft' (default): 3 overlapping cos^2 registers (low / mid / high, 4 octaves wide each, summing to 1 inside).
        fold='hard': the 6 octaves as channels (plain reshape). Hard octaves are NOT equivariant: a semitone up moves
        the D# row of every octave into the next octave's channels (a full jump at the E seam, in all octaves, not only at
        the edges of the CQT); the smooth registers change by at most ~6.5 % per semitone everywhere, and
        equivariance_check measures the difference. fold='none': one flat window, no register information: the
        control for that check (only the padded edge rows are left; not meant for training). Rotated by 8 so ring index 0 = C (bin 0 is E).
  ring  2 convolutions over (the whole 12-ring, 3 frames), circular padding by concatenation: every pitch class sees the
        other 11 at their interval from itself (fifths, thirds), shared weights -> exactly rotation-equivariant.
  pool  over time: 'mean', 'att' (one weight per frame, from features pooled over the ring -> the same for all pitch
        classes, so rotation-invariant), 'both' = mean for the key head, attention for home / notes / amount.
  heads rotate-then-shared-linear, written as a 12-wide circular Conv1d (ONNX-friendly, no torch.roll): the output at
        pitch class p reads the pooled ring starting at p. key: 2 outputs per pitch class (major, minor); pcs: 3 (home,
        notes, amount). Dropout 0.2 before both. GroupNorm throughout (MIOpen cannot build BatchNorm), ELU.
What is left of non-equivariance: zero padding at the bottom / top of the CQT, content that falls off the top, and the
register windows (soft) or the octave seam (hard). Training keeps the usual -5..+6 roll for those.
Budget (CPU at most ~1.5x the previous Keysh network, ~130k-200k parameters): the default (width 16, ring 36) is ~160k;
most of it is the two ring convolutions and the two heads, so `ring` is the size knob (32 -> ~130k, 40 -> ~190k).
"""
import math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
KC_DIR = os.path.join(HERE, '..', '..', '..', 'radio-db', 'reviews', '2026-12-05-home-note-where-wrong', 'code')
BPS = 2                                                              # CQT bins per semitone (keysh_cnn.BPS)


def _windows(fold):
    h = torch.arange(72.)[None]
    if fold == 'none':
        return torch.ones(1, 72)
    if fold == 'hard':
        return (torch.div(h, 12, rounding_mode='floor') == torch.arange(6.)[:, None]).float()        # [6, 72]
    c = torch.tensor([11.5, 35.5, 59.5])[:, None]
    return torch.cos(math.pi * (h - c).clamp(-24, 24) / 48) ** 2                                        # [3, 72]


def _wrap(h):                                                        # circular padding of the 12-ring (dim 2): 12 -> 23
    return torch.cat([h, h[:, :, :11]], 2)


class Ring(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c = nn.Conv2d(i, o, (12, 3), padding=(0, 1)); self.n = nn.GroupNorm(4, o)

    def forward(self, h):                                            # [B, i, 12, T] -> [B, o, 12, T]
        return F.elu(self.n(self.c(_wrap(h))))


class RingHead(nn.Module):
    def __init__(self, d, hid, n, drop):
        super().__init__()
        self.d = nn.Dropout(drop); self.a = nn.Conv1d(d, hid, 12); self.b = nn.Conv1d(hid, n, 1)

    def forward(self, z):                                            # [B, d, 12] -> [B, n, 12]; output p reads the ring from p on
        return self.b(F.elu(self.a(_wrap(self.d(z)))))


class Keysh3E(nn.Module):
    def __init__(self, pool='both', fold='soft', width=16, ring=36, hid=64, drop=0.2):
        super().__init__()
        assert pool in ('mean', 'att', 'both') and fold in ('soft', 'hard', 'none')
        c = lambda i, o, k: nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2), nn.GroupNorm(min(4, o), o), nn.ELU())   # noqa: E731
        a, b = width, width * 3 // 2; self.pool = pool
        self.f = nn.Sequential(c(1, a, 5), nn.MaxPool2d((2, 1)), c(a, b, 3), c(b, b, 3))
        self.register_buffer('win', _windows(fold)); K = self.win.shape[0]
        self.mix = nn.Sequential(nn.Conv2d(b * K, ring, 1), nn.GroupNorm(4, ring), nn.ELU())
        self.r1 = Ring(ring, ring); self.r2 = Ring(ring, ring)
        if pool != 'mean':
            self.att1 = nn.Conv2d(ring, 16, 1); self.att2 = nn.Conv1d(32, 1, 1)
        self.key = RingHead(ring, hid, 2, drop); self.pcs = RingHead(ring, hid, 3, drop)

    def fold(self, x):                                               # x [B, 1, 144, T] -> [B, C x registers, 12, T], ring index 0 = C
        h = self.f(x); B, C, _, T = h.shape; K = self.win.shape[0]   # [B, C, 72, T]
        h = (h.unsqueeze(2) * self.win[None, None, :, :, None]).reshape(B, C * K, 6, 12, T).sum(2)   # registers x 12, index 0 = E
        return torch.cat([h[:, :, 8:], h[:, :, :8]], 2)              # C sits 8 semitones above E

    def answers(self, g):                                            # everything on the ring: exactly rotation-equivariant
        h = self.r1(self.mix(g)); h = h + self.r2(h); zm = za = h.mean(3)     # [B, ring, 12]
        if self.pool != 'mean':
            s = F.elu(self.att1(h)); s = torch.cat([s.mean(2), s.amax(2)], 1)     # [B, 32, T], the same for every rotation
            za = (h * torch.softmax(self.att2(s), 2).unsqueeze(2)).sum(3)
            zm = zm if self.pool == 'both' else za
        k = self.key(zm); p = self.pcs(za)
        return k.flatten(1), p[:, 0], p[:, 1], p[:, 2]

    def forward(self, x):
        return self.answers(self.fold(x))


def _probs(out):
    k, h, n, a = out
    return dict(key24=F.softmax(k, 1), home12=F.softmax(h, 1), notes12=torch.sigmoid(n), amount12=F.softmax(a, 1))


def _rot(p):                                                         # one semitone up: each 12-block one step round
    return torch.cat([torch.roll(p[:, i:i + 12], 1, 1) for i in range(0, p.shape[1], 12)], 1)


@torch.no_grad()
def equivariance_check(model, T=161, seed=0, B=16):
    """Random 'notes' (a quarter of the semitones sounding, random levels, noisy in time) and the same a semitone up
    (2 bins, zero fill, like keysh_cnn.roll). 'edge' = notes over the full band: the top semitone falls off, as in the
    training augmentation (a real loss of input, plus the model's own edge faults). 'inside' = notes only in the middle
    four octaves, silence in the lowest and highest: nothing is lost, so what is left is the model alone (register
    windows or octave seam, and the padded edge rows, which answer even to silence). Per output: max |difference| of the
    softmax / sigmoid outputs against the one-step rotation, argmax agreement (notes: yes / no agreement), and for scale
    `moved` = the same max difference WITHOUT rotating (how far the answers really moved; an untrained net's answers
    are nearly flat, so read max_diff against moved, and expect argmax flips between near-ties). 'ring_exact' = max logit
    difference when the folded ring itself is rotated: the ring convolutions, pooling and heads alone (float noise)."""
    model.eval(); g = torch.Generator().manual_seed(seed); res = {}
    lvl = ((torch.rand(B, 72, 1, generator=g) < 0.25) * torch.rand(B, 72, 1, generator=g) * 8).repeat_interleave(BPS, 1)
    x = torch.log1p(lvl * (0.5 + torch.rand(B, 144, T, generator=g)) + 0.05 * torch.rand(B, 144, T, generator=g))[:, None]
    for name in ('edge', 'inside'):
        if name == 'inside':
            x[:, :, :12 * BPS] = 0; x[:, :, -12 * BPS:] = 0
        xs = torch.zeros_like(x); xs[:, :, BPS:] = x[:, :, :-BPS]
        p0, p1 = _probs(model(x)), _probs(model(xs)); r = {}
        for k in p0:
            want = _rot(p0[k]); got = p1[k]
            agree = ((want >= 0.5) == (got >= 0.5)).float().mean() if k == 'notes12' else (want.argmax(1) == got.argmax(1)).float().mean()
            r[k] = dict(max_diff=round(float((want - got).abs().max()), 5), agree=round(float(agree), 3),
                        moved=round(float((p0[k] - got).abs().max()), 5))
        res[name] = r
    g0 = model.fold(x)
    res['ring_exact'] = max(float((_rot(u) - v).abs().max()) for u, v in zip(model.answers(g0), model.answers(torch.roll(g0, 1, 2)), strict=True))
    return res


@torch.no_grad()
def cpu_time(nets, lengths=(161, 322), runs=30):
    """One CPU thread, median of `runs` forward passes in milliseconds per net and excerpt length (161 frames = 30 s)."""
    torch.set_num_threads(1); out = {}
    for T in lengths:
        x = torch.randn(1, 1, 144, T)
        for name, net in nets.items():
            net.eval()
            for _ in range(3):
                net(x)
            ts = []
            for _ in range(runs):
                t = time.perf_counter(); net(x); ts.append(time.perf_counter() - t)
            out[f'{name} T={T}'] = round(1000 * float(np.median(ts)), 2)
    return out


def main():
    torch.manual_seed(0); count = lambda m: sum(p.numel() for p in m.parameters())   # noqa: E731
    nets = {f'keysh3e {p}': Keysh3E(p) for p in ('mean', 'att', 'both')}
    nets.update({f'keysh3e both {f}': Keysh3E('both', fold=f) for f in ('hard', 'none')})      # the seam, and the exact control
    for k, v in nets.items():
        for name, r in equivariance_check(v).items():
            print(f'equivariance {k} {name}:', r)
    del nets['keysh3e both none']; nets.update({f'keysh3e both ring={r}': Keysh3E('both', ring=r) for r in (32, 40)})
    print('parameters', {k: count(v) for k, v in nets.items()})
    try:
        os.environ['WIDE'] = '2'; sys.path.insert(0, os.path.abspath(KC_DIR))
        import keysh_cnn as KC
        k2 = KC.Net(); nets = dict(keysh2=k2, **nets); print('keysh2 parameters', count(k2))
    except Exception as e:                                           # the timing still runs, without the comparison
        print('keysh_cnn could not be imported, no Keysh 2 comparison:', repr(e))
    t = cpu_time(nets, runs=int(os.environ.get('RUNS', '30'))); print('one-thread CPU ms', t, 'torch', torch.__version__)
    if 'keysh2 T=161' in t:
        print('ratio to keysh2', {k: round(v / t[f"keysh2 T={k.split('T=')[1]}"], 2) for k, v in t.items() if not k.startswith('keysh2')})


if __name__ == '__main__':
    main()
