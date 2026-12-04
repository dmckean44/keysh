"""Tiny time-aware key network for Keysh (Claude 2026-11-28; user: "let's start the electronic gauge and the bigger
time-aware model so we can compare the two"). Research-only training with PyTorch on the box GPU; the trained net is
~50k numbers and is meant to ship as ONNX / numpy on the CPU (release rule: Vulkan GPU or CPU only).
Input: keysh_frames.py frames, log constant-Q, 144 bins (24 per octave, E1 41 Hz - 2.6 kHz), ~5.4 frames/s.
Net (all-convolutional in the spirit of Korzeniowski & Widmer 2017, much smaller):
  conv5x5(8) - conv3x3(8) - pool freq/2 - conv3x3(16) x2 - pool freq/2 - conv3x3(32) x2 - mean over time
  - flatten (32 channels x 36 bins) - linear -> 24 keys.  Convolutions see ~2-3 s of music at once, so the net reads
  how the harmony moves (chord changes, bass steps), which Keysh's time-averaged pictures cannot.
Training: random 128-frame (~24 s) crops, random transposition (frames rolled by 2 bins per semitone, label rotated),
soft labels for 'ambiguous' mode, AdamW, label smoothing 0.05. Grouped 5-fold CV over the training sets (same groups as
keysh_gauge.py), then one model on all training sets for GiantSteps+ (never trained on). Whole-song inference: the net
runs over all frames and averages over time.
    keysh_cnn.py FRAMES_DIR OUT.npz [EPOCHS]      (writes CV probabilities for every song + GiantSteps+ probabilities)"""
import glob, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CROP, BPS = int(os.environ.get('CROP', 128)), 2     # CROP env: training window in frames (128 = ~24 s)
WIDE = int(os.environ.get('WIDE', 1))               # WIDE env: channel multiplier (capacity test)


def load(frames_dir):
    meta, chunks = [], []
    for f in sorted(glob.glob(os.path.join(frames_dir, 'frames-[0-9]*.npz'))):
        z = np.load(f); lens = z['lens']; fr = z['frames']; off = np.concatenate([[0], np.cumsum(lens)])
        for j, s in enumerate(z['meta']):
            meta.append(json.loads(s)); chunks.append(fr[:, off[j]:off[j + 1]])
    return meta, chunks


def target(m):
    y = np.zeros(24, np.float32); t = m['tonic_pc']
    if m['mode'] == 'ambiguous':
        y[t] = y[12 + t] = .5
    else:
        y[(12 if m['mode'] == 'minor' else 0) + t] = 1
    return y


def group(m):
    s, p = m['set'], m['path']; b = os.path.basename(p)
    if s == 'beatport': return 'bp-' + b.split(' - ')[0].split(' ', 1)[-1][:30]
    if s in ('maestro', 'musopen'): return f"{s}-{m.get('title', b)[:40]}"
    if s.startswith('lib'): return 'lib-' + p.split('/')[2]
    if s == 'fma': return 'fma-' + str(int(b[:6]) // 50)
    if s == 'gtzan': return 'gtzan-' + b.split('.')[0] + str(int(b.split('.')[1]) // 10)
    if s == 'swd': return 'swd-' + b.split('_')[1]
    return s + b


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        # GroupNorm, not BatchNorm: MIOpen could not build its BatchNorm kernel for the box's gfx1012 (2026-11-28);
        # GroupNorm runs on PyTorch's own GPU code and needs no batch statistics at inference
        c = lambda i, o, k: nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2), nn.GroupNorm(min(4, o), o), nn.ELU())   # noqa: E731
        a, b_, d = 8 * WIDE, 16 * WIDE, 32 * WIDE
        self.f = nn.Sequential(c(1, a, 5), c(a, a, 3), nn.MaxPool2d((2, 1)), c(a, b_, 3), c(b_, b_, 3), nn.MaxPool2d((2, 1)),
                               c(b_, d, 3), c(d, d, 3), nn.Dropout(0.2))
        self.out = nn.Linear(d * 36, 24)

    def forward(self, x):                       # x [B, 1, 144, T]
        h = self.f(x).mean(3)                   # [B, 32 x WIDE, 36]
        return self.out(h.flatten(1))


def roll(x, k):
    """Transpose by k semitones: shift the frequency axis by BPS*k bins, zero fill (no wrap)."""
    s = BPS * k
    if s == 0: return x
    out = np.zeros_like(x)
    if s > 0: out[s:] = x[:-s]
    else: out[:s] = x[-s:]
    return out


def batch(chunks, ys, idx, rng):
    X = np.zeros((len(idx), 1, 144, CROP), np.float32); Y = np.zeros((len(idx), 24), np.float32)
    for b, i in enumerate(idx):
        c = chunks[i]; T = c.shape[1]
        s0 = rng.integers(0, max(1, T - CROP + 1)); seg = c[:, s0:s0 + CROP].astype(np.float32)
        k = int(rng.integers(-5, 7)); seg = roll(seg, k)
        X[b, 0, :, :seg.shape[1]] = seg
        y = ys[i]; Y[b] = np.concatenate([np.roll(y[:12], k), np.roll(y[12:], k)])
    return torch.from_numpy(X), torch.from_numpy(Y)


def train(chunks, ys, idx, epochs, dev, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    bs = min(64, len(idx)); steps = max(1, epochs * (len(idx) // bs)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    net.train(); t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(idx); tot = 0.0
        for s in range(0, len(perm) - bs + 1, bs):
            X, Y = batch(chunks, ys, perm[s:s + bs], rng); X, Y = X.to(dev), Y.to(dev)
            Y = Y * 0.95 + 0.05 / 24
            loss = -(Y * F.log_softmax(net(X), 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss)
        if ep % 5 == 4 or ep == epochs - 1:
            print(json.dumps(dict(epoch=ep + 1, loss=round(tot / max(1, len(perm) // bs), 4), s=round(time.time() - t0))), flush=True)
    return net


@torch.no_grad()
def predict(net, chunks, idx, dev):
    net.eval(); P = np.zeros((len(idx), 24), np.float32)
    for j, i in enumerate(idx):
        x = torch.from_numpy(chunks[i].astype(np.float32))[None, None].to(dev)
        P[j] = F.softmax(net(x), 1)[0].cpu().numpy()
    return P


def strict(i, m):
    pe, me = i % 12, 'major' if i < 12 else 'minor'; pg, mg = m['tonic_pc'], m['mode']
    if mg == 'ambiguous': return max(strict(i, dict(m, mode='major')), strict(i, dict(m, mode='minor')))
    if (pe, me) == (pg, mg): return 1.0
    if me == mg and (pe - pg) % 12 == 7: return .5
    if me != mg and ((me == 'minor' and (pe + 3) % 12 == pg) or (me == 'major' and (pe - 3) % 12 == pg)): return .3
    if me != mg and pe == pg: return .2
    return 0.0


def main():
    frames_dir, out = sys.argv[1], sys.argv[2]; epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    dev = 'cuda' if torch.cuda.is_available() and not os.environ.get('CPU') else 'cpu'
    if os.environ.get('NO_MIOPEN'):
        torch.backends.cudnn.enabled = False            # convolutions on PyTorch's own GPU kernels (no MIOpen builds)
    meta, chunks = load(frames_dir); ys = np.stack([target(m) for m in meta])
    test = np.array([m['set'] == 'giantsteps' for m in meta]); tr_all = np.where(~test)[0]
    groups = sorted({group(meta[i]) for i in tr_all}); rng = np.random.default_rng(0); rng.shuffle(groups)
    fold = {g: j % 5 for j, g in enumerate(groups)}; Fo = np.array([fold.get(group(m), -1) if not t else -1 for m, t in zip(meta, test)])
    print(json.dumps(dict(songs=len(meta), test=int(test.sum()), device=dev, params=sum(p.numel() for p in Net().parameters()))), flush=True)
    P = np.full((len(meta), 24), np.nan, np.float32)
    runs = ['all'] if os.environ.get('ONLY_ALL') else ['all'] + list(range(5))   # ONLY_ALL: just the GiantSteps+ model
    if os.environ.get('THREADS'):
        torch.set_num_threads(int(os.environ['THREADS']))
    for j in runs:                                      # the GiantSteps+ model first: the headline answer comes early
        tr = np.where((~test) & (Fo != j))[0] if j != 'all' else tr_all
        te = np.where(Fo == j)[0] if j != 'all' else np.where(test)[0]
        net = train(chunks, ys, tr, epochs, dev, seed=11 + (j if j != 'all' else 9))
        P[te] = predict(net, chunks, te, dev)
        if j == 'all':
            net.cpu().eval(); torch.save(net.state_dict(), out.replace('.npz', '.pt'))
        sc = np.mean([strict(int(P[i].argmax()), meta[i]) for i in te])
        print(json.dumps(dict(fold=str(j), n=len(te), strict=round(float(sc), 3))), flush=True)
        np.savez(out, keys=np.array([m['key'] for m in meta]), P=P)     # after every model: partial results survive
    P = np.nan_to_num(P, nan=1 / 24)
    sets = {}
    for i, m in enumerate(meta):
        s = m['set']; s = 'library' if s.startswith('lib') else 'classical' if s in ('maestro', 'musopen', 'swd') else \
            ('fma-electronic' if m.get('genre') == 'Electronic' else 'fma-other') if s == 'fma' else s
        sets.setdefault(s, []).append(strict(int(P[i].argmax()), m))
    print('CNN alone, strict MIREX:', {s: round(float(np.mean(v)), 3) for s, v in sorted(sets.items())})


if __name__ == '__main__':
    main()
