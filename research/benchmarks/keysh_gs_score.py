"""Keysh (the released package, as a user runs it) on the GiantSteps Key previews, scored MIREX-style against the
original 2015 labels (Knees et al. Table 5: 604 tracks) and against the corrected GiantSteps+ labels. MIREX weights with a
fifth credited only above (the README's "Older results" table).
    python keysh_gs_score.py GIANTSTEPS_KEY_DATASET_DIR GIANTSTEPS_AUDIO_DIR GIANTSTEPS_PLUS_KEYS_DIR
GIANTSTEPS_KEY_DATASET_DIR = a clone of https://github.com/GiantSteps/giantsteps-key-dataset (original labels);
GIANTSTEPS_AUDIO_DIR = its previews; GIANTSTEPS_PLUS_KEYS_DIR = the GiantSteps+ key files (Faraldo, Zenodo)."""
import glob, json, os, re, sys
import keysh
O = os.path.join(sys.argv[1], 'annotations', 'key'); A = sys.argv[2]; P = sys.argv[3]
PC = {'C': 0, 'C#': 1, 'DB': 1, 'D': 2, 'D#': 3, 'EB': 3, 'E': 4, 'F': 5, 'F#': 6, 'GB': 6, 'G': 7, 'G#': 8, 'AB': 8, 'A': 9, 'A#': 10, 'BB': 10, 'B': 11}


def parse(s):
    m = re.match(r'^\s*([A-Ga-g][#b]?)\s*(major|minor|maj|min)\s*$', s.strip())
    if not m:
        return None
    t = m.group(1)[0].upper() + m.group(1)[1:].upper().replace('B', 'B') if len(m.group(1)) > 1 else m.group(1).upper()
    t = m.group(1)[0].upper() + ('#' if m.group(1)[1:] == '#' else ('B' if m.group(1)[1:] == 'b' else ''))
    return PC[t], ('minor' if m.group(2).startswith('min') else 'major')


def score(est, ref):
    (te, me), (tr, mr) = est, ref
    if (te, me) == (tr, mr): return 1.0, 'right'
    if me == mr and (te - tr) % 12 == 7: return 0.5, 'fifth'
    if me != mr and ((mr == 'minor' and te == (tr + 3) % 12) or (mr == 'major' and te == (tr + 9) % 12)): return 0.3, 'relative'
    if me != mr and te == tr: return 0.2, 'parallel'
    return 0.0, 'other'


k = keysh.Keysh()
res = {'orig': [], 'gs+': []}
for f in sorted(glob.glob(A + '/*.mp3')):
    tid = os.path.basename(f).split(' ')[0]
    r = k.analyze(f); est = (keysh.KEYS.index(r.key) % 12, 'major' if keysh.KEYS.index(r.key) < 12 else 'minor')
    o = os.path.join(O, tid + '.LOFI.key')
    if os.path.exists(o) and parse(open(o).read()):
        res['orig'].append(score(est, parse(open(o).read())))
    g = glob.glob(os.path.join(P, tid + ' *.txt'))
    if g and parse(open(g[0]).read()):
        res['gs+'].append(score(est, parse(open(g[0]).read())))
for name, v in res.items():
    n = len(v); c = {}
    for _, kk in v: c[kk] = c.get(kk, 0) + 1
    print(json.dumps(dict(labels=name, n=n, exact_pct=round(100 * c.get('right', 0) / n, 2), weighted=round(100 * sum(s for s, _ in v) / n, 2),
                          **{kk: round(100 * c.get(kk, 0) / n, 2) for kk in ('fifth', 'relative', 'parallel', 'other')})))
