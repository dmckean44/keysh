"""Developer check (needs the lpm analyzer code): the package must reproduce the analyzer's Keysh exactly.
For each audio file: the analyzer's excerpts (speed_options.read_audio(path, 2)) through its keynet.KeyNet, against
keysh.Keysh().analyze(path). Reports the largest probability difference and any key that differs.
    python tests/check_equivalence.py LEAN_DIR RUNTIME FILE_LIST.txt (one path per line)"""
import sys

import numpy as np

lean, runtime = sys.argv[1], sys.argv[2]
paths = [l.rstrip('\n') for l in open(sys.argv[3]) if l.strip()]
sys.path.insert(0, lean)
import keynet  # noqa: E402
import speed_options as S  # noqa: E402

import keysh  # noqa: E402

ref = keynet.KeyNet(route=runtime)
k = keysh.Keysh(runtime=runtime)
worst, diff_keys, n = 0.0, 0, 0
for p in paths:
    seg, sr, *_ = S.read_audio(p, 2)
    a = ref([x.mean(1) for _, x in seg], sr)
    b = k.analyze(p)
    for side, mine in (('song', b.song), ('open', b.opening), ('close', b.closing)):
        if a[side] is None or mine is None:
            assert a[side] is None and mine is None, (p, side)
            continue
        d = float(np.max(np.abs(np.asarray(a[side]) - np.asarray(mine.probabilities))))
        worst = max(worst, d)
        diff_keys += int(np.argmax(a[side]) != np.argmax(mine.probabilities))
    assert abs(a['cents'] - b.tuning_cents) < 1e-6, (p, a['cents'], b.tuning_cents)
    # the RETURNED keys, not just the arrays (a near-tie chosen before rounding could differ)
    assert b.key == keysh.KEYS[int(np.argmax(a['song']))], (p, b.key)
    for side, mine in (('open', b.opening), ('close', b.closing)):
        if mine is not None:
            assert mine.key == keysh.KEYS[int(np.argmax(a[side]))], (p, side, mine.key)
    n += 1
print(f'{runtime}: {n} songs, largest probability difference {worst:.2e}, keys that differ {diff_keys}')
