"""Keysh vs the Kuartz key detection benchmark (https://kuartz.app/learn/key-detection-benchmark/, November 2026).
Uses Kuartz's per-track CSV (download it from that page; not redistributed here) for the labels and the other programs'
answers, and keysh-giantsteps-tracks-2026-12-03.jsonl (keysh_gs_tracks.py: the released package on the GiantSteps
previews) for Keysh. Scoring as theirs: MIREX weights with a fifth credited in either direction; the script first checks
that it reproduces every per-track score in their file. 95% ranges from 10,000 bootstrap resamples of the tracks.
    python3 compare_kuartz.py KUARTZ.csv keysh-giantsteps-tracks-2026-12-03.jsonl"""
import csv, json, random, re, sys

PC = {'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8, 'Ab': 8,
      'A': 9, 'A#': 10, 'Bb': 10, 'B': 11}


def parse(s):
    m = re.match(r'\s*([A-G][#b]?)\s+(major|minor)', s or '')
    return (PC[m.group(1)], m.group(2)) if m else None


def score(e, r):
    (te, me), (tr, mr) = e, r
    if (te, me) == (tr, mr):
        return 1.0
    if me == mr and (te - tr) % 12 in (5, 7):
        return 0.5
    if me != mr and ((mr == 'minor' and te == (tr + 3) % 12) or (mr == 'major' and te == (tr + 9) % 12)):
        return 0.3
    if me != mr and te == tr:
        return 0.2
    return 0.0


rows = list(csv.DictReader(open(sys.argv[1])))
ks = {j['id']: parse(j['key']) for j in map(json.loads, open(sys.argv[2]))}
bad = sum(1 for r in rows for c, n in (('kuartz_key', 'kuartz'), ('mixed_in_key_11_key', 'mik'), ('traktor_pro_4_key', 'traktor'))
          for lab, suf in (('reference_key_expert_revised', 'revised'), ('reference_key_original', 'original'))
          if parse(r[lab]) and parse(r[c]) and r[f'{n}_score_{suf}'] != '' and abs(score(parse(r[c]), parse(r[lab])) - float(r[f'{n}_score_{suf}'])) > 1e-9)
print('per-track scores that differ from the file:', bad)
for lab, name in (('reference_key_expert_revised', 'GiantSteps+'), ('reference_key_original', 'original labels')):
    sel = [r for r in rows if parse(r[lab]) and r['beatport_id'] in ks]
    res = {}
    for prog, get in (('Kuartz', lambda r: parse(r['kuartz_key'])), ('Keysh', lambda r: ks[r['beatport_id']]),
                      ('Mixed In Key 11', lambda r: parse(r['mixed_in_key_11_key'])), ('Traktor Pro 4.1', lambda r: parse(r['traktor_pro_4_key']))):
        res[prog] = [score(get(r), parse(r[lab])) if get(r) else 0.0 for r in sel]
    print(f'{name} ({len(sel)} tracks)')
    for prog, v in res.items():
        print(f'  {prog:16s} exactly right {100 * sum(x == 1 for x in v) / len(v):.1f}%  score {100 * sum(v) / len(v):.1f}')
    rng = random.Random(0); n = len(sel)
    for other in ('Kuartz', 'Mixed In Key 11', 'Traktor Pro 4.1'):
        d = sorted(100 * sum(res['Keysh'][i] - res[other][i] for i in idx) / n for idx in ([rng.randrange(n) for _ in range(n)] for _ in range(10000)))
        print(f'  Keysh - {other}: {100 * (sum(res["Keysh"]) - sum(res[other])) / n:+.1f} (95% {d[250]:+.1f} to {d[9750]:+.1f})')
