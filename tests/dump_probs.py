"""Write each file's song / open / close probabilities and tuning (developer check across library versions).
    python tests/dump_probs.py FILE_LIST.txt OUT.jsonl"""
import json, sys
import keysh
k = keysh.Keysh()
with open(sys.argv[2], 'w') as w:
    for p in (l.rstrip('\n') for l in open(sys.argv[1]) if l.strip()):
        r = k.analyze(p)
        import librosa
        w.write(json.dumps(dict(path=p, librosa=librosa.__version__, song=r.song.probabilities,
                                open=r.opening.probabilities if r.opening else None,
                                close=r.closing.probabilities if r.closing else None, cents=r.tuning_cents,
                                cqt_cache=keysh.model._CQT_STATE['patched'])) + '\n')
