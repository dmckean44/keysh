"""Released Keysh on every GiantSteps preview: one JSON line per track (beatport id, key name), for a per-track
comparison with the Kuartz benchmark CSV (same tracks, their labels and their scoring).
    python keysh_gs_tracks.py GIANTSTEPS_AUDIO_DIR > keysh-giantsteps-tracks.jsonl
GIANTSTEPS_AUDIO_DIR holds the GiantSteps Key previews as "<beatport id> <artist - title>.mp3" (the dataset's own
download script, https://github.com/GiantSteps/giantsteps-key-dataset)."""
import glob, json, os, sys
import keysh
k = keysh.Keysh()
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.mp3'))):
    r = k.analyze(f)
    print(json.dumps(dict(id=os.path.basename(f).split(' ')[0], key=r.key, confidence=round(r.confidence, 4))), flush=True)
