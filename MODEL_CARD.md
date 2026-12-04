# Keysh model card

Keysh finds the musical key of a song: a probability for each of the 24 major and minor keys, for the whole song,
its opening and its close, plus the song's tuning offset in cents. It is a small time-aware convolutional network,
127,816 weights in a 0.5 MB file, trained from scratch on 2026-11-28.

| | |
|---|---|
| Model | `keysh-128k-20261128` |
| File | `keysh/keysh-128k.onnx` (ONNX, float32), sha256 `e6c83d239c3a24ce3dac8f9ea1387665be96bde6d41e906378d4f16ee237acf2` |
| Run-time code | `keysh/model.py`, `keysh/audio.py`, `keysh/__init__.py` |
| Training code | `training/keysh_frames.py`, `keysh_cnn.py`, `keysh_net_onnx.py` |
| Code licence | MIT (`LICENSE`) |
| Weights licence | CC BY-NC-SA 4.0 (`LICENSES/CC-BY-NC-SA-4.0.txt`) |

## How it works

- **Input.** The natural log of 1 + a constant-Q spectrogram (`librosa.cqt`): audio resampled to 22,050 Hz, 144 bins
  at 24 per octave from 41.2 Hz, hop 4,096 samples (about 5 frames a second). Drums are left in. The input is not
  tuning-corrected; correcting it lowered the score.
- **Network.** Six 2D convolution layers (5x5 then 3x3, 8 / 16 / 32 channels times 2, GroupNorm, ELU) with two
  frequency poolings, so together they see about 2 to 3 seconds at a time. Then a mean over time and one linear layer
  to 24 keys.
- **Song, opening, close.** The song key is the network over all 30-second excerpts back to back (up to four: the
  first and last 30 s of the music and two from the middle; see `keysh/audio.py`).
  The opening and closing keys come from the first and last excerpt alone (none if an excerpt is shorter than 1 s).
- **Tuning.** A separate peak-based step, not the network: an 8,192-point STFT, spectral peaks between 100 and
  2,000 Hz, parabolic interpolation and a circular mean of their offsets from A440. About 31 ms a song.
- **Where it runs.** CPU through ONNX Runtime (default) or OpenVINO. Both give identical keys in float32 (as does a
  Vulkan GPU through ONNX Runtime's WebGPU provider). Half precision and int8 change some keys and are not used.

## Training data

9,359 labelled songs. Each was shown in random transpositions (the spectrogram shifted, the label rotated with it),
in random 24-second crops, for 20 epochs. GiantSteps+ (566 tracks) was held out and never trained on.

| Source | Songs | What we used | Licence stated by the source |
|---|---|---|---|
| FMA key labels ([Zenodo 12759100](https://zenodo.org/records/12759100)) on Free Music Archive audio ([FMA](https://github.com/mdeff/fma)) | 5,483 | Labels + 30 s clips | Labels CC BY 4.0. FMA metadata CC BY 4.0; audio under each artist's own licence; "meant for research purposes" |
| Beatport EDM Key Dataset ([Zenodo 1101082](https://zenodo.org/records/1101082)) | 1,392 | Labels + audio | CC BY-SA 4.0 on the record; the audio is Beatport store previews |
| GTZAN, with key labels from [dataset-gtzan-key](https://github.com/audiocontentanalysis/dataset-gtzan-key) | 836 | Labels + 30 s clips | Key labels MIT. GTZAN audio: no licence stated |
| [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) piano | 731 | Key from piece titles + audio | CC BY-NC-SA 4.0 |
| A private collection, Hooktheory labels via [Sheet Sage](https://github.com/chrisdonahue/sheetsage) (Donahue et al. 2022) | 430 | Labels | CC BY-NC-SA 3.0 (Hooktheory user contributions) |
| A private collection, Isophonics (Beatles, Queen) and McGill Billboard labels | 219 | Labels | Isophonics: no licence stated. Billboard: CC0 (per [mirdata](https://mirdata.readthedocs.io/en/stable/source/quick_reference.html); McGill's page is offline) |
| A private collection, [Rock Corpus](http://rockcorpus.midside.com/) RS200 labels (de Clercq and Temperley) | 97 | Labels | CC BY 4.0 |
| [Musopen](https://archive.org/details/MusopenCollectionAsFlac) orchestra, quartets and Chopin | 81 | Key from titles + first 30 s | Public Domain Mark 1.0 / CC0 1.0 (archive.org items) |
| [Schubert Winterreise Dataset](https://zenodo.org/records/5139893) | 48 | Labels + first 30 s | CC BY 3.0; the other sources in it are public domain |
| A private collection, McGill Billboard labels (looser match) | 42 | Labels | CC0 (as above) |

The private collection is the author's own purchased recordings. Only their labels come from the sources above; the audio is
not distributed. Live, demo and alternate recordings were removed from the library labels, which describe the studio
versions.

**About the weights licence.** MAESTRO and the Hooktheory labels are non-commercial share-alike, so the weights are
CC BY-NC-SA 4.0 (adaptations of BY-NC-SA 3.0 material may use 4.0). Whether trained weights are an adaptation of their
training data at all is legally unsettled. The Beatport set is CC BY-SA 4.0, which on a strict reading asks for BY-SA
on adaptations; we keep the share-alike condition and add non-commercial, and say so here. Hooktheory's current site
terms forbid training on data taken from the site; these labels come from the Sheet Sage release instead. If you need
weights free of these conditions, retrain on data you are allowed to use (below).

## Accuracy

Strict MIREX weighted score: exact key 1, a fifth above .5, relative major/minor .3, same tonic other mode .2. Every
number except GiantSteps is cross-validated (5 folds; songs grouped so one album, piece, Beatport artist or block of
neighbouring FMA / GTZAN tracks never straddles the split). GiantSteps was never trained on: none of the 1,392 Beatport training previews shares a Beatport ID or an
artist and title with the 600 GiantSteps previews (checked 2026-12-03).

| Test set (songs) | Score | Exactly right |
|---|---|---|
| Classical: MAESTRO, Musopen, Schubert (860) | .834 | |
| GiantSteps+ (expert-checked labels, 566) | .817 | 78.1% |
| GiantSteps Key (original 2015 labels, 599 of 604) | .745 | 70.0% |
| A private rock / pop / soul / country collection (569) | .758 | |
| FMA electronic (634) | .705 | |
| FMA other genres (4,849) | .674 | |
| Hip-hop: FMA + the collection (162) | .669 | |

On GiantSteps+ it scores .832 with credit for a fifth in either direction (the lenient rule some benchmarks use). On
the original GiantSteps Key labels, Knees et al. (ISMIR 2015, Table 5) report for the 2015 versions of popular
software: Rekordbox 3.2.2 71.85% exact / 79.55, Mixed In Key 7 67.22% / 74.60, KeyFinder 45.36% / 59.30, Queen Mary
key detector 39.40% / 52.90, Essentia 30.46% / 44.85 (same tracks, labels and scoring; Keysh run with the released
package).

Against current versions: Kuartz's November 2026 benchmark (https://kuartz.app/learn/key-detection-benchmark/) published
per-track answers for Kuartz, Mixed In Key 11 and Traktor Pro 4.1 on the same previews. Scored the same way (MIREX
weights, a fifth credited in either direction), on GiantSteps+ (566 tracks) exactly right / score: Kuartz 79.7% / 84.2,
Keysh 78.1% / 83.2, Mixed In Key 11 77.2% / 82.8, Traktor Pro 4.1 69.1% / 76.6; on the original labels (565): 72.6% /
77.8, 71.2% / 77.1, 72.4% / 78.0, 65.3% / 73.2. Keysh vs Kuartz and Mixed In Key is within bootstrap noise on both;
Traktor is clearly behind. Script and per-track Keysh answers: research/benchmarks/.

## Limits

- One key per song, opening and close. A key change in the middle of a song is not tracked.
- The network does not explain its answers.
- Labels come from different sources with different habits (crowd labels, experts, piece titles), and some songs
  genuinely sit between keys.
- Cost: about 80 ms of CPU a song for the spectrogram and the network on one thread, plus 31 ms for tuning. Loading
  takes several seconds the first time in a process.

## Retraining on your own data

1. Make a labels file, one JSON object per line: `{"key": "mine/0001", "path": "/audio/song.flac", "seconds": 30,
   "set": "mine", "tonic_pc": 9, "mode": "minor"}`. `key` is a unique ID for the track (not the musical key);
   the musical key is `tonic_pc` (0 for C to 11 for B) and `mode` (`major`, `minor` or `ambiguous`). With `seconds` set, the first that many seconds of the file are used. Without it the script uses
   Keysh's own excerpts (`keysh/audio.py`).
2. Build the spectrograms: `python training/keysh_frames.py labels.jsonl frames-0.npz` (split big sets into
   `frames-0.npz`, `frames-1.npz`, ... in one folder).
3. Train: `WIDE=2 python training/keysh_cnn.py FRAMES_DIR out.npz 20` (PyTorch). It writes cross-validated probabilities for
   every song to `out.npz` and the final model to `out.pt`. Songs whose `set` is `giantsteps` are held out as the test.
4. Export: `WIDE=2 python training/keysh_net_onnx.py export out.pt mymodel`, which writes `mymodel-f32.onnx`.
   Use it with `keysh.Keysh(model_path='mymodel-f32.onnx')` or `keysh --model mymodel-f32.onnx ...`.

Weights you train only on data you are free to use are yours to license as you wish; the MIT licence on the code
allows that.

## Credits

Made by dmckean44 with Claude Opus 5.5 (Anthropic), which did most of the research, training and code.

Free Music Archive (Defferrard et al.) and the FMA key labels; the Beatport EDM Key Dataset (Ángel Faraldo, MTG,
Universitat Pompeu Fabra); GTZAN (George Tzanetakis) and its key annotations; MAESTRO (Google Magenta); Sheet Sage and
the Hooktheory community; Isophonics (Centre for Digital Music, Queen Mary University of London); the McGill Billboard
Project; the Rock Corpus (Trevor de Clercq and David Temperley); Musopen; the Schubert Winterreise Dataset (Weiß et
al.); GiantSteps (Knees, Faraldo et al.) for the test set.
