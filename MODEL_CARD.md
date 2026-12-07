# Keysh model card

Keysh finds the musical key of a song: a probability for each of the 24 major and minor keys, for the whole song,
its opening and its close, how much of the music is on each of the 12 notes, plus the song's tuning offset in cents.
It is a small pitch-equivariant convolutional network, 161,834 weights in a 0.67 MB file, trained from scratch on
2026-12-07.

| | |
|---|---|
| Model | `keysh-162k-20261207` |
| File | `keysh/keysh-162k.onnx` (ONNX, float32), sha256 `b3dc1a9780f796c15bedac4318c1a455cc82967d4b981f0535b70e88d151debb` |
| Run-time code | `keysh/model.py`, `keysh/audio.py`, `keysh/__init__.py` |
| Network code | `training/keysh3e.py` (written by Claude Fable 5.2, Anthropic) |
| Earlier key-only network | `training/keysh_frames.py`, `keysh_cnn.py`, `keysh_net_onnx.py` (see Retraining) |
| Code licence | MIT (`LICENSE`) |
| Weights licence | CC BY-NC-SA 4.0 (`LICENSES/CC-BY-NC-SA-4.0.txt`) |

## How it works

- **Input.** The natural log of 1 + a constant-Q spectrogram (`librosa.cqt`): audio resampled to 22,050 Hz, 144 bins
  at 24 per octave from 41.2 Hz, hop 4,096 samples (about 5 frames a second). Drums are left in. The input is not
  tuning-corrected; correcting it lowered the score.
- **Network.** Pitch-equivariant: three 2D convolutions bring the spectrogram down to one bin per semitone, the
  semitones are folded into the 12 notes (with three overlapping registers kept as channels), and two convolutions run
  around the circle of 12 notes with the same weights at every note. Moving a song up a semitone therefore moves its
  answers up a semitone, nearly exactly (the three register windows and the ends of the frequency range break it a
  little; the training still uses random transpositions for that), so each training song teaches all 12 keys. Over time the key head takes the
  mean and the note head an attention-weighted mean; both heads read the circle starting at each note with shared
  weights (`training/keysh3e.py`). Outputs: 24 key logits, divided by a temperature of 0.9 fitted on held-out songs
  (calibration error 1.6 points, from 5.3), and 12 note shares that sum to 1. The file also carries two outputs Keysh
  doesn't report (a home-note and a used-notes head, trained as helpers).
- **Song, opening, close.** The song key is the network over all 30-second excerpts back to back (up to four: the
  first and last 30 s of the music and two from the middle; see `keysh/audio.py`). The opening and closing keys and
  notes come from the first and last 30 s of the music alone (none if an excerpt is shorter than 1 s).
- **Tuning.** A separate peak-based step, not the network: an 8,192-point STFT, spectral peaks between 100 and
  2,000 Hz, parabolic interpolation and a circular mean of their offsets from A440. About 31 ms a song.
- **Where it runs.** CPU through ONNX Runtime (default) or OpenVINO. Both give identical keys in float32 (as does a
  Vulkan GPU through ONNX Runtime's WebGPU provider). Half precision and int8 change some keys and are not used.

## Training data

Each example was shown in random transpositions (the spectrogram shifted, the labels rotated with it) and random crops,
for 12,000 steps of 64. A quarter of each batch came from songs in modes other than plain major and minor, about 7%
from classical recordings and 5% from generated pieces in rare modes. GiantSteps+ (566 tracks) was held out and never
trained on.

| Source | Songs | What we used | Licence stated by the source |
|---|---|---|---|
| FMA key labels ([Zenodo 12759100](https://zenodo.org/records/12759100)) on Free Music Archive audio ([FMA](https://github.com/mdeff/fma)) | 5,483 | Labels + 30 s clips | Labels CC BY 4.0. FMA metadata CC BY 4.0; audio under each artist's own licence; "meant for research purposes" |
| Beatport EDM Key Dataset ([Zenodo 1101082](https://zenodo.org/records/1101082)) | 1,392 | Labels + audio | CC BY-SA 4.0 on the record; the audio is Beatport store previews |
| GTZAN, with key labels from [dataset-gtzan-key](https://github.com/audiocontentanalysis/dataset-gtzan-key) | 836 | Labels + 30 s clips | Key labels MIT. GTZAN audio: no licence stated |
| [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) piano | 731 | Key from piece titles + audio | CC BY-NC-SA 4.0 |
| Hooktheory song sections from the [Sheet Sage](https://github.com/chrisdonahue/sheetsage) release (Donahue et al. 2022), with the YouTube recordings it aligns them to | 14,999 sections | Key, mode and the melody and chord notes as labels; audio streamed from YouTube for training only | CC BY-NC-SA 3.0 (Hooktheory user contributions); YouTube audio not distributed |
| A private collection, Hooktheory labels via Sheet Sage | 430 | Labels | CC BY-NC-SA 3.0 |
| [KeyFinder v2 dataset](https://www.ibrahimshaath.co.uk/keyfinder/) (Ibrahim Sha'ath, 2014), with a YouTube recording of each track | 809 | Labels; audio from YouTube for training only | No licence stated for the labels; YouTube audio not distributed |
| Flamenco recordings from YouTube (soleá, seguiriya, bulerías, tangos, tientos, taranta and other forms in the flamenco mode) | 638 | Home note from two musical cues that had to agree; audio for training only | Our own labels; YouTube audio not distributed |
| Generated pieces: Hooktheory melodies and chords in Phrygian, Phrygian dominant, Lydian and harmonic minor, played with sampled instruments | 5,859 | Audio + the notes we generated | Instruments: [Karoryfer](https://karoryfer.com/) and [VCSL](https://github.com/sgossner/VCSL) (CC0); drum parts separated from the private collection |
| A private collection, McGill Billboard labels (whole songs, home note only) | 130 | Labels | CC0 (per [mirdata](https://mirdata.readthedocs.io/en/stable/source/quick_reference.html); McGill's page is offline) |
| A private collection, [Rock Corpus](http://rockcorpus.midside.com/) RS200 labels (de Clercq and Temperley) | 97 | Labels | CC BY 4.0 |
| A private collection, Isophonics (Beatles, Queen) and McGill Billboard labels | 81 | Labels | Isophonics: no licence stated. Billboard: CC0 |
| [Musopen](https://archive.org/details/MusopenCollectionAsFlac) orchestra, quartets and Chopin | 81 | Key from titles + first 30 s | Public Domain Mark 1.0 / CC0 1.0 (archive.org items) |
| [Schubert Winterreise Dataset](https://zenodo.org/records/5139893) | 48 | Labels + first 30 s | CC BY 3.0; the other sources in it are public domain |

The private collection is the author's own purchased recordings. Only their labels come from the sources above; the audio is
not distributed. Live, demo and alternate recordings were removed from the library labels, which describe the studio
versions. 180 songs of the collection were kept out of training as test songs. No audio from YouTube is in this
repository or in the model file.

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
artist and title with the 600 GiantSteps previews (checked 2026-12-03), and KeyFinder tracks with a GiantSteps title
were left out. The two rows from the private collection leave out every song with a Hooktheory recording among the
training clips (353 of the 569 rock / pop / soul songs, 8 of the 162 hip-hop songs).

| Test set (songs) | Score | Exactly right |
|---|---|---|
| Classical: MAESTRO, Musopen, Schubert (860) | .865 | |
| GiantSteps+ (expert-checked labels, 566) | .819 | 78.3% |
| GiantSteps Key (original 2015 labels, 599 of 604) | .760 | 71.8% |
| A private rock / pop / soul / country collection (216) | .813 | |
| FMA electronic (634) | .719 | |
| FMA other genres (4,849) | .684 | |
| Hip-hop: FMA + the collection (154) | .686 | |

The original-label row and the exactly-right figures are the released package on the previews. On GiantSteps+ it scores .832 with credit for a fifth in
either direction (the lenient rule some benchmarks use). On the original GiantSteps Key labels, Knees et al. (ISMIR
2015, Table 5) report for the 2015 versions of popular software: Rekordbox 3.2.2 71.85% exact / 79.55, Mixed In Key 7
67.22% / 74.60, KeyFinder 45.36% / 59.30, Queen Mary key detector 39.40% / 52.90, Essentia 30.46% / 44.85 (same tracks,
labels and scoring).

Against current versions: Kuartz's November 2026 benchmark (https://kuartz.app/learn/key-detection-benchmark/) published
per-track answers for Kuartz, Mixed In Key 11 and Traktor Pro 4.1 on the same previews. Scored the same way (MIREX
weights, a fifth credited in either direction), on GiantSteps+ (566 tracks) exactly right / score: Kuartz 79.7% / 84.2,
Keysh 78.3% / 83.2, Mixed In Key 11 77.2% / 82.8, Traktor Pro 4.1 69.1% / 76.6; on the original labels (565): 72.6% /
77.8, 72.9% / 78.4, 72.4% / 78.0, 65.3% / 73.2. Keysh vs Kuartz and Mixed In Key is within bootstrap noise on both;
Traktor is clearly behind. Script and per-track Keysh answers: research/benchmarks/
(`kuartz-comparison-2026-12-07.txt`).

Calibration: on 4,284 held-out items (GiantSteps, held-out Hooktheory artists, held-out KeyFinder artists) the
confidence of the top key is off by 1.6 points on average (expected calibration error), after dividing the key logits
by 0.9.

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

Made by dmckean44 with Claude Opus 5.5 (Anthropic), which did most of the research, training and code. The network
(`training/keysh3e.py`) was designed by Claude Fable 5.2 (Anthropic).

Free Music Archive (Defferrard et al.) and the FMA key labels; the Beatport EDM Key Dataset (Ángel Faraldo, MTG,
Universitat Pompeu Fabra); GTZAN (George Tzanetakis) and its key annotations; MAESTRO (Google Magenta); Sheet Sage and
the Hooktheory community; Isophonics (Centre for Digital Music, Queen Mary University of London); the McGill Billboard
Project; the Rock Corpus (Trevor de Clercq and David Temperley); Musopen; the Schubert Winterreise Dataset (Weiß et
al.); the KeyFinder v2 dataset (Ibrahim Sha'ath); the Karoryfer and VCSL (Versilian Community Sample Library) sample
libraries; GiantSteps (Knees, Faraldo et al.) for the test set.
