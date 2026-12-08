# Keysh

Keysh estimates the musical key of an audio file. It's a small neural network (162,000 weights, a 0.67 MB file) that
analyses a song in about 0.12 s on one CPU thread, plus the time to decode the audio. Along with the key it reports how confident it is, the next most likely
key, the keys of the first and last 30 seconds, how much of the music is on each of the 12 notes, and how far the
recording is from A440 tuning.

The name is said like "quiche", and derived from "key-ish". It started as a key detector for a music radio project and grew into its own package.

```
$ keysh "Rebel Yell/07 - Crank Call.flac"
Rebel Yell/07 - Crank Call.flac   E   12B   0.73 (parallel Em 0.19)   open E   close E   +5 cents
```

That line reads: E major (Camelot 12B) with probability 0.73, E minor next at 0.19, the song opens and ends in E, and
the recording is 5 cents sharp. When the top probability is low, or a runner-up sits close behind it, that's a hint
to check the song by ear.

## Install

```
pip install keysh
pip install "keysh[openvino]"    # optional OpenVINO runtime, same results
```

Python 3.9 or newer. No GPU needed. Keysh reads whatever libsndfile reads: FLAC, WAV, AIFF, OGG, Opus and MP3.

The model file and its card are also on [Hugging Face](https://huggingface.co/dmckean44/keysh).

## Usage

```
keysh song.flac
keysh ~/Music/Album                 # folders are searched recursively
keysh --json song.mp3               # one JSON object per song
keysh --json --probabilities x.wav  # include all 24 key probabilities
keysh --no-tuning ~/Music            # skip the tuning offset, about 10% faster
keysh --jobs 4 ~/Music               # files analysed at once (default: one per CPU core, at most 8)
```

By default Keysh analyses one file per CPU core at a time, up to 8, and prints results in the same order either way.
Each extra job needs about 360 MB of memory. On four cores, 60 songs took 8 seconds with `--jobs 4 --no-tuning` against
35 seconds one at a time (decoding included). Most of the time per song goes into decoding the audio, so a big library
mostly benefits from more cores.

From Python:

```python
import keysh

k = keysh.Keysh()                  # loading takes a few seconds, so reuse it
r = k.analyze("song.flac")
r.key, r.camelot, r.confidence     # ('A minor', '8A', 0.71)
r.relative, r.parallel             # relative and parallel keys with their probabilities
r.major_probability                # 0.18
r.opening.key, r.closing.key       # keys of the first and last 30 seconds
r.tuning_cents                     # -3.2 (None with k.analyze(path, tuning=False))
r.notes                            # {'C': 0.21, 'C#': 0.0, 'D': 0.09, ...}: share of the music on each note
r.opening.notes, r.closing.notes   # the same for the first and last 30 seconds
r.as_dict(probabilities=True)
```

If you already have decoded audio, `k.from_excerpts([mono_array, ...], sample_rate)` returns the raw probabilities
and note shares. `--json` includes the note shares too.

A few notes on the outputs:

- The relative key uses the same notes (C major and A minor). The parallel key has the same tonic in the other mode
  (A minor and A major). Along with a fifth away, these are the most common mix-ups, so Keysh reports both.
- `major_probability` near 0.5 means the song sits between major and minor. Blues-based and modal songs often do.
- The confidence is calibrated on songs Keysh never trained on: of the songs where it says 0.8, about 80% are right.
- The note shares say how much of the music is on each pitch, whatever the octave. They sum to 1. A note that's only
  passed through gets a small share.
- The opening and closing are always the first and last 30 seconds of the music, so in a song under a minute they
  overlap.
- Old records and transfers made at the wrong speed are often 20-40 cents off. If you mix by key, correct the pitch
  before trusting it.

## Accuracy

Scores use the MIREX weighting: 1 for the right key, 0.5 for a fifth away, 0.3 for the relative key, 0.2 for the
parallel key. Where a table credits a fifth in both directions rather than only above, it says so.

### Compared with current DJ software

In November 2026 Kuartz published a test of its own key engine against Mixed In Key 11 and Traktor Pro 4.1
([Kuartz key detection benchmark](https://kuartz.app/learn/key-detection-benchmark/)). It uses the GiantSteps
previews, two-minute Beatport clips of house, techno, drum and bass and so on, scored against the expert-corrected
GiantSteps+ labels and against the original 2015 labels. They published every program's answer for every track, so I
ran the released Keysh package on the same previews and scored it the same way, against their labels. Their scoring
credits a fifth in either direction. Keysh never saw these tracks in training.

| Software | GiantSteps+, exactly right | GiantSteps+, score | Original labels, exactly right | Original labels, score |
|---|---|---|---|---|
| Kuartz (November 2026) | 79.7% | 84.2 | 72.6% | 77.8 |
| Keysh | 78.3% | 83.2 | 72.9% | 78.4 |
| Mixed In Key 11 | 77.2% | 82.8 | 72.4% | 78.0 |
| Traktor Pro 4.1 | 69.1% | 76.6 | 65.3% | 73.2 |

GiantSteps+ has 566 tracks with a single clear key; 565 of them have an original label. Keysh is within 1.4 points
of Kuartz and Mixed In Key exactly right and 1 point on the score, and a bootstrap over the tracks puts every gap inside
the noise (Keysh minus Kuartz on GiantSteps+: -0.9, 95% range -2.7 to +0.8; on the original labels Keysh has the highest
score, +0.5 over Kuartz, 95% range -1.2 to +2.2). Traktor is clearly behind. The Kuartz
results come from the company itself, and all of this is club music in two-minute clips; nobody has compared these
programs on other genres. The per-track results and the scoring script are in
[research/benchmarks/](https://github.com/dmckean44/keysh/tree/main/research/benchmarks) (`kuartz-comparison-2026-12-07.txt`).

### Older results

Knees et al. scored the 2015 versions of the popular tools on the original GiantSteps labels
([ISMIR 2015](https://archives.ismir.net/ismir2015/paper/000246.pdf), Table 5), crediting a fifth only above. Keysh,
scored the same way on the 599 previews still available:

| Software | Exactly right | MIREX score |
|---|---|---|
| Rekordbox 3.2.2 | 71.9% | 79.6 |
| Keysh | 71.8% | 76.0 |
| Mixed In Key 7 | 67.2% | 74.6 |
| KeyFinder | 45.4% | 59.3 |
| Queen Mary key detector (used by Mixxx) | 39.4% | 52.9 |
| Essentia | 30.5% | 44.9 |

Rekordbox's current version hasn't been tested on these tracks as far as I know.

### Other kinds of music

These are cross-validated in five folds. An album, artist, classical piece or run of neighbouring clips never appears
on both the training and the test side. Keysh also learned from YouTube recordings of songs with Hooktheory labels, so
the two rows from the collection leave out every song that has a recording among them.

| Music (songs tested) | MIREX score |
|---|---|
| Classical: piano, orchestra, string quartets, art song (860) | 86.5 |
| Techno and house, GiantSteps+ (566, never trained on) | 81.9 |
| Rock, pop, soul and country from the 1950s on, from one large collection (216) | 81.3 |
| Electronic, Free Music Archive (634) | 71.9 |
| The rest of the Free Music Archive: folk, jazz, experimental, world and more (4,849) | 68.4 |
| Hip-hop, from the Free Music Archive and the collection (154) | 68.6 |

The Free Music Archive and hip-hop scores are lower partly because a lot of those songs have no single clear key, and
their labels come from volunteers rather than trained annotators. I haven't measured jazz separately, because the
usual jazz test set was part of the training data.

## How it works

1. Keysh reads up to four 30-second excerpts: the first and last 30 seconds of music (silence at either end is
   skipped) and two from the middle. Overlapping excerpts are merged, so songs under about 105 seconds are read
   whole.
2. Each excerpt becomes a log-compressed constant-Q spectrogram (librosa): 144 bins at 24 per octave from 41.2 Hz to
   2.6 kHz, about 5 frames a second. Drums are left in.
3. A few convolution layers bring the spectrogram down to one row per semitone and fold it onto the 12 notes. Two more
   run around the circle of notes with the same weights at every note, so the network treats every key nearly alike:
   moving a song up a semitone moves its answers up a semitone, apart from small differences from the low and high
   ends of the range. Averaged over time, this gives the 24 key probabilities and the 12 note shares. The network
   runs three times per song: once over all the excerpts back to back for the song's answers, and once each over the
   first and last 30 seconds of the music for the opening and closing.
4. Tuning is measured separately from spectral peaks between 100 Hz and 2 kHz, averaging their offsets from A440 on a
   circle.

On one CPU thread a song takes about 45 ms for the spectrogram, 50 ms for the three network passes and 30 ms for
tuning, plus decoding.

Training data and the details of each licence are in [MODEL_CARD.md](https://github.com/dmckean44/keysh/blob/main/MODEL_CARD.md).

## Limits

- One key per song, plus the opening and closing keys. Key changes in the middle aren't tracked.
- The note shares are what the network hears in the mix, not a transcription: they don't say which instrument plays
  a note, or when.
- The network can't tell you why it chose a key.
- Some songs don't have one right answer. That's what the confidence, runner-up and major probability are for.

## License

The code is MIT ([LICENSE](https://github.com/dmckean44/keysh/blob/main/LICENSE)).

The model weights (`keysh/keysh-162k.onnx`) are CC BY-NC-SA 4.0
([LICENSES/CC-BY-NC-SA-4.0.txt](https://github.com/dmckean44/keysh/blob/main/LICENSES/CC-BY-NC-SA-4.0.txt)), because
some of the training data is non-commercial share-alike. Whether a dataset's licence carries over to weights trained
on it isn't legally settled, so the weights carry those terms to be safe. If you need weights without them, the model card
explains how to retrain on data you're allowed to use, and weights you train are yours.

## Credits

Written by dmckean44 with Claude Opus 5.5 (Anthropic), which did most of the research, training and code; the network
itself was designed by Claude Fable 5.2 (Anthropic). Training and test data: the Free Music Archive and its key labels,
the Beatport EDM Key Dataset, GTZAN with its key annotations, MAESTRO, Sheet Sage and the Hooktheory community, Ibrahim
Sha'ath's KeyFinder dataset, Isophonics, the McGill Billboard Project, the Rock Corpus, Musopen, the Schubert Winterreise
Dataset, the Karoryfer and VCSL sample libraries, and GiantSteps for testing. Full credits are in the
[model card](https://github.com/dmckean44/keysh/blob/main/MODEL_CARD.md).
