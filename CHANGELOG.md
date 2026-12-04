# Changelog

## 1.1.0 (2026-12)

- `--jobs N` analyses several files at once. The default is one per CPU core, at most 8; each job needs about 360 MB.
  Results come out in the same order as with one job.
- `--no-tuning` (and `analyze(path, tuning=False)`) skips the tuning measurement, which is about a tenth of the time
  per song. Keys and probabilities are unchanged; `tuning_cents` is `None`.
- If a worker can't start (for example a wrong `--model` path) or dies, Keysh stops with exit code 2 instead of
  hanging. Ctrl-C and a closed pipe (`keysh ... | head`) stop the run straight away.
- README: comparison with current DJ software (Kuartz, Mixed In Key 11, Traktor Pro 4.1) on the Kuartz benchmark.

## 1.0.0 (2026-11)

First release.
