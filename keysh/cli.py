"""keysh FILE_OR_FOLDER [...] : the key of each song.

One line per song: path, key, Camelot code, confidence, then the opening and closing keys and the tuning offset.
--json prints one JSON object per song instead (add --probabilities for all 24). Folders are searched recursively for
audio files that libsndfile can read (FLAC, WAV, AIFF, OGG, MP3, ...). --jobs N analyzes N files at once (default: one
per CPU core, at most 8); results are printed in the same order as with one job. --no-tuning skips the tuning step (about a tenth
of the time per song; the keys are unchanged).
"""
import argparse
import json
import os
import sys
from pathlib import Path

AUDIO = {'.flac', '.wav', '.aif', '.aiff', '.ogg', '.oga', '.opus', '.mp3'}


def files(args):
    for a in args:
        p = Path(a)
        if p.is_dir():
            yield from sorted(q for q in p.rglob('*') if q.is_file() and q.suffix.lower() in AUDIO)
        else:
            yield p


_K = None          # the worker's model (one per process)


def _init(runtime, threads, model_path):
    global _K
    import keysh
    _K = keysh.Keysh(runtime=runtime, threads=threads, **({'model_path': model_path} if model_path else {}))


def _one(job):
    """(path, tuning) -> (path, Result or None, error text or None); runs in a worker (or in-process with one job)."""
    f, tuning = job
    try:
        return f, _K.analyze(f, tuning=tuning), None
    except Exception as e:   # noqa: BLE001  (one unreadable file must not stop a folder)
        return f, None, str(e)


def _cores():
    try:
        return len(os.sched_getaffinity(0))      # respects CPU limits (containers, taskset)
    except AttributeError:
        return os.cpu_count() or 1


def _stop(ex):
    """Cancel queued files and stop the workers now (Ctrl-C, a closed pipe, a dead worker)."""
    if ex is None:
        return
    import multiprocessing as mp
    procs = list((getattr(ex, '_processes', None) or {}).values())   # taken first: shutdown() forgets them
    ex.shutdown(wait=False, cancel_futures=True)
    for p in procs + mp.active_children():         # also workers started but not yet registered
        if p.is_alive():
            p.terminate()


def _drop_stdout():
    """After a write error (closed pipe, full disk) the interpreter would retry the failed flush at exit and replace the
    exit status; point stdout at devnull so the status we return stands."""
    try:
        sys.stdout.flush()
    except Exception:                              # noqa: BLE001
        try:                                       # point fd 1 itself at devnull, so neither sys.stdout nor
            fd = os.open(os.devnull, os.O_WRONLY)  # sys.__stdout__ can fail again at exit (the Python docs' recipe)
            os.dup2(fd, sys.stdout.fileno())
            os.close(fd)
        except Exception:                          # noqa: BLE001  no real file descriptor
            sys.stdout = open(os.devnull, 'w')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='keysh', description='The musical key of each song, with how sure Keysh is.')
    ap.add_argument('paths', nargs='+', help='audio files or folders')
    ap.add_argument('--json', action='store_true', help='one JSON object per song')
    ap.add_argument('--probabilities', action='store_true', help='with --json: all 24 key probabilities')
    ap.add_argument('--runtime', default='onnxruntime', choices=['onnxruntime', 'openvino'])
    ap.add_argument('--threads', type=int, default=1, help='threads per network call')
    ap.add_argument('--jobs', '-j', type=int, default=0, help='files analyzed at once (default: one per CPU core, at most 8; each job needs about 360 MB)')
    ap.add_argument('--no-tuning', action='store_true', help='skip the tuning offset (faster; keys unchanged)')
    ap.add_argument('--model', default=None, help='a retrained model (.onnx) in place of the bundled one')
    a = ap.parse_args(argv)
    if a.jobs < 0 or a.threads < 1:
        ap.error('--jobs must be 0 (one per core) or more, --threads 1 or more')
    todo = [(f, not a.no_tuning) for f in files(a.paths)]
    jobs = min(a.jobs or min(_cores(), 8), max(1, len(todo)))      # default capped at 8: ~360 MB per worker
    ex = None
    bad = 0
    try:
        # setup inside the try: map() submits every file at once, so Ctrl-C or a failed worker
        # start can arrive here too
        if jobs == 1:
            _init(a.runtime, a.threads, a.model)
            results = map(_one, todo)
        else:
            # ProcessPoolExecutor: a worker that dies or fails to start raises
            # BrokenProcessPool instead of hanging, and queued files can be cancelled. map() keeps the input order.
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            ex = ProcessPoolExecutor(jobs, mp_context=mp.get_context('spawn'), initializer=_init,
                                     initargs=(a.runtime, a.threads, a.model))
            results = ex.map(_one, todo)
        for f, r, err in results:
            if err is not None:
                bad += 1
                print(f'{f}\terror: {err}', file=sys.stderr)
                continue
            if a.json:
                print(json.dumps(r.as_dict(a.probabilities)), flush=True)
            else:
                edge = lambda e: f'{e.short}' if e else '-'   # noqa: E731
                near = [f'{n} {e.short} {e.confidence:.2f}' for n, e in (('relative', r.relative), ('parallel', r.parallel))
                        if e.confidence >= 0.15]                # name the close call when the other mode is in play
                cents = '-' if r.tuning_cents is None else f'{r.tuning_cents:+.0f} cents'
                print(f'{f}\t{r.short}\t{r.camelot}\t{r.confidence:.2f}' + (f' ({", ".join(near)})' if near else '') +
                      f'\topen {edge(r.opening)}\tclose {edge(r.closing)}\t{cents}', flush=True)
    except BrokenPipeError:                       # e.g. keysh ... | head: stop quietly, don't analyze the rest
        _stop(ex)
        _drop_stdout()
        return 0
    except Exception as e:                        # noqa: BLE001  a worker died or could not start, or stdout failed
        _stop(ex)
        _drop_stdout()
        try:
            print(f'keysh: stopped: {type(e).__name__}: {e}', file=sys.stderr)
        except OSError:                            # stderr on the same full disk
            pass
        return 2
    except BaseException:                         # Ctrl-C: cancel the queue instead of finishing the folder
        _stop(ex)
        raise
    if ex is not None:
        ex.shutdown(wait=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
