"""--no-tuning / tuning=False and --jobs (Keysh 1.1): same keys and probabilities, same output order.
Synthetic chord files, so no music is needed; runs the real model (onnxruntime)."""
import json

import numpy as np
import soundfile as sf

import keysh
from keysh import cli

SR = 22050


def chord(path, root_hz, minor, seconds=12):
    t = np.arange(int(SR * seconds)) / SR
    thirds = (1, 2 ** ((3 if minor else 4) / 12), 2 ** (7 / 12))
    y = sum(np.sin(2 * np.pi * root_hz * m * t) + 0.5 * np.sin(4 * np.pi * root_hz * m * t) for m in thirds)
    sf.write(path, (0.2 * y / np.max(np.abs(y))).astype(np.float32), SR)


def make(tmp_path):
    out = []
    for i, (hz, minor) in enumerate(((261.63, False), (220.0, True), (392.0, False), (329.63, True))):
        p = tmp_path / f'{i}.wav'
        chord(p, hz, minor)
        out.append(p)
    return out


def test_tuning_off_keeps_keys(tmp_path):
    k = keysh.Keysh()
    for p in make(tmp_path):
        a, b = k.analyze(p), k.analyze(p, tuning=False)
        assert b.tuning_cents is None and a.tuning_cents is not None
        assert a.song.probabilities == b.song.probabilities and a.key == b.key
        assert a.opening == b.opening and a.closing == b.closing
        assert b.as_dict()['tuning_cents'] is None


def test_jobs_same_output_and_order(tmp_path, capsys):
    paths = [str(p) for p in make(tmp_path)]
    assert cli.main(['--json', '--jobs', '1', *paths]) == 0
    one = capsys.readouterr().out.splitlines()
    assert cli.main(['--json', '--jobs', '2', *paths]) == 0
    two = capsys.readouterr().out.splitlines()
    assert one == two and [json.loads(x)['path'] for x in one] == paths


def test_no_tuning_text_and_bad_file(tmp_path, capsys):
    paths = [str(p) for p in make(tmp_path)[:2]] + [str(tmp_path / 'missing.wav')]
    assert cli.main(['--no-tuning', '--jobs', '2', *paths]) == 1          # the missing file is reported, the rest printed
    out = capsys.readouterr()
    lines = out.out.splitlines()
    assert len(lines) == 2 and all(line.endswith('\t-') for line in lines)
    assert 'missing.wav\terror:' in out.err


def test_bad_model_with_jobs_exits(tmp_path):
    """A worker that cannot start must end the run (exit 2), not respawn forever."""
    import subprocess
    import sys
    paths = [str(p) for p in make(tmp_path)[:2]]
    p = subprocess.run([sys.executable, '-m', 'keysh.cli', '--jobs', '2', '--model', str(tmp_path / 'nope.onnx'), *paths],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 2 and 'stopped' in p.stderr
    p1 = subprocess.run([sys.executable, '-m', 'keysh.cli', '--jobs', '1', '--model', str(tmp_path / 'nope.onnx'), paths[0]],
                        capture_output=True, text=True, timeout=120)
    assert p1.returncode == 2 and 'stopped' in p1.stderr          # one job: the same exit status


def test_module_analyze_tuning_off(tmp_path):
    p = make(tmp_path)[0]
    r = keysh.analyze(p, tuning=False)
    assert r.tuning_cents is None and r.key == keysh.Keysh().analyze(p).key
