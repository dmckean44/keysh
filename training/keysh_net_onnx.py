"""Keysh's time-aware key net on the release routes (Claude 2026-11-28; user: "can this work with vulcan and openvino and
half precision math?"). Release rule: Vulkan GPU (ONNX Runtime WebGPU EP; Windows ML on Windows) or CPU only.
  export  keysh_net_onnx.py export MODEL.pt OUT_PREFIX     -> OUT_PREFIX-f32.onnx and OUT_PREFIX-f16.onnx
          (f16: weights + activations half precision, input/output f32; GroupNorm statistics are computed by ONNX's
          GroupNormalization / InstanceNormalization in the graph, so the sums stay as the runtime does them)
  run     keysh_net_onnx.py run ROUTE MODEL.onnx FRAMES_DIR LABELS.jsonl [SET]
          ROUTE: ort-cpu | ort-webgpu | ov-cpu | ov-cpu-f16 | ov-gpu | ov-gpu-f16 | torch (needs MODEL.pt)
          Scores every song of SET (default giantsteps) and reports ms per song (one call per song, the whole song's
          frames), the strict MIREX score, and the keys, saved next to the model as <model>.<route>.npy for agreement.
Input: frames [1, 1, 144, T] (keysh_frames.py constant-Q, float32), any T; output: 24 key logits."""
import glob, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def export(pt, prefix):
    import torch
    import keysh_cnn as C
    net = C.Net(); net.load_state_dict(torch.load(pt, map_location='cpu')); net.eval()

    class Half(torch.nn.Module):
        def __init__(self, n):
            super().__init__(); self.n = n.half()

        def forward(self, x):
            return self.n(x.half()).float()
    x = torch.randn(1, 1, 144, 646)
    for name, m in (('f32', net), ('f16', Half(C.Net()))):
        if name == 'f16':
            m.n.load_state_dict(torch.load(pt, map_location='cpu')); m.n.half().eval(); m.eval()
        torch.onnx.export(m, x, f'{prefix}-{name}.onnx', input_names=['frames'], output_names=['logits'],
                          dynamic_axes={'frames': {3: 'time'}}, opset_version=18, dynamo=False)
        print('wrote', f'{prefix}-{name}.onnx', os.path.getsize(f'{prefix}-{name}.onnx'))


def load_songs(frames_dir, labels, want):
    lab = {json.loads(l)['key']: json.loads(l) for l in open(labels)}
    out = []
    for f in sorted(glob.glob(os.path.join(frames_dir, 'frames-[0-9]*.npz'))):
        z = np.load(f); off = np.concatenate([[0], np.cumsum(z['lens'])]); fr = z['frames']
        for j, s in enumerate(z['meta']):
            m = json.loads(s)
            if m['set'] == want:
                out.append((lab[m['key']], fr[:, off[j]:off[j + 1]].astype(np.float32)))
    return out


def runner(route, model):
    if route == 'torch':
        import torch
        import keysh_cnn as C
        net = C.Net(); net.load_state_dict(torch.load(model, map_location='cpu')); net.eval(); torch.set_num_threads(1)
        return lambda x: net(torch.from_numpy(x)).detach().numpy()
    if route.startswith('ort'):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        if route == 'ort-webgpu':
            import onnxruntime_ep_webgpu as Wg
            ort.register_execution_provider_library('WebGpuExecutionProvider', Wg.get_library_path())
            devs = [d for d in ort.get_ep_devices() if d.ep_name == 'WebGpuExecutionProvider']
            so.add_provider_for_devices(devs, {})
        s = ort.InferenceSession(model, so)
        if route == 'ort-webgpu' and 'WebGpuExecutionProvider' not in s.get_providers():
            raise SystemExit('WebGPU EP not active')
        return lambda x: s.run(None, {'frames': x})[0]
    import openvino as ov
    core = ov.Core(); dev = 'GPU' if 'gpu' in route else 'CPU'
    cfg = {'INFERENCE_PRECISION_HINT': 'f16' if route.endswith('f16') else 'f32'}
    if dev == 'CPU':
        cfg['INFERENCE_NUM_THREADS'] = '1'
    c = core.compile_model(core.read_model(model), dev, cfg)
    return lambda x: c([x])[0]


def strict(i, m):
    """Strict MIREX (fifth above only); 'ambiguous' mode counts either (same as keysh_cnn.strict, no torch import)."""
    pe, me = i % 12, 'major' if i < 12 else 'minor'; pg, mg = m['tonic_pc'], m['mode']
    if mg == 'ambiguous': return max(strict(i, dict(m, mode='major')), strict(i, dict(m, mode='minor')))
    if (pe, me) == (pg, mg): return 1.0
    if me == mg and (pe - pg) % 12 == 7: return .5
    if me != mg and ((me == 'minor' and (pe + 3) % 12 == pg) or (me == 'major' and (pe - 3) % 12 == pg)): return .3
    if me != mg and pe == pg: return .2
    return 0.0


def run(route, model, frames_dir, labels, want='giantsteps'):
    songs = load_songs(frames_dir, labels, want)
    f = runner(route, model)
    f(songs[0][1][None, None])                                   # warm-up (shader / kernel compile)
    keys, t0 = [], time.time()
    for _, x in songs:
        keys.append(int(np.argmax(f(x[None, None]))))
    dt = (time.time() - t0) / len(songs)
    sc = np.mean([strict(k, m) for k, (m, _) in zip(keys, songs)])
    np.save(f'{model}.{route}.npy', np.array(keys))
    print(json.dumps(dict(route=route, model=os.path.basename(model), songs=len(songs), ms_per_song=round(dt * 1000, 1),
                          strict=round(float(sc), 4))), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'export':
        export(sys.argv[2], sys.argv[3])
    else:
        run(*sys.argv[2:])
