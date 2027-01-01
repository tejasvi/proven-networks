"""The networks of the set in the JSON form the prover reads (PR_NETS/<id>.json, the earlier release's network format: name, sizes,
kind, domain, layers [{W, b}], and clamp for value networks), from their safetensors files, with the standard library only. Every
float32 weight becomes the same double, so the prover sees exactly the network of the file. This is the conversion that made the
inputs of the set's proofs.

    python3 net_json.py NETWORK.safetensors [NETWORK.safetensors ..] --out DIR      (writes DIR/<id>.json, <id> the file's name)
"""
import argparse, json, os, struct


def to_json(path, eid):
    raw = open(path, 'rb').read(); n = struct.unpack('<Q', raw[:8])[0]; head = json.loads(raw[8:8 + n]); base = 8 + n
    meta = head.pop('__metadata__', {}); t = {}
    for name, x in head.items():
        assert x['dtype'] == 'F32', (path, name, x['dtype'])
        a, b = x['data_offsets']; vals = list(struct.unpack(f'<{(b - a) // 4}f', raw[base + a:base + b]))
        rows, cols = (x['shape'] + [1])[:2] if len(x['shape']) == 2 else (x['shape'][0], None)
        t[name] = [vals[i * cols:(i + 1) * cols] for i in range(rows)] if cols else vals
    L = len([k for k in t if k.endswith('.weight')])
    layers = [dict(W=t[f'layers.{i}.weight'], b=t[f'layers.{i}.bias']) for i in range(L)]
    m = {k: (json.loads(v) if isinstance(v, str) and v[:1] in '[{' else v) for k, v in meta.items()}
    sizes = [len(layers[0]['W'][0])] + [len(l['b']) for l in layers]
    out = dict(name=eid, sizes=sizes, kind=m.get('kind', 'argmax'), domain=[[-1, 1]] * sizes[0], layers=layers)
    if out['kind'] == 'value': out['clamp'] = m['clamp'] if isinstance(m.get('clamp'), list) else [-1.0, 1.0]
    if 'sizes' in m: assert list(map(int, m['sizes'])) == sizes, (eid, m['sizes'], sizes)
    return out


def main():
    ap = argparse.ArgumentParser(description='networks of the set in the JSON form the prover reads')
    ap.add_argument('networks', nargs='+'); ap.add_argument('--out', required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for p in a.networks:
        eid = os.path.basename(p)[:-len('.safetensors')] if p.endswith('.safetensors') else os.path.basename(p)
        with open(os.path.join(a.out, eid + '.json'), 'w') as f: json.dump(to_json(p, eid), f)
    print(f'{len(a.networks)} networks written to {a.out}')


if __name__ == '__main__':
    main()
