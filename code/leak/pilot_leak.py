"""Leak check of the proven set's entries (PLAN_SET section 4) on a folder written by pilot_make.py write.

Checks: (1) the generators' code holds no path, name or prompt passage of the benchmark (leak_check.check1); (2) no task, table,
simulator or rule name of the registry is a rule kind or setting of the generators, and no registry seed is an entry's seed
(leak_check.check2); (3) no entry's weight text (3, 2 and 1 significant digits) equals one of the 100 published networks;
(4) no entry nearly copies (97% agreement on 20,000 points; value: within 5% of the range on 99%) a published network, a T1 or T3
network or a held-out network. The report names the sha256 of the folder's MANIFEST.sha256.

    python3 pilot_leak.py --set DIR --code CODE --bench NETS --t1 T1 --t1-manifest TSV --extra T3=DIR --extra-manifest TSV
        --heldout DIR [DIR ...] --registry ... --bench-prompts DIR --bench-reading FILE --out REPORT_BASE [--markers ...]
"""
import argparse, collections, datetime, glob, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import leak_check, leak_check2   # noqa: E402


def read_safetensors(path):
    raw = open(path, 'rb').read(); n = int.from_bytes(raw[:8], 'little'); h = json.loads(raw[8:8 + n]); base = 8 + n; out = {}
    for k, v in h.items():
        if k == '__metadata__': continue
        a, b = v['data_offsets']; out[k] = np.frombuffer(raw[base + a:base + b], '<f4').reshape(v['shape'])
    return out, h.get('__metadata__', {})


def network(path):
    t, meta = read_safetensors(path); L = len([k for k in t if k.endswith('.weight')])
    n = {'sizes': json.loads(meta['sizes']), 'kind': meta['kind'], 'domain': json.loads(meta['domain']),
         'layers': [{'W': t[f'layers.{i}.weight'].tolist(), 'b': t[f'layers.{i}.bias'].tolist()} for i in range(L)]}
    if 'clamp' in meta: n['clamp'] = json.loads(meta['clamp'])
    return n


def main():
    ap = argparse.ArgumentParser()
    for k in ('--set', '--code', '--bench', '--t1', '--t1-manifest', '--bench-prompts', '--bench-reading', '--out'): ap.add_argument(k, required=True)
    ap.add_argument('--extra', nargs='*', default=[]); ap.add_argument('--extra-manifest', nargs='*', default=[]); ap.add_argument('--heldout', nargs='+', required=True)
    ap.add_argument('--registry', nargs='+', required=True); ap.add_argument('--markers', nargs='*'); a = ap.parse_args()
    cards = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.set, 'cards', '*.json')))]
    nets = {c['id']: network(os.path.join(a.set, 'networks', c['id'] + '.safetensors')) for c in cards}
    import torch
    refs = leak_check2.Refs(torch, torch.device('cpu'), leak_check2.reference_nets(a.bench, a.t1, a.heldout, a.extra)); BH = leak_check.bench_hashes(a.bench)
    exact, near = [], []
    for c in cards:
        n = nets[c['id']]; h = leak_check.hashes(n)
        exact += [dict(id=c['id'], sig=s, benchmark=BH[s][h[s]]) for s in (3, 2, 1) if h[s] in BH[s]]
        arrays = {f'W{i}': np.array([l['W']], np.float32) for i, l in enumerate(n['layers'])}; arrays.update({f'b{i}': np.array([l['b']], np.float32) for i, l in enumerate(n['layers'])})
        arrays['seed'] = np.array([c['seed']]); hits = refs.near(arrays, n['sizes'], n['kind'])[0]
        if hits: near.append(dict(id=c['id'], reference=hits[0][0], share=hits[0][1]))
    t_seeds = {int(l.split('\t')[1]) for m in [a.t1_manifest] + list(a.extra_manifest) for l in open(m).read().split('\n')[1:] if l}
    used = t_seeds | {c['seed'] for c in cards}; sample = [json.load(open(os.path.join(a.t1, f't{i:03d}.json'))) for i in (1, 46, 51, 96, 101, 146, 151, 196)]
    c1 = leak_check.check1(a, sample); c2 = leak_check.check2(a, {c['rule_kind'] for c in cards}, used)
    sys.path.insert(0, os.path.join(a.code, 'gen2')); import pilot_make   # the set's own seed ranges, beside the generators' ranges
    _, reg_seeds = leak_check.registry(a.registry); ranges = (pilot_make.SET_TRAIN, pilot_make.SET_DEV, pilot_make.SET_TEST)
    c2['registry_seeds_in_set_ranges'] = sorted(s for s in reg_seeds if any(s in r for r in ranges)); c2['violations'] += len(c2['registry_seeds_in_set_ranges'])
    c2['set_seed_ranges'] = [[r.start, r.stop - 1] for r in ranges]
    assert all(c['seed'] in pilot_make.SET_TRAIN for c in cards), 'every pilot entry comes from the training range'
    msha = hashlib.sha256(open(os.path.join(a.set, 'MANIFEST.sha256'), 'rb').read()).hexdigest()
    rep = dict(time=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), set=os.path.basename(os.path.normpath(a.set)), entries=len(cards),
               manifest_sha256=msha, references=dict(refs.count), checks={'1_static': c1, '2_names_and_seeds': c2,
               '3_exact_copies': dict(violations=len(exact), examples=exact[:20], digits=[3, 2, 1], against='the 100 published networks'),
               '4_near_copies': dict(violations=len(near), examples=near[:20], rule='argmax: agreement >= 97% with the same class count; value: within 5% of the range on >= 99% of 20,000 points')})
    rep['verdict'] = 'PASS' if all(v['violations'] == 0 for v in rep['checks'].values()) else 'FAIL'
    json.dump(rep, open(a.out + '.json', 'w'), indent=1)
    L = [f"# Leak check of {rep['set']}: {rep['verdict']}", '', f"Time (UTC): {rep['time']}; entries {rep['entries']}; MANIFEST.sha256 has sha256 {msha}.", '',
         f"References: {json.dumps(rep['references'])}.", '', '| check | violations |', '|---|---|'] + [f'| {k} | {v["violations"]} |' for k, v in rep['checks'].items()]
    open(a.out + '.md', 'w').write('\n'.join(L) + '\n'); print(rep['verdict'], {k: v['violations'] for k, v in rep['checks'].items()}, msha)


if __name__ == '__main__':
    main()
