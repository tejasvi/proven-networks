"""Leak check for the networks of the modality route (gen2 shards): the test never touches training.

The test is the published benchmark (networks, tables, registry, simulators, prompts) and T1; the held-out sets of the modality
route (gonogo, ladder, unseen shape) are kept apart from training the same way.

    screen: copy generator shards to a clean folder without the networks that nearly copy a benchmark, T1 or held-out network
        python3 leak_check2.py screen --raw DIR --clean DIR --bench NETS_DIR --t1 T1_DIR --heldout HELDOUT_DIR [--gpu 0] [--follow]
    final: the five checks of PLAN section 4 on stage-2 pair files (lines refer to clean shards); a report per file and one for all
        python3 leak_check2.py final --pairs FILE [FILE ...] --clean DIR --code CODE_DIR --bench NETS_DIR --t1 T1_DIR --heldout DIR
            --t1-manifest TSV --registry PATH [PATH ...] --bench-prompts DIR --bench-reading FILE --out REPORT_BASE [--markers ...]

Check 4 (near copies): same input dimension and kind, argmax with the same class count: agreement of at least 97% on 20,000 fixed
uniform points; value: a difference below 5% of the output range on at least 99% of them. The points are those of leak_check.py.
"""
import argparse, collections, glob, hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
for p in (HERE, CODE, os.path.join(CODE, 'gen2'), os.path.join(CODE, 'train')): sys.path.insert(0, p)
import fmt          # noqa: E402
import leak_check   # noqa: E402

AGREE, VALUE_SHARE, VALUE_TOL = leak_check.AGREE, leak_check.VALUE_SHARE, leak_check.VALUE_TOL


def reference_nets(bench, t1, heldout, extra=None):
    refs = []
    for f in sorted(glob.glob(os.path.join(bench, 'n[0-9][0-9][0-9].json'))):
        n = json.load(open(f))
        if 'finite' in n or n['kind'] not in ('argmax', 'value') or len(n['domain']) > 4: continue
        refs.append(('benchmark/' + os.path.basename(f)[:-5], n))
    refs += [('T1/' + os.path.basename(f)[:-5], json.load(open(f))) for f in sorted(glob.glob(os.path.join(t1, 't[0-9][0-9][0-9].json')))]
    for h in ([heldout] if isinstance(heldout, str) else (heldout or [])):   # one or more held-out folders, each with <set>/nets/*.json
        refs += [('heldout/' + os.path.basename(f)[:-5], json.load(open(f))) for f in sorted(glob.glob(os.path.join(h, '*', 'nets', '*.json')))]
    for item in extra or []:                                                  # further test sets: LABEL=FOLDER of network files
        label, folder = item.split('=', 1)
        refs += [(label + '/' + os.path.basename(f)[:-5], json.load(open(f))) for f in sorted(glob.glob(os.path.join(folder, '*.json')))]
    return refs


class Refs:
    """reference answers on the fixed points, grouped by (input dimension, kind, class count)"""
    def __init__(self, torch, dev, refs):
        self.torch, self.dev = torch, dev; groups = collections.defaultdict(list)
        for name, n in refs: groups[(fmt.dim(n), n['kind'], n['sizes'][-1])].append((name, fmt.answer(n, leak_check.points(fmt.dim(n)))))
        self.groups = {g: ([nm for nm, _ in v], torch.tensor(np.stack([y for _, y in v]), device=dev)) for g, v in groups.items()}
        self.X = {d: torch.tensor(leak_check.points(d), dtype=torch.float64, device=dev) for d in (2, 3, 4)}
        self.count = collections.Counter(nm.split('/')[0] for nm, _ in refs)

    def answers(self, arrays, sizes, kind, nb=128):
        """answers of a shard's networks on the fixed points, float64 like the reference evaluation"""
        torch = self.torch; X = self.X[sizes[0]]; L = len(sizes) - 1; K = len(arrays['seed']); out = []
        for a in range(0, K, nb):
            h = X.unsqueeze(0).expand(min(nb, K - a), -1, -1)
            for i in range(L):
                W = torch.tensor(arrays[f'W{i}'][a:a + nb], dtype=torch.float64, device=self.dev); b = torch.tensor(arrays[f'b{i}'][a:a + nb], dtype=torch.float64, device=self.dev)
                h = torch.baddbmm(b.unsqueeze(1), h, W.transpose(1, 2))
                if i < L - 1: h = torch.relu(h)
            out.append(h.argmax(2) if kind == 'argmax' else h[..., 0].clamp(-1, 1))
        return torch.cat(out)

    def near(self, arrays, sizes, kind):
        """for every network of a shard: [(reference name, share)] of the references it nearly copies"""
        g = (sizes[0], kind, sizes[-1]); K = len(arrays['seed'])
        if g not in self.groups or K == 0: return [[] for _ in range(K)]
        names, R = self.groups[g]; Y = self.answers(arrays, sizes, kind); res = [[] for _ in range(K)]
        for a in range(0, K, 64):
            y = Y[a:a + 64]
            if kind == 'argmax': s = (y.unsqueeze(1) == R.unsqueeze(0)).float().mean(2); hit = s >= AGREE
            else: s = ((y.unsqueeze(1) - R.unsqueeze(0)).abs() < VALUE_TOL * 2.0).float().mean(2); hit = s >= VALUE_SHARE
            for i, j in zip(*[t.tolist() for t in torch_nonzero(self.torch, hit)]): res[a + i].append((names[j], float(s[i, j])))
        return res


def torch_nonzero(torch, m):
    nz = torch.nonzero(m, as_tuple=False)
    return nz[:, 0], nz[:, 1]


def screen_shard(refs, raw, clean, key, log):
    """copy one shard without its near copies; shards without a .jsonl file get lines made from their seeds; the copy keeps the
    file name of the original"""
    base = os.path.join(raw, key); facts = json.load(open(base + '.json')); K = facts['kept']
    arrays = dict(np.load(base + '.npz')) if K else {}
    lines = [json.loads(l) for l in open(base + '.jsonl')] if os.path.exists(base + '.jsonl') else [dict(id=f'n{int(v)}', seed=int(v)) for v in arrays.get('seed', [])]
    near = refs.near(arrays, facts['sizes'], facts['kind']) if K else []
    keep = [i for i in range(K) if not near[i]]
    for i in range(K):
        if near[i]: log.write(json.dumps(dict(key=key, id=lines[i]['id'], seed=lines[i]['seed'], near=near[i])) + '\n')
    out = os.path.join(clean, key)
    if keep:
        sub = {k: (v[keep] if v.ndim and v.shape[0] == K else v) for k, v in arrays.items()}
        np.savez(out + '.tmp.npz', **sub); os.replace(out + '.tmp.npz', out + '.npz')
    with open(out + '.jsonl.tmp', 'w') as f:
        for i in keep: f.write(json.dumps(lines[i]) + '\n')
    os.replace(out + '.jsonl.tmp', out + '.jsonl')
    with open(out + '.json.tmp', 'w') as f: json.dump(dict(facts, kept=len(keep), dropped_near=K - len(keep)), f)
    os.replace(out + '.json.tmp', out + '.json')   # written last: a shard is complete when its .json exists
    return K - len(keep)


def screen(a):
    import torch
    dev = torch.device(f'cuda:{a.gpu}' if a.gpu >= 0 else 'cpu')
    refs = Refs(torch, dev, reference_nets(a.bench, a.t1, a.heldout, a.extra)); os.makedirs(a.clean, exist_ok=True)
    log = open(os.path.join(a.clean, f'screen_drops_{a.slot}.jsonl'), 'a'); total = dropped = 0
    while True:
        todo = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(a.raw, '*.json')))
        todo = [k for i, k in enumerate(todo) if hash_slot(k, a.every) == a.slot and not os.path.exists(os.path.join(a.clean, k + '.json'))]
        for k in todo: dropped += screen_shard(refs, a.raw, a.clean, k, log); total += 1; log.flush()
        if not a.follow: break
        if not todo: time.sleep(20)
    print(json.dumps(dict(shards=total, dropped=dropped, references=dict(refs.count))))


def hash_slot(key, every): return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % every


# ---- final check on stage-2 pair files ------------------------------------------------------------------------------
_BH = None


def _exact(job):
    """check 3 for some networks of one shard (sha256 of their weight text at 3, 2 and 1 significant digits) and their net_sha256"""
    global _BH
    import gen2, netid
    clean, key, idx, bench = job
    if _BH is None: _BH = leak_check.bench_hashes(bench)
    facts, arrays, lines = gen2.read_shard(os.path.join(clean, key)); out = {}
    for j in idx:
        n = gen2.net_dict(facts, arrays, j); h = leak_check.hashes(n)
        out[j] = (netid.net_sha256(n), [dict(seed=int(arrays['seed'][j]), sig=sig, benchmark=_BH[sig][h[sig]]) for sig in (3, 2, 1) if h[sig] in _BH[sig]])
    return key, out


def final(a):
    import multiprocessing as mp
    pool = mp.get_context('spawn').Pool(a.workers)
    import torch, gen2, prompt_mod
    dev = torch.device(f'cuda:{a.gpu}' if a.gpu >= 0 else 'cpu')
    refs = Refs(torch, dev, reference_nets(a.bench, a.t1, a.heldout, a.extra))
    files, need = {}, collections.defaultdict(set)
    for path in a.pairs:     # first pass: what every file refers to
        f = dict(lines=[], seeds=[], families=collections.Counter(), bad_prompt=0)
        for line in open(path):
            e = json.loads(line); f['lines'].append((e['shard'], e['index'], e.get('net_sha256'))); need[e['shard']].add(e['index'])
            f['seeds'].append(e['meta']['seed']); f['families'][e['meta']['family']] += 1
            if 'prompt_sha256' in e and prompt_mod.prompt_id_from(e['messages'], e['net_sha256']) != e['prompt_sha256']: f['bad_prompt'] += 1
        files[path] = f
    near_of, info, missing_keys, shard_sha = {}, {}, set(), {}
    jobs = []
    for key, idx in sorted(need.items()):  # each network once: near copies on the GPU, exact copies and net_sha256 in the pool
        base = os.path.join(a.clean, key)
        if not os.path.exists(base + '.json'): missing_keys.add(key); continue
        shard_sha[key] = {f'{key}.{ext}': leak_check.sha256(f'{base}.{ext}') for ext in ('npz', 'json', 'jsonl')}   # the files behind the lines
        idx = sorted(idx); facts, arrays, lines = gen2.read_shard(base); sub = {k: v[idx] for k, v in arrays.items()}
        for j, hits in zip(idx, refs.near(sub, facts['sizes'], facts['kind'])): near_of[(key, j)] = [dict(seed=int(arrays['seed'][j]), reference=h[0], share=h[1]) for h in hits[:1]]
        jobs.append((a.clean, key, idx, a.bench))
    for key, out in pool.imap_unordered(_exact, jobs, chunksize=4):
        for j, v in out.items(): info[(key, j)] = v
    per_file = {}
    for path, f in files.items():
        exact, near, missing, bad_net = [], [], 0, 0
        for key, j, given in f['lines']:
            if key in missing_keys or (key, j) not in info: missing += 1; continue
            h, ex = info[(key, j)]; exact += ex; near += near_of[(key, j)]
            if given is not None and given != h: bad_net += 1
        per_file[path] = dict(examples=len(f['lines']), exact=exact, near=near, missing=missing, seeds=f['seeds'], families=dict(f['families']),
                              bad_net=bad_net, bad_prompt=f['bad_prompt'], shards={k for k, _, _ in f['lines']})
    t1_seeds = {int(l.split('\t')[1]) for m in [a.t1_manifest] + list(a.extra_manifest) for l in open(m).read().split('\n')[1:] if l}
    used = set(t1_seeds); fam_all = set()
    for f in per_file.values(): used |= set(f['seeds']); fam_all |= set(f['families'])
    sample = [json.load(open(os.path.join(a.t1, f't{i:03d}.json'))) for i in (1, 46, 51, 96, 101, 146, 151, 196)]
    c1 = leak_check.check1(a, sample); c2 = leak_check.check2(a, fam_all, used)
    import prompt_mod   # the prompts of the modality route, checked like the text prompts
    B = set().union(*[leak_check.shingles(t) for t in leak_check.bench_prompt_text(a.bench_prompts, a.bench_reading)])
    for n in sample:
        for arm in fmt.ARMS:
            m = prompt_mod.messages_mod(n, arm); o = set().union(*[leak_check.shingles(x['content']) for x in m]) & B
            if o: c1['prompt_passages'].append(dict(file=f'modality prompt {n["name"]} {arm}', passage=sorted(o)[0])); c1['violations'] += 1
    ok_all = c1['violations'] == 0 and c2['violations'] == 0
    report = dict(time=None, checks={'1_static': c1, '2_names_and_seeds': c2}, files=[], references=dict(refs.count, points=leak_check.N_POINTS, point_seed=leak_check.POINT_SEED))
    for path in a.pairs:
        f = per_file[path]; ok = not f['exact'] and not f['near'] and not f['missing'] and not f['bad_net'] and not f['bad_prompt'] and ok_all
        report['files'].append(dict(file=os.path.basename(path), sha256=leak_check.sha256(path), examples=f['examples'], verdict='PASS' if ok else 'FAIL',
                                    check3_exact_copies=len(f['exact']), check4_near_copies=len(f['near']), networks_missing=f['missing'],
                                    net_sha256_mismatches=f['bad_net'], prompt_sha256_mismatches=f['bad_prompt'],
                                    check3_examples=f['exact'][:20], check4_examples=f['near'][:20], families=f['families'],
                                    seeds_unique=len(set(f['seeds'])) == len(f['seeds']),
                                    shard_files={name: h for k in sorted(f['shards']) if k in shard_sha for name, h in shard_sha[k].items()}))
        report['files'][-1]['shard_files_digest'] = hashlib.sha256(''.join(f'{h}  {n}\n' for n, h in report['files'][-1]['shard_files'].items()).encode()).hexdigest()
    drops = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.clean, 'screen_drops_*.jsonl'))) for l in open(f)]
    def kinds(ds): return dict(networks=len(ds), **collections.Counter(k for d in ds for k in {h[0].split('/')[0] for h in d['near']}))
    report['screen'] = dict(all_shards=kinds(drops), rule='networks dropped from the generator shards before any set was built, by the kinds of reference they nearly copy')
    for f, path in zip(report['files'], a.pairs): f['dropped_in_used_shards'] = kinds([d for d in drops if d['key'] in per_file[path]['shards']])
    report['checks']['3_exact_copies'] = dict(violations=sum(x['check3_exact_copies'] for x in report['files']), digits=[3, 2, 1])
    report['checks']['4_near_copies'] = dict(violations=sum(x['check4_near_copies'] for x in report['files']),
                                             rule=f'argmax: agreement >= {AGREE:.0%} with the same class count; value: |difference| < {VALUE_TOL:.0%} of the range on >= {VALUE_SHARE:.0%} of the points',
                                             references='benchmark networks with at most four inputs, T1, and the held-out sets of this route')
    report['checks']['5_counts'] = dict(per_check={k: v['violations'] for k, v in report['checks'].items() if isinstance(v, dict) and 'violations' in v})
    report['verdict'] = 'PASS' if all(x['verdict'] == 'PASS' for x in report['files']) else 'FAIL'
    import datetime
    report['time'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    json.dump(report, open(a.out + '.json', 'w'), indent=1); open(a.out + '.md', 'w').write(markdown(report))
    for f in report['files']:
        one = dict(report, files=[f], verdict=f['verdict'])
        base = a.out + '_' + os.path.splitext(f['file'])[0]; json.dump(one, open(base + '.json', 'w'), indent=1); open(base + '.md', 'w').write(markdown(one))
    print(report['verdict'], {k: v.get('violations') for k, v in report['checks'].items()})


def markdown(r):
    c = r['checks']; L = [f"# Leak check (networks of the modality route): {r['verdict']}", '', f"Time (UTC): {r['time']}", '',
                          f"References: {json.dumps({k: v for k, v in r['references'].items() if k not in ('points', 'point_seed')})}; "
                          f"{r['references']['points']} fixed uniform points per input dimension.", '', '| check | violations |', '|---|---|']
    L += [f'| {k} | {v["violations"]} |' for k, v in c.items() if isinstance(v, dict) and 'violations' in v]
    if 'screen' in r: L += ['', f"Screen before the sets: {json.dumps(r['screen']['all_shards'])} ({r['screen']['rule']})."]
    L += ['', '| pair file | examples | sha256 | exact copies | near copies | missing networks | dropped in its shards | shard files (digest of their sha256 list) | verdict |', '|---|---|---|---|---|---|---|---|---|']
    L += [f"| {f['file']} | {f['examples']} | {f['sha256']} | {f['check3_exact_copies']} | {f['check4_near_copies']} | {f['networks_missing']} | "
          f"{json.dumps(f.get('dropped_in_used_shards', {}))} | {len(f.get('shard_files', {}))} ({f.get('shard_files_digest', '')}) | {f['verdict']} |" for f in r['files']]
    L += ['', 'The JSON report lists the sha256 of every shard file behind each pair file (shard_files); the digest is the sha256 of the lines "sha256  file" in that order.']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='mode', required=True)
    s = sp.add_parser('screen'); s.add_argument('--raw', required=True); s.add_argument('--clean', required=True)
    s.add_argument('--bench', required=True); s.add_argument('--t1', required=True); s.add_argument('--heldout', required=True, nargs='+')
    s.add_argument('--gpu', type=int, default=0); s.add_argument('--follow', action='store_true')
    s.add_argument('--every', type=int, default=1); s.add_argument('--slot', type=int, default=0)
    s.add_argument('--extra', nargs='*', default=[], help='further test sets as LABEL=FOLDER (network files)')
    f = sp.add_parser('final'); f.add_argument('--pairs', nargs='+', required=True); f.add_argument('--clean', required=True); f.add_argument('--code', required=True)
    f.add_argument('--bench', required=True); f.add_argument('--t1', required=True); f.add_argument('--heldout', required=True, nargs='+'); f.add_argument('--t1-manifest', required=True)
    f.add_argument('--registry', nargs='+', required=True); f.add_argument('--bench-prompts', required=True); f.add_argument('--bench-reading', required=True)
    f.add_argument('--out', required=True); f.add_argument('--gpu', type=int, default=0); f.add_argument('--markers', nargs='*')
    f.add_argument('--workers', type=int, default=24)
    f.add_argument('--extra', nargs='*', default=[], help='further test sets as LABEL=FOLDER (network files)')
    f.add_argument('--extra-manifest', nargs='*', default=[], help='manifests (TSV, seed in column 2) of the further test sets, for check 2')
    a = ap.parse_args()
    screen(a) if a.mode == 'screen' else final(a)


if __name__ == '__main__':
    main()
