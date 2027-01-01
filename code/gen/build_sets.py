"""Training files: nested sets of 3,000, 10,000 and 30,000 pairs in the primary format (working, then program) and in the
program-only format.

Selection: the usable networks are the kept ones that the leak screen did not drop and whose target program passes the
published stage-two program rules (check_rules2). Each shape has a fixed share of every set (SHARES); within a shape a set takes
the first usable networks in seed order, so the smaller sets are subsets of the larger ones. Lines are in seed order.

Each network gives one example. Half of the examples, chosen by seed, show the network after a function-preserving change:
hidden units permuted at random and rescaled by positive factors drawn log-uniformly from [1/3, 3]. The working is computed
from the network as shown; when a probe answer would change (a near tie), the example shows the network unchanged. Trailing
rules whose label equals the final default are dropped from the target (the function stays the same).

    python3 build_sets.py --runs DIR [DIR ...] --drops drops.json --tokenizer tokenizer.json --out OUT_DIR [--sizes 3000 10000 30000]

One JSON object per line: {"id", "messages", "prompt_sha256", "reply", "meta"}; messages is fmt.messages(n, arm); meta holds
seed, family, shape, d, kind, k, augmented, tokens (prompt, reply, total), program lines and constants, and the sampled check's
numbers against the trained network.
"""
import argparse, ast, collections, glob, hashlib, json, os, statistics, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'judge'))
import fmt, make, reading2   # noqa: E402

CAP = 57344
SCALE = (1 / 3, 3.0)
SHARES = {'16': 0.31, '32x32': 0.295, '24x24x24': 0.295, '100x100': 0.10}


def quotas(size):
    q = {s: int(round(p * size)) for s, p in SHARES.items()}
    q[max(SHARES, key=SHARES.get)] += size - sum(q.values())
    return q


def tidy(src):
    """drop trailing rules whose label equals the final default (the function stays the same)"""
    while True:
        f = [s for s in ast.parse(src).body if isinstance(s, ast.FunctionDef) and s.name == 'program'][0]; b = f.body
        if len(b) < 2 or not (isinstance(b[-1], ast.Return) and isinstance(b[-1].value, ast.Constant)): return src
        p = b[-2]
        if not (isinstance(p, ast.If) and not p.orelse and len(p.body) == 1 and isinstance(p.body[0], ast.Return)
                and isinstance(p.body[0].value, ast.Constant) and p.body[0].value.value == b[-1].value.value): return src
        lines = src.split('\n'); src = '\n'.join(lines[:p.lineno - 1] + lines[p.end_lineno:])


def rules_ok(src):
    try: return reading2.check_rules2(None, src)
    except Exception: return None


def shown_network(r):
    """(network as shown, augmented?)"""
    n = r['net']; rng = np.random.default_rng([r['seed'], 3])
    if rng.random() >= 0.5: return n, False
    L = [(np.array(l['W'], np.float64), np.array(l['b'], np.float64)) for l in n['layers']]
    for j in range(len(L) - 1):
        (W, b), (W2, b2) = L[j], L[j + 1]; h = len(b)
        p = rng.permutation(h); s = np.exp(rng.uniform(np.log(SCALE[0]), np.log(SCALE[1]), h))
        L[j] = (W[p] * s[:, None], b[p] * s); L[j + 1] = (W2[:, p] / s[None, :], b2)
    m = dict(n); m['layers'] = [{'W': W.astype(np.float32).tolist(), 'b': b.astype(np.float32).tolist()} for W, b in L]
    if [fmt.fmt_answer(n, v) for _, v in fmt.probe_answers(m)] != [fmt.fmt_answer(n, v) for _, v in fmt.probe_answers(n)]: return n, False
    return m, True


_TOK = None


def example(r):
    global _TOK
    if _TOK is None: _TOK = fmt.Counter(os.environ['TOKENIZER'])
    n, aug = shown_network(r); out = {}; program = tidy(r['program']); size = reading2.check_rules2(None, program); c = r.get('check', {})
    for arm in fmt.ARMS:
        msgs = fmt.messages(n, arm); rep = fmt.reply(n, program, arm)
        p = _TOK.count(fmt.chat_text(msgs)); t = _TOK.count(fmt.chat_text(msgs, rep))
        meta = dict(seed=r['seed'], family=r['family'], shape=r['shape'], d=r['d'], kind=r['kind'], k=r['k'], augmented=aug,
                    tokens=dict(prompt=p, reply=t - p, total=t), program_lines=size['lines'], program_constants=size['constants'],
                    tidied=program != r['program'], check={k: c[k] for k in ('verdict', 'disagree', 'lower', 'max_error', 'tolerance') if k in c})
        out[arm] = json.dumps(dict(id=f"g{r['seed']}", messages=msgs, prompt_sha256=fmt.prompt_sha256(msgs), reply=rep, meta=meta))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--drops', required=True); ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--sizes', nargs='+', type=int, default=[3000, 10000, 30000]); ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args(); os.environ['TOKENIZER'] = a.tokenizer; os.makedirs(a.out, exist_ok=True)
    drops = set(int(s) for s in json.load(open(a.drops))['drops'])
    recs, seen = {}, set()
    for f in sorted(g for d in a.runs for g in glob.glob(os.path.join(d, 'train_*.jsonl'))):
        for line in open(f):
            r = json.loads(line); seen.add(r['seed'])
            if r['kept'] and r['split'] == 'train' and r['seed'] in make.TRAIN_SEEDS: recs[r['seed']] = r
    invalid = sorted(s for s, r in recs.items() if s not in drops and rules_ok(tidy(r['program'])) is None); bad = set(invalid)
    usable = sorted(s for s in recs if s not in drops and s not in bad)
    top = max(a.sizes); qt = quotas(top); chosen = {}
    for shape, q in qt.items():
        got = [s for s in usable if recs[s]['shape'] == shape][:q]
        if len(got) < q: raise SystemExit(f'only {len(got)} usable networks of shape {shape} for {q}')
        chosen[shape] = got
    last = max(s for v in chosen.values() for s in v)
    missing = [s for s in range(make.TRAIN_SEEDS.start, last + 1) if s not in seen]
    if missing: raise SystemExit(f'{len(missing)} seeds below the last chosen one were not generated yet, e.g. {missing[:5]}')
    allc = sorted(s for v in chosen.values() for s in v)
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers) as p: lines = dict(zip(allc, p.map(example, [recs[s] for s in allc], chunksize=8)))
    man = dict(files=[], cap=CAP, shares=SHARES, invalid_targets=len(invalid), drops=len(drops), last_seed=last,
               candidates_up_to_last=len([s for s in seen if s <= last]), kept_up_to_last=len([s for s in recs if s <= last]),
               drops_up_to_last=len([s for s in drops if s <= last]))
    for size in sorted(a.sizes):
        q = quotas(size); members = sorted(s for shape in q for s in chosen[shape][:q[shape]])
        for arm in fmt.ARMS:
            path = os.path.join(a.out, f'train_{arm}_{size}.jsonl')
            with open(path, 'w') as f:
                for s in members: f.write(lines[s][arm] + '\n')
            h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
            metas = [json.loads(lines[s][arm])['meta'] for s in members]; tok = collections.defaultdict(list)
            for mt in metas: tok[mt['shape']].append(mt['tokens']['total'])
            man['files'].append(dict(file=os.path.basename(path), sha256=h, examples=len(members), bytes=os.path.getsize(path),
                                     tokens_total=sum(mt['tokens']['total'] for mt in metas), tokens_prompt=sum(mt['tokens']['prompt'] for mt in metas),
                                     tokens_reply=sum(mt['tokens']['reply'] for mt in metas), over_cap=sum(1 for mt in metas if mt['tokens']['total'] > CAP),
                                     tokens={s: dict(median=int(statistics.median(v)), max=max(v), n=len(v), total=sum(v)) for s, v in sorted(tok.items())},
                                     shape=dict(collections.Counter(mt['shape'] for mt in metas)), kind=dict(collections.Counter(mt['kind'] for mt in metas)),
                                     d=dict(collections.Counter(str(mt['d']) for mt in metas)), k=dict(collections.Counter(str(mt['k']) for mt in metas)),
                                     family=dict(collections.Counter(mt['family'] for mt in metas)), augmented=sum(mt['augmented'] for mt in metas),
                                     tidied=sum(mt['tidied'] for mt in metas), seeds=[members[0], members[-1]]))
    json.dump(man, open(os.path.join(a.out, 'MANIFEST.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'SETS.sha256'), 'w').write(''.join(f"{f['sha256']}  {f['file']}\n" for f in man['files']))
    print(json.dumps({f['file']: (f['examples'], f['over_cap'], f['tokens_total'], f['sha256'][:16]) for f in man['files']}))


if __name__ == '__main__':
    main()
