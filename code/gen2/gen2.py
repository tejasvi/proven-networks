"""GPU-batched generator of small ReLU networks with planted rules (the network-as-modality route).

Networks of one shape, input dimension, kind and class count form one batch and are trained together (batched matrix products)
on the labels of planted rules from code/gen/rules.py: half-plane cascades, polygons and polytopes, linear pieces, square terms,
policies and tables; value networks: clipped linear forms, max and min forms, saturated feedback. A network is kept only if its
planted rule agrees with it: at least 99% of 100,000 uniform points (argmax), or an error of at most 5% of the output range on
100,000 uniform points (value). The target program is the planted rule itself (trailing rules that repeat the default label are
dropped; it must pass the published stage-two program rules). No refining.

Seeds come from ranges disjoint from every earlier training and test range (TRAIN2_SEEDS, HELDOUT2_SEEDS). A batch is named by its
key; its specification and seeds follow from the key alone, so every batch can be made again.

Shard files (one per batch, kept networks only): <key>.npz with W0, b0, W1, b1, ... (arrays [K, out, in] and [K, out], float32),
seed [K], score [K] (agreement, or largest error for value); <key>.json with the batch facts; <key>.jsonl with one line per kept
network: id, seed, family, program.
"""
import argparse, ast, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
for p in (os.path.join(CODE, 'gen'), CODE, os.path.join(CODE, 'judge')): sys.path.insert(0, p)
import rules      # noqa: E402
import fmt        # noqa: E402
import reading2   # noqa: E402

TRAIN2_SEEDS = range(4_000_000_000, 5_000_000_000)
HELDOUT2_SEEDS = range(5_000_000_000, 5_010_000_000)
EARLIER_SEEDS = [range(1_000_000_000, 1_100_000_000), range(2_000_000_000, 2_001_000_000), range(3_000_000_000, 3_100_000_000)]
assert all(max(a.start, b.start) >= min(a.stop, b.stop) for a in EARLIER_SEEDS + [TRAIN2_SEEDS] for b in EARLIER_SEEDS + [HELDOUT2_SEEDS] if a is not b)

RUNGS = {'R0': (), 'R1': (4,), 'R2': (8,), 'R3': (16,), 'R4': (32, 32), 'R5': (24, 24, 24), 'R6': (100, 100)}
HELDOUT_ONLY = {'U48': (48, 48)}            # a shape that training never sees
SHAPES = dict(RUNGS, **HELDOUT_ONLY)
BLOCK = 2048                                  # seeds per batch
N_TRAIN = {2: 8000, 3: 12000, 4: 16000}
N_CHECK = 100000
AGREE, VALUE_TOL = 0.99, 0.05
MIN_SHARE = 0.04
CLASS_K = [2, 3, 4, 5, 6]
CLASS_P_SMALL = [0.4, 0.35, 0.15, 0.05, 0.05]
CLASS_P = [0.3, 0.3, 0.2, 0.1, 0.1]
DIM_P = {2: 0.4, 3: 0.3, 4: 0.3}
VALUE_SHARE = 0.1
FAMILIES = {
    'linear': ({'linmax_lin': 1.0}, {'vclip_lin': 1.0}),
    'small': ({'cascade': 0.3, 'polytope': 0.15, 'linmax': 0.25, 'quad': 0.1, 'policy': 0.1, 'table': 0.1}, {'vclip': 0.5, 'vmaxmin': 0.3, 'vpolicy': 0.2}),
    'full': ({'cascade': 0.17, 'polytope': 0.15, 'linmax': 0.14, 'quad': 0.14, 'policy': 0.14, 'table': 0.14}, {'vclip': 0.375, 'vmaxmin': 0.375, 'vpolicy': 0.25}),
}
# training mix of shapes (the held-out-only shape never appears here)
TRAIN_RUNG_P = {'R0': 0.05, 'R1': 0.05, 'R2': 0.1, 'R3': 0.2, 'R4': 0.2, 'R5': 0.2, 'R6': 0.2}
STEPS, MINIBATCH = 3000, 512
LR = {'R0': 0.3, 'R1': 0.1, 'R2': 0.1, 'R3': 0.03, 'R4': 0.03, 'R5': 0.03, 'R6': 0.01, 'U48': 0.03}   # Adam, cosine decay to zero


def family_set(shape):
    h = SHAPES[shape]
    return 'linear' if not h else ('small' if len(h) == 1 and h[0] <= 8 else 'full')


def class_p(shape):
    h = SHAPES[shape]; return CLASS_P_SMALL if (len(h) <= 1 and (not h or h[0] <= 16)) else CLASS_P


# ---- planted rules ------------------------------------------------------------------------------------------------
def tidy(src):
    """drop trailing rules whose label equals the final default (the function stays the same)"""
    while True:
        f = [s for s in ast.parse(src).body if isinstance(s, ast.FunctionDef) and s.name == 'program'][0]; b = f.body
        if len(b) < 2 or not (isinstance(b[-1], ast.Return) and isinstance(b[-1].value, ast.Constant)): return src
        p = b[-2]
        if not (isinstance(p, ast.If) and not p.orelse and len(p.body) == 1 and isinstance(p.body[0], ast.Return)
                and isinstance(p.body[0].value, ast.Constant) and p.body[0].value.value == b[-1].value.value): return src
        lines = src.split('\n'); src = '\n'.join(lines[:p.lineno - 1] + lines[p.end_lineno:])


def vclip_lin(rng, d):
    tb = rules.Th(); f = rules.lin_form(rng, tb, d, sq=0.0, const=True, sparse=0.2, scale=rng.uniform(0.8, 1.6))
    return rules.Value(d, tb.v, 'vclip', [], ('f', f), tb.free)


def sample_rule(rng, d, k, kind, family):
    if family == 'linmax_lin': r = rules.linmax(rng, d, k, sq=0.0); r.family = 'linmax'; return r
    if family == 'vclip_lin': return vclip_lin(rng, d)
    return rules.sample(rng, d, k, kind, family)


def planted(seed, shape, d, kind, k, Xb):
    """(rule, family, program) whose classes all cover at least MIN_SHARE of the box (value: an output that varies and is not mostly
    clipped) and whose program passes the stage-two rules; None if 60 draws fail"""
    rng = np.random.default_rng([seed, 11]); fa, fv = FAMILIES[family_set(shape)]; fams = fv if kind == 'value' else fa
    names = list(fams); p = np.array([fams[n] for n in names]); p = p / p.sum()
    for _ in range(60):
        family = str(rng.choice(names, p=p))
        try:
            r = sample_rule(rng, d, k, kind, family); prog = tidy(r.program())
        except rules.TooLong: continue
        y = r.label(Xb)
        if kind == 'argmax':
            if y.max() >= k or rules.shares(y, k).min() < MIN_SHARE: continue
        elif y.std() < 0.2 or (np.abs(y) >= 0.999).mean() > 0.6: continue
        try: reading2.check_rules2(None, prog)
        except Exception: continue
        return r, r.family, prog
    return None


def points(key, n, d, tag):
    return np.random.default_rng([abs(hash_key(key)), tag]).uniform(-1, 1, (n, d))


def hash_key(key):
    return int.from_bytes(__import__('hashlib').sha256(key.encode()).digest()[:8], 'little') >> 1


def prep(job):
    """CPU part of a batch for some of its seeds: the planted rules and their labels on the batch's training and check points"""
    key, shape, d, kind, k, seeds = job
    Xt, Xc, Xb = points(key, N_TRAIN[d], d, 1), points(key, N_CHECK, d, 2), points(key, 20000, d, 3)
    out = []
    for s in seeds:
        got = planted(s, shape, d, kind, k, Xb)
        if got is None: out.append((s, None, None, None, None)); continue
        r, fam, prog = got
        yt, yc = r.label(Xt), r.label(Xc)
        if kind == 'argmax': out.append((s, fam, prog, yt.astype(np.int8), yc.astype(np.int8)))
        else: out.append((s, fam, prog, yt.astype(np.float32), yc.astype(np.float16)))
    return out


# ---- batch specifications -------------------------------------------------------------------------------------------
def train_spec(i):
    """the specification and seeds of training batch i"""
    rng = np.random.default_rng([i, 21])
    shape = str(rng.choice(list(TRAIN_RUNG_P), p=np.array(list(TRAIN_RUNG_P.values())) / sum(TRAIN_RUNG_P.values())))
    d = int(rng.choice(list(DIM_P), p=list(DIM_P.values()))); kind = 'value' if rng.random() < VALUE_SHARE else 'argmax'
    k = 1 if kind == 'value' else int(rng.choice(CLASS_K, p=class_p(shape)))
    first = TRAIN2_SEEDS.start + i * BLOCK; assert first + BLOCK <= TRAIN2_SEEDS.stop
    return dict(key=f'train_{i:07d}', shape=shape, d=d, kind=kind, k=k, seeds=list(range(first, first + BLOCK)))


# ---- GPU training ---------------------------------------------------------------------------------------------------
def init_params(torch, sizes, B, gen, dev):
    Ws, bs = [], []
    for a, o in zip(sizes[:-1], sizes[1:]):
        bound = 1 / math.sqrt(a)
        Ws.append(((torch.rand(B, o, a, generator=gen, device=dev) * 2 - 1) * bound).requires_grad_())
        bs.append(((torch.rand(B, o, generator=gen, device=dev) * 2 - 1) * bound).requires_grad_())
    return Ws, bs


def forward(torch, Ws, bs, x):
    """x: [P, d] shared by all networks, or [B, P, d]; returns [B, P, out]"""
    h = x
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = torch.baddbmm(b.unsqueeze(1), h if h.dim() == 3 else h.unsqueeze(0).expand(W.shape[0], -1, -1), W.transpose(1, 2))
        if i < len(Ws) - 1: h = torch.relu(h)
    return h


def train_batch(torch, key, shape, d, kind, k, Yt, dev, steps=STEPS, lr=None, mb=MINIBATCH):
    B = Yt.shape[0]; out = k if kind == 'argmax' else 1; sizes = [d, *SHAPES[shape], out]; lr = LR[shape] if lr is None else lr
    gen = torch.Generator(device=dev); gen.manual_seed(hash_key(key) % (2 ** 62))
    Ws, bs = init_params(torch, sizes, B, gen, dev)
    X = torch.tensor(points(key, N_TRAIN[d], d, 1), dtype=torch.float32, device=dev)
    Y = torch.tensor(Yt, device=dev).long() if kind == 'argmax' else torch.tensor(Yt, device=dev).float()
    opt = torch.optim.Adam(Ws + bs, lr=lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    torch.backends.cuda.matmul.allow_tf32 = True
    for _ in range(steps):
        idx = torch.randint(0, X.shape[0], (mb,), generator=gen, device=dev)
        h = forward(torch, Ws, bs, X[idx])
        if kind == 'argmax': loss = torch.nn.functional.cross_entropy(h.reshape(B * mb, out), Y[:, idx].reshape(B * mb), reduction='sum') / mb
        else:   # the answer is the output clipped to [-1, 1]: where the rule is clipped, only the clipped output must match
            y = Y[:, idx]; e = torch.where(y.abs() < 0.999, h[..., 0] - y, h[..., 0].clamp(-1, 1) - y)
            loss = ((e ** 2).mean(1) + 3 * (e ** 4).mean(1)).sum()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    torch.backends.cuda.matmul.allow_tf32 = False
    return [W.detach() for W in Ws], [b.detach() for b in bs]


def score_batch(torch, Ws, bs, key, d, kind, Yc, dev, nb=256, pc=20000):
    """argmax: agreement with the rule on the check points; value: largest error of the clipped output (float32 throughout)"""
    X = torch.tensor(points(key, N_CHECK, d, 2), dtype=torch.float32, device=dev); B = Ws[0].shape[0]; res = []
    with torch.no_grad():
        for a in range(0, B, nb):
            W, b = [w[a:a + nb] for w in Ws], [v[a:a + nb] for v in bs]; acc = None
            for c in range(0, N_CHECK, pc):
                h = forward(torch, W, b, X[c:c + pc]); y = torch.tensor(Yc[a:a + nb, c:c + pc], device=dev)
                if kind == 'argmax': part = (h.argmax(2) == y.long()).sum(1).double(); acc = part if acc is None else acc + part
                else: part = (h[..., 0].clamp(-1, 1) - y.float()).abs().amax(1).double(); acc = part if acc is None else torch.maximum(acc, part)
            res.append(acc / N_CHECK if kind == 'argmax' else acc)
    return torch.cat(res).cpu().numpy()


def run_batch(torch, pool, spec, dev, n_jobs=16):
    """train one batch and return (kept arrays, facts, lines)"""
    t0 = time.time(); key, shape, d, kind, k, seeds = spec['key'], spec['shape'], spec['d'], spec['kind'], spec['k'], spec['seeds']
    step = max(1, len(seeds) // n_jobs + (len(seeds) % n_jobs > 0))
    parts = pool.map(prep, [(key, shape, d, kind, k, seeds[a:a + step]) for a in range(0, len(seeds), step)])
    rows = [r for p in parts for r in p if r[1] is not None]; t1 = time.time()
    facts = dict(key=key, shape=shape, sizes=[d, *SHAPES[shape], k if kind == 'argmax' else 1], d=d, kind=kind, k=k,
                 seeds=[seeds[0], seeds[-1]], candidates=len(seeds), planted=len(rows))
    if not rows: return None, dict(facts, kept=0), []
    Yt = np.stack([r[3] for r in rows]); Yc = np.stack([r[4] for r in rows])
    Ws, bs = train_batch(torch, key, shape, d, kind, k, Yt, dev)
    sc = score_batch(torch, Ws, bs, key, d, kind, Yc, dev); t2 = time.time()
    keep = np.flatnonzero(sc >= AGREE) if kind == 'argmax' else np.flatnonzero(sc <= VALUE_TOL * 2.0)
    arrays = {}
    for i, (W, b) in enumerate(zip(Ws, bs)):
        arrays[f'W{i}'] = W[keep].cpu().numpy().astype(np.float32); arrays[f'b{i}'] = b[keep].cpu().numpy().astype(np.float32)
    arrays['seed'] = np.array([rows[j][0] for j in keep], np.int64); arrays['score'] = sc[keep].astype(np.float32)
    lines = [dict(id=f"{'q' if key.startswith('train') else 'h'}{rows[j][0]}", seed=rows[j][0], family=rows[j][1], program=rows[j][2], score=float(sc[j])) for j in keep]
    facts.update(kept=len(keep), seconds_cpu=round(t1 - t0, 1), seconds_gpu=round(t2 - t1, 1), score_all=dict(mean=float(sc.mean()), min=float(sc.min())))
    return arrays, facts, lines


def write_shard(folder, arrays, facts, lines):
    os.makedirs(folder, exist_ok=True); base = os.path.join(folder, facts['key'])
    if arrays is not None: np.savez(base + '.tmp.npz', **arrays); os.replace(base + '.tmp.npz', base + '.npz')
    with open(base + '.jsonl.tmp', 'w') as f:
        for l in lines: f.write(json.dumps(l) + '\n')
    os.replace(base + '.jsonl.tmp', base + '.jsonl')
    with open(base + '.json.tmp', 'w') as f: json.dump(facts, f)
    os.replace(base + '.json.tmp', base + '.json')   # written last: a shard is complete when its .json exists


# ---- reading shards -------------------------------------------------------------------------------------------------
def read_shard(base):
    """(facts, arrays, lines) of a shard written by write_shard; base is the path without extension"""
    facts = json.load(open(base + '.json'))
    arrays = dict(np.load(base + '.npz')) if facts['kept'] else {}
    lines = [json.loads(l) for l in open(base + '.jsonl')]
    return facts, arrays, lines


def net_dict(facts, arrays, j, name=None):
    """network j of a shard in the benchmark's file format"""
    L = len(facts['sizes']) - 1
    n = {'name': name or f"n{int(arrays['seed'][j])}", 'sizes': list(facts['sizes']), 'kind': facts['kind'],
         'layers': [{'W': arrays[f'W{i}'][j].tolist(), 'b': arrays[f'b{i}'][j].tolist()} for i in range(L)], 'domain': [[-1, 1]] * facts['d']}
    if facts['kind'] == 'value': n['clamp'] = [-1.0, 1.0]
    return n


# ---- main: a stream of training batches ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--first', type=int, default=0); ap.add_argument('--count', type=int, required=True)
    ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--every', type=int, default=1, help='take batch indices first + gpu_slot + every * j')
    ap.add_argument('--slot', type=int, default=0); ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    import multiprocessing as mp
    pool = mp.get_context('spawn').Pool(a.workers)
    import torch
    dev = torch.device(f'cuda:{a.gpu}')
    for i in range(a.first + a.slot, a.first + a.count, a.every):
        spec = train_spec(i)
        if os.path.exists(os.path.join(a.out, spec['key'] + '.json')): continue
        arrays, facts, lines = run_batch(torch, pool, spec, dev)
        write_shard(a.out, arrays, facts, lines)
        print(json.dumps({k: facts[k] for k in ('key', 'shape', 'd', 'kind', 'k', 'planted', 'kept', 'seconds_cpu', 'seconds_gpu') if k in facts}), flush=True)


if __name__ == '__main__':
    main()
