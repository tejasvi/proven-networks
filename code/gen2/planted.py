"""Networks with a planted region (PLAN section 7, point 1): does a reader find what samples miss?

A network has a main rule made exactly as in gen2 (same families, same checks) plus one small planted region where the answer
differs: an axis box, a small rotated box (a polytope written as |linear form| < half-width per axis) or a ball, covering 0.1 to 1%
of the box [-1, 1]^d (log-uniform). Inside the region the answer is one class that the main rule gives on at most 5% of the
region. Argmax networks only: in a value network a region is either a jump, which no ReLU network follows within 5% of the range
near its edge (the published check would refute every program), or a smooth bump without a sharp inside.

Each planted network has a twin: the same main rule without the region, trained the same way (control networks). Both are
trained in batches on the GPU like gen2 networks; a quarter more training points come from a neighbourhood of the region (1.5
times its size), because a uniform sample alone holds only a few region points. A planted network is kept only if
  1. it agrees with its planted rule on at least 99% of 100,000 uniform points (as gen2);
  2. it gives the region's class on at least 90% of 20,000 points drawn uniformly inside the region (it carries the region);
  3. at least 50 of the published sampled check's own 400,000 uniform points (search(), seed 1) fall inside the region with the
     region's class as the network's answer (the published check sees the region);
and its twin is kept only if it passes check 1 against the main rule. The target program states the region first, then the main
rule; the twin's target is the main rule alone.

The samples reader sees, in place of the weights, N input-output samples of the network (uniform, a fixed seed per network),
written as f(x) = answer lines; N is the largest number whose prompt has no more tokens than the modality reader's prompt of the
same network (fmt.chat_text layout). samples_zero_share() measures the share of regions that no sample hits.

Measures (region_measures): recall inside the region (share of region points where the program answers like the network),
whether it states the region (recall at least 0.5) or touches it (at least 0.1), agreement outside the region, and the precision
of the stated region (share inside the region of the points near it where the program gives the region's class and the main rule
does not).

Two samples readers stand against the weights reader: the token-matched text reader above, and a samples encoder that gives the
language model as many vectors as the weights encoder, made from K = 1,024 or 4,096 samples (samples_for: one fixed sequence per
network, of which every reader sees a prefix). Held-out sets are stratified by volume (VOLUME_BINS, heldout_plan), so that the rate
of stated regions can be drawn against the volume and against the expected number of samples inside (K x volume).

Seeds: PLANTED_SEEDS (training) and PLANTED_HELDOUT_SEEDS (held-out), disjoint from every earlier range.
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
for p in (HERE, os.path.join(CODE, 'gen'), CODE, os.path.join(CODE, 'judge'), os.path.join(CODE, 'train')): sys.path.insert(0, p)
import gen2      # noqa: E402
import rules     # noqa: E402
import fmt       # noqa: E402
import reading2  # noqa: E402

PLANTED_SEEDS = range(5_100_000_000, 5_200_000_000)
PLANTED_HELDOUT_SEEDS = range(5_200_000_000, 5_201_000_000)
_TAKEN = gen2.EARLIER_SEEDS + [gen2.TRAIN2_SEEDS, gen2.HELDOUT2_SEEDS]
assert all(max(a.start, b.start) >= min(a.stop, b.stop) for a in (PLANTED_SEEDS, PLANTED_HELDOUT_SEEDS) for b in _TAKEN)
assert max(PLANTED_SEEDS.start, PLANTED_HELDOUT_SEEDS.start) >= min(PLANTED_SEEDS.stop, PLANTED_HELDOUT_SEEDS.stop)
SHAPES = ['R2', 'R3', 'R4', 'R5', 'R6']             # no region fits beside a main rule in no hidden layer or 4 units
REGION_TYPES = ('box', 'polytope', 'ball')
VOLUME = (0.001, 0.01)                              # share of the box, log-uniform
VOLUME_BINS = [(0.001, 0.00178), (0.00178, 0.00316), (0.00316, 0.00562), (0.00562, 0.01)]   # four equal steps in log volume
K_SAMPLES = (1024, 4096)                            # samples seen by the samples encoder (the text reader sees the first N of them)
REGION_SHARE = 0.25                                 # extra training points from the region's neighbourhood
FIDELITY, CHECK_HITS, MAIN_SHARE_MAX = 0.9, 50, 0.05
BALL = {2: math.pi, 3: 4 * math.pi / 3, 4: math.pi ** 2 / 2}


def c2(v, dec=2): return round(float(v), dec)


def num(v, dec=2):
    s = repr(round(float(v), dec) + 0.0)   # + 0.0 turns -0.0 into 0.0
    return s[:-2] if s.endswith('.0') else s


# ---- regions --------------------------------------------------------------------------------------------------------
class Box:
    kind = 'box'

    def __init__(self, lo, hi): self.lo, self.hi = np.array(lo), np.array(hi)

    def contains(self, X): return np.all((X > self.lo) & (X < self.hi), axis=1)

    def bounds(self): return self.lo, self.hi

    def cond(self): return ' and '.join(f'{num(a)} < x[{i}] < {num(b)}' for i, (a, b) in enumerate(zip(self.lo, self.hi)))

    def spec(self): return dict(type='box', lo=self.lo.tolist(), hi=self.hi.tolist())


class Ball:
    kind = 'ball'

    def __init__(self, c, r): self.c, self.r = np.array(c), float(r)

    def contains(self, X): return ((X - self.c) ** 2).sum(1) < self.r ** 2

    def bounds(self): return self.c - self.r, self.c + self.r

    def cond(self):
        parts = [f'x[{i}]**2' if c == 0 else f"(x[{i}] {'-' if c > 0 else '+'} {num(abs(c))})**2" for i, c in enumerate(self.c)]
        return ' + '.join(parts) + f' < {num(self.r, 3)}**2'

    def spec(self): return dict(type='ball', c=self.c.tolist(), r=self.r)


class Slab:
    """a small rotated box, written as |q_i . x - m_i| < h_i for every axis i (a polytope with 2d faces)"""
    kind = 'polytope'

    def __init__(self, Q, m, h): self.Q, self.m, self.h = np.array(Q), np.array(m), np.array(h)

    def contains(self, X): return np.all(np.abs(X @ self.Q.T - self.m) < self.h, axis=1)

    def bounds(self):
        c = np.linalg.lstsq(self.Q, self.m, rcond=None)[0]; e = np.abs(np.linalg.pinv(self.Q)) @ self.h
        return c - e, c + e

    def cond(self):
        out = []
        for q, m, h in zip(self.Q, self.m, self.h):
            s = ''
            for i, a in enumerate(q):
                a = c2(a)
                if a == 0: continue
                t = f'x[{i}]' if abs(a) == 1 else f'{num(abs(a))}*x[{i}]'
                s = (('-' if a < 0 else '') + t) if not s else s + (' - ' if a < 0 else ' + ') + t
            m = c2(m, 3)
            if m != 0: s += (' - ' if m > 0 else ' + ') + num(abs(m), 3)
            out.append(f'abs({s}) < {num(h, 3)}')
        return ' and '.join(out)

    def spec(self): return dict(type='polytope', Q=self.Q.tolist(), m=self.m.tolist(), h=self.h.tolist())


def from_spec(s):
    if s['type'] == 'box': return Box(s['lo'], s['hi'])
    if s['type'] == 'ball': return Ball(s['c'], s['r'])
    return Slab(s['Q'], s['m'], s['h'])


def volume(region, d, n=1_000_000, seed=0):
    lo, hi = region.bounds(); lo, hi = np.maximum(lo, -1), np.minimum(hi, 1)
    if np.any(hi <= lo): return 0.0
    X = np.random.default_rng(seed).uniform(lo, hi, (n, d))
    return float(region.contains(X).mean() * np.prod(hi - lo) / 2 ** d)


def inside(region, d, n, rng):
    """n points drawn uniformly inside the region (rejection from its bounding box)"""
    lo, hi = region.bounds(); lo, hi = np.maximum(lo, -1), np.minimum(hi, 1); out = []
    while sum(len(o) for o in out) < n:
        X = rng.uniform(lo, hi, (max(4 * n, 1000), d)); out.append(X[region.contains(X)])
    return np.concatenate(out)[:n]


def neighbourhood(region, d, n, rng, grow=1.5):
    lo, hi = region.bounds(); c, s = (lo + hi) / 2, (hi - lo) / 2 * grow
    return rng.uniform(np.maximum(c - s, -1), np.minimum(c + s, 1), (n, d))


PROBES = {d: np.array(fmt.probe_points(d), float) for d in (2, 3, 4)}


def sample_region(rng, d, vbin=None, rtype=None):
    """a region of a random (or the given) type and a log-uniform volume (in VOLUME, or in the given bin of VOLUME_BINS), rounded to
    the program's digits, away from the box's faces and the probe points; the rounded region's volume must stay in the range"""
    lo_v, hi_v = VOLUME if vbin is None else VOLUME_BINS[vbin]
    for _ in range(200):
        t = rtype or REGION_TYPES[int(rng.integers(3))]; v = math.exp(rng.uniform(math.log(lo_v), math.log(hi_v)))
        if t == 'box':
            L = (v * 2 ** d) ** (1 / d); u = rng.uniform(-0.35, 0.35, d); s = L * np.exp(u - u.mean())
            c = np.array([rng.uniform(-1 + si / 2 + 0.03, 1 - si / 2 - 0.03) for si in s])
            reg = Box([c2(a) for a in c - s / 2], [c2(b) for b in c + s / 2])
        elif t == 'ball':
            r = (v * 2 ** d / BALL[d]) ** (1 / d); c = rng.uniform(-1 + r + 0.03, 1 - r - 0.03, d)
            reg = Ball([c2(a) for a in c], c2(r, 3))
        else:
            L = (v * 2 ** d) ** (1 / d); u = rng.uniform(-0.35, 0.35, d); s = L * np.exp(u - u.mean())
            Q = np.linalg.qr(rng.normal(size=(d, d)))[0]; reach = np.abs(Q).T @ (s / 2)
            c = np.array([rng.uniform(-1 + e + 0.03, 1 - e - 0.03) for e in reach])
            reg = Slab([[c2(a) for a in q] for q in Q], [c2(a, 3) for a in Q @ c], [c2(a, 3) for a in s / 2])
        vol = volume(reg, d, 400_000, int(rng.integers(2 ** 31)))
        if not ((0.8 * VOLUME[0] <= vol <= 1.2 * VOLUME[1]) if vbin is None else (lo_v <= vol < hi_v)): continue
        if reg.contains(PROBES[d]).any(): continue
        return reg, vol
    return None, None


def merge(main_src, reg, answer):
    """the region's clause first, then the main rule"""
    lines = main_src.rstrip('\n').split('\n'); assert lines[0] == 'def program(x):'
    clause = rules.wrap_expr('    if ', reg.cond(), ':', '            ', ('(', ')'))
    return '\n'.join([lines[0]] + clause + [f'        return {answer}'] + lines[1:]) + '\n'


def planted_rule(seed, shape, d, k, Xb, vbin=None, rtype=None):
    """(main rule, family, main program, region, region volume, region class, program) or None"""
    got = gen2.planted(seed, shape, d, 'argmax', k, Xb)
    if got is None: return None
    main, family, main_src = got; rng = np.random.default_rng([seed, 31])
    for _ in range(20):
        reg, vol = sample_region(rng, d, vbin, rtype)
        if reg is None: return None
        P = inside(reg, d, 4000, rng); y = main.label(P); share = np.bincount(y.astype(int), minlength=k)[:k] / len(y)
        cls = int(np.argmin(share))
        if share[cls] > MAIN_SHARE_MAX: continue
        try:
            prog = merge(main_src, reg, cls); reading2.check_rules2(None, prog)
        except Exception: continue
        return main, family, main_src, reg, vol, cls, prog
    return None


def planted_labels(main, reg, cls, X):
    y = main.label(X).copy(); y[reg.contains(X)] = cls; return y


# ---- GPU training (per-network training points: a shared uniform sample plus each network's region neighbourhood) ----
def train_batch(torch, key, shape, d, k, Xs, Ys, dev, steps=gen2.STEPS, lr=None, mb=gen2.MINIBATCH):
    """Xs [B, N, d] and Ys [B, N]: every network has its own training points"""
    B = Ys.shape[0]; sizes = [d, *gen2.SHAPES[shape], k]; lr = gen2.LR[shape] if lr is None else lr
    gen = torch.Generator(device=dev); gen.manual_seed(gen2.hash_key(key) % (2 ** 62))
    Ws, bs = gen2.init_params(torch, sizes, B, gen, dev)
    X = torch.tensor(Xs, dtype=torch.float32, device=dev); Y = torch.tensor(Ys, device=dev).long()
    opt = torch.optim.Adam(Ws + bs, lr=lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    torch.backends.cuda.matmul.allow_tf32 = True
    for _ in range(steps):
        idx = torch.randint(0, X.shape[1], (mb,), generator=gen, device=dev)
        h = gen2.forward(torch, Ws, bs, X[:, idx]); loss = torch.nn.functional.cross_entropy(h.reshape(B * mb, k), Y[:, idx].reshape(B * mb), reduction='sum') / mb
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    torch.backends.cuda.matmul.allow_tf32 = False
    return [W.detach() for W in Ws], [b.detach() for b in bs]


def answers(torch, Ws, bs, X, dev, nb=256):
    """answers of every network at its own points X [B, P, d]"""
    out = []
    with torch.no_grad():
        for a in range(0, Ws[0].shape[0], nb):
            x = torch.tensor(X[a:a + nb], dtype=torch.float32, device=dev)
            out.append(gen2.forward(torch, [w[a:a + nb] for w in Ws], [v[a:a + nb] for v in bs], x).argmax(2).cpu().numpy())
    return np.concatenate(out)


def search_points(d, N=400000, seed=1):
    """the uniform points of the published sampled check (search(), default seed), grid included"""
    rng = np.random.default_rng(seed); X = rng.uniform(-1, 1, (N, d))
    g = np.array(np.meshgrid(*[[-1, 0, 1]] * d)).reshape(d, -1).T.astype(float); X[:len(g)] = g
    return X


# ---- the samples reader's prompt --------------------------------------------------------------------------------------
def sample_line(p, a):
    return 'f(' + ', '.join(fmt.num(round(float(v), 2)) if abs(v) >= 0.005 else '0' for v in p) + f') = {int(a)}'


def samples_messages(n, arm, X, y):
    """the prompt of the samples reader: the modality prompt's text with the network's samples in place of its units"""
    import prompt_mod
    sy, u = prompt_mod.prompt_mod(n, arm)
    head, rest = u.split('The network, one vector per unit (its weights and bias, read by an encoder):\n', 1)
    tail = rest.split('\n\n', 1)[1]
    block = f'The network, as {len(y)} input-output samples drawn uniformly from the box:\n' + '\n'.join(sample_line(p, a) for p, a in zip(X, y))
    return [{'role': 'system', 'content': sy}, {'role': 'user', 'content': head + block + '\n\n' + tail}]


def token_matched(n, arm, counter, Xpool, ypool):
    """the largest N whose samples prompt has no more tokens than the modality prompt (binary search)"""
    import prompt_mod
    budget = counter.count(fmt.chat_text(prompt_mod.messages_mod(n, arm))); lo, hi = 0, len(ypool)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counter.count(fmt.chat_text(samples_messages(n, arm, Xpool[:mid], ypool[:mid]))) <= budget: lo = mid
        else: hi = mid - 1
    return lo, budget


def samples_for(n, K, seed):
    """K uniform samples of a network and its answers (float64, as the published evaluation); every samples reader of a network sees
    a prefix of the same sequence: the text reader the first N, the samples encoder the first 1,024 or 4,096"""
    X = np.random.default_rng([seed, 51]).uniform(-1, 1, (K, fmt.dim(n))); return X, fmt.answer(n, X)


def expected_hits(volume_share, K): return volume_share * K


def zero_share_expected(volume_share, K): return (1 - volume_share) ** K


def samples_zero_share(regions_and_samples):
    """share of regions without a sample: [(region spec, samples X)]"""
    zero = [not from_spec(s).contains(np.asarray(X, float)).any() if len(X) else True for s, X in regions_and_samples]
    return sum(zero) / max(1, len(zero))


# ---- measures -------------------------------------------------------------------------------------------------------
def measure_points(spec, d, seed=0, n=20000):
    """fixed point sets for one network: inside the region, near it (4 times its size) and uniform over the box"""
    reg = from_spec(spec); rng = np.random.default_rng([seed, 41])
    return dict(inside=inside(reg, d, n, rng), near=neighbourhood(reg, d, n, rng, grow=4.0), box=rng.uniform(-1, 1, (n, d)))


def region_measures(spec, pts, net, prog, main):
    """net, prog, main: dicts of answers at the point sets of measure_points (network, reply program, main rule)"""
    reg = from_spec(spec); cls = int(np.bincount(net['inside'].astype(int)).argmax())
    recall = float(np.mean(prog['inside'] == net['inside']))
    out_box = ~reg.contains(pts['box']); outside = float(np.mean(prog['box'][out_box] == net['box'][out_box]))
    stated = (prog['near'] == cls) & (main['near'] != cls); inside_near = reg.contains(pts['near'])
    precision = float(inside_near[stated].mean()) if stated.any() else float('nan')
    return dict(region_class=cls, recall=recall, states_region=recall >= 0.5, touches_region=recall >= 0.1, outside_agreement=outside,
                precision=precision, stated_points=int(stated.sum()))


# ---- one batch: planted networks and their twins ------------------------------------------------------------------------
N_INSIDE = 5000


def heldout_plan(per_cell=10):
    """cells of the planted held-out sets: (shape, d, volume bin, region type, class count) with a quota, in a fixed order; 5 shapes x 3 d x
    4 volume bins x 3 types x 2 class counts (2 and 4) x per_cell = 3,600 planted networks with per_cell = 10, 900 per volume bin, and
    their twins"""
    return [(shape, d, vb, t, k, per_cell) for shape in SHAPES for d in (2, 3, 4) for vb in range(len(VOLUME_BINS)) for t in REGION_TYPES for k in (2, 4)]


def prep_planted(job):
    """CPU part for some seeds of a batch: planted rule, per-network training points and labels, check labels, region points"""
    key, shape, d, k, seeds = job[:5]; vbin, rtype = (job[5], job[6]) if len(job) > 5 else (None, None)
    Xu = gen2.points(key, gen2.N_TRAIN[d], d, 1); Xc = gen2.points(key, gen2.N_CHECK, d, 2); Xb = gen2.points(key, 20000, d, 3)
    Xs = search_points(d); n_reg = int(len(Xu) * REGION_SHARE / (1 - REGION_SHARE)); out = []
    for s in seeds:
        got = planted_rule(s, shape, d, k, Xb, vbin, rtype)
        if got is None: out.append(None); continue
        main, family, main_src, reg, vol, cls, prog = got; rng = np.random.default_rng([s, 32])
        X = np.concatenate([Xu, neighbourhood(reg, d, n_reg, rng)]).astype(np.float32)
        hits = np.flatnonzero(reg.contains(Xs))
        out.append(dict(seed=s, family=family, main_program=main_src, program=prog, region=reg.spec(), volume=vol, cls=cls, X=X,
                        y_planted=planted_labels(main, reg, cls, X).astype(np.int8), y_main=main.label(X).astype(np.int8),
                        yc_planted=planted_labels(main, reg, cls, Xc).astype(np.int8), yc_main=main.label(Xc).astype(np.int8),
                        inside=inside(reg, d, N_INSIDE, rng).astype(np.float32), search_hits=Xs[hits].astype(np.float32)))
    return out


def run_planted_batch(torch, pool, spec, dev, n_jobs=16):
    """train the planted networks of one batch and their twins; returns (planted arrays, twin arrays, facts, lines)"""
    key, shape, d, k, seeds = spec['key'], spec['shape'], spec['d'], spec['k'], spec['seeds']; vbin, rtype = spec.get('vbin'), spec.get('rtype')
    step = max(1, -(-len(seeds) // n_jobs))
    rows = [r for part in pool.map(prep_planted, [(key, shape, d, k, seeds[a:a + step], vbin, rtype) for a in range(0, len(seeds), step)]) for r in part if r]
    facts = dict(key=key, shape=shape, sizes=[d, *gen2.SHAPES[shape], k], d=d, kind='argmax', k=k, seeds=[seeds[0], seeds[-1]], candidates=len(seeds), planted=len(rows))
    if not rows: return None, None, dict(facts, kept=0), []
    X = np.stack([r['X'] for r in rows])
    Wp, bp = train_batch(torch, key + '_planted', shape, d, k, X, np.stack([r['y_planted'] for r in rows]), dev)
    Wt, bt = train_batch(torch, key + '_twin', shape, d, k, X, np.stack([r['y_main'] for r in rows]), dev)
    Xc = np.broadcast_to(gen2.points(key, gen2.N_CHECK, d, 2).astype(np.float32), (len(rows), gen2.N_CHECK, d))
    agree_p = (answers(torch, Wp, bp, Xc, dev) == np.stack([r['yc_planted'] for r in rows])).mean(1)
    agree_t = (answers(torch, Wt, bt, Xc, dev) == np.stack([r['yc_main'] for r in rows])).mean(1)
    fidelity = (answers(torch, Wp, bp, np.stack([r['inside'] for r in rows]), dev) == np.array([r['cls'] for r in rows])[:, None]).mean(1)
    P = max(len(r['search_hits']) for r in rows); H = np.zeros((len(rows), max(P, 1), d), np.float32); valid = np.zeros((len(rows), max(P, 1)), bool)
    for i, r in enumerate(rows): H[i, :len(r['search_hits'])] = r['search_hits']; valid[i, :len(r['search_hits'])] = True
    hits = ((answers(torch, Wp, bp, H, dev) == np.array([r['cls'] for r in rows])[:, None]) & valid).sum(1)
    keep = np.flatnonzero((agree_p >= gen2.AGREE) & (fidelity >= FIDELITY) & (hits >= CHECK_HITS) & (agree_t >= gen2.AGREE))
    def arrays(Ws, bs):
        a = {f'W{i}': W[keep].cpu().numpy().astype(np.float32) for i, W in enumerate(Ws)}
        a.update({f'b{i}': b[keep].cpu().numpy().astype(np.float32) for i, b in enumerate(bs)})
        a['seed'] = np.array([rows[j]['seed'] for j in keep], np.int64); return a
    lines = [dict(id=f"p{rows[j]['seed']}", twin=f"c{rows[j]['seed']}", seed=rows[j]['seed'], family=rows[j]['family'], program=rows[j]['program'],
                  main_program=rows[j]['main_program'], region=rows[j]['region'], region_volume=rows[j]['volume'], region_class=rows[j]['cls'],
                  agreement=float(agree_p[j]), twin_agreement=float(agree_t[j]), fidelity=float(fidelity[j]), check_hits=int(hits[j])) for j in keep]
    facts.update(kept=len(keep), dropped=dict(agreement=int((agree_p < gen2.AGREE).sum()), fidelity=int((fidelity < FIDELITY).sum()),
                                              check_hits=int((hits < CHECK_HITS).sum()), twin=int((agree_t < gen2.AGREE).sum())))
    return arrays(Wp, bp), arrays(Wt, bt), facts, lines
