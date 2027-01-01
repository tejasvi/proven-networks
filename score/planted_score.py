"""Score programs on the planted part of the proven set (PLAN_SET_ADD5 section 1) with the measures of PLAN_ADD4 section 2, unchanged:
planted.region_measures on planted.measure_points with 20,000 points (code/gen2/planted.py, imported unchanged).

    python3 planted_score.py PART REPLIES.jsonl [REPLIES.jsonl ..] [--proven-ids FILE] [--out FILE] [--trusted]
    python3 planted_score.py PART --reference [--proven-ids FILE] [--out FILE] [--trusted]   (the entries' own programs as replies)

PART is a folder of the planted part with networks/<id>.safetensors and cards/<id>.json (role, partner, region; for the test part its
private copy) and, for --reference, programs/<id>.py. A reply file holds one JSON object per line, {"id", "method", "program"}. A pair
counts only when both of its networks are proven (--proven-ids: a file with one id a line; without it every pair counts, for checks of
this command on parts not proven yet).

On a planted network a program states the region when its recall inside the region is at least 0.5, its agreement outside the region
at least 0.95 and its precision near the region at least 0.5; it touches the region at a recall of 0.1 or more. On the twin a program
gives a false region when it answers with the planted region's class on at least half of the 20,000 points inside the planted network's
region. A reply that is missing, breaks the published program rules or fails to run states nothing. The main rule of a planted network
is the program of its twin. Reported per method: the shares of planted networks whose region the method states and touches, overall,
by volume bin and by shape, and the share of twins with a false region, each with a 95% Clopper-Pearson interval. Reference rows: the
expected number of the published sampled check's 400,000 points inside each region (400,000 times its volume) and the share of regions
that a uniform draw of K = 1,024 and of K = 4,096 points misses (planted.samples_zero_share, the network's own sample sequence).

Programs run in the published sandbox (the scorer's setup in score.py: Linux with systemd and sudo, numpy only); --trusted runs them
in this process instead, which is meant only for the entries' own programs.
"""
import argparse, collections, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
if not os.path.isdir(os.path.join(CODE, 'gen2')): CODE = os.path.join(CODE, 'code')      # the released code archive: score/ beside code/
for p in (os.path.join(CODE, 'gen2'), os.path.join(CODE, 'gen'), CODE, os.path.join(CODE, 'judge'), HERE): sys.path.insert(0, p)
import planted   # noqa: E402  (unchanged)
import fmt       # noqa: E402

N_CHECK = 400000                    # points of the published sampled check
K_DRAWS = (1024, 4096)


# ---- intervals --------------------------------------------------------------------------------------------------------
def _cdf(k, n, p):
    """P(X <= k) for X binomial(n, p)"""
    if k < 0: return 0.0
    if k >= n or p <= 0: return 1.0
    if p >= 1: return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq) for i in range(k + 1)))


def _root(f, lo=0.0, hi=1.0):
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) > 0: hi = mid
        else: lo = mid
    return (lo + hi) / 2


def clopper_pearson(k, n, alpha=0.05):
    if n == 0: return (float('nan'), float('nan'))
    lo = 0.0 if k == 0 else _root(lambda p: (1 - _cdf(k - 1, n, p)) - alpha / 2)
    hi = 1.0 if k == n else _root(lambda p: alpha / 2 - _cdf(k, n, p))
    return lo, hi


def cell(k, n):
    lo, hi = clopper_pearson(k, n)
    return f'{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]' if n else '0/0'


# ---- networks and programs ----------------------------------------------------------------------------------------------
def network(path):
    raw = open(path, 'rb').read(); m = int.from_bytes(raw[:8], 'little'); head = json.loads(raw[8:8 + m]); base = 8 + m; t = {}
    for k, v in head.items():
        if k == '__metadata__': continue
        a, b = v['data_offsets']; t[k] = np.frombuffer(raw[base + a:base + b], '<f4').reshape(v['shape'])
    meta = head.get('__metadata__', {}); L = len([k for k in t if k.endswith('.weight')])
    n = dict(sizes=json.loads(meta['sizes']), kind=meta['kind'], domain=json.loads(meta['domain']),
             layers=[dict(W=t[f'layers.{i}.weight'], b=t[f'layers.{i}.bias']) for i in range(L)])
    if 'clamp' in meta: n['clamp'] = json.loads(meta['clamp'])
    return n


class Runner:
    """answers of a program at the given points, or None when the program breaks the published rules or fails"""
    def __init__(self, trusted):
        self.trusted = trusted
        if trusted:
            import reading2; self.rules = reading2.check_rules2
        else:                                        # the published sandbox: the scorer's own reading modules, not the generators' copies
            for m in ('reading', 'reading2'): sys.modules.pop(m, None)
            sys.path.insert(0, os.path.join(HERE, 'judge')); import score; score.setup(); self.R = score.R
            assert hasattr(self.R, 'run_program'); self.rules = self.R.check_rules2

    def __call__(self, src, X):
        if not src: return None
        try: self.rules(None, src)
        except Exception: return None
        if self.trusted:
            try:
                ns = {}; exec(compile(src, 'program', 'exec'), ns); f = ns['program']
                return np.array([int(f([float(v) for v in x])) for x in X])
            except Exception: return None
        # the runner's third argument says whether the inputs are integers: the planted networks take real inputs, so False
        # (True would hand the program int(x) for every coordinate, the origin for every point inside the box)
        Y, e = self.R.run_program(src, np.asarray(X, float), False)
        return None if e or len(Y) < len(X) else np.asarray(Y)[:, 0].astype(int)


def answers_at(runner, src, pts):
    """{inside, near, box} answers of a program, or None"""
    out = {}
    for k in ('inside', 'near', 'box'):
        y = runner(src, pts[k])
        if y is None: return None
        out[k] = y
    return out


# ---- scoring ------------------------------------------------------------------------------------------------------------
def score_method(pairs, replies, runner):
    rows = []
    for e in pairs:
        p, t = e['planted'], e['twin']; pts = e['pts']; got = answers_at(runner, replies.get(p['id']), pts)
        if got is None: states = touches = False; m = None
        else:
            m = planted.region_measures(p['region'], pts, e['net'], got, e['main'])
            prec = m['precision']; states = bool(m['states_region'] and m['outside_agreement'] >= 0.95 and prec == prec and prec >= 0.5)
            touches = bool(m['touches_region'])
        yt = runner(replies.get(t['id']), pts['inside'])
        false = bool(yt is not None and np.mean(yt == e['cls']) >= 0.5)
        rows.append(dict(planted=p['id'], twin=t['id'], shape=p['shape'], vbin=p['cell']['vbin'], states=states, touches=touches, false_region=false,
                         recall=None if m is None else m['recall'], outside_agreement=None if m is None else m['outside_agreement'],
                         precision=None if m is None else (m['precision'] if m['precision'] == m['precision'] else None)))
    return rows


def load_pairs(part, proven, ref):
    """(cards, pairs) of a planted part: each pair with its planted network, the measure points, the network's answers there, the
    region's class and the main rule's answers (the twin's own program, run by ref)"""
    cards = {f[:-5]: json.load(open(os.path.join(part, 'cards', f))) for f in os.listdir(os.path.join(part, 'cards')) if f.endswith('.json')}
    pairs = []
    for c in sorted(cards.values(), key=lambda c: c['id']):
        if c['role'] != 'planted': continue
        t = cards[c['partner']]
        if proven is not None and not (c['id'] in proven and t['id'] in proven): continue
        pairs.append(dict(planted=c, twin=t))
    for e in pairs:
        p, t = e['planted'], e['twin']; n = network(os.path.join(part, 'networks', p['id'] + '.safetensors')); e['n'] = n
        e['pts'] = pts = planted.measure_points(p['region'], p['d'])
        e['net'] = {k: fmt.answer(n, pts[k]) for k in pts}; e['cls'] = int(np.bincount(e['net']['inside'].astype(int)).argmax())
        prog = os.path.join(part, 'programs', t['id'] + '.py')
        e['main'] = answers_at(ref, open(prog).read() if os.path.exists(prog) else None, pts)
        assert e['main'] is not None, f"the main rule of {p['id']} (its twin's program) is needed"
    return cards, pairs


def summary(rows):
    n = len(rows); out = dict(pairs=n, states=cell(sum(r['states'] for r in rows), n), touches=cell(sum(r['touches'] for r in rows), n),
                              false_region_on_twins=cell(sum(r['false_region'] for r in rows), n))
    for key in ('vbin', 'shape'):
        g = collections.defaultdict(list)
        for r in rows: g[r[key]].append(r)
        out[f'by_{key}'] = {str(v): dict(states=cell(sum(r['states'] for r in rs), len(rs)), touches=cell(sum(r['touches'] for r in rs), len(rs)))
                            for v, rs in sorted(g.items(), key=lambda x: str(x[0]))}
    return out


def main():
    ap = argparse.ArgumentParser(description='score programs on the planted part with the measures of PLAN_ADD4, unchanged')
    ap.add_argument('part'); ap.add_argument('replies', nargs='*'); ap.add_argument('--reference', action='store_true')
    ap.add_argument('--proven-ids'); ap.add_argument('--out'); ap.add_argument('--trusted', action='store_true')
    a = ap.parse_args()
    proven = set(open(a.proven_ids).read().split()) if a.proven_ids else None
    runner = Runner(a.trusted); ref = Runner(True)           # the main rule is the twin's own program, run as the entries' own programs
    cards, pairs = load_pairs(a.part, proven, ref)
    methods = collections.defaultdict(dict)
    if a.reference:
        for c in cards.values(): methods['reference'][c['id']] = open(os.path.join(a.part, 'programs', c['id'] + '.py')).read()
    for f in a.replies:
        for line in open(f):
            if line.strip():
                r = json.loads(line); methods[r.get('method', os.path.basename(f))].setdefault(r['id'], r.get('program'))
    vols = collections.defaultdict(list)
    for e in pairs: vols[e['planted']['cell']['vbin']].append(N_CHECK * e['planted']['region']['volume'])
    zero = {K: planted.samples_zero_share([(e['planted']['region'], planted.samples_for(e['n'], K, e['planted']['seed'])[0]) for e in pairs]) for K in K_DRAWS}
    reference_rows = dict(expected_check_points_inside_by_volume_bin={str(v): dict(mean=float(np.mean(x)), min=float(np.min(x)), max=float(np.max(x)), regions=len(x))
                                                                      for v, x in sorted(vols.items())},
                          share_of_regions_missed_by_a_uniform_draw={str(K): z for K, z in zero.items()})
    report = dict(part=os.path.basename(os.path.normpath(a.part)), pairs=len(pairs), counted='pairs with both networks proven' if proven is not None else 'every pair',
                  reference_rows=reference_rows, methods={})
    for name, replies in sorted(methods.items()):
        rows = score_method(pairs, replies, runner); report['methods'][name] = dict(summary=summary(rows), rows=rows)
        s = report['methods'][name]['summary']
        print(f"{name}: {s['pairs']} pairs; states {s['states']}; touches {s['touches']}; false region on twins {s['false_region_on_twins']}")
        for key in ('by_vbin', 'by_shape'):
            print(f'  {key}: ' + '; '.join(f"{v} states {x['states']}" for v, x in s[key].items()))
    print('reference rows:', json.dumps(reference_rows))
    if a.out: json.dump(report, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
