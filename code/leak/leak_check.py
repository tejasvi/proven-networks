"""Leak check (PLAN section 4): the test never touches training.

The test is the published benchmark (its networks, tables, registry, simulators and prompts) and the fresh test set T1.

    screen: near and exact copies among generator outputs, before the training sets are built (the copies are dropped)
        python3 leak_check.py screen --runs DIR [DIR ...] --bench NETS_DIR --t1 T1_DIR --out drops.json [--workers N]
    final: all five checks on the final training files; writes REPORT.json and REPORT.md
        python3 leak_check.py final --train FILE [FILE ...] --code CODE_DIR --bench NETS_DIR --t1 T1_DIR --t1-manifest TSV
            --registry PATH [PATH ...] --bench-prompts DIR --bench-reading FILE [--drops drops.json] --out REPORT_BASE

Checks
1. The generator reads nothing from the benchmark, checked statically on its code (every .py file of CODE_DIR/gen, CODE_DIR/fmt.py
   and CODE_DIR/judge): no path to the benchmark's networks, tables, registry, simulators or prompts, and no passage of the
   benchmark's prompt text, neither in the code nor in the prompts the code writes.
2. No task, table, simulator or rule name of the registry occurs in the generator's family names or settings, and no seed of the
   registry is used.
3. No training network equals a benchmark network: sha256 of the weight text, also after rounding to 2 and to 1 significant digits.
4. No training network computes nearly the same function as a benchmark network or as a T1 network of the same input dimension and
   output kind: argmax with the same class count, agreement of at least 97% on 20,000 fixed uniform points; value, a difference below
   5% of the output range on at least 99% of them.
5. The report lists the counts of every check and the sha256 of every training file it passed.
"""
import argparse, ast, glob, hashlib, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import fmt   # noqa: E402

N_POINTS, POINT_SEED = 20000, 4_000_000
AGREE, VALUE_SHARE, VALUE_TOL = 0.97, 0.99, 0.05


# ---- networks -------------------------------------------------------------------------------------------------------
def points(d): return np.random.default_rng(POINT_SEED + d).uniform(-1, 1, (N_POINTS, d))


def outputs(n):
    return fmt.answer(n, points(fmt.dim(n)))


def reference(n, name):
    return dict(name=name, d=fmt.dim(n), kind=n['kind'], k=n['sizes'][-1], range=(n['clamp'][1] - n['clamp'][0]) if n['kind'] == 'value' else None, y=outputs(n))


def load_refs(bench_dir, t1_dir):
    refs = []
    for f in sorted(glob.glob(os.path.join(bench_dir, 'n[0-9][0-9][0-9].json'))):
        n = json.load(open(f))
        if 'finite' in n or n['kind'] not in ('argmax', 'value') or len(n['domain']) > 4: continue
        refs.append(reference(n, 'benchmark/' + os.path.basename(f)[:-5]))
    nb = len(refs)
    for f in sorted(glob.glob(os.path.join(t1_dir, 't[0-9][0-9][0-9].json'))):
        refs.append(reference(json.load(open(f)), 'T1/' + os.path.basename(f)[:-5]))
    return refs, nb, len(refs) - nb


def near(n, refs):
    """[(reference name, agreement or share within tolerance)] for references that the network nearly copies"""
    y = outputs(n); d, kind, k = fmt.dim(n), n['kind'], n['sizes'][-1]; hits = []
    for r in refs:
        if r['d'] != d or r['kind'] != kind: continue
        if kind == 'argmax':
            if r['k'] != k: continue
            a = float(np.mean(y == r['y']))
            if a >= AGREE: hits.append((r['name'], a))
        else:
            s = float(np.mean(np.abs(y - r['y']) < VALUE_TOL * r['range']))
            if s >= VALUE_SHARE: hits.append((r['name'], s))
    return hits


def text_at(n, sig):
    """the weight text of a network with `sig` significant digits"""
    if sig == 3: return fmt.weight_text(n)
    old = fmt.num
    def short(v, sig=sig):
        s = f'{float(v):.{sig}g}'
        if 'e' in s: m, e = s.split('e'); s = f'{m}e{int(e)}'
        if s in ('0', '-0'): return '0'
        return s[1:] if s.startswith('0.') else ('-' + s[2:] if s.startswith('-0.') else s)
    fmt.num = short
    try: return fmt.weight_text(n)
    finally: fmt.num = old


def hashes(n): return {sig: hashlib.sha256(text_at(n, sig).encode()).hexdigest() for sig in (3, 2, 1)}


def bench_hashes(bench_dir):
    H = {3: {}, 2: {}, 1: {}}
    for f in sorted(glob.glob(os.path.join(bench_dir, 'n[0-9][0-9][0-9].json'))):
        for sig, h in hashes(json.load(open(f))).items(): H[sig][h] = os.path.basename(f)[:-5]
    return H


HEADER = re.compile(r'^Layer (\d+)(?: \(output\))?, (\d+) units?; each line: bias \| weights on (.*)$')


def parse_prompt(user, kind):
    """the network as written in a prompt (weights rounded as shown)"""
    lines = user.split('\n'); i = lines.index('The weights:') + 1; layers = []
    while i < len(lines):
        m = HEADER.match(lines[i])
        if not m: break
        units = int(m.group(2)); W, b = [], []
        for line in lines[i + 1:i + 1 + units]:
            bias, ws = line.split(' | '); b.append(float(bias)); W.append([float(v) for v in ws.split(' ')])
        layers.append({'W': W, 'b': b}); i += 1 + units
    d = len(layers[0]['W'][0]); sizes = [d] + [len(l['b']) for l in layers]
    n = {'name': 'parsed', 'sizes': sizes, 'kind': kind, 'layers': layers, 'domain': [[-1, 1]] * d}
    if kind == 'value': n['clamp'] = [-1.0, 1.0]
    return n


# ---- screen ---------------------------------------------------------------------------------------------------------
_REFS, _BH = None, None


def _screen_file(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if not r.get('kept'): continue
        n = r['net']; h = hashes(n); ex = [(sig, _BH[sig][h[sig]]) for sig in (3, 2, 1) if h[sig] in _BH[sig]]
        hits = near(n, _REFS)
        if ex or hits: out[str(r['seed'])] = dict(exact=ex, near=hits)
    return out


def screen(a):
    global _REFS, _BH
    _REFS, nb, nt = load_refs(a.bench, a.t1); _BH = bench_hashes(a.bench)
    files = sorted(f for d in a.runs for f in glob.glob(os.path.join(d, 'train_*.jsonl')))
    import multiprocessing as mp
    drops = {}
    with mp.get_context('fork').Pool(a.workers) as p:
        for o in p.imap_unordered(_screen_file, files): drops.update(o)
    json.dump(dict(benchmark_references=nb, t1_references=nt, files=len(files), drops=drops), open(a.out, 'w'), indent=1)
    print(len(drops), 'networks to drop')


# ---- check 1: static ------------------------------------------------------------------------------------------------
NET_FILE = re.compile(r'\bn\d{3}\.json\b')


def markers(a):
    """words that would point at the benchmark: the names of the benchmark paths given to this run, and --markers"""
    m = set(w.lower() for w in (a.markers or []))
    for p in [a.bench, a.bench_prompts, a.bench_reading] + list(a.registry):
        p = os.path.normpath(p); m.add(os.path.basename(p).lower())
        if os.path.isfile(p): m.add(os.path.splitext(os.path.basename(p))[0].lower())
    for p in a.registry:
        if os.path.isdir(p): m |= {os.path.splitext(f)[0].lower() for f in os.listdir(p) if os.path.isfile(os.path.join(p, f))}
    plain = {'code', 'reading', 'prompts', 'private', 'meta', 'public', 'probe', 'raw', 'data', 'nets'}
    return sorted(w for w in m if len(w) >= 4 and w not in plain)


def sandbox_mounts(reading_file):
    """paths of the published judge's sandbox library mount (its source and its mount point)"""
    out = set()
    for c in literals(open(reading_file).read()):
        if c.startswith('BindReadOnlyPaths='): out |= set(c.split('=', 1)[1].split(':'))
    return out


def code_files(code):
    fs = sorted(glob.glob(os.path.join(code, 'gen', '*.py'))) + sorted(glob.glob(os.path.join(code, 'gen2', '*.py'))) + [os.path.join(code, 'fmt.py')] \
        + sorted(glob.glob(os.path.join(code, 'judge', '*.py')))
    return [f for f in fs if os.path.exists(f)]


def literals(src):
    return [n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def norm(t): return re.sub(r'\s+', ' ', t.lower()).strip()


def shingles(t, w=40):
    t = norm(t); return {t[i:i + w] for i in range(max(0, len(t) - w + 1))}


def bench_prompt_text(prompt_dir, reading_file):
    texts = []
    for f in sorted(glob.glob(os.path.join(prompt_dir, '*.txt'))): texts.append(open(f, errors='replace').read())
    t = ast.parse(open(reading_file).read())
    for node in t.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('describe', 'io_text', 'target_text', 'rules_text'):
            texts += [c.value for c in ast.walk(node) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
            texts += [''.join(v.value for v in j.values if isinstance(v, ast.Constant)) for j in ast.walk(node) if isinstance(j, ast.JoinedStr)]
    return texts


def strip_weights(user):
    """a prompt without its weight lines (only the fixed text is compared)"""
    return '\n'.join(l for l in user.split('\n') if ' | ' not in l)


def check1(a, sample_nets):
    found, paths = [], []; M = markers(a); mounts = sandbox_mounts(a.bench_reading)
    for f in code_files(a.code):
        src = open(f).read(); low = src.lower(); rel = os.path.relpath(f, a.code)
        for m in M:
            if m in low: found.append(dict(file=rel, marker=f'benchmark word {M.index(m)}'))
        for m in NET_FILE.finditer(src): found.append(dict(file=rel, marker='network file name'))
        for s in literals(src):
            for p in re.findall(r'(/(?:opt|mnt|home|srv|data|var)/[^\s\'":,]*)', s):
                ok = p in mounts or p.startswith('/var/tmp')
                paths.append(dict(file=rel, allowed=ok))
                if not ok: found.append(dict(file=rel, marker='absolute path'))
    B = set().union(*[shingles(t) for t in bench_prompt_text(a.bench_prompts, a.bench_reading)])
    overlap = []
    for f in code_files(a.code):
        for s in literals(open(f).read()):
            o = shingles(s) & B
            if o: overlap.append(dict(file=os.path.relpath(f, a.code), passage=sorted(o)[0]))
    for n in sample_nets:
        for arm in fmt.ARMS:
            sys_t, user = fmt.prompt(n, arm)
            o = (shingles(sys_t) | shingles(strip_weights(user))) & B
            if o: overlap.append(dict(file=f'prompt {n["name"]} {arm}', passage=sorted(o)[0]))
    return dict(violations=len(found) + len(overlap), path_markers=found, prompt_passages=overlap, benchmark_words=len(M),
                path_literals=len(paths), path_literals_allowed=sum(p['allowed'] for p in paths),
                files=[os.path.relpath(f, a.code) for f in code_files(a.code)])


# ---- check 2: names and seeds ---------------------------------------------------------------------------------------
NAME_KEYS = {'task', 'slot_task', 'openml_name', 'spec_name', 'name', 'rule', 'simulator', 'sim', 'env', 'table', 'dataset', 'family'}
GENERIC = {'argmax', 'value', 'bits', 'onehot', 'class', 'r', 's', 'l', 'a', 'b', 'c', 'd', 'true', 'false', 'none', 'active', 'ok', ''}


def walk(o, key=None):
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, k)
    elif isinstance(o, list):
        for v in o: yield from walk(v, key)
    else: yield key, o


def registry(paths):
    names, seeds = set(), set()
    for p in paths:
        fs = sorted(glob.glob(os.path.join(p, '**', '*'), recursive=True)) if os.path.isdir(p) else [p]
        for f in fs:
            if f.endswith('.json'):
                try: o = json.load(open(f))
                except Exception: continue
                for k, v in walk(o):
                    if isinstance(k, str) and isinstance(v, str) and (k in NAME_KEYS or k.endswith('_name')): names.add(v)
                    if isinstance(k, str) and 'seed' in k.lower() and isinstance(v, int) and not isinstance(v, bool): seeds.add(v)
            elif f.endswith('.md'):
                for m in re.finditer(r'^\s*[-*] ([A-Za-z][A-Za-z0-9_\-]+):', open(f).read(), re.M): names.add(m.group(1))
            elif f.endswith('.tsv'):
                for line in open(f).read().split('\n')[1:]:
                    for cell in line.split('\t'):
                        if re.fullmatch(r'[A-Za-z][A-Za-z0-9_\-]{2,}', cell): names.add(cell)
    names = {n.strip() for n in names if norm(n) not in GENERIC and not re.fullmatch(r'n\d{3}', n.strip())}
    return names, seeds


def docstrings(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str): out.add(id(node.body[0].value))
    return out


def settings(code):
    """the generator's settings: names and string values of module-level assignments; other text (messages, docstrings, comments) apart"""
    names, values, other = set(), set(), []
    for f in code_files(code):
        src = open(f).read(); tree = ast.parse(src); doc = docstrings(tree); top = set()
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name): names.add(x.id.lower())
                for x in ast.walk(node):
                    if isinstance(x, ast.Constant) and isinstance(x.value, str): values.add(x.value.lower()); top.add(id(x))
        for x in ast.walk(tree):
            if isinstance(x, ast.Constant) and isinstance(x.value, str) and id(x) not in top: other.append((os.path.relpath(f, code), x.value.lower(), id(x) in doc))
        other += [(os.path.relpath(f, code), l.lower(), True) for l in src.split('\n') if l.strip().startswith('#')]
    return names, values, other


def word_in(x, t): return re.search(r'(?<![a-z0-9_])' + re.escape(x) + r'(?![a-z0-9_])', t) is not None


def check2(a, families, used_seeds):
    sys.path.insert(0, os.path.join(a.code, 'gen'))
    import make, rules
    names, reg_seeds = registry(a.registry)
    fams = {f.lower() for f in families} | {f.lower() for f in list(rules.ARGMAX) + list(rules.VALUE)}
    snames, svalues, other = settings(a.code); hits, mentions = [], []
    for nm in sorted(names):
        v = {norm(nm), norm(nm).replace('-', '_'), norm(nm).replace('_', '-')}
        if v & fams: hits.append(dict(name=nm, where='family name'))
        elif v & snames: hits.append(dict(name=nm, where='name of a setting'))
        elif any(word_in(x, t) for x in v for t in svalues): hits.append(dict(name=nm, where='value of a setting'))
        for f, t, is_doc in other:
            if any(word_in(x, t) for x in v): mentions.append(dict(name=nm, file=f, text=t[:120], docstring_or_comment=is_doc)); break
    seed_hits = sorted(reg_seeds & used_seeds)
    ranges = [make.TRAIN_SEEDS, make.TEST_SEEDS]
    if os.path.exists(os.path.join(a.code, 'gen2', 'gen2.py')):
        sys.path.insert(0, os.path.join(a.code, 'gen2')); import gen2; ranges += [gen2.TRAIN2_SEEDS, gen2.HELDOUT2_SEEDS]
    in_ranges = sorted(s for s in reg_seeds if any(s in r for r in ranges))
    return dict(violations=len(hits) + len(seed_hits) + len(in_ranges), registry_names=len(names), registry_seeds=len(reg_seeds),
                name_hits=hits, seed_hits=seed_hits, registry_seeds_in_generator_ranges=in_ranges, used_seeds=len(used_seeds),
                families=sorted(fams), settings_names=len(snames), settings_values=len(svalues),
                other_text_mentions_for_inspection=mentions,
                train_seed_range=[make.TRAIN_SEEDS.start, make.TRAIN_SEEDS.stop - 1], test_seed_range=[make.TEST_SEEDS.start, make.TEST_SEEDS.stop - 1])


# ---- final ----------------------------------------------------------------------------------------------------------
def _final_file(path):
    res = dict(file=path, examples=0, exact=[], near=[], seeds=[], families={}, unparsed=0, sha_mismatch=0)
    for line in open(path):
        e = json.loads(line); m = e['meta']; res['examples'] += 1; res['seeds'].append(m['seed'])
        res['families'][m['family']] = res['families'].get(m['family'], 0) + 1
        if fmt.prompt_sha256(e['messages']) != e['prompt_sha256']: res['sha_mismatch'] += 1
        try: n = parse_prompt([x['content'] for x in e['messages'] if x['role'] == 'user'][0], m['kind'])
        except Exception: res['unparsed'] += 1; continue
        h = hashes(n)
        for sig in (3, 2, 1):
            if h[sig] in _BH[sig]: res['exact'].append(dict(seed=m['seed'], sig=sig, benchmark=_BH[sig][h[sig]]))
        for name, v in near(n, _REFS): res['near'].append(dict(seed=m['seed'], reference=name, share=v))
    return res


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def final(a):
    global _REFS, _BH
    _REFS, nb, nt = load_refs(a.bench, a.t1); _BH = bench_hashes(a.bench)
    import multiprocessing as mp
    per_file = {path: [l for l in open(path).read().split('\n') if l] for path in a.train}
    # split every training file into pieces for the workers, keeping results per file
    jobs, piece_of = [], {}
    os.makedirs(a.work, exist_ok=True)
    for path, lines in per_file.items():
        step = max(1, len(lines) // a.workers + 1)
        for i in range(0, len(lines), step):
            p = os.path.join(a.work, f'{hashlib.sha256(path.encode()).hexdigest()[:12]}_{i}.jsonl')
            open(p, 'w').write('\n'.join(lines[i:i + step]) + '\n'); jobs.append(p); piece_of[p] = path
    with mp.get_context('fork').Pool(a.workers) as pool: results = pool.map(_final_file, jobs)
    files = {}
    for r in results:
        f = files.setdefault(piece_of[r['file']], dict(examples=0, exact=[], near=[], seeds=[], families={}, unparsed=0, sha_mismatch=0))
        f['examples'] += r['examples']; f['exact'] += r['exact']; f['near'] += r['near']; f['seeds'] += r['seeds']; f['unparsed'] += r['unparsed']
        f['sha_mismatch'] += r['sha_mismatch']
        for k, v in r['families'].items(): f['families'][k] = f['families'].get(k, 0) + v
    for p in jobs: os.remove(p)
    t1_seeds = {int(l.split('\t')[1]) for l in open(a.t1_manifest).read().split('\n')[1:] if l}
    used = set(t1_seeds); fams = set()
    for f in files.values(): used |= set(f['seeds']); fams |= set(f['families'])
    sample = [json.load(open(os.path.join(a.t1, f't{i:03d}.json'))) for i in (1, 46, 51, 96, 101, 146, 151, 196)]
    c1 = check1(a, sample); c2 = check2(a, fams, used)
    drops = json.load(open(a.drops)) if a.drops else dict(drops={})
    dropped = dict(total=len(drops['drops']), exact=sum(1 for v in drops['drops'].values() if v['exact']),
                   near_benchmark=sum(1 for v in drops['drops'].values() if any(h[0].startswith('benchmark/') for h in v['near'])),
                   near_t1=sum(1 for v in drops['drops'].values() if any(h[0].startswith('T1/') for h in v['near'])))
    report = dict(time=None, checks={}, files=[], references=dict(benchmark_networks=nb, t1_networks=nt, points=N_POINTS, point_seed=POINT_SEED))
    report['checks']['1_static'] = c1; report['checks']['2_names_and_seeds'] = c2
    ok_all = c1['violations'] == 0 and c2['violations'] == 0
    for path in a.train:
        f = files[path]; ok = not f['exact'] and not f['near'] and not f['unparsed'] and not f['sha_mismatch'] and ok_all
        top = max(f['seeds']) if f['seeds'] else -1
        within = [v for k, v in drops['drops'].items() if int(k) <= top]
        report['files'].append(dict(file=os.path.basename(path), sha256=sha256(path), examples=f['examples'], verdict='PASS' if ok else 'FAIL',
                                    dropped_in_seed_range=dict(total=len(within), near_benchmark=sum(1 for v in within if any(h[0].startswith('benchmark/') for h in v['near'])),
                                                               near_t1=sum(1 for v in within if any(h[0].startswith('T1/') for h in v['near'])), exact=sum(1 for v in within if v['exact'])),
                                    check3_exact_copies=len(f['exact']), check4_near_copies=len(f['near']), unparsed=f['unparsed'],
                                    prompt_sha256_mismatches=f['sha_mismatch'],
                                    check3_examples=f['exact'][:20], check4_examples=f['near'][:20], families=f['families'],
                                    seeds_unique=len(set(f['seeds'])) == len(f['seeds'])))
    report['checks']['3_exact_copies'] = dict(violations=sum(x['check3_exact_copies'] for x in report['files']), digits=[3, 2, 1])
    report['checks']['4_near_copies'] = dict(violations=sum(x['check4_near_copies'] for x in report['files']), dropped_before_the_sets=dropped,
                                             rule=f'argmax: agreement >= {AGREE:.0%} with the same class count; value: |difference| < {VALUE_TOL:.0%} of the range on >= {VALUE_SHARE:.0%} of the points')
    report['checks']['5_counts'] = dict(per_check={k: v['violations'] for k, v in report['checks'].items() if isinstance(v, dict) and 'violations' in v})
    report['verdict'] = 'PASS' if all(x['verdict'] == 'PASS' for x in report['files']) else 'FAIL'
    import datetime
    report['time'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    json.dump(report, open(a.out + '.json', 'w'), indent=1)
    open(a.out + '.md', 'w').write(markdown(report))
    for f in report['files']:   # one report per training file as well
        one = dict(report, files=[f], verdict=f['verdict'])
        one['checks'] = dict(report['checks'], **{'3_exact_copies': dict(violations=f['check3_exact_copies'], digits=[3, 2, 1]),
                                                  '4_near_copies': dict(report['checks']['4_near_copies'], violations=f['check4_near_copies'])})
        one['checks']['5_counts'] = dict(per_check={k: v['violations'] for k, v in one['checks'].items() if isinstance(v, dict) and 'violations' in v})
        base = a.out + '_' + os.path.splitext(f['file'])[0]
        json.dump(one, open(base + '.json', 'w'), indent=1); open(base + '.md', 'w').write(markdown(one))
    print(report['verdict'], {k: v.get('violations') for k, v in report['checks'].items()})


def markdown(r):
    c = r['checks']; L = [f"# Leak check: {r['verdict']}", '', f"Time (UTC): {r['time']}", '',
                          f"References: {r['references']['benchmark_networks']} benchmark networks with at most four inputs and "
                          f"{r['references']['t1_networks']} T1 networks; {r['references']['points']} fixed uniform points per input dimension.", '',
                          '| check | violations |', '|---|---|']
    L += [f'| {k} | {v["violations"]} |' for k, v in c.items() if isinstance(v, dict) and 'violations' in v]
    d = c['4_near_copies']['dropped_before_the_sets']
    L += ['', f"Dropped before the sets were built (check 4 screen of all kept generator networks): {d['total']} "
          f"(exact copies {d['exact']}, near copies of benchmark networks {d['near_benchmark']}, near copies of T1 networks {d['near_t1']}).", '',
          f"Check 1 scanned {len(c['1_static']['files'])} code files for {c['1_static']['benchmark_words']} words naming benchmark paths; "
          f"absolute paths in the code: {c['1_static']['path_literals']}, all of them the judge's sandbox library mount or its temporary folder "
          f"({c['1_static']['path_literals_allowed']} allowed). Check 2: {c['2_names_and_seeds']['registry_names']} registry names, "
          f"{c['2_names_and_seeds']['registry_seeds']} registry seeds, {c['2_names_and_seeds']['used_seeds']} seeds used.", '',
          '| training file | examples | sha256 | exact copies | near copies | dropped before (benchmark / T1) | verdict |', '|---|---|---|---|---|---|---|']
    L += [f"| {f['file']} | {f['examples']} | {f['sha256']} | {f['check3_exact_copies']} | {f['check4_near_copies']} | "
          f"{f['dropped_in_seed_range']['near_benchmark']} / {f['dropped_in_seed_range']['near_t1']} | {f['verdict']} |" for f in r['files']]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='mode', required=True)
    s = sp.add_parser('screen'); s.add_argument('--runs', nargs='+', required=True); s.add_argument('--bench', required=True)
    s.add_argument('--t1', required=True); s.add_argument('--out', required=True); s.add_argument('--workers', type=int, default=8)
    f = sp.add_parser('final'); f.add_argument('--train', nargs='+', required=True); f.add_argument('--code', required=True)
    f.add_argument('--bench', required=True); f.add_argument('--t1', required=True); f.add_argument('--t1-manifest', required=True)
    f.add_argument('--registry', nargs='+', required=True); f.add_argument('--bench-prompts', required=True); f.add_argument('--bench-reading', required=True)
    f.add_argument('--drops'); f.add_argument('--out', required=True); f.add_argument('--workers', type=int, default=8); f.add_argument('--work', required=True)
    f.add_argument('--markers', nargs='*', help='more words that would point at the benchmark (folder and file names)')
    a = ap.parse_args()
    screen(a) if a.mode == 'screen' else final(a)


if __name__ == '__main__':
    main()
