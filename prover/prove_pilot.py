"""One entry of the proven set: the published prover (prove6.prove, unchanged) on the entry's program, with a CPU cap.

Order of attempts (DEVIATIONS 2026-12-31T11:10:53Z and 15:44Z): an argmax entry is first proven at K/D = 1/100; with the CPU left
it then climbs the ladder of tighter bounds 1/1000, 1/500, 3/1000, 1/200, starting at the smallest that is at least 1.5 times the
card's sampled point estimate of disagreement and stepping up after a failure; the first of these proven replaces the 1/100 proof.
If 1/100 fails, the entry is not proven. A value entry uses the published eps. Every attempt is recorded with its CPU time.
Budgets (the published prover's parameters): the CPU cap PUB_CPU_CAP (seconds) and the box-search limit PUB_MAX_LEAVES (default
the published 1,500,000). If the translator refuses list.index, the equivalent loop form (rewrite_index.py, checked equal on
100,000 points and the grid) is proven instead.
After a proof: the modules are joined into one Lean file (Proof.lean: the library imports, then Data, the chunk files in order and
the final file, each without its imports), and for argmax entries the undecided leaves of the box search (boxes where network and
program may still differ, with the share given up inside each) are written to undecided.json; outside them the two are proven
equal. A later, tighter proof replaces these files atomically. A watchdog stops the job at PUB_CPU_CAP CPU seconds (this process,
finished children, running children's wall time) or at PUB_DEADLINE (unix time), records the attempt it stopped with the CPU spent
on it, and keeps any proof already made.

    python3 prove_pilot.py ID PROGRAM_FILE CARD_FILE OUT_DIR
"""
import hashlib, json, os, re, resource, subprocess, sys, threading, time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get('PUB_PROVER', '/opt/publean/prover'))
CAP = float(os.environ.get('PUB_CPU_CAP', '0')); DEADLINE = float(os.environ.get('PUB_DEADLINE', '0'))
MAX_LEAVES = int(os.environ.get('PUB_MAX_LEAVES', '1500000'))
running, lock, stopped = {}, threading.Lock(), threading.Event()
state = threading.Lock()   # held while a proof's files and fields change, so that a stop record never sees half of them
CUR = {}                   # the attempt in progress: tag, K, Dn, CPU and time at its start
fired = threading.Event()  # set by the watchdog when it stops the job; the main thread then only waits for it to exit


def halt_if_fired():
    if fired.is_set(): threading.Event().wait()   # the watchdog writes the stop record and ends the process


class Stopped(Exception): pass


def run_tracked(args, capture_output=False, text=False, timeout=None, **kw):
    if stopped.is_set(): raise Stopped('stopped')
    if capture_output: kw['stdout'] = subprocess.PIPE; kw['stderr'] = subprocess.PIPE
    p = subprocess.Popen(args, text=text, **kw)
    with lock: running[id(p)] = (p, time.time())
    try:
        try: out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill(); out, err = p.communicate(); raise subprocess.TimeoutExpired(args, timeout, output=out, stderr=err)
    finally:
        with lock: running.pop(id(p), None)
    if stopped.is_set(): raise Stopped('stopped')
    return subprocess.CompletedProcess(args, p.returncode, out, err)


subprocess.run = run_tracked
import reading2        # noqa: E402
import prove6          # noqa: E402
import certify5        # noqa: E402
import rewrite_index   # noqa: E402

LAST = {}
_certify = certify5.certify


def certify_kept(*a, **k):
    r = _certify(*a, **k); LAST['c'] = r; return r


certify5.certify = certify_kept   # prove6 imports certify at call time, so it gets this wrapper

eid, prog_file, card_file, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
card = json.load(open(card_file)); t0 = time.time()
rec = dict(id=eid, start=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)), cpu_cap=CAP, max_leaves=MAX_LEAVES,
           rule='1/100 first, then the ladder 1/1000, 1/500, 3/1000, 1/200 from the smallest at least 1.5 x the sampled estimate', attempts=[])


def cpu_now():
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN); now = time.time()
    with lock: inflight = sum(now - t for _, t in running.values())
    return s.ru_utime + s.ru_stime, c.ru_utime + c.ru_stime, inflight


def write(extra=None, name='record.json'):
    a, b, c = cpu_now(); r = dict(rec, wall=round(time.time() - t0, 1), cpu_self=round(a, 1), cpu_children=round(b, 1), cpu_inflight_wall=round(c, 1))
    if extra: r.update(extra)
    tmp = os.path.join(out, name + '.tmp'); open(tmp, 'w').write(json.dumps(r) + '\n'); os.replace(tmp, os.path.join(out, name))


def watchdog():
    while True:
        time.sleep(10); a, b, c = cpu_now(); why = None
        if CAP and a + b + c > CAP: why = f'stopped at the CPU cap of {CAP / 3600:g} CPU-hours'
        if DEADLINE and time.time() > DEADLINE: why = 'stopped at the deadline'
        if why:
            fired.set(); stopped.set()
            with lock: procs = [p for p, _ in running.values()]
            for p in procs:
                try: p.kill()
                except Exception: pass
            with state:
                if CUR: rec['attempts'].append(dict(ok=False, tag=CUR['tag'], K=CUR['K'], Dn=CUR['Dn'], why=why, cpu_sec=round(a + b + c - CUR['cpu0'], 1),
                                                    wall=round(time.time() - CUR['t0'], 1)))
                write(dict(stopped=why, cpu_at_stop=round(a + b + c, 1)))
            os._exit(0)


def leaf_boxes(nodes, d):
    """(lo, hi, share) of every leaf with a positive share given up, walking the halving tree from [-1, 1]^d"""
    out_, stack = [], [(0, [Fraction(-1)] * d, [Fraction(1)] * d)]
    while stack:
        i, lo, hi = stack.pop(); nd = nodes[i]
        if nd is None: continue
        if nd[0] == 'leaf':
            if len(nd) > 2 and nd[2] > 0: out_.append(([float(v) for v in lo], [float(v) for v in hi], float(nd[2])))
            continue
        a, l, r = nd; mid = (lo[a] + hi[a]) / 2
        hl = list(hi); hl[a] = mid; lr = list(lo); lr[a] = mid
        stack.append((l, lo, hl)); stack.append((r, lr, hi))
    return out_


def join_lean(folder, final):
    """one Lean file from the prover's modules: library imports first, then Data, chunks in order and the final file"""
    names = ['Data'] + sorted((f[:-5] for f in os.listdir(folder) if re.fullmatch(r'C\d+\.lean', f)), key=lambda s: int(s[1:])) + [final]
    imports, bodies = [], []
    for nm in names:
        lines = open(os.path.join(folder, nm + '.lean')).read().split('\n')
        for l in lines:
            if l.startswith('import '):
                if not l.split()[1].startswith('G_') and l not in imports: imports.append(l)
        bodies.append('\n'.join(l for l in lines if not l.startswith('import ')))
    return '\n'.join(imports) + '\n' + '\n'.join(bodies)


threading.Thread(target=watchdog, daemon=True).start()
src = open(prog_file).read(); n = reading2.load(os.path.join(os.environ['PR_NETS'], eid + '.json')); d = len(n['domain'])
kind = n['kind']; est = (card.get('sampled_check') or {}).get('disagree')
LADDER = [(1, 1000), (1, 500), (3, 1000), (1, 200)]   # tighter than 1/100, tried in this order after the 1/100 proof
PRE = os.environ.get('PUB_TAG_PREFIX', '')   # distinct Lean module names for a second program of the same network
if kind == 'value': plan = [('v', 1, 100)]
else: plan = [('t1_100', 1, 100)] + [(f't{K}_{Dn}', K, Dn) for K, Dn in LADDER if est is not None and K / Dn >= 1.5 * est]
plan = [(PRE + t, K, Dn) for t, K, Dn in plan]
rec['plan'] = [p[0] for p in plan]


def keep(r, K, Dn, form):
    """write the proof's files under temporary names, then swap them in, set the record's proof fields and record the attempt, all in
    one step"""
    mod = r['lean_module']; folder = os.path.join(os.environ['PR_GEN'], mod)
    lean = join_lean(folder, r.get('final_file', 'Main')); open(os.path.join(out, 'Proof.lean.tmp'), 'w').write(lean)
    und = None
    if kind == 'argmax' and LAST.get('c') and LAST['c'].get('nodes'):
        boxes = leaf_boxes(LAST['c']['nodes'], d); share = float(LAST['c'].get('share', 0.0))
        json.dump(dict(id=eid, bound=K / Dn, share_given_up=share, boxes=[dict(lo=a, hi=b, share=s) for a, b, s in boxes]),
                  open(os.path.join(out, 'undecided.json.tmp'), 'w'))
        und = (len(boxes), share)
    try: subprocess.run(['tar', '-C', os.environ['PR_GEN'], '-czf', os.path.join(out, 'modules.tar.gz.tmp'), mod])
    except Exception: halt_if_fired(); raise
    with state:
        if fired.is_set(): return   # stopped while the files were written: the earlier proof stands
        os.replace(os.path.join(out, 'Proof.lean.tmp'), os.path.join(out, 'Proof.lean'))
        if und: os.replace(os.path.join(out, 'undecided.json.tmp'), os.path.join(out, 'undecided.json'))
        os.replace(os.path.join(out, 'modules.tar.gz.tmp'), os.path.join(out, 'modules.tar.gz'))
        rec['proof'] = dict(module=mod, file='Proof.lean', sha256=hashlib.sha256(lean.encode()).hexdigest(), bytes=len(lean))
        rec['proven_bound'] = (K / Dn) if kind == 'argmax' else 0.05 * (n['clamp'][1] - n['clamp'][0])
        rec['program_proven'] = form; rec['program_sha256'] = hashlib.sha256(form.encode()).hexdigest()
        if und: rec['undecided_boxes'], rec['share_given_up'] = und
        rec['attempts'].append(r); CUR.clear()


def timed(r, K, Dn, tag, ta, cpu0):
    a1, b1, c1 = cpu_now()
    r['K'], r['Dn'], r['tag'], r['wall'], r['cpu_sec'] = K, Dn, tag, round(time.time() - ta, 1), round(a1 + b1 + c1 - cpu0, 1)
    return r


form = src
for k, (tag, K, Dn) in enumerate(plan):
    halt_if_fired(); LAST.clear(); ta = time.time(); a0, b0, c0 = cpu_now()
    with state: CUR.update(tag=tag, K=K, Dn=Dn, cpu0=a0 + b0 + c0, t0=ta)
    try: r = prove6.prove(eid, form, tag, max_leaves=MAX_LEAVES, K=K, Dn=Dn)
    except Exception as e: halt_if_fired(); r = dict(ok=False, why='error: ' + repr(e)[:800])
    halt_if_fired()
    if not r.get('ok') and 'cannot translate: index' in r.get('why', '') and form is src:
        alt = rewrite_index.rewrite(src)
        if alt is not None:
            same, pts = rewrite_index.equivalent(src, alt, d); rec['rewritten'] = dict(program=alt, equivalent=same, points=pts)
            if same:
                form = alt; LAST.clear()
                try: r = prove6.prove(eid, form, tag + 'r', max_leaves=MAX_LEAVES, K=K, Dn=Dn)
                except Exception as e: halt_if_fired(); r = dict(ok=False, why='error: ' + repr(e)[:800])
    halt_if_fired()
    if r.get('ok'): keep(timed(r, K, Dn, tag, ta, a0 + b0 + c0), K, Dn, form)
    else:
        r = timed(r, K, Dn, tag, ta, a0 + b0 + c0)
        with state: rec['attempts'].append(r); CUR.clear()
    write(name='record.partial.json')   # attempts so far, apart from the final record (whose presence marks a finished entry)
    if k == 0 and not r.get('ok'): break   # 1/100 (or eps) not proven: the entry is not proven
    if k > 0 and r.get('ok'): break        # the first tighter bound proven is the entry's bound
halt_if_fired()
rec['maxrss_children_kb'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
with state:
    if not fired.is_set(): stopped.set(); write(); os._exit(0)
threading.Event().wait()
