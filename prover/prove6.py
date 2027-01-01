"""STAGE TWO copy of prove5.py (stage-two rules via reading2; nets from PR_NETS; proofs in PR_GEN; share K/Dn may be set). python3 prove6.py NET PROGRAM_FILE [TAG]"""
import sys, os, json, time, subprocess, hashlib, re, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
os.environ.setdefault('PR_NETS', '/opt/study/nets2')
from reading2 import *
from translate import translate, evtree, size, Unsupported
sys.set_int_max_str_digits(0)
LEAN = '/opt/study/leanprover--lean4---v4.35.0/bin/lean'; OUT = os.environ.get('PR_GEN', '/opt/study/gen_s2'); PK = '/opt/study/packages'
LPATH = ':'.join([OUT + '/lib', os.environ.get('PR_LIB5', '/opt/study/work/lib5')] + [f'{PK}/{p}/.lake/build/lib/lean' for p in 'mathlib batteries aesop Qq proofwidgets plausible LeanSearchClient importGraph Cli'.split()])
OK_AX = {'propext', 'Classical.choice', 'Quot.sound'}
NSLOT = int(os.environ.get('PR_JOBS', '24'))


class Slot:
    """one of NSLOT places shared by all processes on this machine"""
    def __enter__(s):
        import fcntl, random
        os.makedirs('/opt/study/slots', exist_ok=True)
        while True:
            for i in random.sample(range(NSLOT), NSLOT):
                f = open(f'/opt/study/slots/{i}', 'w')
                try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); s.f = f; return s
                except OSError: f.close()
            time.sleep(0.3)

    def __exit__(s, *a): s.f.close()


def lean(mod, f, timeout):
    o = f'{OUT}/lib/{mod}'; os.makedirs(o, exist_ok=True)
    for k in range(4):
        with Slot():
            t = time.time()
            try: r = subprocess.run(['systemd-run', '--user', '--scope', '--quiet', '-p', f'MemoryMax={os.environ.get("PR_LEAN_GB", "24")}G', '-p', 'MemorySwapMax=0', '--', 'nice', '-n', '5', 'choom', '-n', '900', '--', LEAN, '-o', f'{o}/{f}.olean', f'{OUT}/{mod}/{f}.lean'], capture_output=True, text=True, timeout=timeout, env={'LEAN_PATH': LPATH, 'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'XDG_RUNTIME_DIR': os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}')}, cwd=OUT)
            except subprocess.TimeoutExpired: return f, 124, 'time limit', time.time() - t
        if r.returncode not in (-9, 137): break   # killed for memory: try again
        time.sleep(20)
    return f, r.returncode, r.stdout + r.stderr, time.time() - t


def replay(mod, fs):
    """check every finished module once more from its file, with a fresh kernel run (guards against anything added without the kernel)"""
    from concurrent.futures import ThreadPoolExecutor

    def one(f):
        with Slot(): r = subprocess.run(['systemd-run', '--user', '--scope', '--quiet', '-p', f'MemoryMax={os.environ.get("PR_LEAN_GB", "24")}G', '-p', 'MemorySwapMax=0', '--', 'nice', '-n', '5', os.path.dirname(LEAN) + '/leanchecker', f'{mod}.{f}'], capture_output=True, text=True, timeout=3000, env={'LEAN_PATH': LPATH, 'PATH': os.path.dirname(LEAN) + ':/usr/bin:/bin', 'HOME': '/tmp', 'XDG_RUNTIME_DIR': os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}')}, cwd=OUT)
        return f'{f}: {r.returncode} {r.stdout} {r.stderr}' if r.returncode else ''
    with ThreadPoolExecutor(64) as ex: return ' '.join(x for x in ex.map(one, fs) if x)


def compare(n, src, t, fin):
    """the translated program against Python itself"""
    nx = len(n['groups']) if fin else len(n['domain']); X = inputs(n)[0] if fin else np.random.default_rng(77).uniform(-1, 1, (20000, nx)); P, e = run_program(src, X, fin); P = P if P.shape[1] > 1 else P[:, 0]
    Y = np.asarray(evtree(t, [X[:, i] for i in range(nx)], len(X)), float); return float(np.abs(Y - P).max()) if Y.shape == P.shape else float('inf')


def prove(name, src, tag='x', max_leaves=1500000, max_sec=900, lean_sec=3000, K=1, Dn=100):
    from concurrent.futures import ThreadPoolExecutor
    n = load(f'{NETS}/{name}.json'); fin = 'finite' in n; t0 = time.time(); rec = dict(ok=False, name=name, tag=tag, sha=hashlib.sha256(src.encode()).hexdigest()[:16])
    try: rec.update(check_rules(n, src))
    except Bad as e: return {**rec, 'why': f'rules: {e}'}
    try: t = translate(src, len(n['groups']) if fin else len(n['domain']), fin, max(n['groups']) if fin else 1)
    except Unsupported as e: return {**rec, 'why': f'the program uses something the prover cannot translate: {e}'}
    d = compare(n, src, t, fin); rec['translation_gap'] = d
    if d > 1e-9: return {**rec, 'why': f'translated program differs from Python by {d}'}
    mod = 'G_' + re.sub(r'\W', '_', f'{name}_{tag}')
    subprocess.run(['rm', '-rf', f'{OUT}/{mod}', f'{OUT}/lib/{mod}'])
    if fin:
        from leanfin4 import fin_files; mods = fin_files(OUT, mod, n, t)
    else:
        from certify5 import certify; from leangen5 import box_files
        c = certify(n, t, target=K / Dn, max_leaves=max_leaves, max_sec=max_sec); rec.update(leaves=c['leaves'], share=c['share'], search_sec=round(time.time() - t0, 1))
        if not c['ok']:
            w = f"the box search gave up ({c['why']}) after {c['leaves']} boxes"
            if n['kind'] == 'value': i = int(c['f'].argmax()); w += f"; hardest box: centre {np.round(c['centre'][i].numpy(), 4).tolist()}, half-widths {np.round(c['half'][i].numpy(), 5).tolist()}. The bound there exceeds the tolerance by {float(c['f'][i]):.3g}. A program that stays further below the tolerance is easier to prove."
            else: w += f"; share of the volume not yet proved: {100 * c['share']:.2f}% (allowed {100 * K / Dn:g}%). A program that disagrees on less volume, or uses simpler conditions, is easier to prove."
            return {**rec, 'why': w}
        nw = sum(int(w.size) for w in n['W']); per = 8000 if nw < 2000 else (2000 if nw < 6000 else 800)   # boxes per Lean file: big networks need small files (memory)
        mods = box_files(OUT, mod, n, t, c, chunk=max(150, min(c['leaves'] // 1200, per // 4)), files=max(28, c['leaves'] // per), K=K, Dn=Dn)
    rec['lean_module'] = mod; t1 = time.time(); r = lean(mod, 'Data', 600)
    if r[1]: return {**rec, 'why': 'Lean rejected the network data: ' + r[2][:600]}
    with ThreadPoolExecutor(64) as ex: rs = list(ex.map(lambda f: lean(mod, f, lean_sec), mods))
    rec['kernel_cpu_sec'] = round(sum(r[3] for r in rs), 1); badr = [r for r in rs if r[1]]
    if badr: return {**rec, 'why': f'Lean rejected {len(badr)} of {len(rs)} files: {badr[0][0]} {badr[0][2][:500]}'}
    r = lean(mod, 'Main', 400); last = 'Main'
    if r[1] and not fin: r = lean(mod, 'Tree', 1800); last = 'Tree'   # the readable form of a very long program can be too much for the simplifier
    rec['final_file'] = last; ax = re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", r[2].replace('\n', ' ')); rec['axioms'] = ax; rec['lean_sec'] = round(time.time() - t1, 1); rec['total_sec'] = round(time.time() - t0, 1)
    rp = replay(mod, ['Data'] + mods + [last]) if os.environ.get('PR_REPLAY', '1') == '1' else ''; rec['replayed'] = rp == ''
    if rp: return {**rec, 'why': 'the kernel replay of the finished files failed: ' + rp[:600]}
    good = r[1] == 0 and len(ax) == 2 and all(set(a.strip() for a in v.split(',')) <= OK_AX for _, v in ax) and 'sorry' not in r[2] and 'error' not in r[2]
    if not good: return {**rec, 'why': 'the final file failed: ' + r[2][:1500]}
    return {**rec, 'ok': True, 'why': ''}


if __name__ == '__main__':
    r = prove(sys.argv[1], open(sys.argv[2]).read(), sys.argv[3] if len(sys.argv) > 3 else 'x'); print(json.dumps(r, indent=1))
