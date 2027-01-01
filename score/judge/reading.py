"""Prompts, program rules, sandbox and counterexample search for the reading experiment.

A program is a Python function `program(x)`. It is only ever executed inside a sandbox without network and without
access to the training code, the registry or other files. Everything a reading model is told is built in `describe`.
"""
import ast, io, json, math, os, re, subprocess, sys, tempfile, textwrap
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from netlib import load, raw, out, inputs

NETS = os.environ.get('PR_NETS', '/opt/study/nets')
MAX_LINES, MAX_COLS, MAX_CONST = 50, 100, 80


def n_params(n): return sum(w.size for w in n['W']) + sum(b.size for b in n['b'])


def const_limit(n): return min(MAX_CONST, n_params(n) // 4)


def fmt(a):
    a = np.asarray(a, np.float32)
    if a.ndim == 1: return '[' + ', '.join(np.format_float_positional(v, trim='-') if 1e-4 <= abs(v) < 1e6 or v == 0 else repr(float(np.format_float_scientific(v))) for v in a) + ']'
    return '[' + ',\n '.join(fmt(r) for r in a) + ']'


def io_text(n):
    if n.get('finite') == 'onehot':
        g = n['groups']; i = f"The input is a pair of integers x = [a, b] with 0 <= a < {g[0]} and 0 <= b < {g[1]}. It enters the network one-hot: input entry a is 1, input entry {g[0]} + b is 1, all other entries are 0 ({sum(g)} entries)."
    elif n.get('finite') == 'bits': i = f"The input is a list x of {len(n['groups'])} bits, each 0 or 1, fed in directly."
    else: i = f"The input is a list x of {len(n['domain'])} real numbers, each anywhere in [-1, 1]."
    if n['kind'] == 'argmax': o = f"The network's answer is the index (0 to {n['sizes'][-1] - 1}) of the largest of its {n['sizes'][-1]} outputs."
    elif n['kind'] == 'bits':
        m = n['sizes'][-1]; o = "The network's answer is 1 if its output is positive and 0 otherwise." if m == 1 else f"The network's answer is a list of {m} bits: bit k is 1 if output k is positive and 0 otherwise."
    else: o = f"The network's answer is its single output, clipped to [{n['clamp'][0]:g}, {n['clamp'][1]:g}]." if 'clamp' in n else "The network's answer is its single output."
    return i, o


def target_text(n):
    if 'finite' in n: return f"for EVERY one of the {int(np.prod(n['groups']))} possible inputs, program(x) equals the network's answer"
    if n['kind'] == 'value': return f"for EVERY input x in the box, |program(x) - network(x)| <= {0.05 * (n['clamp'][1] - n['clamp'][0]):g} (5% of the output range)"
    return "program(x) equals the network's answer on at least 99% of the volume of the input box"


def rules_text(n):
    ret = {'argmax': 'an integer', 'value': 'a number', 'bits': 'an integer 0 or 1' if n['sizes'][-1] == 1 else 'a list of 0/1 integers'}[n['kind']]
    return textwrap.dedent(f"""\
        Rules for the program:
        - one Python function `def program(x):` that takes the list x and returns {ret};
        - at most {MAX_LINES} lines of at most {MAX_COLS} characters, comments and blank lines not counted;
        - at most {const_limit(n)} numeric constants (indices into x, 0 and 1 are not counted). It must explain the network, not copy its weights;
        - no imports. Allowed: assignments, if/elif/else, return, + - * / // % ** (small integer powers), comparisons, and/or/not, abs, min, max, sum, int, len, range, for loops over fixed ranges, lists, tuples and dictionaries of constants.""")


def describe(n):
    i, o = io_text(n); L = [f"The network is fully connected with layer sizes {n['sizes']}. Layer k computes y = W_k x + b_k; every layer except the last is followed by ReLU, max(0, y). W_k has one row per output unit.", i, o, '']
    for k, (W, b) in enumerate(zip(n['W'], n['b'])): L += [f'W_{k + 1} ({W.shape[0]} rows, {W.shape[1]} columns) =', fmt(W), f'b_{k + 1} =', fmt(b), '']
    return '\n'.join(L)


# ---- program rules -------------------------------------------------------------------------------------------------
class Bad(Exception): pass


OKNODES = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Assign, ast.AugAssign, ast.If, ast.Return, ast.For, ast.Expr, ast.Pass, ast.Break, ast.Continue, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp, ast.Call,
           ast.Name, ast.Load, ast.Store, ast.Constant, ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.GeneratorExp, ast.comprehension, ast.And, ast.Or, ast.Not, ast.Add, ast.Sub, ast.Mult, ast.Div,
           ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift, ast.Attribute, ast.Invert, ast.Is, ast.IsNot)
OKCALLS = {'abs', 'min', 'max', 'sum', 'int', 'len', 'range', 'float', 'bool', 'round', 'any', 'all', 'enumerate', 'zip', 'list', 'tuple', 'sorted', 'set', 'dict', 'divmod', 'pow', 'program'}


def measure(src):
    """(lines, constants, syntax nodes) of a program, raising Bad when it breaks the rules that need no network"""
    try: t = ast.parse(src)
    except SyntaxError as e: raise Bad(f'syntax error: {e}')
    if not any(isinstance(s, ast.FunctionDef) and s.name == 'program' for s in t.body): raise Bad('no function program(x)')
    idx = set()
    for v in ast.walk(t):
        if not isinstance(v, OKNODES): raise Bad(f'not allowed: {type(v).__name__}')
        if isinstance(v, ast.Attribute) and v.attr not in ('get', 'append', 'index', 'count'): raise Bad(f'not allowed: .{v.attr}')
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id not in OKCALLS and not any(isinstance(s, ast.FunctionDef) and s.name == v.func.id for s in t.body): raise Bad(f'not allowed: {v.func.id}()')
        if isinstance(v, ast.Subscript) and isinstance(v.value, ast.Name) and v.value.id == 'x': idx |= {id(c) for c in ast.walk(v.slice)}
    doc = {id(s.value) for s in ast.walk(t) if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)}
    consts = [c.value for c in ast.walk(t) if isinstance(c, ast.Constant) and not isinstance(c.value, (str, bool, type(None))) and id(c) not in idx and c.value not in (0, 1)]
    body = ast.unparse(ast.Module([s for s in t.body], [])); lines = [l for l in re.sub(r'(?m)^\s*("""|\'\'\')[\s\S]*?\1\s*$', '', src).splitlines() if l.strip() and not l.strip().startswith('#')]
    if any(len(l) > MAX_COLS and not l.lstrip().startswith('#') for l in lines): lines = lines + [''] * sum(len(l) // MAX_COLS for l in lines)
    return len(lines), len(consts), sum(1 for _ in ast.walk(t))


def check_rules(n, src):
    l, c, a = measure(src)
    if l > MAX_LINES: raise Bad(f'{l} lines, at most {MAX_LINES} allowed')
    if c > const_limit(n): raise Bad(f'{c} numeric constants, at most {const_limit(n)} allowed')
    return dict(lines=l, constants=c, nodes=a)


# ---- sandbox --------------------------------------------------------------------------------------------------------
def sandbox(code, files=None, timeout=120, mem='4G', keep=None):
    """run code in a fresh process: own user, no network, read-only system, no view of the project folder"""
    d = keep or tempfile.mkdtemp(prefix='sbx_', dir='/var/tmp'); os.makedirs(d, exist_ok=True); os.chmod(d, 0o777)
    for k, v in (files or {}).items(): open(f'{d}/{k}', 'w').write(v)
    open(f'{d}/_code.py', 'w').write(code); subprocess.run(['chmod', '-R', 'a+rwX', d])
    cmd = ['sudo', 'systemd-run', '--quiet', '--pipe', '--wait', '--collect', '-p', 'DynamicUser=yes', '-p', 'PrivateNetwork=yes', '-p', 'ProtectHome=yes', '-p', 'ProtectSystem=strict', '-p', 'PrivateTmp=yes', '-p', 'NoNewPrivileges=yes',
           '-p', 'TemporaryFileSystem=/opt /var/tmp /mnt', '-p', 'BindReadOnlyPaths=/opt/study/py:/opt/py', '-p', f'BindPaths={d}:/work', '-p', f'MemoryMax={mem}', '-p', 'TasksMax=64', '-p', f'RuntimeMaxSec={timeout}', '-p', 'WorkingDirectory=/work',
           '-E', 'PYTHONPATH=/opt/py:/work', '-E', 'OPENBLAS_NUM_THREADS=1', '-E', 'PYTHONDONTWRITEBYTECODE=1', 'python3', '/work/_code.py']
    r = subprocess.run(cmd, capture_output=True, timeout=timeout + 60, stdin=subprocess.DEVNULL)
    if keep is None: subprocess.run(['sudo', 'rm', '-rf', d])
    return r.returncode, r.stdout.decode(errors='replace'), r.stderr.decode(errors='replace')


RUNNER = '''
import numpy as np, sys, traceback
src = open("/work/prog.py").read(); ns = {}
X = np.load("/work/X.npy"); ints = bool(int(open("/work/ints").read())); res = []; err = ""
try:
    exec(compile(src, "program", "exec"), ns); f = ns["program"]
    for r in X.tolist():
        v = f([int(q) for q in r] if ints else r); res.append([float(u) for u in v] if isinstance(v, (list, tuple)) else [float(v)])
except Exception as e: err = traceback.format_exc()[-1500:]
m = max((len(r) for r in res), default=1); np.save("/work/Y.npy", np.array([r + [np.nan] * (m - len(r)) for r in res], float).reshape(len(res), m)); open("/work/err", "w").write(err)
'''


def run_program(src, X, ints, timeout=300):
    d = tempfile.mkdtemp(prefix='sbx_', dir='/var/tmp'); np.save(f'{d}/X.npy', X); open(f'{d}/ints', 'w').write(str(int(ints)))
    try:
        rc, so, se = sandbox(RUNNER, {'prog.py': src}, timeout=timeout, keep=d); e = open(f'{d}/err').read() if os.path.exists(f'{d}/err') else f'no result (exit {rc}) {se[-300:]}'
        Y = np.load(f'{d}/Y.npy') if os.path.exists(f'{d}/Y.npy') else np.zeros((0, 1))
    finally: subprocess.run(['sudo', 'rm', '-rf', d])
    return Y, e


# ---- counterexample search ---------------------------------------------------------------------------------------------
def low99(k, m):
    """one-sided 99.9% lower confidence bound for a proportion k/m (Clopper-Pearson)"""
    from scipy.stats import beta
    return 0.0 if k == 0 else float(beta.ppf(0.001, k, m - k + 1))


def search(n, src, seed=1, N=400000, more=2):
    """Look for a violation of the target. Returns dict(verdict in {'refuted','not refuted','invalid'}, detail, examples)"""
    try: size = check_rules(n, src)
    except Bad as e: return dict(verdict='invalid', detail=str(e), examples=[])
    if 'finite' in n:
        T, X = inputs(n); y = out(n, X); y = y.reshape(len(T), -1); P, e = run_program(src, T, True)
        if e or len(P) < len(T): return dict(verdict='invalid', detail=e or 'no output', examples=[], **size)
        bad = np.array([P.shape[1] != y.shape[1]] * len(T)) if P.shape[1] != y.shape[1] else (P != y).any(1)
        ex = [dict(x=T[i].tolist(), network=y[i].tolist(), program=P[i].tolist()) for i in np.flatnonzero(bad)[:12]]
        return dict(verdict='refuted' if bad.any() else 'not refuted', wrong=int(bad.sum()), of=len(T), detail=f'{int(bad.sum())} of {len(T)} inputs differ', examples=ex, **size)
    d = len(n['domain']); rng = np.random.default_rng(seed); X = rng.uniform(-1, 1, (N, d)); g = np.array(np.meshgrid(*[[-1, 0, 1]] * d)).reshape(d, -1).T.astype(float); X[:len(g)] = g
    y = out(n, X); P, e = run_program(src, X, False)
    if e or len(P) < N: return dict(verdict='invalid', detail=e or 'no output', examples=[], **size)
    P = P[:, 0]
    if n['kind'] == 'value':
        tol = 0.05 * (n['clamp'][1] - n['clamp'][0]); err = np.abs(P - y); err = np.where(np.isnan(err), np.inf, err)
        for r in range(4):   # climb from the worst points
            top = np.argsort(-err)[:200]; Z = np.clip(X[top].repeat(100, 0) + rng.normal(0, 0.05 * 0.35 ** r, (20000, d)), -1, 1); yz = out(n, Z); Pz, e = run_program(src, Z, False); ez = np.abs(Pz[:, 0] - yz); X = np.r_[X, Z]; y = np.r_[y, yz]; P = np.r_[P, Pz[:, 0]]; err = np.r_[err, np.where(np.isnan(ez), np.inf, ez)]
        o = np.argsort(-err); keep = []
        for i in o[:4000]:
            if all(np.abs(X[i] - X[j]).max() > 0.15 for j in keep): keep.append(i)
            if len(keep) == 12: break
        return dict(verdict='refuted' if err.max() > tol else 'not refuted', max_error=float(err.max()), tolerance=tol, share_above=float((err[:N] > tol).mean()), detail=f'largest error found {err.max():.4g}, allowed {tol:g}', examples=[dict(x=np.round(X[i], 5).tolist(), network=float(y[i]), program=float(P[i])) for i in keep], **size)
    bad = P != y; k, m = int(bad.sum()), N
    while more and 0.0075 < k / m < 0.0135:   # near the line: more points
        X2 = rng.uniform(-1, 1, (1000000, d)); y2 = out(n, X2); P2, e = run_program(src, X2, False); b2 = P2[:, 0] != y2; k += int(b2.sum()); m += len(b2); more -= 1
    lo = low99(k, m); i = np.flatnonzero(bad); i = rng.permutation(i)[:12]
    return dict(verdict='refuted' if lo > 0.01 else 'not refuted', disagree=k / m, points=m, lower=lo, detail=f'disagreement on {100 * k / m:.3f}% of the volume (allowed 1%)', examples=[dict(x=np.round(X[j], 5).tolist(), network=int(y[j]), program=float(P[j])) for j in i], **size)


def fenced(text, tag='python'):
    m = re.findall(r'```' + tag + r'\s*\n([\s\S]*?)```', text or ''); return m[-1] if m else None
