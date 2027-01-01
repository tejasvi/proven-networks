"""Stage-two rules (PREREG2 section 3) on top of the stage-one reading module. Import this, never reading, in stage two.
Changes: no text strings; at most 80 constants; digits counted (D_prog, D_net); the sandbox sees numpy only (/opt/study/py_np)."""
import os, io, ast, tokenize, subprocess, tempfile
os.environ.setdefault('PR_NETS', '/opt/study/nets2')
import numpy as np
import reading as R1
from reading import *          # describe, io_text, target_text, run_program, search, fenced, Bad, measure, inputs, out, load
MAX_LINES, MAX_COLS, MAXC2 = 50, 100, 80
PYBIND = os.environ.get('PR_SANDBOX_PY', '/opt/study/py_np')


def digits_prog(src):
    """characters 0-9 outside comments"""
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type != tokenize.COMMENT: out.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError): out = [src]
    return sum(ch.isdigit() for s in out for ch in s)


def digits_net(n):
    return int(sum(sum(ch.isdigit() for ch in np.format_float_positional(np.float32(v), unique=True, trim='-')) for a in list(n['W']) + list(n['b']) for v in np.asarray(a, np.float32).ravel()))


def check_rules2(n, src):
    l, c, a = R1.measure(src)
    t = ast.parse(src)
    if any(isinstance(v, ast.Constant) and isinstance(v.value, str) for v in ast.walk(t)): raise Bad('text strings are not allowed (docstrings included)')
    if l > MAX_LINES: raise Bad(f'{l} lines, at most {MAX_LINES} allowed')
    if c > MAXC2: raise Bad(f'{c} numeric constants, at most {MAXC2} allowed')
    return dict(lines=l, constants=c, nodes=a, digits=digits_prog(src))


def rules_text2(n):
    ret = {'argmax': 'an integer', 'value': 'a number', 'bits': 'an integer 0 or 1' if n['sizes'][-1] == 1 else 'a list of 0/1 integers'}[n['kind']]
    return (f"Rules for the program:\n- one Python function `def program(x):` that takes the list x and returns {ret};\n"
            f"- at most {MAX_LINES} lines of at most {MAX_COLS} characters, comments and blank lines not counted;\n"
            f"- at most {MAXC2} numeric constants (indices into x, 0 and 1 are not counted); no text strings anywhere, docstrings included;\n"
            "- no imports. Allowed: assignments, if/elif/else, return, + - * / // % ** (small integer powers), comparisons, and/or/not, abs, min, max, sum, int, len, range, for loops over fixed ranges, lists, tuples and dictionaries of constants.\n"
            f"- Length is measured in digits (characters 0-9 outside comments). The weights above have {digits_net(n)} digits; a good explanation is much shorter.")


def sandbox2(code, files=None, timeout=120, mem='4G', keep=None):
    """as stage one, but the only Python packages visible are numpy (PYBIND)"""
    d = keep or tempfile.mkdtemp(prefix='sbx_', dir='/var/tmp'); os.makedirs(d, exist_ok=True); os.chmod(d, 0o777)
    for k, v in (files or {}).items(): open(f'{d}/{k}', 'w').write(v)
    open(f'{d}/_code.py', 'w').write(code); subprocess.run(['chmod', '-R', 'a+rwX', d])
    cmd = ['sudo', 'systemd-run', '--quiet', '--pipe', '--wait', '--collect', '-p', 'DynamicUser=yes', '-p', 'PrivateNetwork=yes', '-p', 'ProtectHome=yes', '-p', 'ProtectSystem=strict', '-p', 'PrivateTmp=yes', '-p', 'NoNewPrivileges=yes',
           '-p', 'TemporaryFileSystem=/opt /var/tmp /mnt', '-p', f'BindReadOnlyPaths={PYBIND}:/opt/py', '-p', f'BindPaths={d}:/work', '-p', f'MemoryMax={mem}', '-p', 'TasksMax=64', '-p', f'RuntimeMaxSec={timeout}', '-p', 'WorkingDirectory=/work',
           '-E', 'PYTHONPATH=/opt/py:/work', '-E', 'OPENBLAS_NUM_THREADS=1', '-E', 'PYTHONDONTWRITEBYTECODE=1', '-E', 'PYTHONNOUSERSITE=1', 'python3', '-s', '/work/_code.py']
    r = subprocess.run(cmd, capture_output=True, timeout=timeout + 60, stdin=subprocess.DEVNULL)
    if keep is None: subprocess.run(['sudo', 'rm', '-rf', d])
    return r.returncode, r.stdout.decode(errors='replace'), r.stderr.decode(errors='replace')


# stage-one functions that look these names up at call time now use the stage-two versions
R1.check_rules = check_rules2; R1.sandbox = sandbox2; R1.NETS = os.environ['PR_NETS']
check_rules = check_rules2; sandbox = sandbox2; rules_text = rules_text2; NETS = os.environ['PR_NETS']
