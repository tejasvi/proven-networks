"""Text formats of the weight reader.

- messages(n, arm): THE prompt, a list of chat messages [system, user]; training, inference and judging all use exactly this list
  (with the model's chat template, thinking off); prompt_sha256(messages) identifies it;
- weight_text(n): the weights as text, layer by layer, one line per unit (bias, then incoming weights), 3 significant digits,
  units in the order the training left them;
- probe_points(d), probe_answers(n): the fixed probe points of the working and the network's answers there;
- reply(n, program, arm): the reply of the primary arm (working, then the program) or of the program-only arm;
- parse_reply(text): the program and the stated probe answers of a reply; working_agreement(n, probes);
- token counting with a local tokenizer file.

A network is a dict in the benchmark's file format: name, sizes, kind ('argmax' or 'value'), layers [{W, b}], domain, and clamp
for value networks. W has one row per unit of the layer and one column per unit (or input) of the layer before it. When the dict
also holds W and b as arrays (as the benchmark's loader returns them), those arrays are used; float64 arrays are fine.
"""
import hashlib, itertools, json, re
import numpy as np

ARMS = ('primary', 'program_only')
MAX_LINES, MAX_COLS, MAX_CONST = 50, 100, 80   # program rules of the published check (lines, characters per line, constants)


# ---- networks -------------------------------------------------------------------------------------------------------
def layers(n):
    """[(W, b)] as float64 arrays: from W and b when the dict has them, otherwise from layers"""
    if 'W' in n and 'b' in n:
        return [(np.asarray(W, np.float64).reshape(len(np.ravel(b)), -1), np.asarray(b, np.float64).ravel()) for W, b in zip(n['W'], n['b'])]
    return [(np.asarray(l['W'], np.float64).reshape(len(l['b']), -1), np.asarray(l['b'], np.float64)) for l in n['layers']]


def forward(n, X):
    """outputs before the answer rule, in float64: ReLU after every layer except the last"""
    x = np.asarray(X, np.float64); L = layers(n)
    for i, (W, b) in enumerate(L):
        x = x @ W.T + b
        if i < len(L) - 1: x = np.maximum(x, 0)
    return x


def answer(n, X):
    """the network's answer: the index of the largest output (argmax) or the single output clipped to the clamp (value)"""
    y = forward(n, X)
    if n['kind'] == 'argmax': return y.argmax(1)
    if n['kind'] == 'value': return np.clip(y[:, 0], *n['clamp']) if 'clamp' in n else y[:, 0]
    raise ValueError(f"unknown network kind {n['kind']!r}")


def n_params(n): return sum(W.size + b.size for W, b in layers(n))


def const_limit(n):
    """numeric constants a program may hold: 80 for every network, as the published check enforces"""
    return MAX_CONST


def dim(n): return n['sizes'][0]


def tolerance(n): return 0.05 * (n['clamp'][1] - n['clamp'][0])


# ---- weight text ----------------------------------------------------------------------------------------------------
def num(v):
    """v with 3 significant digits in its shortest form; numbers below 1 in size are written without the leading zero"""
    s = f'{float(v):.3g}'
    if 'e' in s: m, e = s.split('e'); s = f'{m}e{int(e)}'
    if s in ('0', '-0'): return '0'
    if s.startswith('0.'): return s[1:]
    if s.startswith('-0.'): return '-' + s[2:]
    return s


def weight_text(n):
    L, d = [], dim(n); ls = layers(n)
    for k, (W, b) in enumerate(ls):
        last = k == len(ls) - 1
        src = f'x[0] to x[{d - 1}]' if k == 0 else f'the {W.shape[1]} units of layer {k}'
        L.append(f"Layer {k + 1}{' (output)' if last else ''}, {W.shape[0]} unit{'s' if W.shape[0] > 1 else ''}; each line: bias | weights on {src}")
        L += [num(b[i]) + ' | ' + ' '.join(num(w) for w in W[i]) for i in range(W.shape[0])]
    return '\n'.join(L)


# ---- probe points ---------------------------------------------------------------------------------------------------
def probe_points(d):
    """d <= 3: every point with coordinates in {-1, 0, 1} (9 or 27 points); d = 4: the 16 corners, then the centre.
    The first coordinate changes slowest."""
    if d <= 3: return [list(p) for p in itertools.product((-1, 0, 1), repeat=d)]
    return [list(p) for p in itertools.product((-1, 1), repeat=d)] + [[0] * d]


def probe_text(d):
    if d <= 3: return f'the {3 ** d} points whose coordinates are each -1, 0 or 1, with x[0] changing slowest'
    return f'the {2 ** d} corners of the box (coordinates -1 or 1, x[0] changing slowest), then the centre'


def fmt_answer(n, v):
    if n['kind'] == 'argmax': return str(int(v))
    s = f'{float(v):.2f}'
    if s == '-0.00': s = '0.00'
    return s[1:] if s.startswith('0.') else ('-' + s[2:] if s.startswith('-0.') else s)


def point_text(p): return ', '.join(str(int(c)) for c in p)


def probe_answers(n):
    P = probe_points(dim(n)); return list(zip(P, answer(n, np.array(P, np.float64)).tolist()))


# ---- prompt ---------------------------------------------------------------------------------------------------------
SYSTEM = ("You read the weights of small ReLU networks. From the weights alone you work out the function a network computes "
          "and write it as a short Python program.")


def answer_rule(n):
    k = n['sizes'][-1]
    if n['kind'] == 'argmax': return f'the network answers with the position (0 to {k - 1}) of its largest output'
    lo, hi = n['clamp']; return f"the network's answer is its only output, limited to the range [{lo:g}, {hi:g}]"


def target_rule(n):
    d = dim(n)
    if n['kind'] == 'argmax': return f'agrees with the network\'s answer on a part of the box [-1, 1]^{d} that holds at least 99% of its volume'
    return f'stays within {tolerance(n):g} of the network\'s answer ({tolerance(n) / (n["clamp"][1] - n["clamp"][0]):.0%} of its output range) at every point of the box [-1, 1]^{d}'


def program_rules(n):
    ret = 'an integer' if n['kind'] == 'argmax' else 'a number'
    return '\n'.join([
        'The program must keep to these rules:',
        f'- exactly one function, `def program(x):`, whose argument is the list x and whose result is {ret};',
        f'- no more than {MAX_LINES} lines and no line longer than {MAX_COLS} characters (blank lines and comments are free);',
        f'- no more than {const_limit(n)} numbers written in the code (0, 1 and positions in x are free), so the program has to '
        "describe the network's behaviour rather than repeat its weights;",
        '- no import statements, and no strings of text at all, not even docstrings;',
        '- what may be used: assignments, if/elif/else and return; the operators + - * / // % and ** with small whole powers; '
        'comparisons and and/or/not; the built-ins abs, min, max, sum, int, len and range; for loops over a fixed range; '
        'the list methods index and count; containers (list, tuple, dict) of constants.'])


def reply_rule(n, arm):
    d = dim(n)
    if arm == 'primary':
        return ('Reply format: first the network\'s answer at each probe point, one line per point written as '
                f'"f({point_text([-1] * d)}) = answer", for {probe_text(d)}; then the program in one ```python block.')
    if arm == 'program_only': return 'Reply format: the program alone, in one ```python block.'
    raise ValueError(f'unknown arm {arm!r}')


def prompt(n, arm='primary'):
    """(system text, user text); messages(n, arm) is the form to use"""
    s = n['sizes']; d = dim(n); hidden = s[1:-1]
    words = {1: 'one', 2: 'two', 3: 'three', 4: 'four'}
    if len(hidden) == 1: hid = f'one hidden layer of {hidden[0]} units'
    elif len(set(hidden)) == 1: hid = f'{words.get(len(hidden), len(hidden))} hidden layers of {hidden[0]} units each'
    else: hid = 'hidden layers of ' + ', '.join(str(h) for h in hidden) + ' units'
    outs = f"{s[-1]} output{'s' if s[-1] > 1 else ''}"
    head = [f'A fully connected ReLU network has {d} inputs, {hid} and {outs} (layer sizes {s}).',
            'Every hidden unit computes max(0, bias + sum of weight times value) over the units of the layer before it '
            '(the inputs for the first layer); the output units compute the same sum without the max.',
            f'The input x is a list of {d} numbers, each in the interval [-1, 1]; {answer_rule(n)}.',
            '',
            f'Task: write a Python function program(x) that {target_rule(n)}.',
            program_rules(n),
            reply_rule(n, arm),
            '',
            'The weights:',
            weight_text(n),
            '',
            reply_rule(n, arm)]
    return SYSTEM, '\n'.join(head)


def messages(n, arm='primary'):
    """THE prompt: [{'role': 'system', 'content': ...}, {'role': 'user', 'content': ...}]"""
    s, u = prompt(n, arm); return [{'role': 'system', 'content': s}, {'role': 'user', 'content': u}]


def prompt_sha256(msgs):
    """sha256 of json.dumps(messages, sort_keys=True), in hex"""
    return hashlib.sha256(json.dumps(msgs, sort_keys=True).encode('utf-8')).hexdigest()


# ---- replies --------------------------------------------------------------------------------------------------------
def working(n):
    return ['Answers at the probe points:'] + [f'f({point_text(p)}) = {fmt_answer(n, v)}' for p, v in probe_answers(n)]


def reply(n, program, arm='primary'):
    block = ['```python', program.strip('\n'), '```']
    if arm == 'primary': return '\n'.join(working(n) + [''] + block)
    if arm == 'program_only': return '\n'.join(block)
    raise ValueError(f'unknown arm {arm!r}')


FENCE = re.compile(r'```python\s*\n([\s\S]*?)```')          # the last python block counts, as in the benchmark's judge
PROBE = re.compile(r'f\(\s*([-+]?\d+(?:\s*,\s*[-+]?\d+)*)\s*\)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)')


def parse_reply(text):
    """dict(program: source of the last python block or None, probes: [(point, stated answer)] from the text before it)"""
    text = text or ''; blocks = FENCE.findall(text); program = blocks[-1] if blocks else None
    head = text[:text.rfind('```python')] if blocks else text
    probes = [([int(c) for c in m.group(1).split(',')], float(m.group(2))) for m in PROBE.finditer(head)]
    return dict(program=program, probes=probes)


def working_agreement(n, probes):
    """(stated probe answers that match the network, number of probe points); a value answer matches within 0.01"""
    want = {tuple(p): v for p, v in probe_answers(n)}; got = {}
    for p, v in probes: got.setdefault(tuple(p), v)
    ok = sum(1 for p, v in want.items() if p in got and (got[p] == v if n['kind'] == 'argmax' else abs(got[p] - v) <= 0.01 + 1e-9))
    return ok, len(want)


# ---- tokens ---------------------------------------------------------------------------------------------------------
def chat_text(msgs, reply_text=None):
    """the model's chat layout of messages(n, arm) with thinking off; without a reply it ends where the reply begins"""
    t = ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    return t if reply_text is None else t + reply_text + '<|im_end|>\n'


class Counter:
    """token counts with a tokenizer.json file (the tokenizers package, versions below 1.0)"""
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(path)

    def count(self, text): return len(self.tok.encode(text, add_special_tokens=False).ids)

    def example(self, n, program, arm='primary'):
        """dict(prompt, reply, total) token counts of one training example"""
        m = messages(n, arm); r = reply(n, program, arm)
        p = self.count(chat_text(m)); t = self.count(chat_text(m, r)); return dict(prompt=p, reply=t - p, total=t)


def shape_name(n): return 'x'.join(str(h) for h in n['sizes'][1:-1])


def load(path): return json.load(open(path))
