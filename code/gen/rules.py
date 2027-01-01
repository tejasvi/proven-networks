"""Label functions and target programs of the generator, written in one style.

A rule keeps its numeric constants in a vector `th`. It labels points (vectorised: training labels, and refining the
constants against a trained network) and writes itself as a program `def program(x):` under the benchmark's program
rules. Constants live on a grid of two decimals.

Building blocks: linear forms with optional square terms (x[i]**2, x[i]*abs(x[i]), x[i]*x[j], (x[i] - z)**2), named
intermediate values, conditions comparing two expressions, max, min and a dead zone.
"""
import numpy as np

DEC = 2


def cnum(v):
    """a program constant in its shortest decimal form"""
    v = round(float(v), DEC)
    if v == 0: return '0'
    return str(int(v)) if v == int(v) else repr(v)


# ---- linear forms ---------------------------------------------------------------------------------------------------
def feat(X, f, th):
    t, i = f[0], f[1]
    if t == 'x': return X[:, i]
    if t == 'sq': return X[:, i] ** 2
    if t == 'sabs': return X[:, i] * np.abs(X[:, i])
    if t == 'xx': return X[:, i] * X[:, f[2]]
    if t == 'csq': return (X[:, i] - th[f[2]]) ** 2
    raise ValueError(t)


def feat_src(f, th):
    t, i = f[0], f[1]
    if t == 'x': return f'x[{i}]'
    if t == 'sq': return f'x[{i}]**2'
    if t == 'sabs': return f'x[{i}]*abs(x[{i}])'
    if t == 'xx': return f'x[{i}]*x[{f[2]}]'
    if t == 'csq':
        z = round(th[f[2]], DEC)
        return f'x[{i}]**2' if z == 0 else f"(x[{i}] {'-' if z > 0 else '+'} {cnum(abs(z))})**2"
    raise ValueError(t)


class Form:
    """sum of coefficient * feature, plus an optional constant; coefficients and constant are indices into th"""
    def __init__(self, terms, const=None): self.terms, self.const = terms, const

    def eval(self, X, th):
        y = None
        for ci, f in self.terms:
            c = round(th[ci], DEC)
            if c == 0: continue
            v = feat(X, f, th); t = v if c == 1 else (-v if c == -1 else c * v)
            y = t if y is None else y + t
        if y is None: y = np.zeros(len(X))
        if self.const is not None and round(th[self.const], DEC) != 0: y = y + round(th[self.const], DEC)
        return y

    def src(self, th):
        s = ''
        for ci, f in self.terms:
            c = round(th[ci], DEC)
            if c == 0: continue
            fs = feat_src(f, th); m = '' if abs(c) == 1 else cnum(abs(c)) + '*'
            s = (('-' if c < 0 else '') + m + fs) if not s else s + (' - ' if c < 0 else ' + ') + m + fs
        if self.const is not None and round(th[self.const], DEC) != 0:
            c = round(th[self.const], DEC); s = cnum(c) if not s else s + (' - ' if c < 0 else ' + ') + cnum(abs(c))
        return s or '0'

    def indices(self):
        r = [ci for ci, _ in self.terms] + [f[2] for _, f in self.terms if f[0] == 'csq']
        return r + ([self.const] if self.const is not None else [])


# ---- expressions ----------------------------------------------------------------------------------------------------
# ('f', Form) | ('v', name) | ('abs', e) | ('neg', e) | ('c', index) | ('lit', value) | ('max', [e]) | ('min', [e]) | ('dz', e, index)
def ev(e, X, th, env):
    t = e[0]
    if t == 'f': return e[1].eval(X, th)
    if t == 'v': return env[e[1]]
    if t == 'abs': return np.abs(ev(e[1], X, th, env))
    if t == 'neg': return -ev(e[1], X, th, env)
    if t == 'c': return np.full(len(X), round(th[e[1]], DEC))
    if t == 'lit': return np.full(len(X), float(e[1]))
    if t == 'max': return np.maximum.reduce([ev(a, X, th, env) for a in e[1]])
    if t == 'min': return np.minimum.reduce([ev(a, X, th, env) for a in e[1]])
    if t == 'dz':
        u = ev(e[1], X, th, env); w = round(th[e[2]], DEC); return np.maximum(0, u - w) + np.minimum(0, u + w)
    raise ValueError(t)


def sx(e, th):
    t = e[0]
    if t == 'f': return e[1].src(th)
    if t == 'v': return e[1]
    if t == 'abs': return f'abs({sx(e[1], th)})'
    if t == 'neg': return f'-{sx(e[1], th)}'
    if t == 'c': return cnum(th[e[1]])
    if t == 'lit': return cnum(e[1])
    if t in ('max', 'min'): return t + '(' + ', '.join(sx(a, th) for a in e[1]) + ')'
    if t == 'dz':
        u = sx(e[1], th); w = cnum(th[e[2]]); return f'max(0, {u} - {w}) + min(0, {u} + {w})'
    raise ValueError(t)


def e_indices(e):
    t = e[0]
    if t == 'f': return e[1].indices()
    if t in ('abs', 'neg'): return e_indices(e[1])
    if t == 'c': return [e[1]]
    if t in ('max', 'min'): return [i for a in e[1] for i in e_indices(a)]
    if t == 'dz': return e_indices(e[1]) + [e[2]]
    return []


class TooLong(Exception): pass


def pieces(expr, ops=(' and ', ' + ', ' - ')):
    """split an expression before the given operators outside brackets"""
    out, depth, start, i = [], 0, 0, 0
    while i < len(expr):
        c = expr[i]
        if c in '([': depth += 1
        elif c in ')]': depth -= 1
        elif depth == 0:
            for op in ops:
                if expr.startswith(op, i) and i > start: out.append(expr[start:i]); start = i + 1; break
        i += 1
    return out + [expr[start:]]


def wrap_expr(prefix, expr, suffix, cont, open_=('', '')):
    """lines of prefix + expr + suffix within 100 characters; a long expression is broken inside brackets
    (open_ = the bracket pair to add when the expression is not already inside one)"""
    line = prefix + expr + suffix
    if len(line) <= 100: return [line]
    ps = pieces(expr, (' and ',)) if ' and ' in expr else [expr]
    if len(ps) > 1 and all(len(cont) + len(p) <= 96 for p in ps):
        lines = [prefix + open_[0] + ps[0]] + [cont + p for p in ps[1:]]
    else:
        ps = pieces(expr); lines = [prefix + open_[0] + ps[0]]
        for p in ps[1:]:
            if len(lines[-1]) + 1 + len(p) <= 96: lines[-1] += ' ' + p
            else: lines.append(cont + p)
    lines[-1] += open_[1] + suffix
    if any(len(l) > 100 for l in lines): raise TooLong(line)
    return lines


# ---- rules ----------------------------------------------------------------------------------------------------------
class Rule:
    kind = 'argmax'

    def __init__(self, d, k, th, family, free=None):
        self.d, self.k, self.family = d, k, family
        self.th = np.array([round(float(v), DEC) for v in th]); self.free = np.ones(len(self.th), bool) if free is None else np.array(free, bool)

    def program(self, th=None): return self.source(self.th if th is None else th)

    def label(self, X): return self.predict(X, self.th)


class DecisionList(Rule):
    """named values first, then regions in order (a conjunction of conditions and a label); the default label when none matches"""
    def __init__(self, d, k, th, family, pre, regions, default, free=None):
        super().__init__(d, k, th, family, free); self.pre, self.regions, self.default = pre, regions, default

    def predict(self, X, th):
        env = {}
        for name, e in self.pre: env[name] = ev(e, X, th, env)
        y = np.full(len(X), self.default); done = np.zeros(len(X), bool)
        for conds, lab in self.regions:
            m = ~done
            for a, op, b in conds:
                va, vb = ev(a, X, th, env), ev(b, X, th, env); m &= (va > vb) if op == '>' else (va < vb)
            y[m] = lab; done |= m
        return y

    def source(self, th):
        L = ['def program(x):']
        for name, e in self.pre: L += wrap_expr(f'    {name} = ', sx(e, th), '', '        ', ('(', ')'))
        for conds, lab in self.regions:
            L += wrap_expr('    if ', ' and '.join(f'{sx(a, th)} {op} {sx(b, th)}' for a, op, b in conds), ':', '            ', ('(', ')'))
            L.append(f'        return {lab}')
        L.append(f'    return {self.default}')
        if any(len(l) > 100 for l in L): raise TooLong('line')
        return '\n'.join(L) + '\n'


class LinMax(Rule):
    """the position of the largest of k forms (first position on ties, as list.index does)"""
    def __init__(self, d, k, th, family, forms, free=None):
        super().__init__(d, k, th, family, free); self.forms = forms

    def predict(self, X, th): return np.stack([f.eval(X, th) for f in self.forms], 1).argmax(1)

    def source(self, th):
        fs = [f.src(th) for f in self.forms]; L = ['def program(x):']
        for j, f in enumerate(fs):
            L += wrap_expr('    s = [' if j == 0 else '         ', f, ']' if j == len(fs) - 1 else ',', '         ')
        L.append('    return s.index(max(s))')
        if any(len(l) > 100 for l in L): raise TooLong('line')
        return '\n'.join(L) + '\n'


class Table(Rule):
    """rows of a small table (a point and a label); the nearest row by squared distance decides, the first row on ties"""
    def __init__(self, d, k, th, family, rows, free=None):
        super().__init__(d, k, th, family, free); self.rows = rows

    def predict(self, X, th):
        D = np.stack([sum((X[:, i] - round(th[ci], DEC)) ** 2 for i, ci in enumerate(r)) for r, _ in self.rows], 1)
        return np.array([lab for _, lab in self.rows])[D.argmin(1)]

    def source(self, th):
        rows = ['(' + ', '.join(cnum(th[ci]) for ci in r) + f', {lab})' for r, lab in self.rows]
        L = ['def program(x):', '    rows = [' + rows[0] + ','] + ['            ' + r + ',' for r in rows[1:-1]] + ['            ' + rows[-1] + ']',
             f'    dist = [sum((x[i] - r[i])**2 for i in range({self.d})) for r in rows]', f'    return rows[dist.index(min(dist))][{self.d}]']
        if len(rows) == 1: L[1] = '    rows = [' + rows[0] + ']'
        return '\n'.join(L) + '\n'


class Value(Rule):
    """named values first, then the output expression clipped to [-1, 1]"""
    kind = 'value'

    def __init__(self, d, th, family, pre, out, free=None):
        super().__init__(d, 1, th, family, free); self.pre, self.out = pre, out

    def predict(self, X, th):
        env = {}
        for name, e in self.pre: env[name] = ev(e, X, th, env)
        return np.clip(ev(self.out, X, th, env), -1, 1)

    def source(self, th):
        L = ['def program(x):']
        for name, e in self.pre: L += wrap_expr(f'    {name} = ', sx(e, th), '', '        ', ('(', ')'))
        L += wrap_expr('    return max(-1, min(1, ', sx(self.out, th), '))', '        ')
        if any(len(l) > 100 for l in L): raise TooLong('line')
        return '\n'.join(L) + '\n'


# ---- sampling helpers -----------------------------------------------------------------------------------------------
class Th:
    def __init__(self): self.v, self.free = [], []

    def add(self, x, free=True): self.v.append(round(float(x), DEC)); self.free.append(free); return len(self.v) - 1


def rnd(rng, v, fine=0.3):
    """few digits: one decimal, or two decimals with probability `fine`"""
    r = round(float(v), 2 if rng.random() < fine else 1)
    return r


def direction(rng, d, sparse=0.3):
    a = rng.normal(size=d)
    keep = rng.random(d) > sparse
    if not keep.any(): keep[rng.integers(d)] = True
    a = a * keep; a = a / np.abs(a).max()
    return a * rng.uniform(0.5, 1.5)


def lin_form(rng, tb, d, sq=0.0, const=False, sparse=0.3, scale=1.0, fine=0.3, kinds=('sq',)):
    a = direction(rng, d, sparse) * scale; terms = []
    for i in range(d):
        if a[i] != 0:
            v = rnd(rng, a[i], fine) or (0.1 if a[i] > 0 else -0.1); terms.append((tb.add(v), ('x', i)))
    if rng.random() < sq:
        i = int(rng.integers(d)); kind = kinds[int(rng.integers(len(kinds)))]
        q = rnd(rng, rng.choice([-1, 1]) * rng.uniform(0.3, 1.2) * scale, fine) or 0.5
        f = ('xx', i, int((i + 1 + rng.integers(d - 1)) % d)) if kind == 'xx' else (kind, i)
        terms.append((tb.add(q), f))
    c = tb.add(rnd(rng, rng.uniform(-0.5, 0.5) * scale, fine)) if const else None
    return Form(terms, c)


def shares(y, k):
    return np.bincount(y.astype(int), minlength=k)[:k] / len(y)


def balanced(rule, X, k, low):
    y = rule.label(X)
    if y.min() < 0 or y.max() >= k: return False
    return shares(y, k).min() >= low


# ---- families -------------------------------------------------------------------------------------------------------
def cascade(rng, d, k, sq=0.0, kinds=('sq',)):
    tb = Th(); m = int(rng.integers(k - 1, k + 2)); labs = list(rng.permutation(k)) + list(rng.integers(0, k, m + 1 - k))
    regions = []
    for j in range(m):
        f = lin_form(rng, tb, d, sq=sq, kinds=kinds); t = tb.add(rnd(rng, rng.uniform(-0.6, 0.6)))
        regions.append(([(('f', f), '>' if rng.random() < 0.5 else '<', ('c', t))], int(labs[j])))
    return DecisionList(d, k, tb.v, 'quad' if sq else 'cascade', [], regions, int(labs[m]), tb.free)


def polytope(rng, d, k):
    tb = Th(); labs = list(rng.permutation(k)); regions = []
    n_poly = 1 if k == 2 else int(rng.integers(1, min(3, k)))
    for j in range(k - 1):
        if j < n_poly:
            z = rng.uniform(-0.5, 0.5, d); faces = int(rng.integers(3, 7)); conds = []
            for _ in range(faces):
                u = rng.normal(size=d); u = u / np.linalg.norm(u)
                terms = [(tb.add(rnd(rng, u[i], 0.2) or 0.1), ('x', i)) for i in range(d) if abs(u[i]) >= 0.05]
                if not terms: terms = [(tb.add(1.0), ('x', int(np.argmax(np.abs(u)))))]
                r = rng.uniform(0.2, 0.7); t = tb.add(rnd(rng, r + float(u @ z), 0.5))
                conds.append((('f', Form(terms)), '<', ('c', t)))
            regions.append((conds, int(labs[j])))
        else:
            f = lin_form(rng, tb, d); t = tb.add(rnd(rng, rng.uniform(-0.5, 0.5)))
            regions.append(([(('f', f), '>' if rng.random() < 0.5 else '<', ('c', t))], int(labs[j])))
    return DecisionList(d, k, tb.v, 'polytope', [], regions, int(labs[k - 1]), tb.free)


def quad(rng, d, k):
    """decision lists with discs, ellipses and parabolas among the conditions"""
    tb = Th(); labs = list(rng.permutation(k)); regions = []
    for j in range(k - 1):
        r = rng.random()
        if r < 0.45:
            dims = list(range(d)) if (d == 2 or rng.random() < 0.5) else sorted(rng.choice(d, 2, replace=False).tolist())
            terms = []
            for i in dims:
                w = 1.0 if rng.random() < 0.6 else rnd(rng, rng.uniform(0.4, 2.0), 0.0)
                terms.append((tb.add(w, free=w != 1.0), ('csq', i, tb.add(rnd(rng, rng.uniform(-0.6, 0.6), 0.2)))))
            t = tb.add(rnd(rng, rng.uniform(0.1, 0.6) * len(dims) / 2, 0.5))
            regions.append(([(('f', Form(terms)), '<' if rng.random() < 0.75 else '>', ('c', t))], int(labs[j])))
        else:
            f = lin_form(rng, tb, d, sq=1.0 if r < 0.8 else 0.0, kinds=('sq', 'sabs', 'xx')); t = tb.add(rnd(rng, rng.uniform(-0.5, 0.5)))
            regions.append(([(('f', f), '>' if rng.random() < 0.5 else '<', ('c', t))], int(labs[j])))
    return DecisionList(d, k, tb.v, 'quad', [], regions, int(labs[k - 1]), tb.free)


def linmax(rng, d, k, sq=0.0):
    """random forms, or (more often for many classes) forms 2 c.x - |c|^2 of spread prototypes c, so that every class shows"""
    tb = Th()
    if rng.random() < 0.3 + 0.12 * k:
        C = rng.uniform(-0.7, 0.7, (k, d)); forms = []
        for j in range(k):
            terms = [(tb.add(rnd(rng, 2 * C[j, i], 0.4) or 0.1), ('x', i)) for i in range(d)]
            if rng.random() < sq: terms.append((tb.add(rnd(rng, rng.choice([-1, 1]) * rng.uniform(0.3, 1.0))), ('sq', int(rng.integers(d)))))
            forms.append(Form(terms, tb.add(rnd(rng, -(C[j] ** 2).sum() + rng.normal(0, 0.1), 0.4))))
    else: forms = [lin_form(rng, tb, d, sq=sq, const=True, sparse=0.2) for _ in range(k)]
    return LinMax(d, k, tb.v, 'linmax', forms, tb.free)


def table(rng, d, k):
    tb = Th(); m = int(rng.integers(k, k + 5)); labs = list(rng.permutation(k)) + list(rng.integers(0, k, m - k)); rng.shuffle(labs)
    rows = [([tb.add(rnd(rng, rng.uniform(-0.8, 0.8), 0.2)) for _ in range(d)], int(labs[j])) for j in range(m)]
    return Table(d, k, tb.v, 'table', rows, tb.free)


def policy(rng, d, k):
    """synthetic control policies: bang-bang with a dead zone, switching curves, steering by the larger component"""
    tb = Th()
    def ctrl(sabs):
        return lin_form(rng, tb, d, sq=0.7 if sabs else 0.0, kinds=('sabs',), sparse=0.2)
    labs = [int(v) for v in rng.permutation(k)]
    if k == 2:
        u = ctrl(rng.random() < 0.6); t = tb.add(rnd(rng, rng.uniform(-0.3, 0.3)))
        return DecisionList(d, k, tb.v, 'policy', [('s', ('f', u))], [([(('v', 's'), '>', ('c', t))], labs[0])], labs[1], tb.free)
    if k == 3:
        u = ctrl(rng.random() < 0.4); w = tb.add(rnd(rng, rng.uniform(0.1, 0.4))); c = tb.add(rnd(rng, rng.uniform(-0.2, 0.2)))
        pre = [('u', ('f', Form(u.terms, c)))]
        reg = [([(('v', 'u'), '>', ('c', w))], labs[0]), ([(('neg', ('v', 'u')), '>', ('c', w))], labs[1])]
        return DecisionList(d, k, tb.v, 'policy', pre, reg, labs[2], tb.free)
    u, v = ctrl(rng.random() < 0.3), ctrl(rng.random() < 0.3)
    pre = [('u', ('f', u)), ('v', ('f', v))]
    if k in (4, 5):
        reg = []
        if k == 5:
            w = tb.add(rnd(rng, rng.uniform(0.1, 0.3)))
            reg.append(([(('abs', ('v', 'u')), '<', ('c', w)), (('abs', ('v', 'v')), '<', ('c', w))], labs[4]))
        reg += [([(('v', 'u'), '>', ('abs', ('v', 'v')))], labs[0]), ([(('neg', ('v', 'u')), '>', ('abs', ('v', 'v')))], labs[1]),
                ([(('v', 'v'), '>', ('lit', 0))], labs[2])]
        return DecisionList(d, k, tb.v, 'policy', pre, reg, labs[3], tb.free)
    w1, w2 = tb.add(rnd(rng, rng.uniform(0.1, 0.4))), tb.add(rnd(rng, rng.uniform(0.1, 0.4)))
    reg = [([(('v', 'u'), '>', ('c', w1))], labs[0]), ([(('neg', ('v', 'u')), '>', ('c', w1))], labs[1]),
           ([(('v', 'v'), '>', ('c', w2))], labs[2]), ([(('neg', ('v', 'v')), '>', ('c', w2))], labs[3]),
           ([(('f', lin_form(rng, tb, d)), '>', ('c', tb.add(rnd(rng, rng.uniform(-0.3, 0.3)))))], labs[4])]
    return DecisionList(d, k, tb.v, 'policy', pre, reg, labs[5], tb.free)


# ---- value families -------------------------------------------------------------------------------------------------
def vclip(rng, d):
    tb = Th(); f = lin_form(rng, tb, d, sq=0.4, const=True, sparse=0.2, scale=rng.uniform(0.8, 1.6), kinds=('sq', 'xx'))
    return Value(d, tb.v, 'vclip', [], ('f', f), tb.free)


def vmaxmin(rng, d):
    tb = Th(); m = int(rng.integers(2, 4)); s = rng.uniform(0.7, 1.4)
    fs = [('f', lin_form(rng, tb, d, const=True, sparse=0.2, scale=s)) for _ in range(m)]
    if m == 3 and rng.random() < 0.5: out = ('max', [fs[0], ('min', fs[1:])]) if rng.random() < 0.5 else ('min', [fs[0], ('max', fs[1:])])
    else: out = ('max', fs) if rng.random() < 0.5 else ('min', fs)
    if len(sx(out, np.array(tb.v))) > 60: return Value(d, tb.v, 'vmaxmin', [(f'f{j}', fs[j]) for j in range(m)], rename(out, fs), tb.free)
    return Value(d, tb.v, 'vmaxmin', [], out, tb.free)


def rename(out, fs):
    t = out[0]
    if t in ('max', 'min'): return (t, [rename(a, fs) for a in out[1]])
    return ('v', f'f{fs.index(out)}')


def vpolicy(rng, d):
    tb = Th(); g = rng.uniform(0.8, 2.0)
    u = lin_form(rng, tb, d, sq=0.4, kinds=('sabs',), sparse=0.2, scale=g)
    pre = [('u', ('f', u))]
    out = ('dz', ('v', 'u'), tb.add(rnd(rng, rng.uniform(0.05, 0.3)))) if rng.random() < 0.5 else ('v', 'u')
    return Value(d, tb.v, 'vpolicy', pre, out, tb.free)


# ---- smooth formulas (labels only; targets are fitted to the trained network) ---------------------------------------
class Smooth:
    """a smooth label function: sums of sines and a linear part; argmax over k of them, or one clipped value"""
    def __init__(self, rng, d, k, kind):
        self.kind, self.d, self.k = kind, d, k; m = 1 if kind == 'value' else k
        self.W = rng.normal(size=(m, 2, d)) * rng.uniform(0.3, 1.0, (m, 2, 1)); self.P = rng.uniform(-np.pi, np.pi, (m, 2))
        self.A = rng.uniform(0.3, 1.0, (m, 2)) * rng.choice([-1, 1], (m, 2)); self.B = rng.normal(size=(m, d)) * 0.5; self.C = rng.uniform(-0.3, 0.3, m)
        if kind == 'argmax' and k > 2:   # prototype parts keep every class visible
            P = rng.uniform(-0.7, 0.7, (k, d)); self.B = 2 * P; self.C = -(P ** 2).sum(1); self.A = self.A * 0.4
        self.family = 'smooth' if kind == 'argmax' else 'vsmooth'

    def raw(self, X):
        return np.stack([(self.A[j] * np.sin(np.einsum('td,nd->nt', self.W[j], X) + self.P[j])).sum(1) + X @ self.B[j] + self.C[j]
                         for j in range(len(self.A))], 1)

    def label(self, X):
        r = self.raw(X)
        if self.kind == 'value': return np.clip(r[:, 0], -1, 1)
        return r.argmax(1)


def quad_features(d, cross):
    F = [('x', i) for i in range(d)] + [('sq', i) for i in range(d)]
    if cross: F += [('xx', i, j) for i in range(d) for j in range(i + 1, d)]
    return F


def feat_matrix(X, F):
    return np.stack([feat(X, f, None) for f in F], 1)


def fit_linmax(X, y, d, k, cross, iters=300, seed=0):
    """multinomial logistic regression on degree-two features; returns a LinMax rule with rounded constants"""
    import torch
    F = quad_features(d, cross); Z = torch.tensor(np.c_[feat_matrix(X, F), np.ones(len(X))], dtype=torch.float64); t = torch.tensor(y, dtype=torch.long)
    torch.manual_seed(seed); W = torch.zeros(Z.shape[1], k, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W], lr=1, max_iter=iters, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(Z @ W, t) + 1e-5 * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    Wn = W.detach().numpy(); Wn = Wn - Wn.mean(1, keepdims=True); Wn = Wn / max(np.abs(Wn).max(), 1e-9) * 2.0
    tb = Th(); forms = []
    for j in range(k):
        terms = [(tb.add(Wn[i, j]), F[i]) for i in range(len(F)) if round(Wn[i, j], DEC) != 0]
        forms.append(Form(terms, tb.add(Wn[-1, j])))
    return LinMax(d, k, tb.v, 'smooth', forms, tb.free)


def fit_vpoly(X, y, d, cross):
    """least squares on degree-two features over the points where the output is not clipped; a clipped Value rule"""
    F = quad_features(d, cross); Z = np.c_[feat_matrix(X, F), np.ones(len(X))]; m = np.abs(y) < 0.98
    if m.sum() < 50: m = np.ones(len(y), bool)
    w = np.linalg.lstsq(Z[m], y[m], rcond=None)[0]; tb = Th()
    terms = [(tb.add(w[i]), F[i]) for i in range(len(F)) if round(w[i], DEC) != 0]
    f = Form(terms, tb.add(w[-1]))
    return Value(d, tb.v, 'vsmooth', [('u', ('f', f))], ('v', 'u'), tb.free)


ARGMAX = {'cascade': 0.17, 'polytope': 0.15, 'linmax': 0.14, 'quad': 0.14, 'smooth': 0.12, 'policy': 0.14, 'table': 0.14}
VALUE = {'vclip': 0.3, 'vmaxmin': 0.3, 'vpolicy': 0.2, 'vsmooth': 0.2}


def sample(rng, d, k, kind, family):
    """a label source for one network: a rule (its own program is the starting target) or a smooth formula"""
    if kind == 'value':
        if family == 'vsmooth': return Smooth(rng, d, 1, 'value')
        return {'vclip': vclip, 'vmaxmin': vmaxmin, 'vpolicy': vpolicy}[family](rng, d)
    if family == 'smooth': return Smooth(rng, d, k, 'argmax')
    if family == 'cascade': return cascade(rng, d, k)
    if family == 'linmax': return linmax(rng, d, k, sq=0.25)
    return {'polytope': polytope, 'quad': quad, 'table': table, 'policy': policy}[family](rng, d, k)
