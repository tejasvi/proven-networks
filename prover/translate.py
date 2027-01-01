"""Turn a Python program into a decision tree over exact expressions, by symbolic execution.

A run follows one path; when a condition on the inputs is met that is not yet decided, the run is repeated with the
condition assumed true and assumed false, which gives an `ite` node. Loops over fixed ranges and tables of constants are
simply executed. Decimal constants are read as the decimals that stand in the text.
Trees: ('ret', value) or ('ite', a, b, t, f) meaning "if a <= b then t else f" (real inputs), or for integer inputs also
('eq', a, b, t, f). Expressions: Fraction constants or tuples ('var', i), ('add', a, b), ('sub', a, b), ('mul', a, b),
('smul', Fraction, a), ('max', a, b), ('min', a, b), and for integers ('mod', a, n), ('div', a, n).
"""
import ast, sys
from fractions import Fraction as Fr


class Unsupported(Exception): pass


class Split(Exception):
    def __init__(self, atom): self.atom = atom


class Ret(Exception):
    def __init__(self, v): self.v = v


class Brk(Exception): pass


class Cnt(Exception): pass


class Atom:
    """a condition on the inputs: ('le', a, b) or ('eq', a, b)"""
    __slots__ = ('k',)

    def __init__(self, k): self.k = k


class BoolEx:
    """and/or/not over atoms, decided lazily"""
    __slots__ = ('op', 'args')

    def __init__(self, op, args): self.op, self.args = op, args


def is_sym(v): return isinstance(v, tuple) and len(v) > 0 and isinstance(v[0], str) and v[0] in ('var', 'add', 'sub', 'mul', 'smul', 'max', 'min', 'mod', 'div')


def num(v): return isinstance(v, (int, Fr)) and not isinstance(v, bool)


MAXPATH = 4000


class Exec:
    def __init__(self, tree, src, nx, integer):
        self.f = next(s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == 'program'); self.glob = [s for s in tree.body if not (isinstance(s, ast.FunctionDef))]; self.funs = {s.name: s for s in tree.body if isinstance(s, ast.FunctionDef)}
        self.src, self.nx, self.int = src, nx, integer; self.paths = 0

    # ---- truth values under the assumptions of this path
    def truth(self, v):
        if isinstance(v, Atom):
            if v.k in self.asm: return self.asm[v.k]
            if v.k[0] == 'eq':   # x = c excludes x = c'
                for (o, a, b), t in self.asm.items():
                    if o == 'eq' and t and a == v.k[1] and num(b) and num(v.k[2]) and b != v.k[2]: return False
            raise Split(v.k)
        if isinstance(v, BoolEx):
            if v.op == 'not': return not self.truth(v.args[0])
            if v.op == 'and': return all(self.truth(a) for a in v.args)
            return any(self.truth(a) for a in v.args)
        if is_sym(v): return not self.truth(self.cmp('Eq', v, 0))
        return bool(v)

    def conc(self, v):
        """symbolic truth values used as numbers"""
        return int(self.truth(v)) if isinstance(v, (Atom, BoolEx, bool)) else v

    # ---- arithmetic
    def bin(self, op, a, b):
        a, b = self.conc(a), self.conc(b)
        if not is_sym(a) and not is_sym(b):
            if isinstance(a, (list, str)) or isinstance(b, (list, str)) or (isinstance(a, tuple) and op in ('Add', 'Mult')) or isinstance(b, tuple): return {'Add': lambda: a + b, 'Mult': lambda: a * b}[op]()
            if op == 'Div': return Fr(a) / Fr(b)
            if op == 'Pow':
                if not isinstance(b, int) and Fr(b).denominator != 1: raise Unsupported('power with a fractional exponent')
                return Fr(a) ** int(b) if int(b) < 0 else a ** int(b)
            r = {'Add': lambda: a + b, 'Sub': lambda: a - b, 'Mult': lambda: a * b, 'Mod': lambda: a % b, 'FloorDiv': lambda: a // b, 'BitAnd': lambda: a & b, 'BitOr': lambda: a | b, 'BitXor': lambda: a ^ b, 'LShift': lambda: a << b, 'RShift': lambda: a >> b}
            if op not in r: raise Unsupported(op)
            return r[op]()
        if op == 'Add': return a if (num(b) and b == 0) else b if (num(a) and a == 0) else ('add', a, b)
        if op == 'Sub': return a if (num(b) and b == 0) else ('sub', a, b)
        if op == 'Mult':
            if num(a) or num(b):
                c, e = (a, b) if num(a) else (b, a)
                return 0 if c == 0 else e if c == 1 else ('smul', Fr(c), e[2]) if False else ('smul', Fr(c), e)
            return ('mul', a, b)
        if op == 'Div' and num(b): return ('smul', 1 / Fr(b), a)
        if op == 'Pow' and num(b) and Fr(b).denominator == 1 and 0 <= b <= 6:
            r = 1
            for _ in range(int(b)): r = self.bin('Mult', r, a)
            return r
        if self.int and op == 'Mod' and num(b) and b > 0 and Fr(b).denominator == 1: return ('mod', a, int(b))
        if self.int and op == 'FloorDiv' and num(b) and b > 0 and Fr(b).denominator == 1: return ('div', a, int(b))
        if self.int and op in ('BitXor', 'BitAnd', 'BitOr'): # inputs are small: decide every value
            return self.bin(op, self.value(a), self.value(b))
        if self.int and op == 'LShift' and num(b): return self.bin('Mult', a, 2 ** int(b))
        if self.int and op == 'RShift' and num(b): return self.bin('FloorDiv', a, 2 ** int(b))
        raise Unsupported(f'{op} with these arguments')

    def value(self, v):
        """force a small integer expression to a number by deciding its value"""
        if not is_sym(v): return v
        for c in range(self.nx_max + 1):
            if self.truth(Atom(('eq', v, c))): return c
        raise Unsupported('value out of range')

    def cmp(self, op, a, b):
        a, b = self.conc(a), self.conc(b)
        if not is_sym(a) and not is_sym(b):
            if isinstance(a, tuple) and isinstance(b, tuple) and any(is_sym(u) for u in a + b): r = BoolEx('and', [self.cmp('Eq', u, w) for u, w in zip(a, b)]) if len(a) == len(b) else False; return r if op == 'Eq' else BoolEx('not', [r])
            return {'Eq': lambda: a == b, 'NotEq': lambda: a != b, 'Lt': lambda: a < b, 'LtE': lambda: a <= b, 'Gt': lambda: a > b, 'GtE': lambda: a >= b, 'Is': lambda: a == b, 'IsNot': lambda: a != b}[op]()
        if op == 'LtE': return Atom(('le', a, b))
        if op == 'GtE': return Atom(('le', b, a))
        if op == 'Lt': return BoolEx('not', [Atom(('le', b, a))])
        if op == 'Gt': return BoolEx('not', [Atom(('le', a, b))])
        if op in ('Eq', 'NotEq', 'Is', 'IsNot'):
            if not self.int: raise Unsupported('== on real inputs')
            k = Atom(('eq', a, b) if is_sym(a) else ('eq', b, a)); return k if op in ('Eq', 'Is') else BoolEx('not', [k])
        raise Unsupported(op)

    def isin(self, a, c):
        c = list(c) if not isinstance(c, dict) else list(c.keys())
        return BoolEx('or', [self.cmp('Eq', a, k) for k in c])

    def mm(self, op, xs):
        xs = [self.conc(v) for v in xs]; r = xs[0]
        for v in xs[1:]:
            if not is_sym(r) and not is_sym(v): r = (max if op == 'max' else min)(r, v)
            else: r = (op, r, v)
        return r

    # ---- expressions
    def ev(self, e, env):
        t = type(e)
        if t is ast.Constant:
            if isinstance(e.value, float): return Fr(repr(e.value)) if not repr(e.value).endswith('inf') else self.bad('infinite constant')
            return e.value
        if t is ast.Name:
            if e.id in env: return env[e.id]
            raise Unsupported(f'name {e.id}')
        if t is ast.BinOp: return self.bin(type(e.op).__name__, self.ev(e.left, env), self.ev(e.right, env))
        if t is ast.UnaryOp:
            v = self.ev(e.operand, env); o = type(e.op).__name__
            if o == 'Not': return BoolEx('not', [v]) if isinstance(v, (Atom, BoolEx)) else not self.truth(v)
            v = self.conc(v)
            if o == 'USub': return -v if not is_sym(v) else ('smul', Fr(-1), v)
            if o == 'UAdd': return v
            raise Unsupported(o)
        if t is ast.BoolOp:
            vs = []
            for x in e.values:
                v = self.ev(x, env)
                if not isinstance(v, (Atom, BoolEx)):
                    b = self.truth(v)
                    if isinstance(e.op, ast.And) and not b: return False if isinstance(v, bool) else v
                    if isinstance(e.op, ast.Or) and b: return True if isinstance(v, bool) else v
                    continue
                vs.append(v)
            if not vs: return isinstance(e.op, ast.And)
            return BoolEx('and' if isinstance(e.op, ast.And) else 'or', vs)
        if t is ast.Compare:
            l = self.ev(e.left, env); r = []
            for o, c in zip(e.ops, e.comparators):
                c = self.ev(c, env); o = type(o).__name__
                r.append(self.isin(l, c) if o == 'In' else BoolEx('not', [self.isin(l, c)]) if o == 'NotIn' else self.cmp(o, l, c)); l = c
            return r[0] if len(r) == 1 else BoolEx('and', r)
        if t is ast.IfExp: return self.ev(e.body if self.truth(self.ev(e.test, env)) else e.orelse, env)
        if t in (ast.List, ast.Set): return [self.ev(x, env) for x in e.elts]
        if t is ast.Tuple: return tuple(self.ev(x, env) for x in e.elts)
        if t is ast.Dict: return {self.ev(k, env): self.ev(v, env) for k, v in zip(e.keys, e.values)}
        if t is ast.Subscript:
            c = self.ev(e.value, env)
            if isinstance(e.slice, ast.Slice): g = lambda s: None if s is None else int(self.ev(s, env)); return c[g(e.slice.lower):g(e.slice.upper):g(e.slice.step)]
            i = self.conc(self.ev(e.slice, env)); return self.look(c, i)
        if t in (ast.ListComp, ast.GeneratorExp):
            out = []

            def go(gs, env):
                if not gs: out.append(self.ev(e.elt, env)); return
                for v in self.ev(gs[0].iter, env):
                    n = dict(env); self.bind(gs[0].target, v, n)
                    if all(self.truth(self.ev(c, n)) for c in gs[0].ifs): go(gs[1:], n)
            go(e.generators, env); return out
        if t is ast.Call: return self.call(e, env)
        raise Unsupported(t.__name__)

    def bad(self, m): raise Unsupported(m)

    def look(self, c, i):
        if isinstance(c, dict):
            for k, v in c.items():
                if self.truth(self.cmp('Eq', i, k)): return v
            raise Unsupported('missing key')
        if is_sym(i):
            for k in range(len(c)):
                if k == len(c) - 1 or self.truth(Atom(('eq', i, k))): return c[k]
        return c[int(i)]

    def call(self, e, env):
        if isinstance(e.func, ast.Attribute):
            o = self.ev(e.func.value, env); a = [self.ev(x, env) for x in e.args]
            if e.func.attr == 'get':
                for k, v in o.items():
                    if self.truth(self.cmp('Eq', a[0], k)): return v
                return a[1] if len(a) > 1 else None
            if e.func.attr == 'append': o.append(a[0]); return None
            if e.func.attr in ('index', 'count') and not any(is_sym(u) for u in o): return getattr(list(o), e.func.attr)(a[0])
            raise Unsupported(e.func.attr)
        f = e.func.id; a = [self.ev(x, env) for x in e.args]
        if f in self.funs and f != 'program':
            fd = self.funs[f]; n = dict(self.genv); [n.__setitem__(p.arg, v) for p, v in zip(fd.args.args, a)]
            try: self.block(fd.body, n)
            except Ret as r: return r.v
            return None
        if f in ('max', 'min'): return self.mm(f, a if len(a) > 1 else list(a[0]))
        if f == 'abs': v = self.conc(a[0]); return abs(v) if not is_sym(v) else ('max', v, ('smul', Fr(-1), v))
        if f == 'sum':
            r = a[1] if len(a) > 1 else 0
            for v in a[0]: r = self.bin('Add', r, v)
            return r
        if f == 'int':
            v = self.conc(a[0])
            if is_sym(v) and not self.int: raise Unsupported('int() of a real expression')
            return v if is_sym(v) else int(v)
        if f == 'float': return self.conc(a[0])
        if f == 'bool': return self.truth(a[0])
        if f == 'len': return len(a[0])
        if f == 'range': return range(*[int(self.conc(v)) for v in a])
        if f == 'enumerate': return list(enumerate(a[0], *[int(v) for v in a[1:]]))
        if f == 'zip': return [tuple(z) for z in zip(*a)]
        if f in ('list', 'set'): return list(a[0]) if a else []
        if f == 'tuple': return tuple(a[0])
        if f in ('any', 'all'): return BoolEx('or' if f == 'any' else 'and', [v if isinstance(v, (Atom, BoolEx)) else self.truth(v) for v in a[0]])
        if f == 'sorted' and not any(is_sym(v) for v in a[0]): return sorted(a[0])
        if f == 'round' and not is_sym(a[0]): return round(a[0], *a[1:])
        if f == 'divmod': return (self.bin('FloorDiv', *a), self.bin('Mod', *a))
        if f == 'pow': return self.bin('Mod', self.bin('Pow', a[0], a[1]), a[2]) if len(a) > 2 else self.bin('Pow', *a)
        raise Unsupported(f'{f}()')

    # ---- statements
    def bind(self, t, v, env):
        if isinstance(t, ast.Name): env[t.id] = v
        elif isinstance(t, (ast.Tuple, ast.List)):
            v = list(v)
            for a, b in zip(t.elts, v): self.bind(a, b, env)
        elif isinstance(t, ast.Subscript): c = self.ev(t.value, env); c[self.ev(t.slice, env)] = v
        else: raise Unsupported(type(t).__name__)

    def flag_only(self, s, env):
        """`if c: v = True/False` on a truth value: keep it as a formula, so that loops with flags do not double the paths"""
        if s.orelse or len(s.body) != 1 or not isinstance(s.body[0], ast.Assign): return None
        a = s.body[0]
        if len(a.targets) == 1 and isinstance(a.targets[0], ast.Name) and isinstance(a.value, ast.Constant) and isinstance(a.value.value, bool) and isinstance(env.get(a.targets[0].id), (bool, Atom, BoolEx)): return a.targets[0].id, a.value.value
        return None

    def block(self, ss, env):
        for s in ss:
            t = type(s)
            if t is ast.Assign:
                v = self.ev(s.value, env); [self.bind(x, v, env) for x in s.targets]
            elif t is ast.AugAssign: self.bind(s.target, self.bin(type(s.op).__name__, self.ev(s.target, env), self.ev(s.value, env)), env)
            elif t is ast.If:
                c = self.ev(s.test, env); fl = self.flag_only(s, env) if isinstance(c, (Atom, BoolEx)) else None
                if fl: old = env[fl[0]]; env[fl[0]] = BoolEx('or', [c, old]) if fl[1] else BoolEx('and', [BoolEx('not', [c]), old])
                else: self.block(s.body if self.truth(c) else s.orelse, env)
            elif t is ast.Return: raise Ret(self.ev(s.value, env))
            elif t is ast.For:
                broke = False
                for v in self.ev(s.iter, env):
                    self.bind(s.target, v, env)
                    try: self.block(s.body, env)
                    except Brk: broke = True; break
                    except Cnt: continue
                if s.orelse and not broke: self.block(s.orelse, env)
            elif t is ast.Break: raise Brk()
            elif t is ast.Continue: raise Cnt()
            elif t is ast.Expr: self.ev(s.value, env) if not isinstance(s.value, ast.Constant) else None
            elif t is ast.Pass: pass
            else: raise Unsupported(t.__name__)

    def leafval(self, v):
        if isinstance(v, (list, tuple)) and not is_sym(v): return [self.conc(u) for u in v]
        return self.conc(v)

    def run(self, asm):
        self.asm = asm; self.paths += 1
        if self.paths > MAXPATH: raise Unsupported('too many paths')
        try:
            self.genv = {}; self.block(self.glob, self.genv); env = dict(self.genv); xs = [('var', i) for i in range(self.nx)]; env[self.f.args.args[0].arg] = xs
            try: self.block(self.f.body, env)
            except Ret as r: return ('ret', self.leafval(r.v))
            raise Unsupported('no return value')
        except Split as s: k = s.atom
        t = self.run({**asm, k: True}); f = self.run({**asm, k: False})
        return t if t == f else ('ite' if k[0] == 'le' else 'eq', k[1], k[2], t, f)


def translate(src, nx, integer=False, vmax=1):
    sys.setrecursionlimit(20000); x = Exec(ast.parse(src), src, nx, integer); x.nx_max = vmax; return x.run({})


# ---- evaluation of trees (for the comparison with Python), exact on integers, floating point on arrays
def evx(e, X):
    import numpy as np
    if num(e): return float(e) if not isinstance(e, int) else e
    o = e[0]
    if o == 'var': return X[e[1]]
    if o == 'smul':
        v = evx(e[2], X); return v * int(e[1]) if e[1].denominator == 1 else v * float(e[1])
    if o == 'mod': return evx(e[1], X) % e[2]
    if o == 'div': return evx(e[1], X) // e[2]
    a, b = evx(e[1], X), evx(e[2], X)
    return a + b if o == 'add' else a - b if o == 'sub' else a * b if o == 'mul' else np.maximum(a, b) if o == 'max' else np.minimum(a, b)


def evtree(t, X, n):
    """X: list of columns, n rows"""
    import numpy as np
    if t[0] == 'ret':
        v = t[1]; return np.stack([np.broadcast_to(evx(u, X), n) for u in v], 1) if isinstance(v, list) else np.broadcast_to(np.asarray(evx(v, X)), n)
    a, b = evx(t[1], X), evx(t[2], X); c = np.broadcast_to((a <= b) if t[0] == 'ite' else (a == b), n); p, q = evtree(t[3], X, n), evtree(t[4], X, n)
    return np.where(c if p.ndim == 1 else c[:, None], p, q)


def size(t): return 1 if t[0] == 'ret' else 1 + size(t[3]) + size(t[4])
