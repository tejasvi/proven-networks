"""An equivalent form of the generator's argmax and nearest-row programs that the published prover's translator accepts.

The translator cannot take list.index of symbolic values. Two closing lines of the generator's programs use it:
    return s.index(max(s))                       (position of the largest form, the first one on ties)
    return rows[dist.index(min(dist))][N]        (label of the nearest row, the first one on ties)
Each is replaced by a loop over the positions with a strict comparison, which keeps the first position on ties:
    best = 0
    for j in range(1, len(s)):
        if s[j] > s[best]:
            best = j
    return best                                  (or: if dist[j] < dist[best] ... return rows[best][N])
equivalent(...) checks the two programs on uniform points and the grid {-1, 0, 1}^d: the answers must be equal everywhere.
"""
import re

import numpy as np

LINMAX = re.compile(r'^(\s*)return s\.index\(max\(s\)\)\s*$', re.M)
TABLE = re.compile(r'^(\s*)return rows\[dist\.index\(min\(dist\)\)\]\[(\d+)\]\s*$', re.M)


def rewrite(src):
    """the equivalent program, or None if neither closing line occurs"""
    def lm(m):
        i = m.group(1); return f'{i}best = 0\n{i}for j in range(1, len(s)):\n{i}    if s[j] > s[best]:\n{i}        best = j\n{i}return best'
    def tb(m):
        i = m.group(1); return f'{i}best = 0\n{i}for j in range(1, len(dist)):\n{i}    if dist[j] < dist[best]:\n{i}        best = j\n{i}return rows[best][{m.group(2)}]'
    out = LINMAX.sub(lm, src); out = TABLE.sub(tb, out)
    return out if out != src else None


def run(src, X):
    ns = {}; exec(compile(src, 'program', 'exec'), ns); f = ns['program']
    return np.array([f(list(map(float, x))) for x in X], dtype=float)


def equivalent(a, b, d, n=100000, seed=12345):
    X = np.random.default_rng(seed).uniform(-1, 1, (n, d)); g = np.array(np.meshgrid(*[[-1, 0, 1]] * d)).reshape(d, -1).T.astype(float)
    X = np.r_[g, X]; ya, yb = run(a, X), run(b, X)
    return bool(np.array_equal(ya, yb)), int(len(X))
