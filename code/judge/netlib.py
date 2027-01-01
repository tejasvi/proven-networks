"""Reference evaluation of the pilot networks. Float32 evaluation is the plain loop: products, then left-to-right sums."""
import json, numpy as np


def load(path):
    n = json.load(open(path)); n['W'] = [np.array(l['W'], np.float32) for l in n['layers']]; n['b'] = [np.array(l['b'], np.float32) for l in n['layers']]; return n


def raw(n, X, dtype=np.float64):
    x = np.asarray(X, dtype)
    for i, (W, b) in enumerate(zip(n['W'], n['b'])):
        x = x @ W.astype(dtype).T + b.astype(dtype)
        if i < len(n['W']) - 1: x = np.maximum(x, 0)
    return x


def inputs(n):
    """all inputs of a finite network: (table of integers, network input matrix)"""
    g = n['groups']; T = np.stack(np.meshgrid(*[np.arange(k) for k in g], indexing='ij'), -1).reshape(-1, len(g))
    if n['finite'] == 'bits': return T, T.astype(np.float64)
    X = np.zeros((len(T), sum(g))); off = 0
    for j, k in enumerate(g): X[np.arange(len(T)), off + T[:, j]] = 1; off += k
    return T, X


def out(n, X, dtype=np.float64):
    y = raw(n, X, dtype)
    if n['kind'] == 'value': return np.clip(y[:, 0], *n['clamp']) if 'clamp' in n else y[:, 0]
    if n['kind'] == 'argmax': return y.argmax(1)
    return (y > 0).astype(int)
