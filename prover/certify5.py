"""Search for a tree of boxes that proves the target (untrusted; floating point twin of the Lean engine).

certify(net, tree of the program) returns dict(ok, tree, leaves, bad share or worst bound). Nothing here is believed:
Changes since certify4: network and program read the same rounded input; long sides are preferred when a box is split (without this, boxes become endlessly
thin); boxes are ranked by the claimed share or by what a split can still gain (claimed share minus the disagreement sampled inside), whichever needs fewer boxes.
Lean evaluates the same tree in exact integers.
"""
import numpy as np, torch, time
from translate import evtree
from fractions import Fraction as Fr
torch.set_num_threads(12); D64 = torch.float64
EPS = 1e-9
import os
LONG = float(os.environ.get('PR_LONG', '0.7'))   # weight of the preference for the longest side


class Enc:
    """enclosures of a batch: A[..., 0] centre, A[..., 1:] slopes, R radius"""
    __slots__ = ('A', 'R')

    def __init__(s, A, R): s.A, s.R = A, R

    def rad(s): return s.A[..., 1:].abs().sum(-1) + s.R


def relu(e):
    c = e.A[..., 0]; r = e.rad(); U = c + r; V = r - c; on = V <= 0; off = U <= 0
    l = torch.floor(256 * U / (U + V).clamp(min=1e-300)) / 256; l = torch.where(on, torch.ones_like(l), torch.where(off, torch.zeros_like(l), l)); m = torch.where(on | off, torch.zeros_like(l), (1 - l) * U / 2)
    A = e.A * l[..., None]; A[..., 0] += m; return Enc(A, e.R * l + m)


class Net:
    def __init__(s, n):
        from leanprep4 import layers_int, prep, r0box
        d = len(n['domain']); s.r0 = r0box(1 << 40, d, 1 << 40); P = prep(layers_int(n), d, 1 << 40, 256, 1 << 40, s.r0); s.r0 /= 2 ** 40; s.kn = [L['kn'] for L in P['layers']]; s.rho = [L['rho'] / L['S'] for L in P['layers']]   # the same rounding allowance as in Lean
        s.W = [torch.tensor(w.astype(np.float64)) for w in n['W']]; s.b = [torch.tensor(b.astype(np.float64)) for b in n['b']]; s.n = n

    def forward(s, C, H):
        B, d = C.shape; A = torch.zeros(B, d, d + 1, dtype=D64); A[:, :, 0] = C; i = torch.arange(d); A[:, i, i + 1] = H; e = Enc(A, torch.full((B, d), s.r0, dtype=D64)); x = e
        for k, (W, b) in enumerate(zip(s.W, s.b)):
            A = torch.matmul(W, e.A); A[:, :, 0] += b; e = Enc(A, e.R @ W.abs().T + s.rho[k])
            if k < len(s.W) - 1:
                U = (e.A[..., 0] + e.rad()).clamp(min=0); e = relu(e); e = Enc(e.A, e.R + U * s.kn[k] / 2 ** 23)
        return x, e


def ex(e, env, B, d):
    if isinstance(e, (int, Fr)): A = torch.zeros(B, d + 1, dtype=D64); A[:, 0] = float(e); return Enc(A, torch.zeros(B, dtype=D64))
    o = e[0]
    if o == 'var': return env[e[1]]
    if o == 'smul': a = ex(e[2], env, B, d); return Enc(a.A * float(e[1]), a.R * abs(float(e[1])))
    a, b = ex(e[1], env, B, d), ex(e[2], env, B, d)
    if o == 'add': return Enc(a.A + b.A, a.R + b.R)
    if o == 'sub': return Enc(a.A - b.A, a.R + b.R)
    if o in ('max', 'min'):
        p = relu(Enc(a.A - b.A, a.R + b.R)); return Enc(b.A + p.A, b.R + p.R) if o == 'max' else Enc(a.A - p.A, a.R + p.R)
    if o == 'mul':
        ca, cb = a.A[:, :1], b.A[:, :1]; ra, rb = a.A[:, 1:].abs().sum(1), b.A[:, 1:].abs().sum(1); A = cb * a.A + ca * b.A; A[:, 0] -= (ca * cb)[:, 0]
        return Enc(A, ra * rb + (ca[:, 0].abs() + ra) * b.R + (cb[:, 0].abs() + rb) * a.R + a.R * b.R)
    raise ValueError(o)


BIG = 1e300


def sides(q, tie=0):
    """(certainly >= 0, certainly < 0), pessimistic at ties: exact arithmetic may see a tie where rounding does not.
    With tie = 1: the boxes where exact arithmetic might say so."""
    c, r = q.A[:, 0], q.rad(); e = 1e-9 * (c.abs() + r) + 1e-300; e = -e if tie else e; return c - r > e, c + r < -e


def sub(e, m): return Enc(e.A[m], e.R[m])


def strips(t, D, ax, y, env, B, d):
    """share of the box taken by the strips where the claim of subtree `t` may fail although the condition D >= -r holds"""
    if B == 0: return torch.zeros(0, dtype=D64)
    if t[0] == 'ret':
        k = t[1]; S = torch.zeros(B, dtype=D64); I = torch.arange(B); gd = D.A[I, ax + 1]
        for j in range(y.A.shape[1]):
            if j == k: continue
            a = Enc(y.A[:, k] - y.A[:, j], y.R[:, k] + y.R[:, j]); sure = sides(a)[0]; ga = a.A[I, ax + 1]
            kap = torch.where(ga * gd > 0, ga / gd, torch.zeros_like(ga)); L = a.A - kap[:, None] * D.A
            num = 4 * (a.R - L[:, 0]).clamp(min=0) + 4 * kap * D.R + 3 * L[I, ax + 1].abs() + L[:, 1:].abs().sum(1)
            S = S + torch.where(sure, torch.zeros_like(S), torch.where(kap > 0, num / (8 * kap * gd.abs()).clamp(min=1e-300), torch.full_like(S, BIG)))
        return S
    q = ex(('sub', t[2], t[1]), env, B, d); yes, no = sides(q); S = torch.full((B,), BIG, dtype=D64)
    for m, u in ((yes, t[3]), (no, t[4])):
        if m.any(): S[m] = strips(u, sub(D, m), ax[m], sub(y, m), [sub(e, m) for e in env], int(m.sum()), d)
    return S


def share(t, y, env, B, d):
    """(share of each box given up, axis); every box follows only the branches it needs"""
    if B == 0: return torch.zeros(0, dtype=D64), torch.zeros(0, dtype=torch.long)
    if t[0] == 'ret':
        k = t[1]; ok = torch.ones(B, dtype=torch.bool)
        for j in range(y.A.shape[1]):
            if j != k: ok &= sides(Enc(y.A[:, k] - y.A[:, j], y.R[:, k] + y.R[:, j]))[0]
        return (~ok).to(D64), torch.zeros(B, dtype=torch.long)
    q = ex(('sub', t[2], t[1]), env, B, d); yes, no = sides(q); y1, n1 = sides(q, 1); f = torch.zeros(B, dtype=D64); ax = torch.zeros(B, dtype=torch.long); mid = ~(yes | no)
    for m, u in ((yes, t[3]), (no, t[4])):
        if m.any(): f[m], ax[m] = share(u, sub(y, m), [sub(e, m) for e in env], int(m.sum()), d)
    if mid.any():
        Q = sub(q, mid); Y = sub(y, mid); E = [sub(e, mid) for e in env]; b = int(mid.sum()); g, x = Q.A[:, 1:].abs().max(1)
        v = (strips(t[3], Q, x, Y, E, b, d) + strips(t[4], Enc(-Q.A, Q.R), x, Y, E, b, d)).clamp(max=1); v = torch.where(g > 0, v, torch.ones_like(v))
        for m, u in ((y1[mid], t[3]), (n1[mid], t[4])):   # at a tie the kernel may decide either way: take the worse
            if m.any(): v[m] = torch.maximum(v[m], share(u, sub(Y, m), [sub(e, m) for e in E], int(m.sum()), d)[0])
        f[mid] = v; ax[mid] = x
    return f, ax


def excess(t, y, env, B, d, lo, hi, eps):
    """upper bound of |program - clipped output| - eps over the box (<= 0 means proved)"""
    if B == 0: return torch.zeros(0, dtype=D64)
    if t[0] == 'ret':
        p = ex(t[1], env, B, d); z = ex(('max', Fr(lo), ('min', Fr(hi), ('var', d))), env + [Enc(y.A[:, 0], y.R[:, 0])], B, d); q = Enc(p.A - z.A, p.R + z.R); return q.A[:, 0].abs() + q.rad() - eps
    q = ex(('sub', t[2], t[1]), env, B, d); yes, no = sides(q); f = torch.full((B,), -BIG, dtype=D64)
    for m, u in ((~no, t[3]), (~yes, t[4])):
        if m.any(): f[m] = torch.maximum(f[m], excess(u, sub(y, m), [sub(e, m) for e in env], int(m.sum()), d, lo, hi, eps))
    return f


def evaluate(net, t, C, H):
    n = net.n; B, d = C.shape; out = []
    for s in range(0, B, 20000):
        c, h = C[s:s + 20000], H[s:s + 20000]; x, y = net.forward(c, h); env = [Enc(x.A[:, i], x.R[:, i]) for i in range(d)]; b = len(c)
        if n['kind'] == 'value': lo, hi = n['clamp']; out.append((excess(t, y, env, b, d, lo, hi, 0.05 * (hi - lo) * (1 - 1e-6)), torch.zeros(b, dtype=torch.long)))
        else: out.append(share(t, y, env, b, d))
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


def certify(n, t, target=0.01, max_leaves=400000, max_sec=600, log=None):
    if n['kind'] == 'value': return search(n, t, target, max_leaves, max_sec, log)
    q = [search(n, t, target, max_leaves, max_sec, log, r) for r in ('share', 'gain')]
    return min(q, key=lambda r: (not r['ok'], r['leaves'] if r['ok'] else r['share']))


def search(n, t, target, max_leaves, max_sec, log, RANK='share'):
    """n: network, t: translated program. Best-first splitting with the axis chosen by trying all of them."""
    net = Net(n); d = len(n['domain']); t0 = time.time(); val = n['kind'] == 'value'
    C = torch.zeros(1, d, dtype=D64); H = torch.ones(1, d, dtype=D64); f, ax = evaluate(net, t, C, H); dep = torch.zeros(1, dtype=torch.long)
    W = [torch.tensor(w.astype(np.float64)) for w in n['W']]; bb = [torch.tensor(v.astype(np.float64)) for v in n['b']]; K = 16 * d; U = torch.quasirandom.SobolEngine(d, scramble=True, seed=7).draw(K).to(D64) * 2 - 1

    def wrong(C, H, f):
        """sampled share of real disagreement in each box; only a guide for the search"""
        e = torch.zeros(len(f), dtype=D64); q = torch.nonzero(f > 0)[:, 0]
        for s in range(0, len(q), 20000):
            i = q[s:s + 20000]; X = (C[i][:, None] + U * H[i][:, None]).reshape(-1, d); Y = X
            for k, (w, v) in enumerate(zip(W, bb)):
                Y = Y @ w.T + v
                if k < len(W) - 1: Y = Y.clamp(min=0)
            P = torch.tensor(np.asarray(evtree(t, [X[:, j].numpy() for j in range(d)], len(X)), float)).round().long(); e[i] = (Y.argmax(1) != P).double().reshape(len(i), K).mean(1)
        return e
    if RANK == 'share': wrong = lambda C, H, f: torch.zeros(len(f), dtype=D64)
    est = None if val else wrong(C, H, f)
    nodes = [None]; ref = torch.zeros(1, dtype=torch.long)   # nodes[i] = ('leaf', axis) or (axis, left, right); ref: node index of each open leaf
    closed_w = 0.0; closed = 0; goal = target * 0.985
    while True:
        if val: todo = f > 0; tot = float(todo.sum())
        else: w = f * 2.0 ** (-dep.to(D64)); tot = float(w.sum())
        if (val and tot == 0) or (not val and tot <= goal): break
        if len(f) + closed > max_leaves or time.time() - t0 > max_sec or int(dep.max()) > 60: return dict(ok=False, why='too many boxes' if len(f) + closed > max_leaves else 'time' if time.time() - t0 > max_sec else 'depth', leaves=len(f) + closed, share=tot, centre=C, half=H, f=f)
        if val: idx = torch.nonzero(todo)[:, 0]; worst = torch.argsort(-f[idx]); idx = idx[worst[:20000]]
        else:
            real = float((est * 2.0 ** (-dep.to(D64))).sum())
            gain = (f - est).clamp(min=0) * 2.0 ** (-dep.to(D64)) + 1e-6 * w if RANK == 'gain' else w; o = torch.argsort(-gain); cs = torch.cumsum(gain[o], 0); k = int((cs < 0.5 * float(cs[-1])).sum()) + 1; idx = o[:max(1, min(k, 20000))]; idx = idx[w[idx] > 0]
        c, h = C[idx], H[idx]; m = len(idx); best = None
        for a in range(d):
            h2 = h.clone(); h2[:, a] /= 2; cl = c.clone(); cl[:, a] -= h2[:, a]; cr = c.clone(); cr[:, a] += h2[:, a]; fa, xa = evaluate(net, t, torch.cat([cl, cr]), torch.cat([h2, h2])); s = torch.maximum(fa[:m], fa[m:]) + 0.1 * (fa[:m].clamp(min=0) + fa[m:].clamp(min=0)) if val else fa[:m] + fa[m:]
            s = s - 1e-9 * h[:, a] - (0 if val else LONG * 2 * f[idx].clamp(max=1) * h[:, a] / h.max(1)[0])   # prefer long sides, else boxes become endlessly thin
            if best is None: best = [s, torch.full((m,), a), cl, cr, h2, fa[:m], fa[m:], xa[:m], xa[m:]]
            else:
                u = s < best[0]
                for j, v in enumerate([s, torch.full((m,), a), cl, cr, h2, fa[:m], fa[m:], xa[:m], xa[m:]]): best[j][u] = v[u]
        base = len(nodes); r = ref[idx].tolist(); axs = best[1].tolist()
        for q in range(m): nodes[r[q]] = (axs[q], base + 2 * q, base + 2 * q + 1); nodes += [None, None]
        keep = torch.ones(len(f), dtype=torch.bool); keep[idx] = False; nr = torch.arange(m) * 2 + base
        C = torch.cat([C[keep], best[2], best[3]]); H = torch.cat([H[keep], best[4], best[4]]); f = torch.cat([f[keep], best[5], best[6]]); ax = torch.cat([ax[keep], best[7], best[8]]); dep = torch.cat([dep[keep], dep[idx] + 1, dep[idx] + 1]); ref = torch.cat([ref[keep], nr, nr + 1])
        if not val: est = torch.cat([est[keep], wrong(best[2], best[4], best[5]), wrong(best[3], best[4], best[6])])
        done = f <= 0   # finished leaves leave the working set
        for q, a in zip(ref[done].tolist(), ax[done].tolist()): nodes[q] = ('leaf', a, 0.0)
        closed += int(done.sum()); C, H, f, ax, dep, ref = C[~done], H[~done], f[~done], ax[~done], dep[~done], ref[~done]; est = None if val else est[~done]
        if log: log(f'leaves {closed + len(f)} open {len(f)} {"unproved boxes" if val else "share"} {tot:.5g} {time.time() - t0:.0f}s')
        if len(f) == 0: tot = 0.0; break
    for q, a, v in zip(ref.tolist(), ax.tolist(), f.tolist()): nodes[q] = ('leaf', a, max(v, 0.0) if not val else 0.0)
    return dict(ok=True, nodes=nodes, leaves=closed + len(f), share=tot, depth=int(dep.max()) if len(dep) else 0, sec=round(time.time() - t0, 1))
