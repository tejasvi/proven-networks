"""Training of one ReLU network on uniform samples of the box (CPU), and function-preserving changes of its hidden units."""
import numpy as np

SHAPES = {'16': (16,), '32x32': (32, 32), '24x24x24': (24, 24, 24), '100x100': (100, 100)}


def build(torch, d, hidden, k):
    L, prev = [], d
    for h in hidden: L += [torch.nn.Linear(prev, h), torch.nn.ReLU()]; prev = h
    L.append(torch.nn.Linear(prev, k)); return torch.nn.Sequential(*L)


def export(model, name, d, hidden, k, kind):
    import torch
    lin = [m for m in model if isinstance(m, torch.nn.Linear)]
    layers = [{'W': m.weight.detach().numpy().astype(np.float32).tolist(), 'b': m.bias.detach().numpy().astype(np.float32).tolist()} for m in lin]
    n = {'name': name, 'sizes': [d, *hidden, k], 'kind': kind, 'layers': layers, 'domain': [[-1, 1]] * d}
    if kind == 'value': n['clamp'] = [-1.0, 1.0]
    return n


def train(seed, d, hidden, k, kind, X, y, Xv=None, yv=None, max_epochs=400, batch=256, lr=3e-3, acc_goal=0.995, err_goal=0.04):
    """Adam with cosine decay; stops at the goal (argmax: training accuracy; value: maximum error on the held-out sample).
    Returns (model, dict of training facts)."""
    import torch
    torch.manual_seed(seed % (2 ** 63)); torch.set_num_threads(1)
    model = build(torch, d, hidden, k if kind == 'argmax' else 1)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long if kind == 'argmax' else torch.float32)
    Xvt = torch.tensor(Xv, dtype=torch.float32) if Xv is not None else None
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max_epochs)
    g = torch.Generator().manual_seed(seed % (2 ** 63)); N = len(X); best = None; ep = 0
    for ep in range(1, max_epochs + 1):
        perm = torch.randperm(N, generator=g)
        for i in range(0, N, batch):
            idx = perm[i:i + batch]; out = model(Xt[idx])
            if kind == 'argmax': loss = torch.nn.functional.cross_entropy(out, yt[idx])
            else: e = out[:, 0] - yt[idx]; loss = (e ** 2).mean() + 3 * (e ** 4).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if ep % 5 == 0 or ep == max_epochs:
            with torch.no_grad():
                if kind == 'argmax':
                    acc = (model(Xt).argmax(1) == yt).double().mean().item(); best = acc
                    if acc >= acc_goal + 0.001: break
                else:
                    err = (model(Xvt)[:, 0].clamp(-1, 1) - torch.tensor(yv, dtype=torch.float32)).abs().max().item(); best = err
                    if err < err_goal * 0.8: break
    return model, dict(epochs=ep, final=best)


def permute_rescale(n, rng, lo=0.5, hi=2.0):
    """the same function: hidden units of every hidden layer permuted at random and rescaled by positive factors from [lo, hi]"""
    L = [(np.array(l['W'], np.float64), np.array(l['b'], np.float64)) for l in n['layers']]
    for j in range(len(L) - 1):
        W, b = L[j]; W2, b2 = L[j + 1]; h = len(b)
        p = rng.permutation(h); s = rng.uniform(lo, hi, h)
        W, b = W[p] * s[:, None], b[p] * s
        W2 = W2[:, p] / s[None, :]
        L[j], L[j + 1] = (W, b), (W2, b2)
    m = dict(n); m['layers'] = [{'W': W.astype(np.float32).tolist(), 'b': b.astype(np.float32).tolist()} for W, b in L]
    return m
