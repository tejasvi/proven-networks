"""Exact integer form of a network and its packed layers (the untrusted side; Lean re-checks every number)."""
import json, sys, os
from fractions import Fraction as Fr
import numpy as np


def exact_int(vals):
    """smallest s with all vals * 2^s integers"""
    s = 0
    for v in vals:
        f = Fr(float(v)); d = f.denominator.bit_length() - 1; s = max(s, d)
    return s


def layers_int(n):
    out = []
    for l in n['layers']:
        W = [[Fr(float(np.float32(w))) for w in r] for r in l['W']]; b = [Fr(float(np.float32(v))) for v in l['b']]
        s = exact_int([x for r in W for x in r] + b); q = 1 << s
        out.append((s, [[int(x * q) for x in r] for r in W], [int(x * q) for x in b]))
    return out


def prep(LI, d, S0, w, Min, r0=0):
    """LI = list of (s, W, b). d = digits - 1. Input enclosures have |centre| + radius <= Min at scale S0. Returns dict."""
    X = 1 << w; H = X // 2; n = d + 1; Off = sum(H * X ** k for k in range(n)); S = S0; M = Min + r0; res = []; zbits = 0
    for (s, W, b) in LI:
        zbits = max(zbits, w * n + max(max(abs(x) for x in r) for r in W).bit_length() + 2 + len(W[0]).bit_length())
    Z = 1 << zbits
    for li, (s, W, b) in enumerate(LI):
        nin = len(W[0]); Wa = max(max(abs(x) for x in r) for r in W); Hw = 1 << Wa.bit_length(); S1 = S << s; B = [x * S for x in b]
        need = [-(Off * (1 - sum(r)) + bb) for r, bb in zip(W, B)]; K = max(0, max(need)); C = [K - v for v in need]
        rho = max(((2 * nin + 2) * (1 << 77) * abs(bb) + 4 * nin * S1) // (1 << 100) + 1 for bb in B)
        cols = [sum((W[i][j] + Hw) * Z ** i for i in range(len(W))) for j in range(nin)]; ac = [sum(abs(W[i][j]) * Z ** i for i in range(len(W))) for j in range(nin)]
        A = max(sum(map(abs, r)) * M + abs(bb) + rho for r, bb in zip(W, B))   # bound for |unit| over the whole domain (crude)
        res.append(dict(cols=cols, acols=ac, C=C, Hw=Hw, K=K, Wm=Hw + Wa, rho=rho, M=A, S=S1, kn=2 * len(W) + 2)); S = S1; M = 2 * A + n + 2
    return dict(X=X, H=H, n=n, Off=Off, Z=Z, layers=res, S0=S0, Min=Min)


def relu(P, M, a, r):
    X, H, n = P['X'], P['H'], P['n']; c = a % X; R = r; t = a // X
    for _ in range(n - 1): R += abs(t % X - H); t //= X
    if H + R <= c: return (a, r) if c + R <= H + M else None
    if c + R <= H: return (P['Off'], 0)
    if not (c + R <= H + M and H + R <= c + M): return None
    U, V = c + R - H, H + R - c; l = 256 * U // (U + V); m = ((256 - l) * U) // 512 + 1; o = 0; t = a
    for k in range(n): o += ((l * (t % X) + (256 - l) * H) // 256) * X ** k; t //= X
    return (o + m, l * r // 256 + 1 + m + n)


def run(P, l):
    for i, L in enumerate(P['layers']):
        S2 = sum(a for a, _ in l); s = sum(a * c for (a, _), c in zip(l, L['cols'])); r = sum(q * c for (_, q), c in zip(l, L['acols'])); Z = P['Z']; K2 = L['Hw'] * S2 + L['K']; o = []
        if S2 * L['Wm'] >= Z or sum(q for _, q in l) * L['Wm'] >= Z: return None
        for c in L['C']: o.append((s % Z + c - K2, r % Z + L['rho'])); s //= Z; r //= Z
        if i < len(P['layers']) - 1:
            o = [relu(P, L['M'], a, q) for a, q in o]
            if None in o: return None
        l = o
    return l


def digits(P, a): return [(a // P['X'] ** k) % P['X'] - P['H'] for k in range(P['n'])]


def boxin(P, c, h):
    """c, h integers at scale S0"""
    return [(P['Off'] + ck + hk * P['X'] ** (k + 1), 0) for k, (ck, hk) in enumerate(zip(c, h))]


def r0box(S0, d, Min): return (S0 * 2 ** 23 + (2 * d + 2) * (Min * 2 ** 23 + S0)) // 2 ** 46 + 1


def lit(v): return 'n![' + ', '.join(map(str, v)) + ']'


def lean_layer(L): return f"{{ cols := {lit(L['cols'])}, acols := {lit(L['acols'])}, C := {lit(L['C'])}, Hw := nat% {L['Hw']}, K := nat% {L['K']}, Wm := nat% {L['Wm']}, rho := nat% {L['rho']}, M := nat% {L['M']}, kn := nat% {L['kn']} }}"


if __name__ == '__main__':
    sys.set_int_max_str_digits(0); n = json.load(open(sys.argv[1])); d = len(n['domain']); F = 40; LI = layers_int(n); P = prep(LI, d, 1 << F, int(sys.argv[2]), 1 << F)
    print('shifts', [l[0] for l in LI], 'Z bits', P['Z'].bit_length(), 'M bits', [L['M'].bit_length() for L in P['layers']], 'scale bits', [L['S'].bit_length() for L in P['layers']], file=sys.stderr)
    rng = np.random.default_rng(0); boxes = [([int(v) for v in rng.integers(-(1 << F) + (1 << 34), (1 << F) - (1 << 34), d)], [1 << 34] * d) for _ in range(20)]
    from netlib import load, raw
    N = load(sys.argv[1])
    for c, h in boxes[:4]:
        o = run(P, boxin(P, c, h)); y = raw(N, np.array(c) / 2.0 ** F)[None]; S = P['layers'][-1]['S']; print([(digits(P, a)[0] / S, [round(g / S, 6) for g in digits(P, a)[1:]], q / S) for a, q in o], y, file=sys.stderr)
    print("import PR.Engine\nopen PR\nset_option maxRecDepth 1000000\nset_option profiler true\nset_option profiler.threshold 20")
    print(f"noncomputable def N : List PLayer := [{', '.join(lean_layer(L) for L in P['layers'])}]")
    print(f"noncomputable def go (l : List (ℕ × ℕ)) : Bool := netK {P['X']} {P['H']} {P['n']} {P['Off']} {P['Z']} N l fun o => @List.rec (ℕ × ℕ) (fun _ => Bool) true (fun p _ _ => Nat.ble p.2 {1 << 400} && Nat.ble p.1 {1 << 3000}) o")
    for i, (c, h) in enumerate(boxes[:3]): print(f"theorem t{i} : go {'[' + ', '.join(f'({a}, {q})' for a, q in boxin(P, c, h)) + ']'} = true := by decide +kernel")
    print("theorem t9 : (" + ' && '.join(f"go {'[' + ', '.join(f'({a}, {q})' for a, q in boxin(P, c, h)) + ']'}" for c, h in boxes) + ") = true := by decide +kernel")
