"""Write the Lean files for one proof. Everything here is untrusted: Lean re-checks all of it."""
import os, sys, json
from fractions import Fraction as Fr
from leanprep4 import layers_int, prep, lit, lean_layer, r0box
sys.setrecursionlimit(100000)


def ilit(v): return 'z![' + ', '.join(map(str, v)) + ']'


def lean_net(LI): return '[' + ',\n  '.join(f"{{ s := {s}, W := [{', '.join(ilit(r) for r in W)}], b := {ilit(b)} }}" for s, W, b in LI) + ']'


def den(t):
    """common denominator of all constants of a tree or expression"""
    from math import lcm
    if isinstance(t, (int, Fr)): return Fr(t).denominator
    r = 1
    for x in t[1:]:
        if isinstance(x, (int, Fr, tuple)): r = lcm(r, den(x))
        elif isinstance(x, list): r = lcm(r, *[den(u) for u in x])
    return r


def lex(e, D):
    """expression as a Lean `Ex`; constants over the common denominator D"""
    if isinstance(e, (int, Fr)): f = Fr(e); return f"(.num {'true' if f < 0 else 'false'} {abs(f.numerator) * (D // f.denominator)} {D})"
    o = e[0]
    if o == 'var': return f'(.var {e[1]})'
    if o == 'smul': f = e[1]; return f"(.smul {'true' if f < 0 else 'false'} {abs(f.numerator) * (D // f.denominator)} {D} {lex(e[2], D)})"
    return f"(.{o} {lex(e[1], D)} {lex(e[2], D)})"


def lpr(t, D, val, ind='  '):
    if t[0] == 'ret': return f"(.ret {lex(t[1], D) if val else int(t[1])})"
    return f"(.ite {lex(t[1], D)} {lex(t[2], D)}\n{ind}{lpr(t[3], D, val, ind + '  ')}\n{ind}{lpr(t[4], D, val, ind + '  ')})"


def pick(d, k, m): return '.tt' if m == 0 else pick(d, k, m - 1) if m - 1 == k else f"(.and (.lt (.var {d + m - 1}) (.var {d + k})) {pick(d, k, m - 1)})"


def lcl(t, D, d, m, val, L):
    if t[0] == 'ret':
        if not val: return pick(d, int(t[1]), m)
        c = f"(.max {L['lo']} (.min {L['hi']} (.var {d})))"; e = lex(t[1], D); return f"(.and (.le (.sub {e} {c}) {L['eps']}) (.le (.sub {c} {e}) {L['eps']}))"
    return f"(.ite {lex(t[1], D)} {lex(t[2], D)}\n  {lcl(t[3], D, d, m, val, L)}\n  {lcl(t[4], D, d, m, val, L)})"


# ---- readable form -------------------------------------------------------------------------------------------------
def rnum(f): f = Fr(f); s = str(abs(f.numerator)) if f.denominator == 1 else f'{abs(f.numerator)}/{f.denominator}'; return f'-({s})' if f < 0 else s


def show(e, p=0):
    if isinstance(e, (int, Fr)): return f'({rnum(e)})' if p > 1 and (Fr(e) < 0 or Fr(e).denominator != 1) else rnum(e)
    o = e[0]
    if o == 'var': return f'x {e[1]}'
    if o == 'smul': s = f"{show(e[1], 2)} * {show(e[2], 2)}"; return f'({s})' if p > 1 else s
    if o in ('add', 'sub'): s = f"{show(e[1], 1)} {'+' if o == 'add' else '-'} {show(e[2], 2 if o == 'sub' else 1)}"; return f'({s})' if p > 1 or (p == 1 and o == 'sub') else s
    if o == 'mul': s = f'{show(e[1], 2)} * {show(e[2], 2)}'; return f'({s})' if p > 1 else s
    return f'{o} ({show(e[1])}) ({show(e[2])})' if p <= 1 else f'({o} ({show(e[1])}) ({show(e[2])}))'


def showtree(t, ind='  '):
    if t[0] == 'ret': return show(t[1]) if not isinstance(t[1], list) else '[' + ', '.join(show(u) for u in t[1]) + ']'
    return f"if {show(t[1])} ≤ {show(t[2])} then\n{ind}  {showtree(t[3], ind + '  ')}\n{ind}else {showtree(t[4], ind)}"


def const_list(t, D):
    """the distinct constants of a tree as (sign, numerator over D, value)"""
    out = {}

    def go(e):
        if isinstance(e, (int, Fr)): f = Fr(e); out[(f < 0, abs(f.numerator) * (D // f.denominator))] = f
        elif isinstance(e, tuple):
            for u in e[1:]: go(u) if e[0] != 'var' else None
    def tr(t):
        if t[0] == 'ret': go(t[1]) if not isinstance(t[1], (int,)) or isinstance(t[1], Fr) else None
        else: go(t[1]); go(t[2]); tr(t[3]); tr(t[4])
    tr(t); return sorted(((s, n, f) for (s, n), f in out.items()), key=lambda q: (q[0], q[1]))


def const_lemmas(t, D):
    r = "theorem sgn_f : sgn false = 1 := rfl\ntheorem sgn_t : sgn true = -1 := rfl\n"
    for j, (neg, k, f) in enumerate(const_list(t, D)): r += f"theorem k{j} : ({'-1' if neg else '1'} : ℝ) * (((({k} : ℕ) : ℝ)) / (({D} : ℕ) : ℝ)) = {rnum(f)} := by norm_num\n"
    return r


# ---- trees of boxes ---------------------------------------------------------------------------------------------------
def count(nodes):
    c = [0] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1): n = nodes[i]; c[i] = 1 if n[0] == 'leaf' else c[n[1]] + c[n[2]]
    return c


def depths(nodes):
    d = [0] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1): n = nodes[i]; d[i] = 0 if n[0] == 'leaf' else 1 + max(d[n[1]], d[n[2]])
    return d


def tterm(nodes, i):
    o = []

    def go(i):
        n = nodes[i]
        if n[0] == 'leaf': o.append(chr(97 + n[1]))
        else: o.append(chr(65 + n[0])); go(n[1]); go(n[2])
    go(i); return 'tree% "' + ''.join(o) + '"'


def bound(nodes, i, T):
    """upper bound for the volume count of a subtree, from the floating point shares with a small reserve"""
    n = nodes[i]
    if n[0] == 'leaf': return min(1048576, int(n[2] * 1048576 * (1 + 1e-6)) + 2) * 2 ** T
    return bound(nodes, n[1], T - 1) + bound(nodes, n[2], T - 1)


HEAD = "import PR.Gen\nopen PR\nset_option maxRecDepth 1000000\nset_option maxHeartbeats 0\nset_option linter.all false\n"


def box_files(out, mod, n, t, cert, w=256, F=40, chunk=250, files=28, K=1, Dn=100):
    """files for a network on a box; returns the list of chunk modules"""
    val = n['kind'] == 'value'; d = len(n['domain']); LI = layers_int(n); S0 = 1 << F; r0 = r0box(S0, d, S0); P = prep(LI, d, S0, w, S0, r0); D = den(t); m = n['sizes'][-1]; Sout = P['layers'][-1]['S']
    if val: lo, hi = (Fr(v).limit_denominator(10 ** 9) for v in n['clamp']); eps = (hi - lo) / 20; D = __import__('math').lcm(D, den(lo), den(hi), den(eps)); L = dict(lo=lex(lo, D), hi=lex(hi, D), eps=lex(eps, D))
    else: L = {}
    os.makedirs(f'{out}/{mod}', exist_ok=True); ns = f'namespace {mod}\n'
    data = HEAD + ns + f"/-- the trained network: exact float32 weights as integers over powers of two -/\ndef net : List Layer := {lean_net(LI)}\n\n/-- the same network, packed for the engine -/\ndef packed : List PLayer := [{', '.join(lean_layer(l) for l in P['layers'])}]\n\n"
    data += f"/-- the program -/\ndef prog : Pr {'Ex' if val else 'ℕ'} :=\n  {lpr(t, D, val)}\n\ndef claim : Cl :=\n  {lcl(t, D, d, m, val, L)}\n\n"
    data += f"def S : Setup := {{ H := nat% {P['H']}, Off := nat% {P['Off']}, Z := nat% {P['Z']}, S0 := nat% {S0}, Min := nat% {S0}, r0 := nat% {r0}, Sout := nat% {Sout}, d := {d}, pows := {lit([P['X'] ** (j + 1) for j in range(d)])}, layers := packed, claim := claim }}\n\n"
    data += "theorem ok : SetupOK S net := setupB_ok (by decide +kernel)\n" + (f"theorem claim_eq : S.claim = prog.within S.d {L['lo']} {L['hi']} {L['eps']} := rfl\n" if val else f"theorem claim_eq : S.claim = prog.labels S.d {m} := by rfl\n") + f"end {mod}\n"
    open(f'{out}/{mod}/Data.lean', 'w').write(data)
    nodes = cert['nodes']; c = count(nodes); dep = depths(nodes); T0 = dep[0]; H = P['H']; chunks = []; top = []

    def go(i, T, b):
        """returns the name of the lemma about node i; big subtrees are split further"""
        nd = nodes[i]
        if nd[0] == 'leaf' or c[i] <= chunk: chunks.append((i, T, b)); return i
        a = nd[0]; q, h = b[a]; assert h % 2 == 0; bl, br = list(b), list(b); bl[a] = (q - h // 2, h // 2); br[a] = (q + h // 2, h // 2); go(nd[1], T - 1, bl); go(nd[2], T - 1, br); top.append((i, T, b, a, nd[1], nd[2], bl, br)); return i
    go(0, T0, [(H, S0)] * d)
    lim = K * 2 ** (20 + T0) // Dn; base = {i: 0 if val else bound(nodes, i, T) for i, T, b in chunks}; extra = 0 if val else max(0, (lim - sum(base.values())) * 19 // 20 // len(chunks)); B = {i: v + extra for i, v in base.items()}
    bx = lambda b: '[' + ', '.join(f'(nat% {q}, nat% {h})' for q, h in b) + ']'
    nf = max(1, min(len(chunks), max(files, c[0] // 8000))); mods = []; order = sorted(range(len(chunks)), key=lambda j: -c[chunks[j][0]])
    for f in range(nf):
        s = HEAD.replace('import PR.Gen', f'import {mod}.Data') + ns
        for j in order[f::nf]:
            i, T, b = chunks[j]; s += f"def t{i} : Tr := {tterm(nodes, i)}\n"
            s += f"theorem c{i} : treeB S t{i} {bx(b)} = true := by decide +kernel\n" if val else f"theorem c{i} : treeN S t{i} {T} {bx(b)} ≤ {B[i]} := le_of_ble (by decide +kernel)\n"
        open(f'{out}/{mod}/C{f}.lean', 'w').write(s + f'end {mod}\n'); mods.append(f'C{f}')
    # the file that puts everything together
    s = HEAD.replace('import PR.Gen', '\n'.join(f'import {mod}.{x}' for x in mods)) + 'open MeasureTheory\n' + ns
    for i, T, b, a, l, r, bl, br in top:
        s += f"def t{i} : Tr := .node {a} t{l} t{r}\n"; h = f"(by decide +kernel : halves {a} {bx(b)} = some ({bx(bl)}, {bx(br)}))"
        if val: s += f"theorem c{i} : treeB S t{i} {bx(b)} = true := treeB_node {h} c{l} c{r}\n"
        else: B[i] = B[l] + B[r]; s += f"theorem c{i} : treeN S t{i} {T} {bx(b)} ≤ {B[i]} := treeN_node {h} c{l} c{r}\n"
    s += f"theorem box_eq : box1 S.H S.S0 S.d = {bx([(H, S0)] * d)} := by decide +kernel\n" + (f"theorem all : treeB S t0 (box1 S.H S.S0 S.d) = true := by rw [box_eq]; exact c0\n" if val else f"theorem all : treeN S t0 {T0} (box1 S.H S.S0 S.d) ≤ {B[0]} := by rw [box_eq]; exact c0\n")
    fx = f'Fin {d} → ℝ'
    s += f"\n/-- the program in readable form -/\nnoncomputable def program (x : {fx}) : {'ℝ' if val else 'ℕ'} :=\n  {showtree(t)}\n\n"
    if val:
        s += const_lemmas(t, D) + f"theorem program_eq (x : {fx}) : {'(prog.run (List.ofFn x)).eval (List.ofFn x)' if val else 'prog.run (List.ofFn x)'} = program x := by\n  have hx : ∀ i : ℕ, ∀ h : i < {d}, (List.ofFn x).getD i 0 = x ⟨i, h⟩ := getD_ofFn x\n"
        s += "  have " + ' '.join(f'h{i} : (List.ofFn x).getD {i} 0 = x {i} := hx {i} (by decide)\n  have' for i in range(d)) + " _ := hx\n"
        s += f"  unfold prog program\n  simp only [Pr.run, {'apply_ite, ' if val else ''}Ex.eval, sgn_f, sgn_t, {', '.join(f'h{i}' for i in range(d))}, {', '.join(f'k{j}' for j in range(len(const_list(t, D))))}]{' <;> (try split_ifs) <;> (first | rfl | ring_nf)' if val else ''}\n\n"
        s += f"/-- For every input in the box, every order of float32 operations and every rounding mode, program and network differ by at most {eps}, both read at the same rounded input `x'`. -/\n"
        s += f"theorem main (x x' : {fx}) (hx : x ∈ unitBox {d}) (hn : Near x' x) (y : List ℝ) (hy : MNet net (List.ofFn x') y) :\n    |program x' - max ({rnum(lo)}) (min ({rnum(hi)}) (y.getD 0 0))| ≤ {rnum(eps)} := by\n"
        s += f"  have h := agree_within ok (p := prog) (by decide) claim_eq (by decide) (t := t0) all hx hn hy\n  rw [← program_eq]; simp only [Ex.eval, sgn] at h ⊢; norm_num at h ⊢; exact h\n\n"
        s += f"/-- the same for the network as a function on real numbers -/\ntheorem main_exact (x : {fx}) (hx : x ∈ unitBox {d}) : |program x - max ({rnum(lo)}) (min ({rnum(hi)}) ((netR net (List.ofFn x)).getD 0 0))| ≤ {rnum(eps)} :=\n  main x x hx (near_refl x) _ (MNet.exact net _ (by decide))\n"
    else:
        s += const_lemmas(t, D) + f"theorem program_eq (x : {fx}) : {'(prog.run (List.ofFn x)).eval (List.ofFn x)' if val else 'prog.run (List.ofFn x)'} = program x := by\n  have hx : ∀ i : ℕ, ∀ h : i < {d}, (List.ofFn x).getD i 0 = x ⟨i, h⟩ := getD_ofFn x\n"
        s += "  have " + ' '.join(f'h{i} : (List.ofFn x).getD {i} 0 = x {i} := hx {i} (by decide)\n  have' for i in range(d)) + " _ := hx\n"
        s += f"  unfold prog program\n  simp only [Pr.run, {'apply_ite, ' if val else ''}Ex.eval, sgn_f, sgn_t, {', '.join(f'h{i}' for i in range(d))}, {', '.join(f'k{j}' for j in range(len(const_list(t, D))))}]{' <;> (try split_ifs) <;> (first | rfl | ring_nf)' if val else ''}\n\n"
        s += f"/-- Inputs `x` with this defect fill at most {K}/{Dn} of the box: for `x` itself or a rounded `x'`, some float32 evaluation of the network on `x'` chooses something else than the program does for the same `x'`. -/\n"
        s += f"theorem main : volume {{x : {fx} | x ∈ unitBox {d} ∧ ¬ ∀ x' y, Near x' x → MNet net (List.ofFn x') y → Picks y (program x')}} ≤ ENNReal.ofReal ({K} / {Dn}) * volume (unitBox {d}) := by\n"
        s += f"  have h : volume {{x : {fx} | x ∈ unitBox {d} ∧ ¬ ∀ x' y, Near x' x → MNet net (List.ofFn x') y → Picks y (prog.run (List.ofFn x'))}} ≤ ENNReal.ofReal ((({K} : ℕ) : ℝ) / (({Dn} : ℕ) : ℝ)) * volume (unitBox {d}) :=\n    agree_volume_le ok (p := prog) (m := {m}) claim_eq (by decide) (by decide) (fun _ => rfl) (t := t0) (T := {T0}) (K := {K}) (D := {Dn}) (B := {B[0]}) (by norm_num) all (by decide +kernel)\n"
        s += f"  simp only [program_eq] at h; exact_mod_cast h\n\n"
        s += f"/-- the same for the network as a function on real numbers -/\ntheorem main_exact : volume {{x : {fx} | x ∈ unitBox {d} ∧ ¬ Picks (netR net (List.ofFn x)) (program x)}} ≤ ENNReal.ofReal ({K} / {Dn}) * volume (unitBox {d}) :=\n  volume_exact (by decide) main\n"
    tail = f"end {mod}\n#print axioms {mod}.main\n#print axioms {mod}.main_exact\n"; open(f'{out}/{mod}/Main.lean', 'w').write(s + tail)
    # the same for the program's syntax tree, without the readable form (for very long programs)
    q = s[:s.index('\n/-- the program in readable form -/')]; r = s[s.index('/-- ', s.index('theorem program_eq')):]
    if val: r = r.replace('  rw [← program_eq]; simp only', '  simp only').replace("program x'", "(prog.run (List.ofFn x')).eval (List.ofFn x')").replace('program x', '(prog.run (List.ofFn x)).eval (List.ofFn x)')
    else: r = r.replace('  simp only [program_eq] at h; exact_mod_cast h', '  exact_mod_cast h').replace("program x'", "prog.run (List.ofFn x')").replace('program x', 'prog.run (List.ofFn x)')
    open(f'{out}/{mod}/Tree.lean', 'w').write(q + '\n' + r + tail)
    return mods
