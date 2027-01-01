"""Ties one proof file to its entry, with Python's standard library only (no numpy).

    python3 bind.py CARD.json NETWORK.safetensors PROGRAM.py PROOF.lean

1. The sha256 of network, program and proof equal the card's.
2. The network written in the proof (`def net`) is the network file: the exact float32 weights of every layer as integers over one
   power of two, recomputed here and compared character by character.
3. The program written in the proof (`def prog`, and `def program`, its readable form) is the program file, translated by the
   published translator (translate.py, unchanged) and written as the published prover writes it.
4. Prints the bound that the theorem states and compares it with the card's proven_bound.
Exit code 0 if all hold. The Lean kernel then checks that the theorem holds for this network and this program.
"""
import hashlib, json, re, struct, sys
from fractions import Fraction as Fr
from math import lcm

import translate


def sha(path): return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def read_safetensors(path):
    raw = open(path, 'rb').read(); n = struct.unpack('<Q', raw[:8])[0]; head = json.loads(raw[8:8 + n]); base = 8 + n
    meta = head.pop('__metadata__', {}); out = {}
    for name, t in head.items():
        if t['dtype'] != 'F32': raise SystemExit(f'{name}: dtype {t["dtype"]}, expected F32')
        a, b = t['data_offsets']; cnt = (b - a) // 4; vals = struct.unpack(f'<{cnt}f', raw[base + a:base + b]); shape = t['shape']
        out[name] = [list(vals[i * shape[1]:(i + 1) * shape[1]]) for i in range(shape[0])] if len(shape) == 2 else list(vals)
    return out, meta


def layers_int(t):
    """(s, W, b) per layer: the smallest s such that all weights and biases times 2^s are integers (as the published prover)"""
    out = []; L = len([k for k in t if k.endswith('.weight')])
    for i in range(L):
        W = [[Fr(w) for w in r] for r in t[f'layers.{i}.weight']]; b = [Fr(v) for v in t[f'layers.{i}.bias']]
        s = max([x.denominator.bit_length() - 1 for r in W for x in r] + [x.denominator.bit_length() - 1 for x in b] + [0]); q = 1 << s
        out.append((s, [[int(x * q) for x in r] for r in W], [int(x * q) for x in b]))
    return out


# the published prover's writers (leangen5.py), unchanged
def ilit(v): return 'z![' + ', '.join(map(str, v)) + ']'
def lean_net(LI): return '[' + ',\n  '.join(f"{{ s := {s}, W := [{', '.join(ilit(r) for r in W)}], b := {ilit(b)} }}" for s, W, b in LI) + ']'


def den(t):
    if isinstance(t, (int, Fr)): return Fr(t).denominator
    r = 1
    for x in t[1:]:
        if isinstance(x, (int, Fr, tuple)): r = lcm(r, den(x))
        elif isinstance(x, list): r = lcm(r, *[den(u) for u in x])
    return r


def lex(e, D):
    if isinstance(e, (int, Fr)): f = Fr(e); return f"(.num {'true' if f < 0 else 'false'} {abs(f.numerator) * (D // f.denominator)} {D})"
    o = e[0]
    if o == 'var': return f'(.var {e[1]})'
    if o == 'smul': f = e[1]; return f"(.smul {'true' if f < 0 else 'false'} {abs(f.numerator) * (D // f.denominator)} {D} {lex(e[2], D)})"
    return f"(.{o} {lex(e[1], D)} {lex(e[2], D)})"


def lpr(t, D, val, ind='  '):
    if t[0] == 'ret': return f"(.ret {lex(t[1], D) if val else int(t[1])})"
    return f"(.ite {lex(t[1], D)} {lex(t[2], D)}\n{ind}{lpr(t[3], D, val, ind + '  ')}\n{ind}{lpr(t[4], D, val, ind + '  ')})"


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


def block(text, start):
    """the text after `start` up to the next blank line"""
    i = text.find(start)
    if i < 0: return None
    j = text.find('\n\n', i); return text[i + len(start):j if j >= 0 else len(text)]


def main():
    card_f, net_f, prog_f, proof_f = sys.argv[1:5]
    card = json.load(open(card_f)); fails = []
    want = dict(network=(card.get('sha256') or {}).get('network'), program=(card.get('sha256') or {}).get('program'),
                proof=(card.get('proof') or {}).get('sha256'))
    got = dict(network=sha(net_f), program=sha(prog_f), proof=sha(proof_f))
    for k in got:
        ok = want[k] == got[k]; print(f'sha256 {k}: {got[k]} {"= card" if ok else "!= card " + str(want[k])}')
        if not ok: fails.append(f'sha256 {k}')
    proof = open(proof_f, encoding='utf-8').read(); t, meta = read_safetensors(net_f)
    net_text = lean_net(layers_int(t))
    ok = block(proof, 'def net : List Layer := ') == net_text; print(f'network in the proof = network file: {ok}')
    if not ok: fails.append('network')
    d = len(t['layers.0.weight'][0]); kind = card.get('kind', 'argmax'); val = kind == 'value'; src = open(prog_f).read()
    tree = translate.translate(src, d, False, 1); D = den(tree)
    if val:
        lo, hi = (Fr(v).limit_denominator(10 ** 9) for v in (card.get('clamp') or [-1.0, 1.0])); eps = (hi - lo) / 20; D = lcm(D, den(lo), den(hi), den(eps))
    ok = block(proof, f"def prog : Pr {'Ex' if val else 'ℕ'} :=\n  ") == lpr(tree, D, val); print(f'program in the proof (prog) = program file: {ok}')
    if not ok: fails.append('prog')
    fx = f'Fin {d} → ℝ'
    ok = block(proof, f"noncomputable def program (x : {fx}) : {'ℝ' if val else 'ℕ'} :=\n  ") == showtree(tree); print(f'program in the proof (readable) = program file: {ok}')
    if not ok: fails.append('program')
    m = re.search(r'≤ ENNReal\.ofReal \((\d+) / (\d+)\) \* volume', proof) if not val else re.search(r'\| ≤ ([0-9/]+) := by', proof)
    print('bound stated by the theorem:', (f'the inputs where network and program may differ fill at most {m.group(1)}/{m.group(2)} of the box'
                                            if not val else f'|program - clipped network| <= {m.group(1)} everywhere in the box') if m else 'not found')
    if not m: fails.append('bound')
    else:
        stated = Fr(int(m.group(1)), int(m.group(2))) if not val else Fr(m.group(1))
        claimed = card.get('proven_bound'); ok = claimed is not None and Fr(claimed).limit_denominator(10 ** 6) == stated
        print(f'bound in the card (proven_bound {claimed}) = bound of the theorem: {ok}')
        if not ok: fails.append('bound in the card')
    print('BIND OK' if not fails else 'BIND FAILED: ' + ', '.join(fails)); sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
