"""The stage-two program rules of the published check, copied unchanged: check_rules2 (no text strings, docstrings
included; at most 80 numeric constants; at most 50 lines) and digits_prog. The sandbox and prompt functions of the
original file are left out; programs that pass here hold no import, so the sandbox's set of packages does not matter.
"""
import io, ast, tokenize
from reading import Bad
import reading as R1
MAX_LINES, MAX_COLS, MAXC2 = 50, 100, 80


def digits_prog(src):
    """characters 0-9 outside comments"""
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type != tokenize.COMMENT: out.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError): out = [src]
    return sum(ch.isdigit() for s in out for ch in s)


def check_rules2(n, src):
    l, c, a = R1.measure(src)
    t = ast.parse(src)
    if any(isinstance(v, ast.Constant) and isinstance(v.value, str) for v in ast.walk(t)): raise Bad('text strings are not allowed (docstrings included)')
    if l > MAX_LINES: raise Bad(f'{l} lines, at most {MAX_LINES} allowed')
    if c > MAXC2: raise Bad(f'{c} numeric constants, at most {MAXC2} allowed')
    return dict(lines=l, constants=c, nodes=a, digits=digits_prog(src))
