"""Run this first: a test that fails when a program's inputs reach it changed. The program `1 if x[0] > 0.5 else 0` must answer 0 at
x = (0.2, 0) and 1 at x = (0.8, 0) on every path of this release that runs or reads programs; a path that rounded or truncated the
inputs would give 0 at both points.

    python3 test_inputs.py [--planted-score FILE]

The paths, each tested where it is present (the test names any path that is not shipped beside it):
    sandbox           the published runner (judge/reading.py run_program through score.py's setup), with real inputs
    scorer            score.py's judging (the published search) of a small network whose class is 1 exactly when x[0] > 0.5: the
                      program passes, and the program `1 if x[0] > 0 else 0` is refuted
    check             the proof checker's reading of the program (check/translate.py, as check/bind.py reads it)
    planted sandbox   planted_score.py's runner in the sandbox (--planted-score: another copy of planted_score.py)
    planted in-process  the same runner in this process (planted_score.py --trusted)
The sandbox paths need Linux with systemd and sudo, as the scorer does. Prints one line per path and ends with ALL PASS, or exits 1.
"""
import argparse, importlib.util, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = 'def program(x):\n    return 1 if x[0] > 0.5 else 0\n'
WRONG = 'def program(x):\n    return 1 if x[0] > 0 else 0\n'
X = np.array([[0.2, 0.0], [0.8, 0.0]])
WANT = [0, 1]
results = []


def report(path, got, ok, note=''):
    results.append(ok); print(f"{'PASS' if ok else 'FAIL'} {path}: {got}{' ' + note if note else ''}", flush=True)


def answers(path, fn):
    try: got = [int(round(float(v))) for v in fn()]
    except Exception as e: return report(path, f'error {e!r}'[:200], False)
    report(path, f'answers {got[0]} and {got[1]}', got == WANT, '' if got == WANT else f'(expected {WANT[0]} and {WANT[1]})')


def threshold_network():
    """sizes [2, 2, 2]: hidden relu(x0 - 0.5), relu(0.5 - x0); class 1 exactly when x0 > 0.5"""
    W1 = np.array([[1, 0], [-1, 0]], np.float32); b1 = np.array([-0.5, 0.5], np.float32)
    W2 = np.array([[0, 1], [1, 0]], np.float32); b2 = np.zeros(2, np.float32)
    return dict(sizes=[2, 2, 2], kind='argmax', domain=[[-1, 1]] * 2, W=[W1, W2], b=[b1, b2])


def main():
    ap = argparse.ArgumentParser(description='a test that fails when program inputs are rounded or truncated')
    ap.add_argument('--planted-score', default=os.path.join(HERE, 'planted_score.py'))
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(HERE, 'judge')); sys.path.insert(0, HERE)
    import score
    score.setup(); R = score.R
    answers('sandbox', lambda: R.run_program(SRC, X, False)[0][:, 0])
    n = threshold_network()
    try:
        right, wrong = R.search(n, SRC).get('verdict'), R.search(n, WRONG).get('verdict')
        report('scorer', f'the program is {right}, the wrong program is {wrong}', right == 'not refuted' and wrong == 'refuted')
    except Exception as e: report('scorer', f'error {e!r}'[:200], False)
    check = os.path.join(os.path.dirname(HERE), 'check')
    if os.path.exists(os.path.join(check, 'translate.py')):
        sys.path.insert(0, check); import translate
        answers('check', lambda: translate.evtree(translate.translate(SRC, 2, False, 1), [X[:, 0], X[:, 1]], len(X)))
    else: print('(check: the proof checker is not shipped beside this test)')
    if os.path.exists(a.planted_score):
        try:
            spec = importlib.util.spec_from_file_location('planted_score_tested', a.planted_score); ps = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ps)
        except Exception as e:
            for path in ('planted sandbox', 'planted in-process'): report(path, f'planted_score.py does not load: {e!r}'[:200], False)
        else:
            answers('planted sandbox', lambda: ps.Runner(False)(SRC, X))
            answers('planted in-process', lambda: ps.Runner(True)(SRC, X))
    else: print('(planted: planted_score.py is not shipped beside this test)')
    if all(results): print('ALL PASS')
    else: print('FAILED'); sys.exit(1)


if __name__ == '__main__':
    main()
