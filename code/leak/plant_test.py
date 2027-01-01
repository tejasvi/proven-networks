"""Planted faults: shows that every check of leak_check.py can fail.

Builds a small training file from clean examples plus planted ones, and a copy of the generator code with one planted path,
then runs the final check on it and prints which checks fail. Expected: checks 1 to 4 all fail.

    python3 plant_test.py --clean FILE --bench NETS_DIR --t1 T1_DIR --code CODE_DIR --work DIR -- [arguments of leak_check.py final]
"""
import argparse, json, os, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'gen'))
import fmt, net as netmod   # noqa: E402


def example(n, program, seed, family, kind):
    m = fmt.messages(n, 'primary')
    return json.dumps(dict(id=f'g{seed}', messages=m, prompt_sha256=fmt.prompt_sha256(m), reply=fmt.reply(n, program, 'primary'),
                           meta=dict(seed=seed, family=family, shape=fmt.shape_name(n), d=fmt.dim(n), kind=kind, k=n['sizes'][-1])))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--clean', required=True); ap.add_argument('--bench', required=True)
    ap.add_argument('--t1', required=True); ap.add_argument('--code', required=True); ap.add_argument('--work', required=True)
    ap.add_argument('rest', nargs=argparse.REMAINDER)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); rng = np.random.default_rng(7)
    lines = open(a.clean).read().split('\n')[:20]
    bench = [json.load(open(os.path.join(a.bench, f))) for f in sorted(os.listdir(a.bench)) if f.endswith('.json') and f[1:4].isdigit()]
    b = [n for n in bench if 'finite' not in n and n['kind'] == 'argmax' and len(n['domain']) <= 4][0]
    t = json.load(open(os.path.join(a.t1, 't001.json')))
    lines.append(example(b, 'def program(x):\n    return 0\n', 1_000_000_001, 'cascade', 'argmax'))                       # check 3 and 4: a benchmark copy
    lines.append(example(netmod.permute_rescale(t, rng), 'def program(x):\n    return 0\n', 1_000_000_002, 'cascade', t['kind']))   # check 4: a T1 copy, permuted
    reg = json.loads(lines[0]); reg['meta'] = dict(reg['meta'], family='iris', seed=20261229); lines.append(json.dumps(reg))  # check 2
    path = os.path.join(a.work, 'planted.jsonl'); open(path, 'w').write('\n'.join(l for l in lines if l) + '\n')
    code = os.path.join(a.work, 'code'); shutil.rmtree(code, ignore_errors=True); shutil.copytree(a.code, code)
    with open(os.path.join(code, 'gen', 'rules.py'), 'a') as f: f.write("\nEXTRA = '" + os.path.join(os.path.abspath(a.bench), 'n001.json') + "'\n")   # check 1
    rest = [x for x in a.rest if x != '--']
    cmd = [sys.executable, os.path.join(HERE, 'leak_check.py'), 'final', '--train', path, '--code', code, '--bench', a.bench, '--t1', a.t1,
           '--out', os.path.join(a.work, 'planted_report'), '--work', os.path.join(a.work, 'tmp')] + rest
    subprocess.run(cmd, check=True)
    r = json.load(open(os.path.join(a.work, 'planted_report.json')))
    got = {k: v.get('violations') for k, v in r['checks'].items() if 'violations' in v}
    print('violations per check:', got, 'verdict:', r['verdict'])
    print('all four checks fail on planted faults:', all(got[k] > 0 for k in ('1_static', '2_names_and_seeds', '3_exact_copies', '4_near_copies')))


if __name__ == '__main__':
    main()
