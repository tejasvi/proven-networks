"""Planted faults for leak_check2.py: a shard holding a benchmark network, a T1 network and a held-out network, pair lines that
refer to them (one with a wrong net_sha256), and a family named after a registry task; the final check must fail on each.

    python3 plant_test2.py --clean CLEAN_DIR --pairs CLEAN_PAIR_FILE --work DIR -- [arguments of leak_check2.py final without --pairs/--clean/--out]
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
for p in (CODE, os.path.join(CODE, 'gen2'), os.path.join(CODE, 'train')): sys.path.insert(0, p)
import gen2, netid, prompt_mod, fmt   # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--clean', required=True); ap.add_argument('--pairs', required=True); ap.add_argument('--work', required=True)
    ap.add_argument('--bench', required=True); ap.add_argument('--t1', required=True); ap.add_argument('--heldout', required=True)
    ap.add_argument('rest', nargs=argparse.REMAINDER)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); clean = os.path.join(a.work, 'clean'); os.makedirs(clean, exist_ok=True)
    for f in glob.glob(os.path.join(a.clean, 'train_*')):
        dst = os.path.join(clean, os.path.basename(f))
        if not os.path.exists(dst): os.symlink(os.path.abspath(f), dst)
    B = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.bench, 'n[0-9][0-9][0-9].json')))]
    T = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.t1, 't*.json')))]
    H = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.heldout, 'gonogo', 'nets', '*.json')))]
    triples = [(b, t, h) for b in B if 'finite' not in b and b['kind'] == 'argmax' and len(b['domain']) <= 4 and b['sizes'][1:-1] == [32, 32]
               for t in T if t['sizes'] == b['sizes'] and t['kind'] == 'argmax' for h in H if h['sizes'] == b['sizes']]
    b, t, h = triples[0]; planted = [b, t, h]; key = 'train_9999999'
    for n in planted:
        if n['sizes'] != b['sizes']: raise SystemExit('the planted networks need one shape for one shard')
    arrays = {f'W{i}': np.stack([np.array(n['layers'][i]['W'], np.float32) for n in planted]) for i in range(len(b['layers']))}
    arrays.update({f'b{i}': np.stack([np.array(n['layers'][i]['b'], np.float32) for n in planted]) for i in range(len(b['layers']))})
    arrays['seed'] = np.array([4_999_999_000, 4_999_999_001, 4_999_999_002]); arrays['score'] = np.ones(3, np.float32)
    facts = dict(key=key, shape='R4', sizes=b['sizes'], d=b['sizes'][0], kind='argmax', k=b['sizes'][-1], seeds=[4_999_999_000, 4_999_999_002], candidates=3, planted=3, kept=3)
    lines = [dict(id=f'q{s}', seed=int(s), family='cascade', program='def program(x):\n    return 0\n', score=1.0) for s in arrays['seed']]
    gen2.write_shard(clean, arrays, facts, lines)
    out = [l for l in open(a.pairs).read().split('\n') if l][:20]
    for j in range(3):
        n = gen2.net_dict(facts, arrays, j); hsh = netid.net_sha256(n); m = prompt_mod.messages_mod(n, 'primary')
        meta = dict(seed=int(arrays['seed'][j]), family='iris' if j == 2 else 'cascade', shape='R4', sizes=facts['sizes'], d=facts['d'], kind='argmax', k=facts['k'])
        out.append(json.dumps(dict(id=lines[j]['id'], messages=m, shard=key, index=j, net_sha256=hsh if j else '0' * 64,
                                   prompt_sha256=prompt_mod.prompt_id_from(m, hsh if j else '0' * 64), reply=fmt.reply(n, lines[j]['program'], 'primary'), meta=meta)))
    pairs = os.path.join(a.work, 'planted_pairs.jsonl'); open(pairs, 'w').write('\n'.join(out) + '\n')
    rest = [x for x in a.rest if x != '--']
    subprocess.run([sys.executable, os.path.join(HERE, 'leak_check2.py'), 'final', '--pairs', pairs, '--clean', clean, '--bench', a.bench, '--t1', a.t1,
                    '--heldout', a.heldout, '--out', os.path.join(a.work, 'planted_report')] + rest, check=True)
    r = json.load(open(os.path.join(a.work, 'planted_report.json'))); f = r['files'][0]
    print('verdict', r['verdict'], 'exact', f['check3_exact_copies'], 'near', f['check4_near_copies'], 'net_sha256 mismatches', f['net_sha256_mismatches'],
          'name hits', r['checks']['2_names_and_seeds']['name_hits'], [e['reference'] for e in f['check4_examples']])


if __name__ == '__main__':
    main()
