"""planted_score.py must measure the same in the sandbox as in this process. On a planted part with its programs (the development
part), four sets of replies are scored in both modes and every per-pair measure (states, touches, false region, recall, outside
agreement, precision) must be equal:
    reference   each entry's own program: the planted networks' regions stated, no false region on the twins
    swapped     each planted network answered with its twin's program and each twin with its planted partner's program: no region
                stated, a false region on the twins
    constant    `return 0` everywhere
    threshold   `1 if x[0] > 0.5 else 0` everywhere (its answers change inside the box, so a runner that truncated the inputs
                would differ here)

    python3 test_planted_modes.py PART [--methods NAME ..] [--out FILE]      (all four by default)

Needs Linux with systemd and sudo for the sandbox, as the scorer does. Exits 1 when the two modes differ anywhere.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import planted_score as ps   # noqa: E402

FIELDS = ('states', 'touches', 'false_region', 'recall', 'outside_agreement', 'precision')


def main():
    ap = argparse.ArgumentParser(description='the planted scorer measures the same in the sandbox and in this process')
    ap.add_argument('part'); ap.add_argument('--out'); ap.add_argument('--methods', nargs='*', default=[]); a = ap.parse_args()
    sandbox = ps.Runner(False); here = ps.Runner(True)
    cards, pairs = ps.load_pairs(a.part, None, here)
    prog = {i: open(os.path.join(a.part, 'programs', i + '.py')).read() for i in cards}
    methods = dict(reference=prog,
                   swapped={**{e['planted']['id']: prog[e['twin']['id']] for e in pairs}, **{e['twin']['id']: prog[e['planted']['id']] for e in pairs}},
                   constant={i: 'def program(x):\n    return 0\n' for i in cards},
                   threshold={i: 'def program(x):\n    return 1 if x[0] > 0.5 else 0\n' for i in cards})
    report, same = {}, True
    for name, replies in methods.items():
        if a.methods and name not in a.methods: continue
        rs, rt = ps.score_method(pairs, replies, sandbox), ps.score_method(pairs, replies, here)
        diff = [(x['planted'], f, x[f], y[f]) for x, y in zip(rs, rt) for f in FIELDS if x[f] != y[f]]
        same &= not diff and len(rs) == len(rt) == len(pairs)
        s, t = ps.summary(rs), ps.summary(rt)
        report[name] = dict(pairs=len(rs), sandbox=dict(states=s['states'], touches=s['touches'], false_region=s['false_region_on_twins']),
                            in_process=dict(states=t['states'], touches=t['touches'], false_region=t['false_region_on_twins']),
                            differences=len(diff), first_differences=diff[:5])
        print(f"{name}: {len(rs)} pairs; sandbox states {s['states']}, false regions {s['false_region_on_twins']}; in process states {t['states']}, "
              f"false regions {t['false_region_on_twins']}; per-pair differences {len(diff)}", flush=True)
    if a.out: json.dump(dict(part=os.path.basename(os.path.normpath(a.part)), identical=same, methods=report), open(a.out, 'w'), indent=1)
    print('IDENTICAL' if same else 'THE MODES DIFFER'); sys.exit(0 if same else 1)


if __name__ == '__main__':
    main()
