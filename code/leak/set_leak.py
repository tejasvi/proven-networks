"""Leak check of the proven set's splits (PLAN_SET section 4) on the folders written by set_make.py (or pilot_make.py) write.

Checks: (1) the generators' code holds no path, name or prompt passage of the benchmark (leak_check.check1); (2) no task, table,
simulator or rule name of the registry is a rule kind or setting of the generators, no registry seed is an entry's seed or lies in a
split's range, and every entry's seed lies in the range of its own split (leak_check.check2 and the ranges); (3) no entry's weight text
(3, 2 and 1 significant digits) equals one of the 100 published networks; (4) no entry nearly copies a published network, a T1 or T3
network or a held-out network; (5) no entry nearly copies an entry of another split. Near copy: argmax, agreement >= 97% with the same
class count on 20,000 fixed points; value, within 5% of the range on >= 99% of them (computed here with numpy, apart from the screens
of the generator runs). The report names the sha256 of every folder's MANIFEST.sha256; the test split is read from its private folder.

    python3 set_leak.py --split train=DIR dev=DIR test=PRIVATE_DIR [--public-test DIR] --code CODE --bench NETS --t1 T1
        --t1-manifest TSV --extra T3=DIR --extra-manifest TSV --heldout DIR [DIR ...] --registry ... --bench-prompts DIR
        --bench-reading FILE --out REPORT_BASE [--markers ...]
"""
import argparse, datetime, glob, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
for p in (HERE, CODE, os.path.join(CODE, 'gen2')): sys.path.insert(0, p)
import leak_check, leak_check2, pilot_leak   # noqa: E402
import set_make                               # noqa: E402


def folder(path, BH):
    """a folder's cards, each network's answers on the fixed points and its exact copies of published networks (the networks themselves
    are not kept, so that a whole set fits in a small job), and the sha256 of its MANIFEST.sha256"""
    cards, items, exact = [], [], []
    for f in sorted(glob.glob(os.path.join(path, 'cards', '*.json'))):
        c = json.load(open(f)); n = pilot_leak.network(os.path.join(path, 'networks', c['id'] + '.safetensors')); h = leak_check.hashes(n)
        cards.append(c); items.append((set_make.group_of(n), set_make.answers(n)))
        exact += [dict(id=c['id'], sig=g, benchmark=BH[g][h[g]]) for g in (3, 2, 1) if h[g] in BH[g]]
    return cards, items, exact, hashlib.sha256(open(os.path.join(path, 'MANIFEST.sha256'), 'rb').read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ('--code', '--bench', '--t1', '--t1-manifest', '--bench-prompts', '--bench-reading', '--out'): ap.add_argument(k, required=True)
    ap.add_argument('--split', nargs='+', required=True); ap.add_argument('--public-test', nargs='*', default=[])
    ap.add_argument('--extra', nargs='*', default=[]); ap.add_argument('--extra-manifest', nargs='*', default=[]); ap.add_argument('--heldout', nargs='+', required=True)
    ap.add_argument('--registry', nargs='+', required=True); ap.add_argument('--markers', nargs='*'); a = ap.parse_args()
    BH = leak_check.bench_hashes(a.bench)
    splits = dict(x.split('=', 1) for x in a.split); data = {s: folder(p, BH) for s, p in splits.items()}
    manifests = {s: d[3] for s, d in data.items()}
    for pt in a.public_test:                                                  # the public folders of the test parts
        manifests[os.path.basename(os.path.normpath(pt)) + '_public'] = hashlib.sha256(open(os.path.join(pt, 'MANIFEST.sha256'), 'rb').read()).hexdigest()
    entries = [(s, c, None) for s in data for c in data[s][0]]; items = [x for s in data for x in data[s][1]]
    refs = leak_check2.reference_nets(a.bench, a.t1, a.heldout, a.extra); ritems = [(set_make.group_of(n), set_make.answers(n)) for _, n in refs]
    exact = [dict(split=s, **e) for s in data for e in data[s][2]]
    near = [dict(split=entries[i][0], id=entries[i][1]['id'], reference=refs[j][0], share=v) for i, j, v in set_make.near_pairs(items, ritems)]
    cross = [dict(a=f'{entries[i][0]}/{entries[i][1]["id"]}', b=f'{entries[j][0]}/{entries[j][1]["id"]}', share=v)    # by the cards' splits:
             for i, j, v in set_make.near_pairs(items) if entries[i][1]['split'] != entries[j][1]['split']]   # folders of one split are not compared
    t_seeds = {int(l.split('\t')[1]) for m in [a.t1_manifest] + list(a.extra_manifest) for l in open(m).read().split('\n')[1:] if l}
    sample = [json.load(open(os.path.join(a.t1, f't{i:03d}.json'))) for i in (1, 46, 51, 96, 101, 146, 151, 196)]
    c1 = leak_check.check1(a, sample); c2 = leak_check.check2(a, {c['rule_kind'] for _, c, _ in entries}, t_seeds | {c['seed'] for _, c, _ in entries})
    _, reg_seeds = leak_check.registry(a.registry)
    c2['registry_seeds_in_set_ranges'] = sorted(x for x in reg_seeds if any(x in r for r in list(set_make.SPLITS.values()) + [set_make.PLANTED_SET_SEEDS]))
    own = lambda c: set_make.PLANTED_SET_SEEDS if c.get('part') == 'planted' else set_make.SPLITS.get(c['split'], range(0))   # an entry's own range
    c2['entries_outside_their_split_range'] = [f'{s}/{c["id"]}' for s, c, _ in entries if c['seed'] not in own(c)]
    c2['violations'] += len(c2['registry_seeds_in_set_ranges']) + len(c2['entries_outside_their_split_range'])
    c2['entries_outside_their_split_range'] = c2['entries_outside_their_split_range'][:20]
    c2['set_seed_ranges'] = dict({s: [r.start, r.stop - 1] for s, r in set_make.SPLITS.items()}, planted=[set_make.PLANTED_SET_SEEDS.start, set_make.PLANTED_SET_SEEDS.stop - 1])
    rep = dict(time=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), splits={s: len(d[0]) for s, d in data.items()},
               manifest_sha256=manifests, references={k: sum(1 for nm, _ in refs if nm.split('/')[0] == k) for k in sorted({nm.split('/')[0] for nm, _ in refs})},
               checks={'1_static': c1, '2_names_and_seeds': c2,
                       '3_exact_copies': dict(violations=len(exact), examples=exact[:20], digits=[3, 2, 1], against='the 100 published networks'),
                       '4_near_copies_of_references': dict(violations=len(near), examples=near[:20]),
                       '5_near_copies_between_splits': dict(violations=len(cross), examples=cross[:20])},
               rule='near copy: argmax, agreement >= 97% with the same class count; value, within 5% of the range on >= 99% of 20,000 fixed points')
    rep['verdict'] = 'PASS' if all(v['violations'] == 0 for v in rep['checks'].values()) else 'FAIL'
    json.dump(rep, open(a.out + '.json', 'w'), indent=1)
    L = [f"# Leak check of the proven set's splits: {rep['verdict']}", '', f"Time (UTC): {rep['time']}; entries {json.dumps(rep['splits'])}.", '',
         'MANIFEST.sha256 of each folder: ' + '; '.join(f'{k} {v}' for k, v in manifests.items()) + '.', '', f"References: {json.dumps(rep['references'])}.", '',
         '| check | violations |', '|---|---|'] + [f'| {k} | {v["violations"]} |' for k, v in rep['checks'].items()]
    open(a.out + '.md', 'w').write('\n'.join(L) + '\n'); print(rep['verdict'], {k: v['violations'] for k, v in rep['checks'].items()}, json.dumps(manifests))


if __name__ == '__main__':
    main()
