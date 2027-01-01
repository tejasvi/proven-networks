"""Report of a leak screen (leak_check2.py screen): per shape, the networks before and after the screen, and the dropped networks
by the kind of reference they nearly copy (benchmark, T1, held-out), with the most frequent references.

    python3 screen_report.py CLEAN_DIR      (writes SCREEN_REPORT.json and SCREEN_REPORT.md there)
"""
import collections, glob, json, os, sys


def main(clean):
    shards = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(clean, '*.json'))) if not os.path.basename(f).startswith('SCREEN_REPORT')]
    drops = [json.loads(l) for f in sorted(glob.glob(os.path.join(clean, 'screen_drops_*.jsonl'))) for l in open(f)]
    per_shape = collections.defaultdict(lambda: dict(shards=0, before=0, after=0))
    for s in shards:
        p = per_shape[str(s.get('shape'))]; p['shards'] += 1; p['after'] += s['kept']; p['before'] += s['kept'] + s.get('dropped_near', 0)
    kinds = collections.Counter(k for d in drops for k in {h[0].split('/')[0] for h in d['near']})
    refs = collections.Counter(h[0] for d in drops for h in d['near'])
    bench = sorted({h[0] for d in drops for h in d['near'] if h[0].startswith('benchmark/')})
    rep = dict(folder=os.path.basename(os.path.normpath(clean)), shards=len(shards), networks_before=sum(p['before'] for p in per_shape.values()),
               networks_after=sum(p['after'] for p in per_shape.values()), dropped=len(drops), dropped_by_reference_kind=dict(kinds),
               benchmark_networks_hit=bench, most_hit_references=refs.most_common(15), per_shape=dict(sorted(per_shape.items())))
    json.dump(rep, open(os.path.join(clean, 'SCREEN_REPORT.json'), 'w'), indent=1)
    L = [f"# Leak screen of {rep['folder']}", '', f"Shards {rep['shards']}; networks before {rep['networks_before']:,}, after {rep['networks_after']:,}, "
         f"dropped {rep['dropped']:,} ({rep['dropped'] / max(1, rep['networks_before']):.2%}).", '',
         'A dropped network nearly copies at least one reference (argmax: agreement of at least 97% on 20,000 fixed points with the same class '
         'count; value: within 5% of the range on 99% of them); one network can hit references of several kinds.', '',
         '| reference kind | dropped networks that hit it |', '|---|---|'] + [f'| {k} | {v:,} |' for k, v in kinds.most_common()]
    L += ['', f"Benchmark networks nearly copied: {', '.join(n.split('/')[1] for n in bench) or 'none'}.", '', '| shape | shards | before | after | dropped |', '|---|---|---|---|---|']
    L += [f"| {s} | {p['shards']} | {p['before']:,} | {p['after']:,} | {p['before'] - p['after']:,} |" for s, p in sorted(per_shape.items())]
    open(os.path.join(clean, 'SCREEN_REPORT.md'), 'w').write('\n'.join(L) + '\n')
    print(json.dumps({k: rep[k] for k in ('folder', 'shards', 'networks_before', 'networks_after', 'dropped', 'dropped_by_reference_kind', 'benchmark_networks_hit')}))


if __name__ == '__main__':
    main(sys.argv[1])
