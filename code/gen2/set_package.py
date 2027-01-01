"""Packaging of a split after its proofs. The proven cards (written apart by the prover) become the split's cards; entries whose proof
failed keep their card with the reason added ("tested, not proven", also listed in not_proven.jsonl); a summary of the proofs goes to
PROOFS.json; the prover's card folder and manifest are moved aside; MANIFEST.sha256 is written again over every file of the split.
MANIFEST.json is left as it is.

Checks before anything is changed: the prover's manifest verifies; every proven card equals the generator's card on every field the
generator wrote (only proven_bound and proof were empty, undecided_boxes is new); every proof file and box list matches its card;
the proven and the not proven entries split the entries exactly. Cards are replaced one by one through a temporary file.

    python3 set_package.py --set DIR --proven-cards DIR --not-proven FILE --prover-manifest FILE --aside DIR [--candidate-cards DIR]
        (--candidate-cards: the generator's cards kept apart by an earlier packaging, when the prover has written new proven cards)
    python3 set_package.py --set DIR --handover DIR --aside DIR [--details FILE] [--public DIR]
        (--public: for a test part packaged in its private copy, the public folder whose short cards get the proven bound and the proof's
        sha256, or the reason a proof failed)
        (--handover: the prover's folder with cards_proven/, proofs/, not_proven.jsonl and MANIFEST_PROOFS.sha256 for a split not
        packaged before; the proofs are copied into the split's folder and the handover is left as it is)
    python3 set_package.py --set DIR --update DIR --candidate-cards DIR --aside DIR [--details FILE]
        (--update: a prover's handover of a few entries into a split packaged before: cards_proven/ and proofs/ of those entries, the
        full new not_proven.jsonl and MANIFEST_PROOFS.sha256 over them; only entries proven now may leave the not proven list.
        --details: a JSON object id -> shorter detail text for not proven entries, applied to the list and to their cards)
"""
import argparse, collections, hashlib, json, os, shutil, statistics, subprocess, sys

AXIOMS = {'propext', 'Classical.choice', 'Quot.sound'}


def sha(path):
    """sha256 of a file; large files are read with large direct reads (the shared disk is limited by requests, not by bytes)"""
    if os.path.getsize(path) >= 1 << 20:
        r = subprocess.run(['dd', f'if={path}', 'bs=16M', 'iflag=direct', 'status=none'], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == os.path.getsize(path): return hashlib.sha256(r.stdout).hexdigest()
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def shas(paths, workers=8):
    """sha256 of many files, read side by side"""
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(workers) as ex: return dict(zip(paths, ex.map(sha, paths)))


def copy(src, dst):
    tmp = os.path.join(os.path.dirname(dst), '.' + os.path.basename(dst) + '.part')
    if os.path.getsize(src) >= 1 << 20:
        r = subprocess.run(['dd', f'if={src}', 'bs=16M', 'iflag=direct', 'status=none'], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == os.path.getsize(src):
            open(tmp, 'wb').write(r.stdout); os.replace(tmp, dst); return
    shutil.copyfile(src, tmp); os.replace(tmp, dst)


def verify_manifest(path):
    base = os.path.dirname(os.path.abspath(path)); lines = [l.rstrip('\n').split('  ', 1) for l in open(path)]
    got = shas([os.path.join(base, name) for _, name in lines])
    return [name for digest, name in lines if got[os.path.join(base, name)] != digest]


def load_cards(folder): return {f[:-5]: json.load(open(os.path.join(folder, f))) for f in os.listdir(folder) if f.endswith('.json')}


_SHA = {}                                                                      # proof sha256 computed ahead, side by side


def check_proven(p, c, base):
    """a proven card p against the generator's card c; its proof and box list are read from the folder base"""
    cid = c['id']; f = os.path.join(base, p['proof']['file'])
    if f not in _SHA: _SHA.update(shas([f]))
    assert all(p[k] == c[k] for k in c if k not in ('proven_bound', 'proof', 'not_proven')) and c.get('proven_bound') is None and c.get('proof') is None, cid
    assert set(p) - set(c) <= {'undecided_boxes'} and 'not_proven' not in p and p['proven_bound'] is not None and p['proof']['replayed'] is True, cid
    assert _SHA[f] == p['proof']['sha256'] and set(p['proof']['axioms']) <= AXIOMS, cid
    if c['kind'] == 'argmax': assert p.get('undecided_boxes') and os.path.exists(os.path.join(base, p['undecided_boxes']['file'])), cid


def failed_card(c, r): return dict(c, not_proven={k: v for k, v in r.items() if k not in ('id', 'shape', 'd', 'kind', 'rule_kind')})


def summarize(cards, proven, failed):
    by = lambda key: {v: dict(attempted=n, proven=sum(1 for cid in proven if cards[cid][key] == v)) for v, n in sorted(collections.Counter(c[key] for c in cards.values()).items())}
    arg = [p['proven_bound'] for p in proven.values() if p['kind'] == 'argmax']; boxes = [p['undecided_boxes']['count'] for p in proven.values() if p.get('undecided_boxes')]
    return dict(attempted=len(cards), proven=len(proven), not_proven=len(failed), share_proven=round(len(proven) / len(cards), 4),
                not_proven_by_reason=dict(collections.Counter(r['reason'] for r in failed.values())),
                argmax_bounds=dict(collections.Counter(str(b) for b in arg)), argmax_median_bound=statistics.median(arg) if arg else None,
                tight_at_most_0_1_percent=sum(1 for b in arg if b <= 0.001),
                value_bounds=dict(collections.Counter(str(p['proven_bound']) for p in proven.values() if p['kind'] == 'value')),
                by_shape=by('shape'), by_rule_kind=by('rule_kind'), by_kind=by('kind'), by_d=by('d'),
                cpu_hours=round(sum(p['proof']['cpu_sec'] or 0 for p in proven.values()) / 3600 + sum(r.get('cpu_sec') or 0 for r in failed.values()) / 3600, 2),
                dollars_proven=round(sum(p['proof'].get('dollars') or 0 for p in proven.values()), 4),
                undecided_boxes_median=statistics.median(boxes) if boxes else None)


def put(path, text):
    tmp = os.path.join(os.path.dirname(path), '.' + os.path.basename(path) + '.part'); open(tmp, 'w').write(text); os.replace(tmp, path)


def finish(S, summary, proven, failed):
    put(os.path.join(S, 'PROOFS.json'), json.dumps(summary, indent=1))
    files = sorted(os.path.relpath(os.path.join(d, f), S) for d, _, fs in os.walk(S) for f in fs if f != 'MANIFEST.sha256')
    assert not any(f.endswith('.part') for f in files)
    got = shas([os.path.join(S, f) for f in files]); put(os.path.join(S, 'MANIFEST.sha256'), ''.join(f'{got[os.path.join(S, f)]}  {f}\n' for f in files))
    print(json.dumps(dict(files=len(files), manifest_sha256=sha(os.path.join(S, 'MANIFEST.sha256')), proven=len(proven), not_proven=len(failed),
                          share_proven=summary['share_proven'], not_proven_by_reason=summary['not_proven_by_reason'], argmax_bounds=summary['argmax_bounds'])))


def full(a):
    S = a.set; H = a.handover                                   # H: a handover folder of the prover's (left as it is)
    if H: a.proven_cards, a.not_proven, a.prover_manifest = (os.path.join(H, x) for x in ('cards_proven', 'not_proven.jsonl', 'MANIFEST_PROOFS.sha256'))
    bad = verify_manifest(a.prover_manifest); assert not bad, f'the prover manifest does not verify: {bad[:5]}'
    ref = a.candidate_cards or os.path.join(S, 'cards')          # the generator's cards (kept apart when the split was packaged before)
    cards = load_cards(ref); assert set(cards) == set(load_cards(os.path.join(S, 'cards'))), 'the generator cards must match the split'
    proven = load_cards(a.proven_cards); failed = {r['id']: r for r in map(json.loads, open(a.not_proven))}
    assert not set(proven) & set(failed) and set(proven) | set(failed) == set(cards), 'proven and not proven entries must split the entries'
    _SHA.update(shas([os.path.join(H or S, p['proof']['file']) for p in proven.values()]))
    for cid, p in proven.items(): check_proven(p, cards[cid], H or S)
    for cid, r in failed.items(): assert all(r[k] == cards[cid][k] for k in ('shape', 'd', 'kind', 'rule_kind')), cid
    details = json.load(open(a.details)) if a.details else {}; assert set(details) <= set(failed)
    failed = {i: dict(r, detail=details.get(i, r['detail'])) for i, r in failed.items()}
    summary = summarize(cards, proven, failed)
    os.makedirs(a.aside, exist_ok=True)                          # from here on the split's folder changes
    shutil.copytree(os.path.join(S, 'cards'), os.path.join(a.aside, 'cards_replaced' if a.candidate_cards else 'cards_before_proofs'))
    if H:                                                        # the proofs come into the split's folder, one file at a time
        jobs = []
        for cid in sorted(proven):
            src, dst = os.path.join(H, 'proofs', cid), os.path.join(S, 'proofs', cid); os.makedirs(dst, exist_ok=True)
            jobs += [(os.path.join(src, f), os.path.join(dst, f)) for f in sorted(os.listdir(src))]
        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(8) as ex: list(ex.map(lambda j: copy(*j), jobs))
        order = [json.loads(l)['id'] for l in open(a.not_proven)]
        put(os.path.join(S, 'not_proven.jsonl'), ''.join(json.dumps(failed[i]) + '\n' for i in order))
    for cid, c in sorted(cards.items()):
        put(os.path.join(S, 'cards', cid + '.json'), json.dumps(proven[cid] if cid in proven else failed_card(c, failed[cid]), indent=1))
    if not H:
        shutil.move(a.proven_cards, os.path.join(a.aside, os.path.basename(os.path.normpath(a.proven_cards))))
        shutil.move(a.prover_manifest, os.path.join(a.aside, os.path.basename(a.prover_manifest)))
    got = shas([os.path.join(S, p['proof']['file']) for p in proven.values()])
    for p in proven.values(): assert got[os.path.join(S, p['proof']['file'])] == p['proof']['sha256'], p['id']
    finish(S, summary, proven, failed)


def refresh_public(private, public):
    """the public short cards of a test part after its private copy was packaged: the proven bound, and in the sha256 field the sha256 of
    the network, the program and the proof (no proof file, program or box list), or the reason a proof failed; the public MANIFEST.sha256
    is written again (MANIFEST.json is left as it is)"""
    full = load_cards(os.path.join(private, 'cards')); short = load_cards(os.path.join(public, 'cards')); assert set(full) == set(short), 'the two copies differ'
    for tid, c in sorted(full.items()):
        digest = c['proof']['sha256'] if c.get('proof') else None
        p = dict(short[tid], proven_bound=c.get('proven_bound'), proof=dict(sha256=digest) if digest else None)
        p['sha256'] = dict(network=short[tid]['sha256']['network'], program=short[tid]['sha256']['program'], proof=digest)   # all three
        if c.get('not_proven'): p['not_proven'] = dict(reason=c['not_proven']['reason'])
        assert c['sha256']['network'] == p['sha256']['network'] and c['sha256']['program'] == p['sha256']['program'], tid
        put(os.path.join(public, 'cards', tid + '.json'), json.dumps(p, indent=1))
    files = sorted(os.path.relpath(os.path.join(d, f), public) for d, _, fs in os.walk(public) for f in fs if f != 'MANIFEST.sha256')
    put(os.path.join(public, 'MANIFEST.sha256'), ''.join(f'{sha(os.path.join(public, f))}  {f}\n' for f in files))
    print(json.dumps(dict(public=public, cards=len(full), proven=sum(1 for c in full.values() if c.get('proof')), manifest_sha256=sha(os.path.join(public, 'MANIFEST.sha256')))))


def update(a):
    S, U = a.set, a.update
    bad = verify_manifest(os.path.join(U, 'MANIFEST_PROOFS.sha256')); assert not bad, f'the handover manifest does not verify: {bad[:5]}'
    cards = load_cards(a.candidate_cards); cur = load_cards(os.path.join(S, 'cards')); assert set(cards) == set(cur), 'the generator cards must match the split'
    new = load_cards(os.path.join(U, 'cards_proven')); details = json.load(open(a.details)) if a.details else {}
    _SHA.update(shas([os.path.join(U, p['proof']['file']) for p in new.values()]))
    for cid, p in new.items(): check_proven(p, cards[cid], U)
    before = {r['id']: r for r in map(json.loads, open(os.path.join(S, 'not_proven.jsonl')))}
    after = {r['id']: r for r in map(json.loads, open(os.path.join(U, 'not_proven.jsonl')))}
    assert set(after) == set(before) - set(new), 'only entries proven now may leave the not proven list'
    assert all(after[i] == before[i] for i in after), 'the handover changes records of entries that stay not proven'
    assert set(details) <= set(after), 'shorter details are only for entries that stay not proven'
    failed = {i: dict(r, detail=details.get(i, r['detail'])) for i, r in after.items()}
    proven = {i: c for i, c in cur.items() if c.get('proof') and i not in new}; proven.update(new)
    assert not set(proven) & set(failed) and set(proven) | set(failed) == set(cards), 'proven and not proven entries must split the entries'
    summary = summarize(cards, proven, failed)
    os.makedirs(a.aside, exist_ok=True)                          # from here on the split's folder changes
    for sub in ('cards', 'proofs'): os.makedirs(os.path.join(a.aside, sub), exist_ok=True)
    for i in sorted(set(new) | set(details)): shutil.copyfile(os.path.join(S, 'cards', i + '.json'), os.path.join(a.aside, 'cards', i + '.json'))
    for i in sorted(new):
        if os.path.isdir(os.path.join(S, 'proofs', i)): shutil.copytree(os.path.join(S, 'proofs', i), os.path.join(a.aside, 'proofs', i))
    for f in ('not_proven.jsonl', 'MANIFEST.sha256', 'PROOFS.json'): shutil.copyfile(os.path.join(S, f), os.path.join(a.aside, f))
    for i in sorted(new):
        dst = os.path.join(S, 'proofs', i); os.makedirs(dst, exist_ok=True)
        assert set(os.listdir(dst)) <= set(os.listdir(os.path.join(U, 'proofs', i))), i     # no stale file stays behind
        for f in sorted(os.listdir(os.path.join(U, 'proofs', i))):
            tmp = os.path.join(dst, '.' + f + '.part'); shutil.copyfile(os.path.join(U, 'proofs', i, f), tmp); os.replace(tmp, os.path.join(dst, f))
        put(os.path.join(S, 'cards', i + '.json'), json.dumps(new[i], indent=1))
    for i in sorted(failed): put(os.path.join(S, 'cards', i + '.json'), json.dumps(failed_card(cards[i], failed[i]), indent=1))
    put(os.path.join(S, 'not_proven.jsonl'), ''.join(json.dumps(failed[r['id']]) + '\n' for r in map(json.loads, open(os.path.join(U, 'not_proven.jsonl')))))
    got = shas([os.path.join(S, p['proof']['file']) for p in proven.values()])
    for p in proven.values(): assert got[os.path.join(S, p['proof']['file'])] == p['proof']['sha256'], p['id']
    finish(S, summary, proven, failed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True); ap.add_argument('--aside', required=True); ap.add_argument('--candidate-cards', default='')
    ap.add_argument('--proven-cards'); ap.add_argument('--not-proven'); ap.add_argument('--prover-manifest'); ap.add_argument('--update'); ap.add_argument('--details')
    ap.add_argument('--handover'); ap.add_argument('--public', help='a test part: its public folder, whose short cards are filled in after the packaging')
    a = ap.parse_args()
    if a.update: assert a.candidate_cards, '--update needs --candidate-cards'; update(a)
    else: assert a.handover or (a.proven_cards and a.not_proven and a.prover_manifest); full(a)
    if a.public: refresh_public(a.set, a.public)


if __name__ == '__main__':
    main()
