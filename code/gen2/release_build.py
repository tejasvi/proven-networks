"""The release of the proven set (PLAN_SET_ADD2 section 5 and the release checklist), built locally into one folder; nothing is uploaded.

    python3 release_build.py --out DIR --part NAME=FOLDER .. [--part NAME=PUBLIC_FOLDER,private=PRIVATE_FOLDER ..] --check DIR --score DIR
        --pub-code DIR --starter-from NAME [--starter-example ID] --licences APACHE_TXT CC_BY_TXT [--only COMPONENT ..] [--shapes SHAPE ..]

A part with a private folder is a test part: its programs and proofs stay unpublished, its public short cards carry the proven bound
and the proof's sha256 (set_package.py --public). Every card goes out as released (release_pack.release_card): the text of
undecided_boxes.meaning is replaced by release_pack.MEANING and every other byte stays as made.
Components (--only; all by default, in this order; each can run as its own job):
    parts       parts/<name>.tar.gz: the part's proven entries (networks, cards, programs; test parts: networks and short cards), its
                MANIFEST.json without the seed ranges of the development and test splits, PROOFS.json, and a MANIFEST.sha256 of the files;
                the sha256 the cards carry are checked against the network and program files (test parts: the private ones)
    proofs      proofs/proofs_<part>_<shape>.tar.gz, or _part<k> when one archive would pass 2 GB: the proofs of the proven entries of
                every part but the test parts, one archive per part and shape; unpacked in the release folder beside the parts they give
                <name>/proofs/<id>/...; proofs/PROOF_ARCHIVES_<shape>.json lists the archives of a shape and their entries (--shapes:
                some shapes only); every archive is read back unless --no-readback
    verify      read the proof archives back (their Proof.lean files against the sha256 in the cards), as a job of its own
    not_proven  tested_not_proven.tar.gz with the entries whose proof failed, published apart (test parts: networks and short cards),
                and tested_not_proven.jsonl (part, id, shape, d, kind, the reason and the cause; not for test parts: rule kind, detail,
                CPU seconds). The cause is the prover's; records written before the prover gave causes get the cause their reason and
                detail name unambiguously (CAUSES), else null
    starter     starter.tar.gz: 100 proven entries of one part in the large run's mix, with proofs, the checker, the scorer and a
                walk-through of about ten minutes (release_pack.starter)
    cards       read every card back out of the parts, tested_not_proven and the starter: byte for byte the card in the set's folder
                except the text of undecided_boxes.meaning, which must read release_pack.MEANING; every part's and the starter's
                cards all present; the sha256 the cards carry against the network, program and proof files in the same archive; for
                every card with a box list, the boxes' shares times their volumes add up to share_given_up (release_pack.check_box_shares)
    code        code.tar.gz: the generators, the leak checks, the packaging and release tools, the checker, the scorer and (--prover DIR) the
                published prover, prove6.py and the modules it imports, unchanged
    baselines   baselines.tar.gz (--baselines DIR): the folder of the paper's baselines as it stands (prompt, API client and runners with
                their settings from the environment, aggregate score tables), unpacked as baselines/, with a MANIFEST.sha256
    docs        README.md, LICENSE (Apache-2.0: the code) and LICENSE-DATA (CC BY 4.0: the data)
    manifest    proofs/PROOF_ARCHIVES.json (the shapes merged) and RELEASE_MANIFEST.sha256 over every file of the release
Archives: tar (ustar), members in name order, times and owners zero, compressed at level 6 by pigz -n (gzip where pigz is missing)
without a file name or time; the same inputs and tools give the same bytes.
"""
import argparse, collections, concurrent.futures, glob, hashlib, json, os, re, shutil, sys, textwrap

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, HERE)
import release_pack   # noqa: E402

COMPONENTS = ['parts', 'proofs', 'verify', 'not_proven', 'starter', 'cards', 'code', 'baselines', 'docs', 'manifest']
SHAPES = ['none', '4', '8', '16', '32x32', '24x24x24', '100x100']
LIMIT = release_pack.LIMIT
sha = release_pack.sha
# The prover's causes of a failed proof, with the reason and the detail text that name each one; a record written before the prover
# gave causes gets the one cause its reason and detail match, or none (null) when they name none of them
CAUSES = [('CPU cap', 'timeout', r'stopped at the CPU cap of [0-9.]+ CPU-hours'),
          ('box-search limit (boxes)', 'timeout', r'box search limit \(boxes\)'),
          ('box-search depth limit', 'timeout', r'box search limit \(depth\)'),
          ('box-search time limit', 'timeout', r'box search limit \(time\)'),
          ('Lean rejected box files: a box claim evaluates to false (decide)', 'other',
           r'Lean rejected [0-9]+ of [0-9]+ box files: in \S+ the box claim evaluates to false \(decide\)(, .*)?')]


def cause_of(r):
    """a not-proven record's cause: the prover's, or the one cause of CAUSES that its reason and detail name, else None"""
    if 'cause' in r: return r['cause']
    hits = [c for c, reason, detail in CAUSES if r.get('reason') == reason and re.fullmatch(detail, r.get('detail') or '')]
    return hits[0] if len(hits) == 1 else None


def parse_parts(items):
    parts = {}
    for item in items:
        name, rest = item.split('=', 1); fields = rest.split(','); folder = fields[0]
        private = next((f.split('=', 1)[1] for f in fields[1:] if f.startswith('private=')), None)
        parts[name] = dict(folder=folder, private=private)
    return parts


def cards_of(folder): return {f[:-5]: json.load(open(os.path.join(folder, 'cards', f))) for f in sorted(os.listdir(os.path.join(folder, 'cards'))) if f.endswith('.json')}


def status(c):
    if c.get('proof'): return 'proven'
    if c.get('not_proven'): return 'not proven'
    raise SystemExit(f"entry {c['id']} has neither a proof nor a reason: package its part first")


def clean_manifest(m):
    """a part's MANIFEST.json without the seed ranges of the development and test splits and without the internal ids"""
    m = dict(m); m.pop('internal_ids', None)
    if isinstance(m.get('seeds'), dict): m['seeds'] = {k: v for k, v in m['seeds'].items() if k not in ('dev', 'test')}
    return m


def load(src): return src if isinstance(src, bytes) else release_pack.read_file(src)
def digest(src): return hashlib.sha256(src).hexdigest() if isinstance(src, bytes) else sha(src)
def mode(src): return 0o644 if isinstance(src, bytes) else release_pack.mode_of(src)


def released_card(path): return release_pack.release_card(release_pack.read_file(path))[0]


def write_archive(path, members):
    """members: [(arcname, source path or the bytes themselves)]; written in name order, the files read ahead by threads"""
    arc = release_pack.Archive(path)
    for (name, src), data in release_pack.prefetch(sorted(members, key=lambda m: m[0]), lambda m: load(m[1])): arc.add_data(data, name, mode(src))
    arc.close(); return os.path.getsize(path)


def staged(stage, name, text):
    p = os.path.join(stage, name.replace('/', '__')); open(p, 'w').write(text); return p


def build_parts(a, parts, stage):
    os.makedirs(os.path.join(a.out, 'parts'), exist_ok=True); rep = {}
    for name, p in parts.items():
        F = p['folder']; C = cards_of(F); test = bool(p['private']); ids = sorted(i for i, c in C.items() if status(c) == 'proven')
        files = [(f'{name}/networks/{i}.safetensors', os.path.join(F, 'networks', i + '.safetensors')) for i in ids]
        files += [(f'{name}/cards/{i}.json', released_card(os.path.join(F, 'cards', i + '.json'))) for i in ids]
        if not test: files += [(f'{name}/programs/{i}.py', os.path.join(F, 'programs', i + '.py')) for i in ids]
        files.append((f'{name}/MANIFEST.json', staged(stage, f'{name}/MANIFEST.json', json.dumps(clean_manifest(json.load(open(os.path.join(F, 'MANIFEST.json')))), indent=1))))
        if os.path.exists(os.path.join(F, 'PROOFS.json')): files.append((f'{name}/PROOFS.json', os.path.join(F, 'PROOFS.json')))
        D = {arc: digest(src) for arc, src in files}
        for i in ids:                   # the sha256 each card carries, against the files it names (the proofs: the proofs component)
            s = C[i]['sha256']; assert s['network'] == D[f'{name}/networks/{i}.safetensors'], f'{name}/{i}: network'
            if not test: assert s['program'] == D[f'{name}/programs/{i}.py'], f'{name}/{i}: program'
            else:
                P = p['private']; full = json.load(open(os.path.join(P, 'cards', i + '.json')))
                assert s['program'] == sha(os.path.join(P, 'programs', i + '.py')) == full['sha256']['program'], f'{name}/{i}: program'
                assert s['proof'] == C[i]['proof']['sha256'] == full['proof']['sha256'], f'{name}/{i}: proof'
        man = ''.join(f'{D[arc]}  {arc[len(name) + 1:]}\n' for arc in sorted(D))
        files.append((f'{name}/MANIFEST.sha256', staged(stage, f'{name}/MANIFEST.sha256', man)))
        size = write_archive(os.path.join(a.out, 'parts', f'{name}.tar.gz'), files)
        rep[name] = dict(entries=len(ids), test_part=test, bytes=size, manifest_sha256=hashlib.sha256(man.encode()).hexdigest())
        print(json.dumps(dict(part=name, **rep[name])), flush=True)
    return rep


def build_proofs(a, parts):
    """the proofs of the proven entries of every part but the test parts, one archive per part and shape (proofs_<part>_<shape>.tar.gz,
    or _part<k> when one archive would pass the limit), so that a reader can take one part; PROOF_ARCHIVES_<shape>.json lists them"""
    O = os.path.join(a.out, 'proofs'); os.makedirs(O, exist_ok=True)
    by = collections.defaultdict(list)
    for name, p in parts.items():
        if p['private']: continue
        for i, c in cards_of(p['folder']).items():
            if status(c) == 'proven': by[(name, c['shape'])].append((name, i, c['proof']['sha256'], p['folder']))
    read = lambda e: [(f, release_pack.read_file(f)) for f in sorted(glob.glob(os.path.join(e[3], 'proofs', e[1], '*')))]
    for shape in (a.shapes or SHAPES):
        index = []
        for name in parts:
            items = sorted(by.get((name, shape), []))
            if not items: continue
            group, arc = [], None
            for (_, i, digest, F), files in release_pack.prefetch(items, read):
                bound = sum(len(b) + 1024 for _, b in files)
                if arc is not None and arc.tell() + bound + release_pack.MARGIN > a.limit: close_archive(arc, group); arc = None
                if arc is None:
                    arc = release_pack.Archive(os.path.join(O, f'proofs_{name}_{shape}_part{len(group) + 1}.tar.gz'))
                    group.append(dict(archive=os.path.basename(arc.path), part=name, shape=shape, entries=[]))
                for f, b in files: arc.add_data(b, f'{name}/proofs/{i}/{os.path.basename(f)}', release_pack.mode_of(f))
                group[-1]['entries'].append(f'{name}/{i}')
            close_archive(arc, group)
            if len(group) == 1:
                new = os.path.join(O, f'proofs_{name}_{shape}.tar.gz'); os.replace(os.path.join(O, group[0]['archive']), new); group[0]['archive'] = os.path.basename(new)
            digests = {f'{n}/{i}': d for n, i, d, F in items}
            for x in group: x['proofs'] = {e: digests[e] for e in x['entries']}
            index += group
        if not index: continue
        if not a.no_readback: verify_shape(O, index)
        json.dump(index, open(os.path.join(O, f'PROOF_ARCHIVES_{shape}.json'), 'w'), indent=1)
        for x in index: print(json.dumps(dict(archive=x['archive'], entries=len(x['entries']), bytes=x['bytes'])), flush=True)


def close_archive(arc, group):
    arc.close(); group[-1].update(bytes=os.path.getsize(arc.path), sha256=sha(arc.path))


def verify_shape(O, index):
    """read every archive of a shape back: its Proof.lean files must have the sha256 written in the cards"""
    for x in index:
        assert x['bytes'] <= LIMIT, x['archive']; seen = {}
        with release_pack.read_archive(os.path.join(O, x['archive'])) as tf:
            for m in tf:
                q = m.name.split('/')
                if q[-1] == 'Proof.lean': seen[f'{q[0]}/{q[2]}'] = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
        assert seen == x['proofs'], f"the proofs in {x['archive']} differ from the cards"
        print(json.dumps(dict(archive=x['archive'], read_back=len(seen))), flush=True)


def build_verify(a):
    O = os.path.join(a.out, 'proofs')
    for shape in (a.shapes or SHAPES):
        f = os.path.join(O, f'PROOF_ARCHIVES_{shape}.json')
        if os.path.exists(f): verify_shape(O, json.load(open(f)))


def not_proven_records(p):
    """(id, card, full not-proven record) of a part's entries whose proof failed; a test part's full records are in its private cards"""
    for i, c in cards_of(p['folder']).items():
        if status(c) != 'not proven': continue
        r = json.load(open(os.path.join(p['private'], 'cards', i + '.json')))['not_proven'] if p['private'] else c['not_proven']
        assert r['reason'] == c['not_proven']['reason'], i
        yield i, c, r


def build_not_proven(a, parts):
    files, lines, source = [], [], collections.Counter()
    for name, p in parts.items():
        F = p['folder']; test = bool(p['private'])
        for i, c, r in not_proven_records(p):
            files += [(f'{name}/networks/{i}.safetensors', os.path.join(F, 'networks', i + '.safetensors')), (f'{name}/cards/{i}.json', released_card(os.path.join(F, 'cards', i + '.json')))]
            if not test: files.append((f'{name}/programs/{i}.py', os.path.join(F, 'programs', i + '.py')))
            cause = cause_of(r); source['from the prover' if 'cause' in r else 'from reason and detail' if cause else 'null'] += 1
            line = dict(part=name, id=i, shape=c['shape'], d=c['d'], kind=c['kind'], reason=r['reason'], cause=cause)
            if not test: line.update(rule_kind=c['rule_kind'], detail=r.get('detail'), cpu_sec=r.get('cpu_sec'))
            lines.append(line)
    lines.sort(key=lambda x: (x['part'], x['id'])); open(os.path.join(a.out, 'tested_not_proven.jsonl'), 'w').write(''.join(json.dumps(x) + '\n' for x in lines))
    size = write_archive(os.path.join(a.out, 'tested_not_proven.tar.gz'), files) if files else 0
    print(json.dumps(dict(not_proven=len(lines), by_reason=dict(collections.Counter(x['reason'] for x in lines)),
                          by_cause=dict(collections.Counter(x['cause'] for x in lines)), cause_source=dict(source), bytes=size)), flush=True)


def build_starter(a, parts, stage):
    F = parts[a.starter_from]['folder']; out = os.path.join(stage, 'starter')
    release_pack.starter(argparse.Namespace(set=F, out=out, check=a.check, score=a.score, n=100, d_split='60/40', example=a.starter_example))
    shutil.move(os.path.join(stage, 'starter.tar.gz'), os.path.join(a.out, 'starter.tar.gz'))


def archive_members(path):
    """{name: bytes} for the cards and manifests of an archive, {name: sha256} for its other files"""
    out = {}
    with release_pack.read_archive(path) as tf:
        for m in tf:
            if not m.isfile(): continue
            b = tf.extractfile(m).read()
            out[m.name] = b if '/cards/' in m.name or m.name.endswith('MANIFEST.sha256') else hashlib.sha256(b).hexdigest()
    return out


def check_manifest(A, top):
    """the MANIFEST.sha256 at top/ lists every other file under top/ with its sha256"""
    listed = {f: d for d, f in (ln.split('  ', 1) for ln in A[f'{top}/MANIFEST.sha256'].decode().splitlines())}
    files = {n[len(top) + 1:] for n in A if n.startswith(top + '/') and n != f'{top}/MANIFEST.sha256'}
    assert set(listed) == files, f'{top}/MANIFEST.sha256 does not list the files'
    for f, d in listed.items(): assert d == (hashlib.sha256(A[f'{top}/{f}']).hexdigest() if isinstance(A[f'{top}/{f}'], bytes) else A[f'{top}/{f}']), f'{top}/{f}'


def check_cards(label, A, root, cards, want, olds, shares, programs, proofs=False):
    """the cards under root/cards/ of an archive against the cards of the set's folder ({id: path}): byte for byte, except that the
    text of undecided_boxes.meaning reads release_pack.MEANING; the sha256 they carry against the files under root/ of the archive;
    the box lists of the cards that carry MEANING are collected in shares ({box list: what check_box_shares needs of the card}) and
    checked by build_cards"""
    got = {n[len(root) + 7:-5] for n in A if n.startswith(root + '/cards/')}
    assert (got == want) if want is not None else (got <= set(cards)), f'{label}: {len(got)} cards'
    assert programs or not any(n.startswith(f'{root}/programs/') for n in A), f'{label}: programs of a test part'
    new = json.dumps(release_pack.MEANING).encode(); k = 0
    for i in sorted(got):
        rel = A[f'{root}/cards/{i}.json']; orig = release_pack.read_file(cards[i]); box = json.loads(orig).get('undecided_boxes')
        if isinstance(box, dict) and 'meaning' in box and box['meaning'] != release_pack.MEANING:
            lit = json.dumps(box['meaning']).encode(); at = orig.find(lit)
            assert orig.count(lit) == 1 and rel == orig[:at] + new + orig[at + len(lit):], f'{label}/{i}: more than the meaning changed'
            olds[box['meaning']] += 1; k += 1
        else: assert rel == orig, f'{label}/{i}: changed'
        c = json.loads(rel); s = c['sha256']
        assert s['network'] == A[f'{root}/networks/{i}.safetensors'], f'{label}/{i}: network'
        if programs: assert s['program'] == A[f'{root}/programs/{i}.py'], f'{label}/{i}: program'
        if proofs: assert c['proof']['sha256'] == A[f'{root}/proofs/{i}/Proof.lean'], f'{label}/{i}: proof'
        ub = c.get('undecided_boxes')
        if isinstance(ub, dict) and ub.get('meaning') == release_pack.MEANING:         # the text speaks of the box shares: check them
            path = os.path.join(os.path.dirname(os.path.dirname(cards[i])), ub['file'])
            shares.setdefault(path, dict(id=c['id'], d=c['d'], proven_bound=c['proven_bound'], undecided_boxes=ub))
            if proofs: assert A[f"{root}/{ub['file']}"] == sha(path), f'{label}/{i}: box list'
    return dict(archive=label, cards=len(got), meaning_rewritten=k, unchanged=len(got) - k)


def build_cards(a, parts):
    olds = collections.Counter(); shares = {}; rows = []; nots = collections.defaultdict(set)
    for name, p in parts.items():
        F = p['folder']; C = cards_of(F); paths = {i: os.path.join(F, 'cards', i + '.json') for i in C}
        A = archive_members(os.path.join(a.out, 'parts', f'{name}.tar.gz')); check_manifest(A, name)
        rows.append(check_cards(f'parts/{name}.tar.gz', A, name, paths, {i for i, c in C.items() if status(c) == 'proven'}, olds, shares, not p['private']))
        nots[name] = {i for i, c in C.items() if status(c) == 'not proven'}
    f = os.path.join(a.out, 'tested_not_proven.tar.gz')
    if os.path.exists(f):
        A = archive_members(f)
        for name, p in parts.items():
            if nots[name]:
                rows.append(check_cards(f'tested_not_proven.tar.gz {name}', {n: v for n, v in A.items() if n.startswith(name + '/')}, name,
                                        {i: os.path.join(p['folder'], 'cards', i + '.json') for i in nots[name]}, nots[name], olds, shares, not p['private']))
        assert sum(r['cards'] for r in rows if r['archive'].startswith('tested_')) == sum(len(v) for v in nots.values()) == sum(1 for n in A if '/cards/' in n)
    f = os.path.join(a.out, 'starter.tar.gz')
    if os.path.exists(f):
        F = parts[a.starter_from]['folder']; A = archive_members(f); check_manifest(A, 'starter')
        rows.append(check_cards('starter.tar.gz', A, 'starter/entries', {i: os.path.join(F, 'cards', i + '.json') for i, c in cards_of(F).items() if status(c) == 'proven'},
                                None, olds, shares, True, proofs=True))
        assert rows[-1]['cards'] == 100, 'the starter holds 100 entries'
    for r in rows: print(json.dumps(r), flush=True)
    with concurrent.futures.ProcessPoolExecutor(3) as ex:                   # the box lists, three at a time (the largest hold 0.5 M boxes)
        rels = list(ex.map(release_pack.check_box_file, shares.items(), chunksize=4))
    print(json.dumps(dict(cards=sum(r['cards'] for r in rows), meaning_rewritten=sum(r['meaning_rewritten'] for r in rows), old_texts=dict(olds),
                          all_else_byte_identical=True, carried_sha256_match=True, box_lists_checked=len(rels),
                          box_shares_worst_relative_difference=max(rels, default=0.0))), flush=True)


PROVER = ('prove6.py', 'certify5.py', 'leangen5.py', 'leanprep4.py', 'translate.py', 'reading2.py', 'reading.py', 'netlib.py')   # prove6.py and what it imports
DRIVER = (('prove_pilot.py', 'prove_pilot_large_v1.py'), ('rewrite_index.py', 'rewrite_index.py'))   # the set's driver: (name, file)


def build_code(a, stage):
    skip = lambda f: '__pycache__' in f or f.endswith(('.pyc', '.part')) or os.path.basename(f) in ('env.sh', 'paths.sh')
    files = []
    for sub in ('gen', 'gen2', 'judge', 'leak'):
        files += [(f'code/{sub}/{os.path.basename(f)}', f) for f in sorted(glob.glob(os.path.join(CODE, sub, '*.py')))]
    files.append(('code/fmt.py', os.path.join(CODE, 'fmt.py'))); files.append(('code/pub/rewrite_index.py', os.path.join(a.pub_code, 'rewrite_index.py')))
    for root, label in ((a.check, 'check'), (a.score, 'score')):
        for d, dirs, fs in os.walk(root):
            dirs[:] = [x for x in dirs if x not in ('__pycache__', 'lib', 'offline', '.lake')]
            files += [(f'{label}/' + os.path.relpath(os.path.join(d, f), root), os.path.join(d, f)) for f in fs if not skip(os.path.join(d, f))]
    if a.prover: files += [(f'prover/{f}', os.path.join(a.prover, f)) for f in PROVER]       # the published prover, unchanged
    if a.prover_driver: files += [(f'prover/{name}', os.path.join(a.prover_driver, src)) for name, src in DRIVER]   # as it ran
    files += [(f'prover/{os.path.basename(f)}', f) for f in sorted(glob.glob(os.path.join(CODE, 'prover', '*.py')))]   # net_json, entry_folder
    files.append(('LICENSE', a.licences[0]))
    size = write_archive(os.path.join(a.out, 'code.tar.gz'), files); print(json.dumps(dict(code_files=len(files), bytes=size)), flush=True)


def build_baselines(a):
    if not a.baselines: print('no baselines folder given'); return
    B = a.baselines; rel = sorted(os.path.relpath(os.path.join(d, f), B) for d, _, fs in os.walk(B) for f in fs if '__pycache__' not in d)
    files = [(f'baselines/{r}', os.path.join(B, r)) for r in rel]
    man = ''.join(f'{sha(src)}  {arc[len("baselines/"):]}\n' for arc, src in files)
    files.append(('baselines/MANIFEST.sha256', man.encode()))
    size = write_archive(os.path.join(a.out, 'baselines.tar.gz'), files)
    print(json.dumps(dict(baselines_files=len(rel), bytes=size, manifest_sha256=hashlib.sha256(man.encode()).hexdigest())), flush=True)


def readme_template():
    """the README's text with the fields {contents}, {starter_mb} and {failed} (prose, kept apart from the settings of the code)"""
    return """# Proven Networks: trained networks with proven programs

## Start here
starter.tar.gz ({starter_mb} MB) holds 100 entries in the large run's mix of shapes, kinds and input dimensions (60% d = 2 and 40% d = 3 in
every shape), their proofs, the two commands (check/check_entry.sh checks one entry's proof, score/score.py scores a reader's programs)
and a walk-through of about ten minutes. Unpack it and run python3 score/test_inputs.py first: it must end with ALL PASS.

Requirements: Linux with systemd and sudo (for the program sandbox) and Python 3 with numpy; for proofs, Lean v4.35.0 and Mathlib
(about 12 GB of disk), and PyTorch for the prover. Memory: most checks need a few GiB; the largest (100x100 at d = 3) needed more
than 40 GiB.

## What the set is
Each entry is a small trained ReLU network (d = 2 or 3 inputs in [-1, 1], 4 in the hard4 part; argmax over 2 to 6 classes or one
clipped value), a short program in plain Python, and a machine-checked Lean proof that the two agree: for argmax, the network picks the
program's class on all of the box except at most the proven share of its volume (any float32 evaluation, inputs rounded); for a value
network, |program(x) - clip(network(x))| <= eps at every point. Each card states its proven bound.

## Contents
{contents}

Unpack a part and its proof archives (proofs/proofs_<part>_*.tar.gz) in one folder: the proofs land beside the part as
<part>/proofs/<id>/. The test parts publish networks and short cards only; their programs and proofs are kept back, and their cards give
the proven bound and the sha256 of the program and of the proof. Entries whose proof failed are published apart, with the reason and
the cause, in tested_not_proven.

## The files of a part
    <part>/networks/<id>.safetensors   the network: float32 weights, tensors layers.<i>.weight [out, in] and layers.<i>.bias;
                                       metadata sizes, kind (argmax or value), domain and, for value networks, clamp
    <part>/programs/<id>.py            the reference program, def program(x): in plain Python (not in the test parts)
    <part>/cards/<id>.json             the card: seed, generator, rule kind, shape, d, kind, classes, training record, the sampled
                                       check, the proven bound, the proof's record and the sha256 of network, program and proof; for
                                       argmax, undecided_boxes lists the boxes the proof search could not decide, with the share of
                                       each that the search gave up (the test parts: short cards with shape, sizes, d, kind, classes,
                                       the proven bound and the three sha256; the main test part's also give program_constants, the
                                       number of numeric constants of the withheld program, counted as the published rules count them)
    <part>/proofs/<id>/Proof.lean      the proof (from the proof archives); undecided.json (argmax): those boxes
    <part>/MANIFEST.json, PROOFS.json  how the part was composed, and its proof counts, bounds and costs
    <part>/MANIFEST.sha256             sha256 of the part's files

One field of the released cards differs from the cards as made: the text of undecided_boxes.meaning. The cards were made with a text
saying that outside the boxes network and program are proven equal, which says more than the theorem. In every card it is replaced by
a text that says what the list is: the boxes the proof search could not decide, each with the share of it the search gave up, as
floating-point estimates. The proof certifies only the total (network and program differ on at most proven_bound of the input cube);
the boxes show where the search placed that volume and are not a separately verified statement. As a consistency check of the
search's numbers, the build checked for every card that the boxes' shares times their volumes (as shares of the input box) add up to
share_given_up. Every other byte of the cards is as made, and the sha256 digests they carry are unchanged.

## Entries whose proof failed
{failed}

## Scoring a reader
The answers of the test parts (their programs and proofs) are withheld so that published scores stay comparable; a fresh test set drawn
with seeds of your own measures the same. To score a reader offline, draw the fresh set with the public generator in code.tar.gz, let
the reader write a program for each network, then score and prove the programs. From the folder where code.tar.gz is unpacked, with
EMPTY an empty folder (the earlier study's reference sets, against which the near-copy screen tests, are not in this release, so the
screen tests against nothing) and PR_SANDBOX_PY a folder that holds numpy alone (as for the scorer):

    python3 code/gen2/set_make.py gen1 --split test --start 0 --count 42 --workers 12 --out fresh/gen1 --secret fresh/secret.json --create-secret
    python3 code/gen2/set_make.py gen2 --split test --first 0 --count 25 --threads 12 --out fresh/gen2 --secret fresh/secret.json
    PR_SANDBOX_PY=DIR python3 code/gen2/set_make.py check --split test --gen1 fresh/gen1 --gen2 fresh/gen2 --out fresh/checked.jsonl \\
        --pub-code code/pub --eval-code score/judge --bench EMPTY --t1 EMPTY --heldout EMPTY --workers 16
    python3 code/gen2/set_make.py select --test fresh/checked.jsonl --d-split 60/40 --target-test 60 --target-train 0 --target-dev 0 \\
        --target-hard4 0 --out fresh/selection.json
    PR_SANDBOX_PY=DIR python3 code/gen2/set_make.py write --split test --selection fresh/selection.json --checked fresh/checked.jsonl \\
        --out fresh/test_public --private fresh/test_private
    python3 score/score.py fresh/test_public REPLIES.jsonl --private fresh/test_private

select takes at most its target, in the large run's mix of shapes and input dimensions: where the candidates do not fill a stratum it
takes fewer (short_of_target counts the gap), and a small target can round every stratum's share down to nothing (in a test of these
commands, a target of 60 gave 59 entries and a target of 4 none).

Then prove the programs with the prover in code.tar.gz, prover/: the published prove6.py, named on every card (byte-identical to
code/prove6.py of the earlier release, doi:10.5281/zenodo.25787977; sha256
540ae0300262b5146efddb12bd9456349c608a6b93e606da64cf706c4973c799), the modules it imports (certify5.py, leangen5.py, leanprep4.py,
translate.py, reading2.py, reading.py and netlib.py, all byte-identical to the earlier release's), and the driver that made the set's
proofs, prove_pilot.py with rewrite_index.py, as it ran (sha256 89ef822e24315b567063c82bf8e67479bbee21c31119eefdac0a0b41533584a6).
The driver's docstring says that outside the undecided boxes network and program are proven equal; that says more than the theorem,
which certifies only the total, so read the cards' undecided_boxes.meaning instead. For one network ID of a part PART and a program
file PROGRAM, from the folder where code.tar.gz is unpacked, once check/ is set up (check/lib built):

    python3 prover/net_json.py PART/networks/ID.safetensors --out nets
    XDG_RUNTIME_DIR=/run/user/$(id -u) PR_NETS=$PWD/nets PR_GEN=$PWD/gen PR_LIB5=$PWD/check/lib PUB_PROVER=$PWD/prover \\
        PUB_CPU_CAP=14400 PUB_MAX_LEAVES=3000000 python3 prover/prove_pilot.py ID PROGRAM PART/cards/ID.json out/ID
    python3 prover/entry_folder.py out/ID PART/networks/ID.safetensors
    bash check/check_entry.sh out/ID

net_json.py writes the network as the prover reads it (nets/ID.json, the earlier release's network format) with exactly the same
float32 values. The driver proves 1/100 first and then climbs the ladder of tighter bounds that every card's bound_rule gives,
starting from the card's sampled estimate (with a card file that holds an empty JSON object it proves 1/100 alone), within the CPU
cap PUB_CPU_CAP (seconds) and the box-search limit PUB_MAX_LEAVES. The set used the budgets on its cards (proof.runs: cpu_cap and
max_leaves): 4 CPU-hours and 3 million boxes for argmax networks with hidden layers, 2 CPU-hours at d = 4, otherwise 2 CPU-hours and
1.5 million. It writes out/ID/Proof.lean, undecided.json (argmax), modules.tar.gz and record.json (every attempt, the proven bound
and the program as proven: the program, or its loop form when the translator refuses list.index). entry_folder.py adds card.json,
network.safetensors and program.py beside the proof, and check_entry.sh then checks it as it checks the set's entries. prove6.py
alone, python3 prover/prove6.py ID PROGRAM [TAG] with the same PR_ settings, proves 1/100 and prints its record, leaving the Lean
modules in PR_GEN. Both need numpy, scipy and PyTorch, systemd-run for the Lean jobs (hence XDG_RUNTIME_DIR), the library compiled
into check/lib by check/build_library.sh, and the Lean toolchain and the compiled Mathlib packages at
/opt/study/leanprover--lean4---v4.35.0 and /opt/study/packages, the paths prove6.py names (a link /opt/study to the folder that holds
both does), with /opt/study/slots writable. Other settings: PR_JOBS (Lean jobs at once, default 24), PR_LEAN_GB (memory of one Lean
job, default 24 GiB), PUB_DEADLINE (a unix time to stop at) and PUB_TAG_PREFIX (distinct Lean module names for a second program of the
same network).

## The proof checker without network access
check/setup.sh downloads Lean v4.35.0 and Mathlib. Without network access there are two ways. check/setup_offline.sh BUNDLE.tar.zst
takes a bundle that the release does not ship: it must hold the toolchain folder leanprover--lean4---v4.35.0 (with bin/lean and
bin/leanchecker) and a folder packages with the compiled Mathlib packages mathlib, batteries, aesop, Qq, proofwidgets, plausible,
LeanSearchClient, importGraph and Cli (each with its .lake/build/lib/lean), at the versions pinned in check/lean (lean-toolchain and
mathlib-lake-manifest.json). Or, when Lean v4.35.0 and that Mathlib are installed already, write check/paths.sh with two lines,
TOOLCHAIN=/path/to/leanprover--lean4---v4.35.0 and PACKAGES=/path/to/packages, and run bash check/build_library.sh: it compiles the
published library (check/lean/PR) into check/lib and writes check/env.sh (LEAN, LEANCHECKER and LEAN_PATH_BASE), which
check/check_entry.sh reads.

## Check the files
    sha256sum -c RELEASE_MANIFEST.sha256        (every file of the release)
Inside every part, MANIFEST.sha256 lists the part's files.

## Citation and code
The data: doi:10.5281/zenodo.25858387. The paper: doi:10.5281/zenodo.25858389. The code: https://github.com/tejasvi/proven-networks.

## Licences
The data (networks, programs, cards, proofs) is under CC BY 4.0 (LICENSE-DATA); the code (code.tar.gz, the checker and the scorer in the
starter) is under Apache-2.0 (LICENSE).

## Archives
tar (ustar) with members in name order, times and owners zero, compressed at level 6 by pigz -n without a file name or time; the
same inputs and tools give the same bytes. Any gzip reader unpacks them.
"""


def build_docs(a, parts):
    shutil.copyfile(a.licences[0], os.path.join(a.out, 'LICENSE')); shutil.copyfile(a.licences[1], os.path.join(a.out, 'LICENSE-DATA'))
    rows = []
    for name, p in parts.items():
        C = cards_of(p['folder']); n = sum(1 for c in C.values() if status(c) == 'proven')
        rows.append(f"- parts/{name}.tar.gz: {n} proven entries" + (' (test part: networks and short cards)' if p['private'] else ''))
    rows += ['- proofs/: the proofs, one archive per part and shape (proofs_<part>_<shape>.tar.gz; _part<k> where one archive would pass 2 GB);',
             '  PROOF_ARCHIVES.json lists the entries of each',
             '- tested_not_proven.tar.gz and tested_not_proven.jsonl: entries whose proof failed, with the reason and the cause',
             '- starter.tar.gz: see Start here',
             '- baselines.tar.gz (unpacks to baselines/): what the paper\'s baselines used and scored: the frontier models\' prompt as used',
             "  (paper 2's published prompt code, unchanged, with the template and an example), the API client and the runner scripts, whose",
             '  private settings (cloud project, region, folders) are placeholders read from environment variables, listed at the top of',
             '  each file, and the aggregate score tables of every baseline (counts and shares only; no test entry is named);',
             '  baselines/README.md describes each file',
             '- code.tar.gz: the generators, the leak checks, the packaging and release tools, the proof checker (check/), the scorers (score/)',
             "  and the published prover (prover/), with score/test_inputs.py, the test to run first (it fails when a program's inputs reach it",
             '  changed)',
             '- LICENSE, LICENSE-DATA, RELEASE_MANIFEST.sha256']
    st = os.path.join(a.out, 'starter.tar.gz'); starter_mb = f'{os.path.getsize(st) / 1e6:.0f}' if os.path.exists(st) else '?'
    mapped = [name for name, p in parts.items() if any('cause' not in r for _, _, r in not_proven_records(p))]
    named = ' and '.join(mapped) if len(mapped) <= 2 else ', '.join(mapped[:-1]) + ' and ' + mapped[-1]
    failed = ('tested_not_proven.jsonl has one line per entry whose proof failed: part, id, shape, d, kind, the reason (timeout or other) '
              'and the cause, one of "' + '", "'.join(c for c, _, _ in CAUSES[:-1]) + f'" and "{CAUSES[-1][0]}", or null; the lines of the '
              "parts other than the test parts also give the rule kind, the prover's detail text and the CPU seconds. " +
              ('Every record of the prover gives the cause.' if not mapped else
               f"The prover's records of the {named} part{'s' if len(mapped) > 1 else ''} give no cause; there it is read from the reason "
               "and the detail where they name exactly one of these causes (a stop at the CPU cap, at the box search's limit on boxes, "
               "depth or time, or Lean rejecting box files because a box claim evaluates to false), and it would be null where they named "
               "none of them."))
    text = readme_template().format(contents='\n'.join(rows), starter_mb=starter_mb, failed=textwrap.fill(failed, 134, break_on_hyphens=False, break_long_words=False))
    open(os.path.join(a.out, 'README.md'), 'w').write(text)


def build_manifest(a):
    O = os.path.join(a.out, 'proofs'); merged = []
    for s in SHAPES:
        f = os.path.join(O, f'PROOF_ARCHIVES_{s}.json')
        if os.path.exists(f): merged += json.load(open(f))
    if merged: json.dump(merged, open(os.path.join(O, 'PROOF_ARCHIVES.json'), 'w'), indent=1)
    files = sorted(os.path.relpath(os.path.join(d, f), a.out) for d, _, fs in os.walk(a.out) for f in fs if f != 'RELEASE_MANIFEST.sha256')
    open(os.path.join(a.out, 'RELEASE_MANIFEST.sha256'), 'w').write(''.join(f'{sha(os.path.join(a.out, f))}  {f}\n' for f in files))
    total = sum(os.path.getsize(os.path.join(a.out, f)) for f in files)
    print(json.dumps(dict(files=len(files), bytes=total, manifest_sha256=sha(os.path.join(a.out, 'RELEASE_MANIFEST.sha256')))), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--part', nargs='+', required=True); ap.add_argument('--check', required=True)
    ap.add_argument('--score', required=True); ap.add_argument('--pub-code', required=True); ap.add_argument('--starter-from', required=True)
    ap.add_argument('--starter-example', help='an entry of the starter part that the walk-through uses as its example (added to the 100)')
    ap.add_argument('--baselines', help="the folder of the paper's baselines (prompt, client, runners, aggregate scores)")
    ap.add_argument('--prover', help='the folder of the published prover (prove6.py and the modules it imports)')
    ap.add_argument('--prover-driver', help='the folder of the driver that made the set\'s proofs (prove_pilot_large_v1.py, rewrite_index.py)')
    ap.add_argument('--licences', nargs=2, required=True); ap.add_argument('--only', nargs='*', choices=COMPONENTS)
    ap.add_argument('--shapes', nargs='*', choices=SHAPES); ap.add_argument('--limit', type=int, default=LIMIT)
    ap.add_argument('--no-readback', action='store_true', help='proofs: leave the read-back to the verify component (a job of its own)')
    a = ap.parse_args(); parts = parse_parts(a.part); os.makedirs(a.out, exist_ok=True)
    stage = a.out.rstrip('/') + '_staging'; os.makedirs(stage, exist_ok=True)
    for comp in a.only or COMPONENTS:
        {'parts': lambda: build_parts(a, parts, stage), 'proofs': lambda: build_proofs(a, parts), 'not_proven': lambda: build_not_proven(a, parts),
         'starter': lambda: build_starter(a, parts, stage), 'code': lambda: build_code(a, stage), 'docs': lambda: build_docs(a, parts),
         'manifest': lambda: build_manifest(a), 'verify': lambda: build_verify(a), 'cards': lambda: build_cards(a, parts),
         'baselines': lambda: build_baselines(a)}[comp]()


if __name__ == '__main__':
    main()
