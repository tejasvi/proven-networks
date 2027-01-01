"""Release items of the proven set (PLAN_SET_ADD2 section 5), built locally; nothing is uploaded.

    proofs   --set DIR --out DIR [--limit BYTES]   the proofs as archives of at most 2 GB, by shape: proofs_<shape>.tar.gz, or
                                                   proofs_<shape>_part<k>.tar.gz when one archive would pass the limit. Unpacked in the
                                                   set's folder they give proofs/<id>/Proof.lean (and undecided.json for argmax).
                                                   PROOF_ARCHIVES.json lists the entries of every archive, PROOF_ARCHIVES.sha256 the
                                                   archives. Every archive is read back and its proofs compared with the cards.
    starter  --set DIR --out DIR --check DIR --score DIR [--n 100]
                                                   the starter archive: n proven entries drawn in the large run's mix (set_make.select_mix),
                                                   with their proofs, the proof checker, the scorer and a walk-through of about ten
                                                   minutes (README.md); written as a folder and as starter.tar.gz. The cards go out
                                                   as released (release_card: the text of undecided_boxes.meaning rewritten)

Archives are reproducible: members in name order, times and owners zero, pigz -n (or gzip) without a file name or time.
"""
import argparse, collections, contextlib, glob, gzip, hashlib, io, json, math, os, shutil, statistics, subprocess, sys, tarfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
LIMIT = 2_000_000_000          # bytes of one archive
MARGIN = 64 * 2 ** 20          # room for what the compressor still holds when the next entry is weighed


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


class Archive:
    """a reproducible .tar.gz: ustar, members as added (callers add them in name order), times and owners zero; compressed by pigz -n -6
    when it is installed (parallel, no file name or time in the header), else by Python's gzip at level 6 without a name or time"""
    def __init__(self, path, level=6):
        self.path = path; self.raw = open(path, 'wb'); self.plain = 0; self.proc = None
        if shutil.which('pigz'):
            self.proc = subprocess.Popen(['pigz', '-n', f'-{level}', '-p', '8', '-c'], stdin=subprocess.PIPE, stdout=self.raw)
            self.tf = tarfile.open(fileobj=self.proc.stdin, mode='w|', format=tarfile.USTAR_FORMAT)
        else:
            self.gz = gzip.GzipFile(filename='', mode='wb', fileobj=self.raw, compresslevel=level, mtime=0)
            self.tf = tarfile.open(fileobj=self.gz, mode='w', format=tarfile.USTAR_FORMAT)

    def add(self, path, name):
        ti = tarfile.TarInfo(name); ti.size = os.path.getsize(path); ti.mtime = 0; ti.uid = ti.gid = 0; ti.uname = ti.gname = ''
        ti.mode = 0o755 if os.access(path, os.X_OK) and not path.endswith(('.json', '.lean', '.py', '.md', '.safetensors')) or path.endswith('.sh') else 0o644
        with open(path, 'rb') as f: self.tf.addfile(ti, f)
        self.plain += ti.size

    def add_data(self, data, name, mode=0o644):
        ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = 0; ti.uid = ti.gid = 0; ti.uname = ti.gname = ''; ti.mode = mode
        self.tf.addfile(ti, io.BytesIO(data)); self.plain += ti.size

    def tell(self):
        """compressed bytes written so far (the compressor may still hold some; callers keep a margin)"""
        self.raw.flush(); return os.fstat(self.raw.fileno()).st_size

    def close(self):
        self.tf.close()
        if self.proc:
            self.proc.stdin.close(); assert self.proc.wait() == 0, 'pigz failed'
        else: self.gz.close()
        self.raw.close()


def mode_of(path):
    return 0o755 if os.access(path, os.X_OK) and not path.endswith(('.json', '.lean', '.py', '.md', '.safetensors')) or path.endswith('.sh') else 0o644


def read_file(path):
    """a file's bytes; large files are read with large direct reads (the shared disk is limited by requests, not by bytes)"""
    if os.path.getsize(path) >= 1 << 20:
        r = subprocess.run(['dd', f'if={path}', 'bs=16M', 'iflag=direct', 'status=none'], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == os.path.getsize(path): return r.stdout
    with open(path, 'rb') as f: return f.read()


@contextlib.contextmanager
def read_archive(path):
    """a .tar.gz opened as a stream read with large direct reads (the shared disk is limited by requests, not by bytes); members in
    archive order, each readable while it is the current one"""
    p = subprocess.Popen(['dd', f'if={path}', 'bs=16M', 'iflag=direct', 'status=none'], stdout=subprocess.PIPE)
    done = False
    try:
        with tarfile.open(fileobj=p.stdout, mode='r|gz', bufsize=1 << 20) as tf: yield tf
        done = True
    finally:
        p.stdout.close(); code = p.wait()
    assert not done or code == 0, f'reading {path} failed'


def prefetch(items, fn, workers=8, ahead=24):
    """(item, fn(item)) in the order of items, with up to `ahead` items read in advance by `workers` threads"""
    import concurrent.futures as cf, collections as co
    it = iter(items); q = co.deque()
    with cf.ThreadPoolExecutor(workers) as ex:
        for x in it:
            q.append((x, ex.submit(fn, x)))
            if len(q) >= ahead: y, f = q.popleft(); yield y, f.result()
        while q: y, f = q.popleft(); yield y, f.result()


def proven_cards(set_dir):
    return [c for c in (json.load(open(f)) for f in sorted(glob.glob(os.path.join(set_dir, 'cards', '*.json')))) if c.get('proof')]


# The text of undecided_boxes.meaning in the released cards. The cards were made with a text saying that outside the boxes network and
# program are proven equal, which says more than the theorem: the proof certifies only the total undecided volume, not where it lies.
# The box list and its shares are the search's floating-point numbers; check_box_shares checks only that they agree with the card
# (the shares times the boxes' volumes add up to share_given_up), a consistency check of the search's numbers.
MEANING = ("The boxes the proof search could not decide, each with the share of it the search gave up (floating-point estimates). The "
           "proof certifies only the total: network and program differ on at most proven_bound of the input cube. These boxes show where "
           "the search placed that volume; they are not a separately verified statement.")
SHARE_TOLERANCE = 1e-9         # relative; the sums differ from share_given_up by rounding only (at most 4e-16 on the trial)


def check_box_shares(card, boxes_json):
    """the box list of an argmax card (undecided.json, parsed) against the card: as many boxes as the card counts, each inside the input
    box with a share in [0, 1], and the shares times the boxes' volumes (as shares of [-1, 1]^d) adding up to share_given_up, at most
    the proven bound; returns the relative difference of the sum"""
    ub = card['undecided_boxes']; boxes = boxes_json['boxes']; d = card['d']; g = ub['share_given_up']
    assert boxes_json['share_given_up'] == g and len(boxes) == ub['count'], f"{card['id']}: the box list differs from the card"
    assert all(len(b['lo']) == len(b['hi']) == d and 0 <= b['share'] <= 1 and all(-1 <= l <= h <= 1 for l, h in zip(b['lo'], b['hi'])) for b in boxes), card['id']
    total = math.fsum(b['share'] * math.prod(h - l for l, h in zip(b['lo'], b['hi'])) / 2 ** d for b in boxes)
    rel = abs(total - g) / g if g else (0.0 if total == 0 else math.inf)
    assert rel <= SHARE_TOLERANCE and g <= float(card['proven_bound']) * (1 + SHARE_TOLERANCE), f"{card['id']}: shares add up to {total!r}, the card says {g!r}"
    return rel


def check_box_file(item):
    """check_box_shares for (the box list's path, the card), reading the list"""
    path, card = item
    return check_box_shares(card, json.loads(read_file(path)))


def canonical(card): return json.dumps(card, sort_keys=True)


def release_card(data):
    """(the card's bytes as released, the old text or None): the text of undecided_boxes.meaning replaced by MEANING and every other
    byte unchanged. The old text must stand exactly once in the file, and the card read back must equal the original with that one
    field changed."""
    card = json.loads(data); box = card.get('undecided_boxes')
    if not isinstance(box, dict) or 'meaning' not in box or box['meaning'] == MEANING: return data, None
    old = box['meaning']
    for lit in dict.fromkeys([json.dumps(old).encode(), json.dumps(old, ensure_ascii=False).encode()]):
        key = b'"meaning": ' + lit
        if data.count(key) == 1 and data.count(lit) == 1: break
    else: raise ValueError(f"card {card.get('id')}: the text of undecided_boxes.meaning is not found exactly once")
    new = data.replace(key, b'"meaning": ' + json.dumps(MEANING).encode())
    want = json.loads(data); want['undecided_boxes']['meaning'] = MEANING
    assert canonical(json.loads(new)) == canonical(want), card.get('id')
    return new, old


def proofs(a):
    cards = proven_cards(a.set); by_shape = collections.defaultdict(list)
    for c in cards: by_shape[c['shape']].append(c)
    os.makedirs(a.out, exist_ok=True); assert not os.listdir(a.out), 'the output folder must be new or empty'
    index = []
    for shape in sorted(by_shape):
        parts, arc = [], None
        for c in sorted(by_shape[shape], key=lambda c: c['id']):
            files = sorted(glob.glob(os.path.join(a.set, 'proofs', c['id'], '*')))
            bound = sum(os.path.getsize(f) + 1024 for f in files)
            if arc is not None and arc.tell() + bound + MARGIN > a.limit: arc.close(); arc = None
            if arc is None:
                arc = Archive(os.path.join(a.out, f'proofs_{shape}_part{len(parts) + 1}.tar.gz')); parts.append(dict(archive=arc, entries=[]))
            for f in files: arc.add(f, os.path.relpath(f, a.set))
            parts[-1]['entries'].append(c['id'])
        arc.close()
        for k, p in enumerate(parts, 1):
            path = p['archive'].path
            if len(parts) == 1: os.replace(path, os.path.join(a.out, f'proofs_{shape}.tar.gz')); path = os.path.join(a.out, f'proofs_{shape}.tar.gz')
            index.append(dict(archive=os.path.basename(path), shape=shape, part=k, parts=len(parts), entries=p['entries'],
                              bytes=os.path.getsize(path), plain_bytes=p['archive'].plain, sha256=sha(path)))
    want = {c['id']: c['proof']['sha256'] for c in cards}; seen = {}
    for x in index:                                                   # read every archive back
        assert x['bytes'] <= a.limit, x['archive']
        with tarfile.open(os.path.join(a.out, x['archive']), 'r:gz') as tf:
            for m in tf.getmembers():
                parts_ = m.name.split('/')
                if parts_[-1] == 'Proof.lean': seen[parts_[1]] = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
    assert seen == want, 'the proofs in the archives differ from the cards'
    json.dump(dict(set=os.path.basename(os.path.normpath(a.set)), limit_bytes=a.limit, archives=index), open(os.path.join(a.out, 'PROOF_ARCHIVES.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'PROOF_ARCHIVES.sha256'), 'w').write(''.join(f"{x['sha256']}  {x['archive']}\n" for x in index))
    for x in index: print(f"{x['archive']:34s} {len(x['entries']):5d} entries {x['plain_bytes'] / 1e6:9.1f} MB -> {x['bytes'] / 1e6:8.1f} MB")
    print(f'{len(index)} archives, {sum(x["bytes"] for x in index) / 1e6:.1f} MB, all proofs read back and equal to the cards')


WALK = """# Starter: {n} entries of the proven set

{n} entries of the set, each a trained ReLU network with a short program and a machine-checked proof that the two agree, plus the
command that checks a proof and the command that scores programs. Reading and running take about ten minutes; the one-time setup
of the proof checker (Lean and Mathlib, about 12 GB of disk) is not counted.

## What is inside

    entries/networks/<id>.safetensors   the network: float32 weights, tensors layers.<i>.weight [out, in] and layers.<i>.bias;
                                        metadata sizes, kind (argmax or value), domain and, for value networks, clamp
    entries/programs/<id>.py            its reference program, def program(x): in plain Python (at most 80 constants, 50 lines)
    entries/cards/<id>.json             the card: seed, generator, rule kind, shape, d, kind, classes, training record, the sampled
                                        check's numbers, the proven bound and the sha256 of network, program and proof. For the
                                        release the text of undecided_boxes.meaning is rewritten (the cards were made with a text
                                        that said more than the theorem); every other byte of the card is as made
    entries/proofs/<id>/Proof.lean      the proof, one Lean file; undecided.json (argmax): the boxes the proof search could not
                                        decide, each with the share of it the search gave up (floating-point estimates). The proof
                                        certifies only the total, at most proven_bound of the input cube; these boxes show where the
                                        search placed that volume and are not a separately verified statement
    check/                              the proof checker (check_entry.sh and its README)
    score/                              the scorer (score.py) with the published judge, and test_inputs.py, the test to run first
    MANIFEST.sha256                     sha256 of every file

The {n} entries: {shapes}. Argmax {argmax}, value {value}; d = 2: {d2}, d = 3: {d3}. Proven bounds of the argmax entries:
{bounds}.

## 0. Run this first (one minute; Linux with systemd and sudo, Python 3 with numpy)

    python3 score/test_inputs.py

runs the program `1 if x[0] > 0.5 else 0` at x = (0.2, 0) and (0.8, 0) through every path here that runs or reads programs: the
published sandbox runner, the scorer's check of a small network, and the proof checker's reading of the program. Each must answer 0
and 1; a path that rounded or truncated the inputs would answer 0 twice. The last line must be ALL PASS.

## 1. One entry (two minutes)

    python3 -m json.tool entries/cards/{ex}.json | head -60
    cat entries/programs/{ex}.py

{example_note}The card's proof.statement says what the theorem states; for this entry: "{statement}". The network has sizes {sizes}; its
program has {constants} constants in {lines} lines. The sampled check found a disagreement on {disagree} of the volume.

## 2. Scoring programs (three minutes; Linux with systemd and sudo, Python 3 with numpy)

    python3 score/score.py entries --reference

judges every entry's own program with the published sampled check (400,000 points and more near the line; programs run in a
sandbox without network) and prints the score curve: the share of entries passing with at most 5, 10, 20, 40 and 80 constants and
with at most the reference size. Every reference program passed this check when its entry was made, so all {n} should pass. To
score a method, write one line per entry,

    {{"entry": "{ex}", "program": "def program(x):\\n    ..."}}

and run python3 score/score.py entries REPLIES.jsonl. The proven score comes from the proof checker below, run on proofs a method
makes for its own programs.

## 3. Checking proofs (five minutes after the setup)

Setup once, with network access: bash check/setup.sh (Lean v4.35.0 through elan, Mathlib's compiled files, then the published
library compiled from its source). Then

    bash check/check_entry.sh entries {ex}

checks in four steps that the proof is about this network and this program (the sha256 of the three files and the exact weights
and program inside the proof), that Lean compiles it, that its two theorems use only the axioms propext, Classical.choice and
Quot.sound, and that leanchecker replays it. The last line is CHECK OK or CHECK FAILED with the reason. The replay times measured
when the proofs were made are in each card (proof.kernel_cpu_sec, median {kernel} s over these entries). All entries in turn (the
replay times alone add up to about {kernel_total} minutes on one core, compiling comes on top):

    for f in entries/cards/*.json; do bash check/check_entry.sh entries "$(basename "$f" .json)"; done

or several at a time (each check works in a folder of its own), for example eight:

    ls entries/cards | sed 's/[.]json$//' | xargs -P 8 -I{{}} bash check/check_entry.sh entries {{}}

## What is proven

Argmax: the volume of the points of [-1, 1]^d where the network does not pick the program's class (any float32 evaluation, inputs
rounded) is at most the card's proven bound times the volume of the box. Value: |program(x) - clip(network(x))| <= eps at every
point of the box, eps on the card.
"""


def starter(a):
    import set_make
    cards = {c['id']: c for c in proven_cards(a.set)}
    rows = [dict(id=i, meta=dict(shape=c['shape'], d=c['d'], family=c['rule_kind'], kind=c['kind']), check=dict(verdict='not refuted'), near=[], loop_equal=None)
            for i, c in cards.items()]
    chosen = sorted(r['id'] for r in set_make.select_mix(rows, a.n, a.d_split)); assert len(chosen) == a.n, len(chosen)
    example = getattr(a, 'example', None)
    if example and example not in chosen:               # the example joins in place of an entry of its own kind, so that the mix stays
        assert example in cards, f'{example} is not a proven entry of {a.set}'
        e = cards[example]; same = lambda c, keys: all(c[k] == e[k] for k in keys)
        out = next((i for keys in (('shape', 'd', 'kind', 'rule_kind'), ('shape', 'd', 'kind')) for i in chosen if same(cards[i], keys)), None)
        assert out is not None, f'no entry of the kind of {example} to give way'
        chosen = sorted(set(chosen) - {out} | {example})
    O = a.out; assert not os.path.exists(O) or not os.listdir(O), 'the output folder must be new or empty'
    for sub in ('networks', 'cards', 'programs', 'proofs'): os.makedirs(os.path.join(O, 'entries', sub), exist_ok=True)
    for i in chosen:
        shutil.copyfile(os.path.join(a.set, 'networks', i + '.safetensors'), os.path.join(O, 'entries', 'networks', i + '.safetensors'))
        with open(os.path.join(O, 'entries', 'cards', i + '.json'), 'wb') as f: f.write(release_card(read_file(os.path.join(a.set, 'cards', i + '.json')))[0])
        shutil.copyfile(os.path.join(a.set, 'programs', i + '.py'), os.path.join(O, 'entries', 'programs', i + '.py'))
        shutil.copytree(os.path.join(a.set, 'proofs', i), os.path.join(O, 'entries', 'proofs', i))
    skip = shutil.ignore_patterns('__pycache__', 'env.sh', 'paths.sh', 'lib', 'offline', '.lake', '*.olean', '*.pyc')
    shutil.copytree(a.check, os.path.join(O, 'check'), ignore=skip)
    os.makedirs(os.path.join(O, 'score')); shutil.copyfile(os.path.join(a.score, 'score.py'), os.path.join(O, 'score', 'score.py'))
    shutil.copyfile(os.path.join(a.score, 'test_inputs.py'), os.path.join(O, 'score', 'test_inputs.py'))
    shutil.copytree(os.path.join(a.score, 'judge'), os.path.join(O, 'score', 'judge'), ignore=skip)
    C = [cards[i] for i in chosen]; arg = [c for c in C if c['kind'] == 'argmax']
    ex = cards[example] if example else min(arg, key=lambda c: (c['proof']['bytes'], c['id']))   # the given example, else the smallest argmax proof
    sc = ex['sampled_check']
    text = WALK.format(n=a.n, shapes=', '.join(f'{s} {k}' for s, k in sorted(collections.Counter(c['shape'] for c in C).items())),
                       argmax=len(arg), value=len(C) - len(arg), d2=sum(c['d'] == 2 for c in C), d3=sum(c['d'] == 3 for c in C),
                       bounds=', '.join(f'{100 * float(b):g}% for {k}' for b, k in sorted(collections.Counter(c['proven_bound'] for c in arg).items())),
                       ex=ex['id'], example_note=f"The example, {ex['id']}, is the entry the paper shows as its worked example. " if example else '', statement=ex['proof']['statement'], sizes=ex['sizes'], constants=sc['constants'], lines=sc['lines'],
                       disagree=f"{100 * sc['disagree']:.2f}%", kernel=f"{statistics.median(c['proof']['kernel_cpu_sec'] for c in C):.0f}",
                       kernel_total=f"{sum(c['proof']['kernel_cpu_sec'] for c in C) / 60:.0f}")
    open(os.path.join(O, 'README.md'), 'w').write(text)
    files = sorted(os.path.relpath(os.path.join(d, f), O) for d, _, fs in os.walk(O) for f in fs if f != 'MANIFEST.sha256')
    open(os.path.join(O, 'MANIFEST.sha256'), 'w').write(''.join(f'{sha(os.path.join(O, f))}  {f}\n' for f in files))
    tgz = os.path.join(os.path.dirname(os.path.normpath(O)), 'starter.tar.gz'); arc = Archive(tgz)
    for f in sorted(files + ['MANIFEST.sha256']): arc.add(os.path.join(O, f), 'starter/' + f)
    arc.close()
    print(json.dumps(dict(entries=a.n, files=len(files) + 1, folder=O, archive=tgz, archive_bytes=os.path.getsize(tgz), archive_sha256=sha(tgz),
                          manifest_sha256=sha(os.path.join(O, 'MANIFEST.sha256')), example=ex['id'])))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='mode', required=True)
    p = sp.add_parser('proofs'); p.add_argument('--set', required=True); p.add_argument('--out', required=True); p.add_argument('--limit', type=int, default=LIMIT)
    s = sp.add_parser('starter'); s.add_argument('--set', required=True); s.add_argument('--out', required=True); s.add_argument('--check', required=True)
    s.add_argument('--score', required=True); s.add_argument('--n', type=int, default=100); s.add_argument('--d-split', default='55/45'); s.add_argument('--example')
    a = ap.parse_args(); {'proofs': proofs, 'starter': starter}[a.mode](a)


if __name__ == '__main__':
    main()
