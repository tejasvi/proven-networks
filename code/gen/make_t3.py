"""T3: fresh test networks made exactly like T1, by make.make_one (the same label sources, training, refinement and stage-one
sampled check), from T3_SEEDS, a range disjoint from every earlier one. One output file per worker, as make.worker writes them.

    python3 make_t3.py --start 0 --count 1000 --workers 56 --out DIR
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import make   # noqa: E402

T3_SEEDS = range(6_000_000_000, 6_001_000_000)
EARLIER = [make.TRAIN_SEEDS, make.TEST_SEEDS, range(3_000_000_000, 3_100_000_000), range(4_000_000_000, 5_010_000_000),
           range(5_100_000_000, 5_201_000_000), range(5_300_000_000, 5_310_000_000), range(6_100_000_000, 6_200_000_000)]
assert all(max(T3_SEEDS.start, r.start) >= min(T3_SEEDS.stop, r.stop) for r in EARLIER)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--start', type=int, default=0); ap.add_argument('--count', type=int, required=True)
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--chunk', type=int, default=3); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    seeds = [T3_SEEDS[i] for i in range(a.start, a.start + a.count)]
    jobs = [('test3', seeds[i:i + a.chunk], a.out, True) for i in range(0, len(seeds), a.chunk)]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers, maxtasksperchild=4) as p:
        for _ in p.imap_unordered(make.worker, jobs): pass


if __name__ == '__main__':
    main()
