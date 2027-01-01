"""Candidate pools of the large run on one machine, from a plan: the generation jobs (set_make.py gen1 and gen2) run side by side,
then the published check and the reference screen (set_make.py check) run for each output. Marks let a rerun continue where it
stopped (generation also skips finished batches and seeds). The work folder's out/ is copied to a bucket folder every two minutes
and once more at the end. No selection is made and no entry is written.

    python3 code/gen2/set_pool.py PLAN.json          (run in the work folder)

PLAN: {"sync": BUCKET_FOLDER_URL, "jobs": [["gen1", "--split", "train", ...], ["code/gen2/planted_set.py", "cells", ...], ...],
       "checks": [{"split": "train", "gen1": ["out/g1_train"], "gen2": ["out/g2_train"], "out": "out/checked_train.jsonl"},
                  {"argv": ["code/gen2/planted_set.py", "check", ...], "out": "out/checked_planted.jsonl"}, ...],
       "check_args": ["--pub-code", DIR, "--eval-code", DIR, "--bench", DIR, ...]}
"""
import datetime, json, os, subprocess, sys, threading


def say(text):
    with open('logs/run.log', 'a') as f: f.write(datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ ') + text + '\n')


def sync(dest, log):
    with open(log, 'w') as f: subprocess.run(['gcloud', 'storage', 'rsync', '-r', 'out', dest], stdout=f, stderr=subprocess.STDOUT)


def main():
    plan = json.load(open(sys.argv[1]))
    for d in ('marks', 'logs', 'out'): os.makedirs(d, exist_ok=True)
    S = [sys.executable, 'code/gen2/set_make.py']; stop = threading.Event()
    def loop():
        while not stop.wait(120): sync(plan['sync'], 'logs/sync.log')
    threading.Thread(target=loop, daemon=True).start()
    try:
        if not os.path.exists('marks/generated'):
            say(f"generation start: {len(plan['jobs'])} jobs")
            argv = lambda job: [sys.executable] + job if job[0].endswith('.py') else S + job     # a job names its script, or is set_make.py's
            procs = [subprocess.Popen(argv(job), stdout=open(f'logs/job_{k:02d}.log', 'a'), stderr=subprocess.STDOUT) for k, job in enumerate(plan['jobs'])]
            bad = [k for k, p in enumerate(procs) if p.wait() != 0]
            if bad: say(f'generation: jobs {bad} failed'); sys.exit(4)
            open('marks/generated', 'w').close(); say('generation done')
        for c in plan['checks']:
            mark = 'marks/checked_' + os.path.basename(c['out'])
            if os.path.exists(mark): continue
            say(f"check {c.get('split', '')} -> {c['out']} start")
            args = ([sys.executable] + c['argv'] if 'argv' in c else
                    S + ['check', '--split', c['split'], '--gen1', *c['gen1'], '--gen2', *c['gen2'], '--out', c['out']] + plan['check_args'])
            with open(f"logs/check_{os.path.basename(c['out'])}.log", 'w') as f: r = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT)
            if r.returncode: say(f"check {c.get('split', '')} failed"); sys.exit(5)
            open(mark, 'w').close()
            say(f"check {c.get('split', '')} done: " + open(f"logs/check_{os.path.basename(c['out'])}.log").read().strip().split('\n')[-1])
        say('pool done')
    finally:
        stop.set(); sync(plan['sync'], 'logs/sync_final.log')


if __name__ == '__main__':
    main()
