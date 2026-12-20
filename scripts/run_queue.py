"""Run a list of experiment jobs on a shared server, N at a time.

    python scripts/run_queue.py config/revision_jobs.txt                 # run
    python scripts/run_queue.py config/revision_jobs.txt --status        # progress
    python scripts/run_queue.py config/revision_jobs.txt --list          # plan, no run
    python scripts/run_queue.py config/revision_jobs.txt --only exp13    # regex on names

Launch it detached so it survives the SSH session:

    nohup python scripts/run_queue.py config/revision_jobs.txt --parallel 10 --gpus 0 \
        > logs/queue.log 2>&1 &

Job file: one job per line, `hours | name | ENV=VALUE ENV=VALUE | script`;
`#` starts a comment. `hours` is a rough estimate used only for the order:
the longest pending job starts first (LPT scheduling), so the long ones do not
end up alone at the end. Every job writes logs/queue/<name>.log; a job that
exits with 0 leaves <name>.done and is skipped if the queue is launched again,
so the queue can be stopped and resumed (the experiments themselves resume
from their partial CSV). Jobs go to the GPU with fewest running jobs, and BLAS
threads are capped per job (--threads, default cores / parallel). When every
job has finished, each experiment is merged with `<script> --merge`.
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
QDIR = os.path.join(ROOT, "logs", "queue")
MERGEABLE = re.compile(r"experiments/exp\d+_\w+\.py$")


def parse(path):
    jobs = []
    for ln, line in enumerate(open(path, encoding="utf-8"), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 4:
            sys.exit(f"{path}:{ln}: expected 'hours | name | ENV=.. | script'")
        hours, name, env, script = parts
        envd = dict(kv.split("=", 1) for kv in env.split()) if env else {}
        jobs.append(dict(hours=float(hours), name=name, env=envd, script=script))
    names = [j["name"] for j in jobs]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        sys.exit(f"duplicated job names: {sorted(dup)}")
    return jobs


def state(name):
    for st in ("done", "failed"):
        if os.path.exists(os.path.join(QDIR, f"{name}.{st}")):
            return st
    pid = os.path.join(QDIR, f"{name}.pid")
    if os.path.exists(pid):
        try:
            os.kill(int(open(pid).read()), 0)
            return "running"
        except (OSError, ValueError):
            return "stale"
    return "pending"


def last_line(name):
    p = os.path.join(QDIR, f"{name}.log")
    if not os.path.exists(p):
        return ""
    with open(p, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 4000))
        lines = [l for l in f.read().decode("utf-8", "replace").splitlines()
                 if l.strip() and "Warning" not in l and "warn" not in l]
    return lines[-1][:110] if lines else ""


def status(jobs):
    tot = {}
    for j in sorted(jobs, key=lambda j: j["name"]):
        st = state(j["name"])
        tot[st] = tot.get(st, 0) + 1
        extra = last_line(j["name"]) if st in ("running", "failed", "stale") else ""
        print(f"  {st:8s} {j['hours']:5.1f}h  {j['name']:38s} {extra}")
    print("  " + "  ".join(f"{k}: {v}" for k, v in sorted(tot.items())))


def python_bin():
    for c in (os.path.join(ROOT, ".venv", "bin", "python"), sys.executable):
        if os.path.exists(c):
            return c
    return "python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--parallel", type=int, default=int(os.environ.get("PARALLEL", 8)))
    ap.add_argument("--gpus", default=os.environ.get("GPUS", "0"))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--no-merge", action="store_true")
    a = ap.parse_args()

    os.makedirs(QDIR, exist_ok=True)
    jobs = parse(a.jobs)
    if a.only:
        jobs = [j for j in jobs if re.search(a.only, j["name"])]
    if a.status:
        status(jobs)
        return
    if a.retry_failed:
        for j in jobs:
            f = os.path.join(QDIR, f"{j['name']}.failed")
            if os.path.exists(f):
                os.remove(f)

    pending = sorted([j for j in jobs if state(j["name"]) in ("pending", "stale")],
                     key=lambda j: -j["hours"])
    if a.list:
        tot = sum(j["hours"] for j in pending)
        for j in pending:
            print(f"  {j['hours']:5.1f}h  {j['name']:38s} {' '.join(f'{k}={v}' for k, v in j['env'].items())}  {j['script']}")
        print(f"  {len(pending)} jobs, {tot:.0f} job-hours; with {a.parallel} in parallel "
              f">= {max(tot / a.parallel, max([j['hours'] for j in pending] or [0])):.0f} h")
        return

    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    threads = a.threads or max(1, (os.cpu_count() or 8) // a.parallel)
    py = python_bin()
    running = {}          # name -> (Popen, gpu, t0)
    print(f"[queue] {len(pending)} jobs, parallel={a.parallel}, gpus={gpus}, "
          f"threads/job={threads}, python={py}", flush=True)

    def stop(*_):
        for p, _, _ in running.values():
            p.terminate()
        sys.exit(1)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    while pending or running:
        for name, (p, g, t0) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            os.remove(os.path.join(QDIR, f"{name}.pid"))
            st = "done" if rc == 0 else "failed"
            open(os.path.join(QDIR, f"{name}.{st}"), "w").write(f"{rc}\n")
            print(f"[queue] {time.strftime('%d %H:%M')} {st:6s} {name} "
                  f"({(time.time() - t0) / 3600:.1f} h, rc={rc})", flush=True)
            del running[name]
        while pending and len(running) < a.parallel:
            j = pending.pop(0)
            load = {g: 0 for g in gpus}
            for _, g, _ in running.values():
                load[g] += 1
            g = min(gpus, key=lambda x: load[x])
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=g,
                       PYTHONUNBUFFERED="1", **{k: str(threads) for k in (
                           "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}, **j["env"])
            log = open(os.path.join(QDIR, f"{j['name']}.log"), "a")
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M')} gpu={g} "
                      f"{j['env']} {j['script']}\n")
            log.flush()
            p = subprocess.Popen([py, "-u", *j["script"].split()], cwd=ROOT, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
            open(os.path.join(QDIR, f"{j['name']}.pid"), "w").write(str(p.pid))
            running[j["name"]] = (p, g, time.time())
            print(f"[queue] {time.strftime('%d %H:%M')} start  {j['name']} gpu={g} "
                  f"pid={p.pid} ({len(pending)} pending)", flush=True)
        time.sleep(20)

    if a.no_merge:
        return
    failed = [j["name"] for j in jobs if state(j["name"]) == "failed"]
    if failed:
        print(f"[queue] failed jobs: {failed}; merge anyway with --merge per script")
    for script in sorted({j["script"].split()[0] for j in jobs}):
        if MERGEABLE.search(script):
            print(f"[queue] merging {script}", flush=True)
            subprocess.run([py, script, "--merge"], cwd=ROOT)


if __name__ == "__main__":
    main()
