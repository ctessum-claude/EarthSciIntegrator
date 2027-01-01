"""Equal processes, each on its own core, by turns with and without the large blocks of marks.patch.

blocks.py <out dir> <processes> <working dir> <request.json> <columns> <run_plan> <its arguments> ...

Every process serves the request once to warm up, once counted by `perf stat`, and prints its use of memory
on standard error before each request. The request names `files` only; the output file is added here.
"""
import json, os, signal, subprocess, sys, time

OUT, N, CWD, REQUEST, COLUMNS, COMMAND = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6:]
VARIANTS = [
    ("as built", {}),
    ("blocks: what loading builds", {"L12_BLOCKS": "load"}),
    ("blocks: what the runs allocate", {"L12_BLOCKS": "run"}),
    ("blocks: both", {"L12_BLOCKS": "all"}),
]
EVENTS = "cycles:u,instructions:u,dtlb_load_misses.walk_active:u,dtlb_store_misses.walk_active:u,cycle_activity.stalls_l3_miss:u"
request = json.load(open(REQUEST))
cores = sorted(os.sched_getaffinity(0))
runs = [
    subprocess.Popen(
        ["taskset", "-c", str(cores[k * len(cores) // N]), *COMMAND],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{OUT}/{k}.err", "w"),
        text=True, cwd=CWD, env={**os.environ, **VARIANTS[k % len(VARIANTS)][1]},
    )
    for k in range(N)
]


def serve():
    for k, p in enumerate(runs):
        p.stdin.write(json.dumps({**request, "cells_json": f"{OUT}/{k}.res"}) + "\n")
        p.stdin.flush()
    answers = [json.loads(p.stdout.readline()) for p in runs]
    assert all(a["ok"] for a in answers), answers
    return [a["seconds"] * 1e3 / COLUMNS for a in answers]


def memory(p):
    rows = (line.split() for line in open(f"/proc/{p.pid}/smaps_rollup"))
    kb = {r[0]: int(r[1]) for r in rows if r[0] in ("Rss:", "AnonHugePages:")}
    return kb["Rss:"] / 1e6, kb["AnonHugePages:"] / 1e6


serve()
counters = [subprocess.Popen(["perf", "stat", "-x,", "-e", EVENTS, "-o", f"{OUT}/{k}.stat", "-p", str(p.pid)]) for k, p in enumerate(runs)]
time.sleep(5)
ms = serve()
for c in counters:
    c.send_signal(signal.SIGINT)
for c in counters:
    c.wait()
print(subprocess.run(f"sha256sum {OUT}/*.res | cut -c1-12 | sort | uniq -c", shell=True, capture_output=True, text=True).stdout)
for v, (name, _) in enumerate(VARIANTS):
    ks = range(v, N, len(VARIANTS))
    counts = {}
    for k in ks:
        for line in open(f"{OUT}/{k}.stat"):
            f = line.split(",")
            if len(f) > 3 and f[0].isdigit():
                counts.setdefault(f[2], []).append(int(f[0]) / COLUMNS / 1e6)
    rss, huge = (sum(x) / len(ks) for x in zip(*(memory(runs[k]) for k in ks)))
    means = {e: round(sum(x) / len(x), 1) for e, x in counts.items()}
    print(f"{name}: {sum(ms[k] for k in ks) / len(ks):.1f} ms per column; {rss:.2f} GB resident, {huge:.2f} in huge pages; million per column {means}", flush=True)
for p in runs:
    p.stdin.close()
for p in runs:
    p.wait()
