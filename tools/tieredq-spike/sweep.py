#!/usr/bin/env python3
"""Sustained single-query throughput of saved TieredQ indexes with 1, 2, 4 and
8 callers at nprobe 128.

usage: sweep.py DATA OUT BITS...   (1m rows; builds each index, then searches
in a process with one library thread). Appends "S,name,callers,qps" to
OUT/sweep.csv.
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

SECONDS, PASSES, CALLERS = 4, 3, (1, 2, 4, 8)
HERE = Path(__file__).resolve().parent


def throughput(search, queries, callers):
    done = [0] * callers
    start = time.perf_counter()
    end = start + SECONDS

    def work(t):
        i = t * len(queries) // callers
        while time.perf_counter() < end:
            search(queries[i % len(queries) : i % len(queries) + 1])
            i += 1
            done[t] += 1

    threads = [threading.Thread(target=work, args=(t,)) for t in range(callers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sum(done) / (time.perf_counter() - start)


def measure(data, out, names):
    import numpy as np
    import tieredq

    queries = np.load(f"{data}/queries.npy")
    loaded = {b: tieredq.TieredQIVFIndex.load(f"{out}/sweep-{b}.tq") for b in names}
    for _ in range(PASSES):
        for callers in CALLERS:
            for bits, index in loaded.items():
                qps = throughput(lambda q: index.search(q, k=10, nprobe=128), queries, callers)
                print(f"S,tieredq-{bits},{callers},{qps:.1f}", flush=True)


def main():
    data, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    if os.environ.get("TIEREDQ_NUM_THREADS") == "1":
        return measure(data, out, names)
    for bits in names:
        subprocess.run([sys.executable, HERE / "bench.py", "build", data, "ivf", bits, f"{out}/sweep-{bits}.tq",
                        "--rows", "0:1000000"], env=dict(os.environ, TIEREDQ_NUM_THREADS="8"), check=True)
    with open(f"{out}/sweep.csv", "a") as f:
        subprocess.run([sys.executable, __file__, data, out, *names],
                       env=dict(os.environ, TIEREDQ_NUM_THREADS="1", OMP_NUM_THREADS="1"), stdout=f, check=True)
    for path in Path(out).glob("sweep-*.tq"):
        path.unlink()


if __name__ == "__main__":
    main()
