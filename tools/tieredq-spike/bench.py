#!/usr/bin/env python3
"""Build or search one TieredQ index and print one JSON line per measurement.

Building and searching run as separate processes, so that each peak RSS and
thread count is its own. run.py sets TIEREDQ_NUM_THREADS: 8 to build, 1 to
search (the 8-thread numbers come from 8 callers, one query each).

usage: bench.py build  DATA KIND BITS INDEX [--rows A:B] [--train FILE.npy]
       bench.py search DATA KIND BITS INDEX --rows A:B --gt GT.npy
KIND is ivf, refine (1 bit per dimension in RAM, the rest in INDEX.refine) or
graph (IVFGraphIndex with a TieredQ final store).
"""
import argparse
import json
import os
import resource
import threading
import time

import numpy as np
import tieredq

from exact import recall

DIMS, LISTS, K = 768, 1000, 10


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def ef_bytes(path, n):
    """Bytes of the packed id map: the word array after the list table."""
    data = open(path, "rb").read()
    key = np.uint64(n).tobytes() + np.uint32(0).tobytes()
    at = data.find(key)
    while at >= 0:
        table = at + 8
        t = np.frombuffer(data, np.uint32, 2 * LISTS, table).reshape(-1, 2)
        if t[:, 1].sum(dtype=np.int64) == n:
            return int(np.frombuffer(data, np.uint64, 1, table + 8 * LISTS)[0]) * 8
        at = data.find(key, at + 1)
    return None


def build(a, rows):
    base = rss_mb()
    info = {}
    if a.kind == "graph":
        start = time.perf_counter()
        index = tieredq.IVFGraphIndex.build(rows, final="tieredq", final_code_bits=a.bits, final_metric="cosine")
        info["build_s"] = time.perf_counter() - start
        index.save(a.index)
    else:
        extra = {"refine_path": a.index + ".refine"} if a.kind == "refine" else {}
        train = np.load(a.train) if a.train else None
        start = time.perf_counter()
        index = tieredq.TieredQIVFIndex(DIMS, a.bits, lists=LISTS, metric="cosine", **extra)
        if train is not None:
            index.train_lists(train)
        index.build(rows)
        info["build_s"] = time.perf_counter() - start
        info["phases"] = index.build_stats
        info["manifolds"] = index.manifolds
        index.save(a.index)
    n = len(rows)
    info.update(vec_per_s=n / info["build_s"], peak_rss_mb=rss_mb(), rss_before_mb=base,
                storage_bytes=index.storage_bytes, file_bytes=os.path.getsize(a.index))
    info["b_per_vec"] = info["file_bytes"] / n
    if a.kind == "refine":
        info["refine_bytes"] = os.path.getsize(a.index + ".refine")
        info["b_per_vec"] += info["refine_bytes"] / n
    if a.kind != "graph":
        ids = ef_bytes(a.index, n)
        if ids is not None:
            info["id_b_per_vec"] = ids / n
    print(json.dumps(info))


def measure(search, queries, threads, passes):
    """Single-query calls from `threads` callers: the best of `passes` by QPS,
    with each query's best latency."""
    lat = np.full(len(queries), np.inf)
    found = np.zeros((len(queries), K), np.int64)
    qps = 0.0

    def work(t):
        for i in range(t, len(queries), threads):
            start = time.perf_counter()
            ids = search(queries[i : i + 1])
            lat[i] = min(lat[i], time.perf_counter() - start)
            found[i] = ids

    for _ in range(passes):
        ts = [threading.Thread(target=work, args=(t,)) for t in range(threads)]
        start = time.perf_counter()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        qps = max(qps, len(queries) / (time.perf_counter() - start))
    return found, {"p50_us": float(np.percentile(lat, 50) * 1e6), "p99_us": float(np.percentile(lat, 99) * 1e6),
                   "qps": qps}


def search(a, rows, queries, truth):
    if a.kind == "graph":
        index = tieredq.IVFGraphIndex.load(a.index)
        points = [({"effort": e}, lambda q, e=e: index.search(q, k=K, effort=e)[1][0])
                  for e in (0.5, 1.0, 2.0, 4.0, 8.0)]
    else:
        extra = {"refine_path": a.index + ".refine"} if a.kind == "refine" else {}
        index = tieredq.TieredQIVFIndex.load(a.index, **extra)
        sweep = [(32, None), (64, None), (128, None), (LISTS, None), (LISTS, 1000)]
        points = [({"nprobe": p, "candidates": c},
                   lambda q, p=p, c=c: index.search(q, k=K, nprobe=p, candidates=c)[1][0]) for p, c in sweep]
    loaded = rss_mb()

    def run(tag, params, fn):
        for q in queries[:50]:
            fn(q[None])
        passes = 1 if params.get("nprobe") == LISTS else 3
        found, one = measure(fn, queries, 1, passes)
        out = dict(tag, **params, recall=recall(found, truth), recall_tie=recall(found, truth, rows, queries),
                   serve_rss_mb=loaded, **{k + "_1t": v for k, v in one.items()})
        _, eight = measure(fn, queries, 8, passes)
        out.update({k + "_8t": v for k, v in eight.items()})
        print(json.dumps(out), flush=True)

    for params, fn in points:
        run({}, params, fn)
    if a.kind == "refine":
        index.attach_refine(a.index + ".refine", reads="direct")
        for params, fn in points[:4]:
            run({"reads": "direct"}, params, fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["build", "search"])
    ap.add_argument("data")
    ap.add_argument("kind", choices=["ivf", "refine", "graph"])
    ap.add_argument("bits", type=int)
    ap.add_argument("index")
    ap.add_argument("--rows", required=True, help="A:B of corpus.npy, or a .npy of row numbers")
    ap.add_argument("--train")
    ap.add_argument("--gt")
    a = ap.parse_args()
    corpus = np.load(f"{a.data}/corpus.npy", mmap_mode="r")
    if a.rows.endswith(".npy"):
        rows = np.ascontiguousarray(corpus[np.load(a.rows)])
    else:
        lo, hi = map(int, a.rows.split(":"))
        rows = np.ascontiguousarray(corpus[lo:hi])
    del corpus
    if a.op == "build":
        build(a, rows)
    else:
        search(a, rows, np.load(f"{a.data}/queries.npy"), np.load(a.gt))


if __name__ == "__main__":
    main()
