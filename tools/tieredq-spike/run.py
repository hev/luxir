#!/usr/bin/env python3
"""Run the ladder. usage: run.py DATA OUT STAGE...

STAGE is 10k, 100k, 1m (bit-budget sweep), refine, graph (both at 1m) or oos
(PCA and lists fitted on other rows). Appends to OUT/<stage>.jsonl.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from exact import topk

HERE = Path(__file__).resolve().parent
ROWS = {"10k": 10_000, "100k": 100_000, "1m": 1_000_000}
BITS = [384, 576, 768, 1152, 1536, 2304]


def bench(op, threads, *args):
    env = dict(os.environ, TIEREDQ_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
    p = subprocess.run([sys.executable, HERE / "bench.py", op, *map(str, args)], env=env,
                       capture_output=True, text=True)
    if p.returncode:
        print(p.stderr[-3000:], file=sys.stderr)
        return []
    return [json.loads(line) for line in p.stdout.splitlines()]


def one(data, out, stage, tag, kind, bits, rows, gt, train=None):
    index = out / "index.tq"
    built = bench("build", 8, data, kind, bits, index, "--rows", rows, *(["--train", train] if train else []))
    if built:
        for found in bench("search", 1, data, kind, bits, index, "--rows", rows, "--gt", gt):
            line = dict(tag, kind=kind, bits=bits, build=built[0], **found)
            with open(out / f"{stage}.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
            print(stage, tag, kind, bits, {k: found[k] for k in found if k in ("nprobe", "effort", "candidates",
                  "reads", "recall", "p50_us_1t")}, f"{built[0]['b_per_vec']:.1f}B", flush=True)
    for f in out.glob("index*"):
        f.unlink()


def shift_slices(data, out):
    """Row sets for the shift test: (name, train rows, evaluated rows)."""
    corpus = np.load(data / "corpus.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    # Prefix order: fit on the first 100k, evaluate on rows never seen.
    sets = [("next100k", np.arange(100_000), np.arange(100_000, 200_000)),
            ("rest900k", np.arange(100_000), np.arange(100_000, 1_000_000))]
    # A forced shift: k-means into 8 clusters, fit on four and evaluate on the other four.
    x = np.ascontiguousarray(corpus[np.sort(rng.choice(len(corpus), 50_000, replace=False))])
    centres = x[rng.choice(len(x), 8, replace=False)]
    for _ in range(15):
        near = (x @ centres.T).argmax(1)
        centres = np.stack([x[near == c].mean(0) for c in range(8)])
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    label = np.concatenate([(corpus[i : i + 100_000] @ centres.T).argmax(1) for i in range(0, len(corpus), 100_000)])
    a, b = np.flatnonzero(label < 4), np.flatnonzero(label >= 4)
    b = rng.permutation(b)
    sets.append(("clusters", np.sort(rng.choice(a, 100_000, replace=False)), np.sort(b[:100_000])))
    print("cluster halves", len(a), len(b))
    return corpus, rng, sets


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for stage in sys.argv[3:]:
        if stage in ROWS:
            # 960 and 1344 pin down the 0.85 and 0.90 points at 1m.
            for bits in sorted(BITS + ([960, 1344] if stage == "1m" else [])):
                one(data, out, stage, {}, "ivf", bits, f"0:{ROWS[stage]}", data / f"gt-{stage}.npy")
        elif stage == "refine":
            for total in (2, 3, 4):
                one(data, out, stage, {}, "refine", total * 768, "0:1000000", data / "gt-1m.npy")
        elif stage == "graph":
            for bits in (1536, 2304):
                one(data, out, stage, {}, "graph", bits, "0:1000000", data / "gt-1m.npy")
        elif stage == "oos":
            corpus, rng, sets = shift_slices(data, out)
            queries = np.load(data / "queries.npy")
            for name, train, evaluated in sets:
                np.save(out / "rows.npy", evaluated)
                np.save(out / "gt.npy", evaluated_gt(corpus, evaluated, queries))
                # Control: the same number of training rows from the evaluated set itself.
                own = np.sort(rng.choice(evaluated, len(train), replace=False)) if len(train) < len(evaluated) else evaluated
                for fit, picked in (("other", train), ("own", own)):
                    np.save(out / "train.npy", np.ascontiguousarray(corpus[picked]))
                    for bits in (768, 1536, 2304):
                        one(data, out, stage, {"set": name, "fit": fit}, "ivf", bits, out / "rows.npy",
                            out / "gt.npy", out / "train.npy")


def evaluated_gt(corpus, rows, queries):
    """Positions, within the evaluated rows, of each query's exact top 10."""
    return topk(np.ascontiguousarray(corpus[rows]), queries)


if __name__ == "__main__":
    main()
