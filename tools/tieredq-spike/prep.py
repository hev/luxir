#!/usr/bin/env python3
"""Convert the fetched FineWeb files to the arrays bench.py reads.

usage: prep.py DATA_DIR OUT_DIR

Writes OUT_DIR/corpus.npy (the 1m prefix, unit f32), queries.npy (1000 x 768,
every Nth ground-truth row, as the RaBitQ benchmarks pick them) and, per rung,
gt-<rung>.npy (1000 x 10 row ids). Then checks exact FP32 search against each
ground truth, strictly and counting ties.
"""
import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from exact import recall, topk

RUNGS = {"10k": 10_000, "100k": 100_000, "1m": 1_000_000}
NQ, DIMS = 1000, 768


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    src, out = sys.argv[1], sys.argv[2]
    corpus = np.empty((RUNGS["1m"], DIMS), np.float32)
    n = 0
    pf = pq.ParquetFile(f"{src}/src/train-part0__0047.parquet")
    for batch in pf.iter_batches(batch_size=20000, columns=["dense_embedding"]):
        col = batch.column(0)[: len(corpus) - n]
        corpus[n : n + len(col)] = col.flatten().to_numpy(zero_copy_only=False).reshape(-1, DIMS)
        n += len(col)
        if n == len(corpus):
            break
    assert n == len(corpus)
    corpus = unit(corpus)
    np.save(f"{out}/corpus.npy", corpus)

    queries = None
    check = {}
    for rung, rows in RUNGS.items():
        meta = json.load(open(f"{src}/{rung}/slice.json"))
        assert meta["rows"] == rows and meta["sources"][0]["doc_id_start"] == 0
        gt = pq.read_table(f"{src}/{rung}/bf_all_dense_k1000.parquet", columns=["query_id", "hit_ids"])
        pick = gt.take(pa.array(np.arange(NQ) * (gt.num_rows // NQ)))
        ids = pick["query_id"].to_pylist()
        hits = np.array([[int(x) for x in h.as_py()[:10]] for h in pick["hit_ids"]], np.int64)
        np.save(f"{out}/gt-{rung}.npy", hits)
        q = pq.read_table(f"{src}/{rung}/all.parquet", columns=["qid", "dense_embedding"])
        q = q.filter(pc.is_in(q["qid"], value_set=pa.array(ids)))
        by_id = dict(zip(q["qid"].to_pylist(), q["dense_embedding"].to_pylist()))
        mine = unit(np.array([by_id[i] for i in ids], np.float32))
        assert queries is None or np.array_equal(queries, mine)
        queries = mine
        exact = topk(corpus[:rows], queries)
        check[rung] = {
            "strict": recall(exact, hits),
            "tie_aware": recall(exact, hits, corpus[:rows], queries),
        }
        print(rung, check[rung], flush=True)
    np.save(f"{out}/queries.npy", queries)
    json.dump(check, open(f"{out}/bruteforce.json", "w"))


if __name__ == "__main__":
    main()
