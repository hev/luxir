#!/usr/bin/env python3
"""Convert a lyrbench FineWeb rung to the raw files bench.cpp reads.

usage: prep.py SRC_RUNG_DIR OUT_DIR ROWS [QUERIES]

Writes corpus.f32 (ROWS x 768, fp16 source widened), queries.f32 (Q x 768) and
gt.i32 (Q x 100 row numbers). Row number == ground-truth doc id: slice.json
takes the first ROWS rows of one source file with doc_id_start 0.
"""
import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DIMS, TOP = 768, 100


def main():
    src, out, rows = sys.argv[1], sys.argv[2], int(sys.argv[3])
    nq = int(sys.argv[4]) if len(sys.argv) > 4 else 1000

    meta = json.load(open(f"{src}/slice.json"))
    s = meta["sources"]
    assert len(s) == 1 and s[0]["doc_id_start"] == 0 and s[0]["take_first"] == rows, meta

    written = 0
    with open(f"{out}/corpus.f32", "wb") as f:
        # lyrbench names the cached file after the source path below data/.
        name = s[0]["path"].replace("/", "_", 1).replace("/", "_")
        pf = pq.ParquetFile(f"{src}/{name}")
        for batch in pf.iter_batches(batch_size=20000, columns=["dense_embedding"]):
            col = batch.column(0)[: rows - written]
            v = col.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
            assert v.size == len(col) * DIMS
            v.tofile(f)
            written += len(col)
            if written == rows:
                break
    assert written == rows

    gt = pq.read_table(f"{src}/bf_all_dense_k1000.parquet", columns=["query_id", "hit_ids"])
    total = gt.num_rows
    pick = gt.take(pa.array(np.arange(nq) * (total // nq)))
    ids = pick["query_id"].to_pylist()
    hits = np.array([[int(x) for x in h.as_py()[:TOP]] for h in pick["hit_ids"]], dtype=np.int32)
    assert hits.shape == (nq, TOP) and hits.min() >= 0 and hits.max() < rows
    hits.tofile(f"{out}/gt.i32")

    q = pq.read_table(f"{src}/all.parquet", columns=["qid", "dense_embedding"])
    q = q.filter(pc.is_in(q["qid"], value_set=pa.array(ids)))
    by_id = dict(zip(q["qid"].to_pylist(), q["dense_embedding"].to_pylist()))
    np.array([by_id[i] for i in ids], dtype=np.float32).tofile(f"{out}/queries.f32")
    print(f"rows={rows} queries={nq} (every {total // nq}th of {total})")


if __name__ == "__main__":
    main()
