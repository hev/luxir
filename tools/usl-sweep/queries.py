# SPDX-License-Identifier: Apache-2.0
"""Prepare fixed query inputs outside the client processes."""

import sys
from pathlib import Path

import orjson
import pyarrow.parquet as pq

batch = next(pq.ParquetFile(sys.argv[1]).iter_batches(64, columns=["dense_embedding"]))
vectors = batch.column("dense_embedding").to_pylist()
if len(vectors) != 64 or any(len(v) != 768 for v in vectors):
    raise ValueError("expected 64 FineWeb dense queries of dimension 768")
Path("queries.json").write_bytes(orjson.dumps(vectors))
