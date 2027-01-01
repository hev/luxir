# Copyright 2026 Yonik Seeley and Luxir contributors
# SPDX-License-Identifier: Apache-2.0
"""Load a fresh FineWeb prefix and publish both IVF overlays."""

import http.client
import sys
from urllib.parse import urlsplit

import numpy as np
import orjson
import pyarrow.parquet as pq


def send(client, action, body, mime="application/json"):
    client.request("POST", "/collections/main/_" + action, body, {"Content-Type": mime})
    res = client.getresponse()
    raw = res.read()
    if res.status != 200:
        raise RuntimeError((res.status, raw[:800]))
    for line in raw.splitlines() if mime.endswith("ndjson") else [raw]:
        row = orjson.loads(line)
        if "error" in row or row.get("status", "ok") != "ok" or row.get("errors"):
            raise RuntimeError(line[:800])
    return row


def batches(source, count):
    pos = 0
    for batch in pq.ParquetFile(source).iter_batches(
        500, columns=["text", "url", "token_count", "dense_embedding"]
    ):
        vectors = (
            batch.column("dense_embedding")
            .flatten()
            .to_numpy()
            .astype(np.float32)
            .reshape(len(batch), 768)
        )
        output = bytearray()
        for vec, text, url, tokens in zip(
            vectors,
            batch.column("text"),
            batch.column("url"),
            batch.column("token_count"),
            strict=True,
        ):
            if not np.isfinite(vec).all() or not vec.any():
                raise ValueError(pos)
            doc = {
                "id": str(pos),
                "body_t": text.as_py(),
                "domain_s": urlsplit(url.as_py()).hostname or "unknown",
                "tokens_i": tokens.as_py(),
                "one_v": vec,
                "two_v": vec,
            }
            output.extend(
                orjson.dumps(
                    doc, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_APPEND_NEWLINE
                )
            )
            pos += 1
            if pos == count:
                yield output
                return
        yield output
    raise ValueError("short input")


def seed(source, count):
    client = http.client.HTTPConnection("127.0.0.1", 19400, timeout=3600)
    fields = {
        name: {
            "type": "vector",
            "dims": 768,
            "metric": "cosine",
            "ann": {"codec": "rabitq", "rabitq": {"bits": bits}},
        }
        for bits, name in enumerate(["one_v", "two_v"], 1)
    }
    admin = http.client.HTTPConnection("127.0.0.1", 19402, timeout=60)
    # A default idle merge can rewrite the layout halfway through a series.
    schema = {"fields": fields, "merge_policy": {"idle_merge_after_ms": 0}}
    print(send(admin, "schema", orjson.dumps(schema)))
    for i, body in enumerate(batches(source, count), 1):
        send(client, "update", body, "application/x-ndjson")
        if i % 20 == 0:
            print(i * 500, flush=True)
    print(
        send(
            client,
            "update",
            b'{"commit":{"wait_for_merges":true,"build_aux_indexes":["*"]}}',
        )
    )
    result = send(
        client, "search", b'{"query":{"all":true},"limit":0,"count_limit":-1}'
    )
    print(result)
    if int(result["found"]) != count:
        raise ValueError("wrong live count")


if __name__ == "__main__":
    seed(sys.argv[1], int(sys.argv[2]))
