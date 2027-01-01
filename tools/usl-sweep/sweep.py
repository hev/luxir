# Copyright 2026 Yonik Seeley and Luxir contributors
# SPDX-License-Identifier: Apache-2.0
"""One process and persistent connection per closed-loop client."""

import asyncio
import http.client
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path
from time import monotonic, process_time, sleep

import orjson


def workloads(vectors):
    def search(q, **kw):
        return dict(query=q, fields=["id"], limit=10, **kw)

    def match(words, op="or"):
        return {"match": {"body_t": words, "operator": op}}

    def instant(q, **kw):
        return search({"instant_query": dict(q=q, fields=["body_t"], **kw)})

    def knn(v, field="one_v", k=20):
        return {"knn": {"field": field, "query": v, "k": k}}

    lexical = match("new york", "and")
    bounds = [{"range": {"field": "tokens_i", "gte": 300, "lt": 900}}]
    yield "and", [search(lexical)]
    yield "or", [search(match("new york city"))]
    yield (
        "or20",
        [
            search(
                match(
                    "new york city world news school music health food home business art university science history water time technology sports games"
                )
            )
        ],
    )
    yield "phrase", [search({"phrase": {"field": "body_t", "text": "new york"}})]
    yield "prefix", [instant("new yo")]
    yield "typo", [instant("yrok city")]
    yield (
        "popular",
        [instant("new yo", popularity={"field": "tokens_i", "reference": 500})],
    )
    yield "range", [search(lexical, filter=bounds)]
    yield (
        "any4096",
        [search({"any_of": {"field": "id", "values": list(map(str, range(4096)))}})],
    )
    yield (
        "facets",
        [
            search(
                {"all": True},
                ops={
                    "domains": {"field_facet": {"field": "domain_s", "limit": 10}},
                    "size": {
                        "range_facet": {
                            "field": "tokens_i",
                            "start": 0,
                            "end": 5000,
                            "gap": 250,
                        }
                    },
                },
            )
        ],
    )
    yield "rbq1", [search(knn(v)) for v in vectors]
    yield "rbq2", [search(knn(v, "two_v")) for v in vectors]
    yield "filtered", [search(knn(v), filter=bounds) for v in vectors]
    yield (
        "hybrid",
        [
            {
                "ops": {
                    "mix": {
                        "fusion": {
                            "rrf": {},
                            "sources": {
                                "lex": {"query": lexical, "limit": 100},
                                "vec": {"query": knn(v, k=100), "limit": 100},
                            },
                            "fields": ["id"],
                            "limit": 10,
                        }
                    }
                }
            }
            for v in vectors
        ],
    )
    fast = search({"expr": {"q": "id:1234"}})
    for wire in ["http", "tcp", "uds"]:
        yield wire, [fast]
    yield "rw", [search(lexical)]


def post(client, body, write=False, commit=True):
    path, mime = ("update?commit=true", "x-ndjson") if write else ("search", "json")
    if write and not commit:
        path = "update"
    client.request(
        "POST",
        "/collections/main/_" + path,
        body,
        {"Content-Type": "application/" + mime},
    )
    res = client.getresponse()
    raw = res.read()
    if res.status != 200 or b'"error":' in raw:
        raise RuntimeError((res.status, raw[:800]))
    return raw


async def worker(index, name, bodies, seconds, barrier):
    if name in ("tcp", "uds"):
        import grpc
        from luxir_pb2_grpc import SearcherStub
        from luxir_types_pb2 import SearchRequest

        addr = (
            "127.0.0.1:19401"
            if name == "tcp"
            else "unix:" + str(Path("fw.sock").absolute())
        )
        channel = grpc.aio.insecure_channel(addr)
        stream = SearcherStub(channel).Search(timeout=seconds + 60)
        request = SearchRequest(collection="main")
        top = request.ops["main"].top_docs
        top.query.expr.q = "id:1234"
        top.limit = 10
        top.fields.append("id")

        async def op(i):
            await stream.write(request)
            result = await stream.read()
            if result.HasField("error") or result.more or not result.ops:
                raise RuntimeError(str(result)[:500])
    else:
        client = http.client.HTTPConnection("127.0.0.1", 19400, timeout=60)

        async def op(i):
            if name in ("rw", "batched") and (i + index) % 5 == 0:
                post(
                    client,
                    orjson.dumps(
                        {
                            "id": f"live-{index}-{i}",
                            "body_t": "new york city",
                            "tokens_i": i,
                        }
                    )
                    + b"\n",
                    True,
                    name == "rw" or (i + index) % 50 == 0,
                )
            else:
                post(client, bodies[(i + index) % len(bodies)])

    for i in range(-5, 0):
        await op(i)
    barrier.wait(60)
    start = monotonic()
    cpu = process_time()
    samples = []
    now = start
    while now - start < seconds or (name in ("rw", "batched") and len(samples) % 5):
        await op(len(samples))
        end = monotonic()
        samples.append((end - now) * 1000)
        now = end
    used = process_time() - cpu
    if name in ("tcp", "uds"):
        await channel.close()
    return samples, start, now, used


def run(*args):
    try:
        return asyncio.run(worker(*args, gate))
    except Exception:
        gate.abort()
        raise


def init(barrier):
    global gate
    gate = barrier


def snapshot(pid):
    admin = http.client.HTTPConnection("127.0.0.1", 19402, timeout=10)
    admin.request("GET", "/metrics")
    response = admin.getresponse()
    raw = response.read()
    if response.status != 200:
        raise RuntimeError(raw[:300])
    counters = {}
    for line in raw.decode().splitlines():
        if (
            line.startswith(
                ("luxir_search", "luxir_index", "luxir_commit", "luxir_ingest")
            )
            and "_bucket" not in line
        ):
            key, value = line.rsplit(" ", 1)
            counters[key] = float(value)
    counters["cpu_s"] = sum(
        map(int, Path(f"/proc/{pid}/stat").read_text().split()[13:15])
    ) / os.sysconf("SC_CLK_TCK")
    return counters


def point(name, bodies, n, seconds, pid):
    if os.getloadavg()[0] > 20:
        raise RuntimeError("host busy")
    barrier = mp.Barrier(n + 1)
    with mp.Pool(n, init, (barrier,)) as pool:
        results = pool.starmap_async(
            run, [(j, name, bodies, seconds) for j in range(n)]
        )
        deadline = monotonic() + 90
        while barrier.n_waiting < n:
            if results.ready():
                results.get()
            if barrier.broken or monotonic() > deadline:
                raise RuntimeError("worker failed during warmup")
            sleep(0.005)
        before = snapshot(pid)
        barrier.wait(60)
        rows = results.get(timeout=seconds + 90)
        after = snapshot(pid)
    lat = sorted(t for times, *_ in rows for t in times)
    duration = max(row[2] for row in rows) - min(row[1] for row in rows)
    delta = {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}
    return {
        "name": name,
        "n": n,
        "count": len(lat),
        "ops_s": len(lat) / duration,
        "p50_ms": lat[math.ceil(0.5 * len(lat)) - 1],
        "p99_ms": lat[math.ceil(0.99 * len(lat)) - 1],
        "client_cpu_pct": 100 * sum(row[3] for row in rows) / duration / n,
        "elapsed_s": duration,
        "metrics": delta,
    }


def sweep(pid, seconds, out):
    vectors = orjson.loads(Path("queries.json").read_bytes())
    client = http.client.HTTPConnection("127.0.0.1", 19400, timeout=60)
    commit = None
    for name, queries in workloads(vectors):
        profile = post(client, orjson.dumps(dict(queries[0], profile=True)))
        current = orjson.loads(profile)["commit"]
        if commit is not None and current != commit:
            raise RuntimeError(f"index changed before {name}: {commit} -> {current}")
        commit = current
        (out / (name + ".json")).write_bytes(profile)
        if not seconds:
            print(name, profile[:120])
            continue
        bodies = list(map(orjson.dumps, queries))
        for n in (1, 2, 4, 8, 16):
            result = point(name, bodies, n, seconds, pid)
            print(name, n, round(result["ops_s"], 1), flush=True)
            with (out / "points.jsonl").open("ab") as f:
                f.write(orjson.dumps(result) + b"\n")

        # Paired diagnostic runs are separate from the default-policy USL fit.
        if out.name == "1000000" and name in (
            "or20",
            "prefix",
            "popular",
            "typo",
            "facets",
            "rbq1",
            "rbq2",
            "hybrid",
            "rw",
        ):
            control = "batched" if name == "rw" else name + "-serial"
            if name != "rw":
                bodies = [orjson.dumps(dict(q, max_parallel=1)) for q in queries]
            for n in (1, 8, 16):
                result = point(control, bodies, n, seconds, pid)
                print(control, n, round(result["ops_s"], 1), flush=True)
                with (out / "controls.jsonl").open("ab") as f:
                    f.write(orjson.dumps(result) + b"\n")


if __name__ == "__main__":
    sweep(int(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3]))
