# Live FineWeb USL sweep

Use a quiet Linux host with systemd user scopes, 8 available CPUs, 16 GiB
free memory, at least 50 GiB free scratch and ports 19400-19403 available.
The scratch path must be short enough for a Unix socket. Use a fresh directory
for each experiment. Exclude other CPU or disk intensive work.

Build the server on the revision being measured. Generate its Python bindings
from the same checkout. Supply the Qdrant/FineWeb-10B shard
`data/00/train-part0__0047.parquet` at revision
`d153e9fad5607d5ac40b6bc663730536e7fc8e76` and the lyrbench
FineWeb 10k `all.parquet` queries. Put kit-climb on PATH. Its native
receipt format here matches kit-cloud a95702a0.

```bash
set -eu
git submodule update --init
bash deps/fetch_sources.sh
./tools/dev-container cmake --preset container-release
./tools/dev-container cmake --build build/container-release -j 8 --target luxir
repo=$PWD
scripts=$repo/tools/usl-sweep
work=$(mktemp -d)
cd "$work"
ln -s "$SHARD" fine.parquet
queries=$HOME/.cache/lyrbench/datasets/fineweb/10k/all.parquet
echo "eb6125f9b6bec33bda141d473baea796e08ec7aceb6e740cf3b6c611f1e35a75  fine.parquet" | sha256sum -c -
echo "9dfbf2c91264b110324ef45a48ad3fca782b42b3134618e7ac4370655fd2718a  $queries" | sha256sum -c -
uv venv --python 3.12 env
uv pip install --python env/bin/python pyarrow==27.0.0 numpy==2.6.0 orjson==3.13.0 protobuf==7.37.1 grpcio-tools==1.86.1 grpcio==1.86.1
env/bin/python -m grpc_tools.protoc -I"$repo/protos" --python_out=. --grpc_python_out=. luxir.proto luxir_types.proto
env/bin/python "$scripts/queries.py" "$queries"
run_rung() {
  uptime
  systemd-run --user --scope -p MemoryHigh=13G -p MemoryMax=16G -p MemorySwapMax=0 \
    taskset -c 0-7 "$scripts/rung.sh" "$1" "$2"
  env/bin/python "$scripts/fit.py" "$1" > "$1/table.md"
}
run_rung 10000 0.5
```

Before each promotion check counts, errors, memory.peak (ram_bytes),
memory.events, available disk, server.log, vector profiles and host load.
Stop on failed points or client saturation. Run `run_rung 100000 2` and
then `run_rung 1000000 2` separately. Keep the raw points.jsonl,
controls.jsonl, profiles, stats and per-shape receipts. The store directories
contain the corpus. Each rung creates its own fresh server and index.

## Interpretation

Each client warms up five operations on its own connection before the barrier.
HTTP uses persistent HTTP/1.1 and pre-encoded JSON. gRPC uses one bidirectional
stream per client. Clients submit one operation at a time, rotating through 64
query vectors with staggered starts. Lexical strings are fixed. The transport
probe looks up the same ID. Response handling includes reading the complete
HTTP body or receiving the protobuf response. Compare these as end-to-end
client stacks. CPU1 is aggregate server process CPU time per operation at one
client, including background work. The latency columns are client wall time
in microseconds. The shared CPU budget includes the clients.

The final mixed phase interleaves four AND reads with one single-document
NDJSON upsert and EOF commit, finishing complete cycles. The 1M controls
compare serial request execution on workers and, separately, one EOF commit
per ten writes per client. These controls run after their corresponding
workload and are excluded from fits. Concurrent clients can publish other
clients' changes. Batching changes visibility.

kit-climb solves nonnegative least squares on N*Q1/QN - 1. R2 uses observed
capacity QN/Q1. Peak and maximum are continuous model estimates. With zero
beta and alpha below one the peak is infinite and capacity tends to 1/alpha.
Safe is kit-climb's last tested concurrency before exceeding the fitted peak
or 100 ms p99. Local policy prices are placeholders. Ignore cost projections.
Inspect raw points and sample counts before trusting tails or extrapolating
past 16. A fit alone cannot identify a lock or prove memory saturation.

## Checks and limits

The runner expects a 16 GiB cgroup, at most eight logical CPUs and zero
swap. On a 32-thread host it stops before a point if one-minute load exceeds
20. Check other jobs and headroom before starting each rung. Sixteen clients
oversubscribe these CPUs. They do not represent sixteen independent cores.
The 8192 MiB server setting covers managed allocations only.

The seed script sends the same embedding to two vector fields, commits with
auxiliary index construction and checks the exact count. Inspect the knn
pieces in rbq1.json and rbq2.json for IVF selection. Each NAME.json is a
single profiled HTTP example, including for transport shapes. Timings are
unprofiled and use the actual named transport. The fitter checks timed
operations against deltas from the admin listener, including accepted
documents and live commit activity. It assumes exclusive use of this server.

For hotspot discovery use the envelope even if kit-climb advises against
production promotion for contention or coherency. Its cost and provisioning
decisions are unrelated to local memory safety. Compare the measured best
point with Safe. Verify suspected bottlenecks with metrics and the controls.
For example, divide luxir_search_queue_wait_seconds_sum by timed search
count, and compare luxir_commit_phase_seconds_total by phase per commit.
The mixed phase reuses IDs across points and the batched control runs on
the resulting index. Treat batching as a sensitivity check. For a decision
on durability or visibility, measure equivalent semantics on fresh stores.

The default 60-second idle merge can replace the index in the middle of a
series. The schema disables idle merges and the driver checks the commit
in each profiled request before the mixed phase. Ordinary ingest merges
remain enabled. Keep this setting consistent when comparing results.

Run `python3 tools/usl-sweep/test_fit.py` from the checkout with kit-climb
on PATH to test native receipts, counter validation and the zero-beta case.
