# Native TieredQ prototype

The codec targets single-valued, normalized cosine vectors. A schema example
for a 768-dimensional vector field is

```json
{
  "type": "vector",
  "dims": 768,
  "metric": "cosine",
  "ann": {
    "codec": "tieredq",
    "nlist": 1000,
    "tieredq": {"bits_per_dim": 1.25, "no_rescore": true}
  }
}
```

The rate applies to the PCA code, including the sign plane. The writer rounds
the bit budget to the nearest bit (at least one), then pads to a 16-bit word.
The segment shares one orthogonal basis trained on centered IVF residuals.
A normalized Hadamard transform mixes adjacent PCs of equal width in that
basis. Row metadata consists of three signed 16-bit numbers for the mean
projection, code normalization and list-direction correction. The gate uses
a heuristic margin around a sign estimate. It can lose candidates.

With `no_rescore`, flush buffers training vectors, then writes one index
image directly in the values slice. Presence metadata maps ranks to docs.
The image occupies whole fixed-stride units to preserve the column framing.
There is no raw column, duplicate overlay or exact search. Multiple segments
are searched independently. Automatic merges skip these segments and forced
merges reject them. Independent frames cannot be concatenated. Retain an
external source to reindex. Selecting vector fields for separate document
storage can independently retain their inputs.

With the default `no_rescore: false`, request a `vec.<field>` overlay at
commit. The raw vectors survive and supply exact rescoring, exact scans and
merge training data. Without an overlay the raw column remains searchable.
The prototype supports document kNN with a default of 64 probes, or an
explicit per-segment probe count. Groups and descendant queries are excluded.
The prototype pins the whole image per query and copies the routing model.
It is intended for local segments. The benchmark reuses a loaded model.

## Reproduce the FineWeb ladder

Use the normalized arrays from the #613 spike's `prep.py` with matching
ground truth for each prefix. The harness expects little-endian, contiguous
float32 corpus and query matrices, and int64 top-10 IDs. It measures the
native codec directly, excluding collection ingest, document metadata and
request setup. Build timing includes serialization and column padding.
Run inside luxir-sync-gcc:16.2.0 with the arrays mounted at /arrays and
limits of 8 CPUs and 20 GiB.

```sh
set -e
p=/opt/vcpkg/installed/x64-linux-luxir-v2
g++ -std=c++23 -O3 -Isrc -I"$p/include/openblas" src/luxir/codec/TieredQ.cpp \
  tools/tieredq/bench.cpp "$p/lib/libopenblas.a" -lgfortran -lpthread -o /tmp/tieredq
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for rung in 10k 100k 1m; do
  for rate in 1.25 2; do
    taskset -c 0-7 /tmp/tieredq /arrays "$rung" "$rate" 8
  done
done > /tmp/measurements
python3 tools/tieredq/tables.py < /tmp/measurements
```

Each point times all 1,000 queries, with three passes at 64 and 128 probes
and one pass at 1,000 probes. All callers partition the same queries.
Fit alpha and beta by nonnegative least squares on N/C(N)-1 and compute
R^2 on relative throughput. The projected peak extrapolates beyond the
observations when N_peak exceeds eight. With beta zero the reported maximum
is the asymptote. Capacity uses decimal TB and excludes operational reserves.

For the two-cache-domain sensitivity check on oven, use the optional final
argument to limit probes and spread callers across both groups of cores.

```sh
for rate in 1.25 2; do
  taskset -c 0-3,8-11 /tmp/tieredq /arrays 1m "$rate" 8 128
done
```

To measure completion-driven scheduling separately, set `TIEREDQ_QUEUE=1`
and allow the same eight workers to run on cores 0-15. This comparison
changes both scheduling and the allowed CPU set. Keep the fixed-partition
ladder as the primary result.

```sh
for rate in 1.25 2; do
  TIEREDQ_QUEUE=1 taskset -c 0-15 /tmp/tieredq /arrays 1m "$rate" 8 128
done
```

For a queue comparison that keeps CPU placement the same as the primary
sweep, repeat the last command with `taskset -c 0-7`. The captured outputs
are `measurements.txt` (primary), `split.txt` (two L3 domains), `queued.txt`
(queue on 0-15) and `control.txt` (queue on 0-7). Feed each file separately
to `tables.py`.
