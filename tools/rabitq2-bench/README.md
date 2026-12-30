# No-rescore 2-bit RaBitQ benchmark

Compares `RaBitQ2Scorer` over `RaBitQ2List` against FAISS IVF RaBitQ 2-bit
(its own two-stage search, and its distance computer on every probed row) and
Luxir's 1-bit `RaBitQScorer`, on the FineWeb rungs of lyrbench.

    PYTHON=/path/to/python-with-pyarrow run.sh WORK_DIR [10k 100k 1m]

All methods share one IVF (nlist 1000, spherical k-means on rotated vectors),
1000 queries and exact FP32 ground truth. Codes are FAISS codes completed as
`VectorIndexBuilder` completes them. Latencies include the coarse probe and,
for the compact lists, decoding the ids of the 10 results; they exclude the
query rotation, which every method shares. QPS 8t runs one query per thread.
Each method takes three passes over the queries in turn with the others, and
reports each query's best time and the best QPS, so that other load on a shared
host weighs less. The `-hot` rows run each query four times and time the last,
with 16 probes, whose lists fit in cache.

The `# bytes` lines are the sizes of the packed lists plus the FP32 centroids
and a 16-byte list entry per list. The `luxir-*-today` lines are the arithmetic
size of the current overlay's codes, factors, amplitude and raw ids without the
FP32 column; they are not measured files.
