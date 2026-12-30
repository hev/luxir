# TurboQuant / Matryoshka / bitpacked-id spike

Throwaway measurement harness for vector-code bytes per row against
recall@10 on FineWeb gte-multilingual-base embeddings. Not part of the engine
build.

    python3 -m venv /tmp/v && /tmp/v/bin/pip install pyarrow numpy
    PYTHON=/tmp/v/bin/python tools/turboquant-spike/run.sh /tmp/spike-work
    /tmp/v/bin/python tools/turboquant-spike/summarize.py /tmp/spike-work/results-*.csv

`run.sh` builds `spike.cpp` with `src/luxir/query/RaBitQScorer.cpp` inside the
Luxir dev image (for FAISS) under `--cpus 8 --memory 20g`, and reads the
lyrbench cache at `~/.cache/lyrbench/fineweb/{10k,100k,1m}` (`LYRBENCH_DATA`).

## What is measured

- Luxir pieces used as is: `VectorRotation::FHT_KAC` with the RaBitQ seed, and
  `RaBitQScorer` (4 query bits) for 1-bit lists. 2/4-bit lists use FAISS's
  RaBitQ distance computer, as Luxir does, but score every row with all bits
  (Luxir gates on the 1-bit estimate first).
- `VectorIndexBuilder::finishRaBitQCode`'s sign-factor rewrite is copied into
  the harness. Luxir's IVF training and overlay format are not exercised.
- IVF: one per dimension, `nlist = sqrt(N)`, spherical k-means, shared by all
  methods.
- `TQ*`: Lloyd-Max scalar codes of the rotated unit vector. `TQr*`: the same on
  the residual to the list centroid plus one scale byte; `u` rescales the scale
  byte so the estimate is unbiased (RaBitQ's correction).
- `+QJL`: d extra sign bits of a second rotation of the quantization error;
  `QJL` shares one error norm, `QJLn` stores one byte per row.
- `id_packed_b`: 128-id frame-of-reference delta blocks, computed from the real
  lists. The scan itself reads a plain u32 array, so decode cost is not timed.
- `all_in_b` = code + meta + packed ids + (centroids and offsets)/N.
- `pages`: 4 KiB pages of the probed lists, computed, not measured. Rescoring
  adds up to 100 random reads.
- Latency is in RAM. The `TQ*` float kernels are not tuned; do not read their
  latency as the cost of the format.
- Ground truth was computed from fp16 sources; 1000 of the 100k dense queries
  (every 100th) are used.

## Results

`results/` holds the CSVs of the 2026-12-30 run on `oven` (Ryzen 9 9955HX),
the gate and IVF-build lines of the 1M log, and `tables.md` from `summarize.py`.
The `RaBitQ3` rows were appended from a second run of the same harness.
