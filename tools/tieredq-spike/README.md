# TieredQ spike

Benchmarks [TieredQ](https://github.com/SeanPedersen/TieredQ) (commit
`5f9d0473a56d70322165bbcd578594ec88ad00cc`, version 0.3.0 plus later commits)
against the FineWeb RaBitQ baselines of hev/luxir#11. No engine code.

```bash
# fetch, build TieredQ, run every stage (8 CPUs, 20 GiB; needs docker)
tools/tieredq-spike/run.sh WORK_DIR
# caller sweep for the USL fit, inside the same image
docker run --rm --network none --cpus 8 --memory 20g -v $PWD/tools/tieredq-spike:/src:ro \
  -v WORK_DIR:/work python:3.13-bookworm \
  /work/venv/bin/python /src/sweep.py /work/arrays /work/results 768 960 1152 1536
# the same sweep for RaBitQ (see rabitq_sweep.sh), then the tables
RABITQ_REPO=CHECKOUT tools/tieredq-spike/rabitq_sweep.sh WORK_DIR RBQ_WORK_DIR
tools/tieredq-spike/summarize.py WORK_DIR/results
```

`summarize.py` with no argument reads the committed `results/` (the 2026-12-31
run on `oven`, Ryzen 9 9955HX, shared host). `results/rabitq-1m.csv` is the
hev/luxir#11 benchmark (`f568685d`) rerun on the same data and host.

- `bench.py`: one build or search of one index, as its own process.
- `run.py`: the stages `10k 100k 1m refine graph oos`.
- `prep.py`, `exact.py`: data conversion and exact FP32 ground-truth checks.
- Recall is strict id overlap with the exact top 10; `recall_tie` in the JSON
  also counts rows tying the 10th score.
- `serve_rss_mb` includes the corpus loaded for tie checks; it is not the
  index's memory. Use `build.storage_bytes` for that.
