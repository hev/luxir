#!/usr/bin/env bash
# Build TieredQ at a pinned commit and run the ladder in containers capped at
# 8 CPUs / 20 GiB.
#
# usage: run.sh WORK_DIR [STAGE ...]   (default: 10k 100k 1m refine graph oos)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mkdir -p "$1" && cd "$1" && pwd)
shift
stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(10k 100k 1m refine graph oos)
sha=5f9d0473a56d70322165bbcd578594ec88ad00cc
image=python:3.13-bookworm

mkdir -p "$work/tq" "$work/data" "$work/arrays" "$work/results"
[ -f "$work/data/src/train-part0__0047.parquet" ] || bash "$here/fetch.sh" "$work/data"
if [ ! -d "$work/tq/TieredQ-$sha" ]; then
  curl -sSfL "https://codeload.github.com/SeanPedersen/TieredQ/tar.gz/$sha" | tar -xz -C "$work/tq"
fi
if [ ! -x "$work/venv/bin/python" ]; then
  docker run --rm --cpus 8 --memory 20g --memory-swap 20g -v "$work:/work" "$image" bash -ec "
    python -m venv /work/venv
    /work/venv/bin/pip install -q numpy==2.3.5 pyarrow==22.0.0 cmake ninja
    PATH=/work/venv/bin:\$PATH CMAKE_BUILD_PARALLEL_LEVEL=8 /work/venv/bin/pip install -q /work/tq/TieredQ-$sha"
fi
dock() {
  docker run --rm --network none --cpus 8 --memory 20g --memory-swap 20g \
    -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 \
    -v "$here:/src:ro" -v "$work:/work" "$image" /work/venv/bin/python "$@"
}
[ -f "$work/arrays/bruteforce.json" ] || dock /src/prep.py /work/data /work/arrays
dock -u /src/run.py /work/arrays /work/results "${stages[@]}"
