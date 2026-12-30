#!/usr/bin/env bash
# Build the benchmark in a Luxir build image and run the ladder, capped at
# 8 CPUs / 20 GiB.
#
# usage: run.sh WORK_DIR [RUNG ...]     (default rungs: 10k 100k 1m)
# WORK_DIR gets the converted data, the binary and results-<rung>.csv.
# Needs python3 with pyarrow and numpy (override with PYTHON=), docker, and a
# rootless daemon (or a WORK_DIR writable by the container's root).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
work=$(mkdir -p "$1" && cd "$1" && pwd)
shift
rungs=("$@")
[ ${#rungs[@]} -eq 0 ] && rungs=(10k 100k 1m)
data=${LYRBENCH_DATA:-$HOME/.cache/lyrbench/fineweb}
python=${PYTHON:-python3}
export OMP_NUM_THREADS=8  # also caps pyarrow in prep.py
image=${LUXIR_DEV_IMAGE:-luxir-sync-gcc:16.2.0}

dock() {
  docker run --rm --network none --cpus 8 --memory 20g --memory-swap 20g \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=8 \
    -v "$repo:/src:ro" -v "$work:/work" "$image" bash -ec "$1"
}

dock '
  T=$(ls -d /opt/vcpkg/installed/x64-linux-*v2 | head -1)
  # x86-64-v2 is the shipped baseline; the kernels select their level at run time.
  F="-std=c++23 -O3 -march=x86-64-v2 -DNDEBUG -fopenmp -I/src/src -I$T/include"
  for s in RaBitQScorer RaBitQ2Scorer; do
    g++ $F -ffp-contract=off -c /src/src/luxir/query/$s.cpp -o /work/$s.o
  done
  g++ $F -c /src/tools/rabitq2-bench/bench.cpp -o /work/bench.o
  g++ -fopenmp /work/bench.o /work/RaBitQScorer.o /work/RaBitQ2Scorer.o -o /work/bench \
    -L$T/lib -lfaiss -lopenblas -lfmt -lpthread
'

declare -A rows=([10k]=10000 [100k]=100000 [1m]=1000000)
for r in "${rungs[@]}"; do
  mkdir -p "$work/$r"
  [ -f "$work/$r/gt.i32" ] || "$python" "$here/prep.py" "$data/$r" "$work/$r" "${rows[$r]}"
  dock "/work/bench /work/$r ${rows[$r]} > /work/results-$r.csv"
done
