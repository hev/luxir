#!/usr/bin/env bash
# The same caller sweep for the RaBitQ baselines: builds PR hev/luxir#11's
# benchmark with rabitq_sweep.inc inserted and runs it at 1m.
#
# usage: rabitq_sweep.sh WORK_DIR RBQ_WORK_DIR
# RBQ_WORK_DIR is a finished `tools/rabitq2-bench/run.sh RBQ_WORK_DIR 1m` run of
# the checkout named by RABITQ_REPO (it has 1m/ converted data).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(cd "$1" && pwd)
rbq=$(cd "$2" && pwd)
repo=${RABITQ_REPO:?checkout of d/luxir-rabitq2-norescore-simd-20261230}
sed -e '/for (size_t nprobe : {16, 32, 64, 128, 1000}) {/e cat '"$here/rabitq_sweep.inc" \
  "$repo/tools/rabitq2-bench/bench.cpp" > "$rbq/sweep.cpp"
docker run --rm --network none --cpus 8 --memory 20g --memory-swap 20g \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=8 -v "$repo:/src:ro" -v "$rbq:/work" \
  "${LUXIR_DEV_IMAGE:-luxir-sync-gcc:16.2.0}" bash -ec '
  T=$(ls -d /opt/vcpkg/installed/x64-linux-*v2 | head -1)
  F="-std=c++23 -O3 -march=x86-64-v2 -DNDEBUG -fopenmp -I/src/src -I$T/include"
  g++ $F -c /work/sweep.cpp -o /work/sweep.o
  g++ -fopenmp /work/sweep.o /work/RaBitQScorer.o /work/RaBitQ2Scorer.o -o /work/sweep-bench \
    -L$T/lib -lfaiss -lopenblas -lfmt -lpthread
  /work/sweep-bench /work/1m 1000000' | grep '^S,' > "$work/results/sweep-rabitq.csv"
