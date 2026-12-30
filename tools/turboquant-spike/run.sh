#!/usr/bin/env bash
# Build the spike in the Luxir dev image and run the ladder, capped at 8 CPUs / 20 GiB.
#
# usage: run.sh WORK_DIR [RUNG ...]     (default rungs: 10k 100k 1m)
# WORK_DIR gets the converted data, the binary and results-<rung>.csv.
# Needs python3 with pyarrow and numpy (override with PYTHON=) and docker.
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
image=${LUXIR_DEV_IMAGE:-$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -m1 'luxir-dev:')}

dock() {
  docker run --rm --network none --cpus 8 --memory 20g --memory-swap 20g \
    -e OPENBLAS_NUM_THREADS=1 \
    -v "$repo:/src:ro" -v "$work:/work" "$image" bash -ec "$1"
}

dock '
  T=$(ls -d /opt/vcpkg/installed/x64-linux-*v2 | head -1)
  F="-std=c++23 -O3 -march=native -DNDEBUG -fopenmp -I/src/src -I$T/include"
  g++ $F -ffp-contract=off -c /src/src/luxir/query/RaBitQScorer.cpp -o /work/RaBitQScorer.o
  g++ $F -c /src/tools/turboquant-spike/spike.cpp -o /work/spike.o
  g++ -fopenmp /work/spike.o /work/RaBitQScorer.o -o /work/spike \
    -L$T/lib -lfaiss -lopenblas -lfmt -lspdlog -lpthread
'

declare -A rows=([10k]=10000 [100k]=100000 [1m]=1000000)
for r in "${rungs[@]}"; do
  mkdir -p "$work/$r"
  [ -f "$work/$r/gt.i32" ] || "$python" "$here/prep.py" "$data/$r" "$work/$r" "${rows[$r]}"
  dock "/work/spike /work/$r ${rows[$r]} 8 > /work/results-$r.csv"
done
