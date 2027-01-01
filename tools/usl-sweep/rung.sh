#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a fresh systemd scope in the directory with the venv and inputs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$1
seconds=$2
mkdir "$out"
group=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
[[ $(cat "$group/memory.max") == 17179869184 ]]
[[ $(cat "$group/memory.swap.max") == 0 ]]
taskset -pc $$
[[ $(nproc) -le 8 ]]
if curl -s --max-time 1 http://127.0.0.1:19400/health; then exit 1; fi
uptime
awk '$1 > 20 {exit 1}' /proc/loadavg
"$here"/../../build/container-release/bin/luxir --server.workers=8 \
  --server.host=127.0.0.1 --server.http.port=19400 --server.grpc.port=19401 \
  --server.grpc.unix-socket="$PWD/fw.sock" --max-ram-mb=8192 \
  --store.backend=fs --store.data-dir="$PWD/$out/store" >"$out/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
echo "$pid" >"$out/pid"
for _ in {1..120}; do
  if curl -fs http://127.0.0.1:19400/health; then break; fi
  kill -0 "$pid"
  sleep 1
done
curl -fsS http://127.0.0.1:19400/health
kill -0 "$pid"
start=$SECONDS
env/bin/python -u "$here/seed.py" fine.parquet "$out"
echo "seed $((SECONDS-start))s"
curl -fsS http://127.0.0.1:19402/_stats >"$out/stats.json"
uptime
awk '$1 > 20 {exit 1}' /proc/loadavg
env/bin/python -u "$here/sweep.py" "$pid" "$seconds" "$out"
cat "$group/memory.peak" >"$out/ram_bytes"
du -sb "$out/store" | cut -f1 >"$out/disk_bytes"
cat "$group/memory.events"
uptime
