#!/usr/bin/env bash
# Fetch the FineWeb 10k/100k/1m ground truth and the source parquet, checking hashes.
#
# usage: fetch.sh DATA_DIR
set -euo pipefail
mkdir -p "$1"/{src,10k,100k,1m}
cd "$1"
gt=https://huggingface.co/datasets/hevlayer/FineWeb-1B-ground-truth/resolve/a515e22b9267d931812b9b565388d331dfc7ed0a
for r in 10k 100k 1m; do
  for f in slice.json SHA256SUMS all.parquet bf_all_dense_k1000.parquet; do
    curl -sSfL --retry 3 -o "$r/$f" "$gt/$r/$f"
  done
  (cd "$r" && grep -E ' (\./)?(slice.json|all.parquet|bf_all_dense_k1000.parquet)$' SHA256SUMS | sha256sum -c)
done
curl -sSfL --retry 3 -o src/train-part0__0047.parquet \
  https://huggingface.co/datasets/Qdrant/FineWeb-10B/resolve/d153e9fad5607d5ac40b6bc663730536e7fc8e76/data/00/train-part0__0047.parquet
echo "eb6125f9b6bec33bda141d473baea796e08ec7aceb6e740cf3b6c611f1e35a75  src/train-part0__0047.parquet" | sha256sum -c
