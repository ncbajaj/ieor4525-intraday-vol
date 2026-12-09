#!/usr/bin/env bash
# Only needed if compute runs on the box: split the two parquet files into <=95 MiB chunks inside the project (CopyToBox limit is 100 MiB).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tmp/chunks
for f in features features_norm; do
  src="data/features_ffill/$f.parquet"
  shasum -a 256 "$src" > "tmp/chunks/$f.sha256"
  split -b 95m -a 2 "$src" "tmp/chunks/$f.part."
done
ls -la tmp/chunks
