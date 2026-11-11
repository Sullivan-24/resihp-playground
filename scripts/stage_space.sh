#!/usr/bin/env bash
# Stage a self-contained Hugging Face Space (Docker SDK) from this repository.
#
#   scripts/stage_space.sh [out_dir]                      # default: build/space
#   hf repos create <user>/<space> --type space --space-sdk docker --public
#   hf upload <user>/<space> build/space . --type space   # publish
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/build/space}"

rm -rf "$out"
mkdir -p "$out/webapp"
cp "$root/Dockerfile" "$root/.dockerignore" "$root/pyproject.toml" "$out/"
cp "$root/deploy/space/README.md" "$out/README.md"
rsync -a --exclude __pycache__ "$root/resim" "$out/"
cp "$root/webapp/__init__.py" "$out/webapp/"
rsync -a --exclude __pycache__ --exclude cache "$root/webapp/backend" "$out/webapp/"
rsync -a --exclude node_modules --exclude dist --exclude '*.tsbuildinfo' "$root/webapp/frontend" "$out/webapp/"

echo "Staged the Space in $out"
