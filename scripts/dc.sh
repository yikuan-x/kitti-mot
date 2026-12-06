#!/usr/bin/env bash
# Run a command inside the dev container (kitti-mot:dev, built from docker/Dockerfile.dev) with the repo
# mounted at /workspace and the GPU attached. Strict reuse: never pulls or builds images.
#   bash scripts/dc.sh cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   bash scripts/dc.sh bash -lc 'ctest --test-dir build --output-on-failure'
# IMAGE=kitti-mot:runtime bash scripts/dc.sh ...   to use the base runtime image instead.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST_ROOT="$(cd "$ROOT" && (pwd -W 2>/dev/null || pwd))"   # Windows path under Git Bash, plain path elsewhere
export MSYS_NO_PATHCONV=1                                  # stop Git Bash from rewriting /workspace
exec docker run --pull=never --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e TRT_EXTRA_FLAGS \
  -v "$HOST_ROOT:/workspace" -w /workspace "${IMAGE:-kitti-mot:dev}" "$@"
