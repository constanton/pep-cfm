#!/usr/bin/env bash
set -euo pipefail

logdir="outputs"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ ! -x .venv/bin/tensorboard ]]; then
    echo "Missing .venv/bin/tensorboard; run: uv pip install --python .venv/bin/python tensorboard" >&2
    exit 1
fi

CUDA_VISIBLE_DEVICES="" exec .venv/bin/tensorboard \
    --logdir "$logdir" --host 127.0.0.1 --port 6006 "$@"
