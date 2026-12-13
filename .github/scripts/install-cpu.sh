#!/usr/bin/env bash
# CI seulement : les dépendances du lockfile, mais torch en version CPU.
# Le torch CUDA du lockfile tire environ 3 Go de paquets nvidia-* inutiles sur
# un runner sans GPU. En local, `uv sync --locked` reste la seule commande.
set -euo pipefail

uv lock --check
uv venv --python 3.12 --allow-existing
requirements="$(mktemp)"
uv export --locked --no-hashes --no-emit-project --format requirements-txt \
  | grep -vE '^(torch|triton|nvidia-|cuda-)' >"$requirements"
torch_version="$(uv export --locked --no-hashes --no-emit-project | sed -n 's/^torch==\([^ ;]*\).*/\1/p')"
uv pip install -r "$requirements"
uv pip install "torch==${torch_version}" --index-url https://download.pytorch.org/whl/cpu
uv pip install --no-deps -e .
uv run --no-sync python -c "import torch; assert not torch.version.cuda; print('torch', torch.__version__)"
