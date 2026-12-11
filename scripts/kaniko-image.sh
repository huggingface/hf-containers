#!/usr/bin/env bash
# Copies osscontainertools/kaniko vX.Y.Z to cr.hf.co/huggingface/hf-containers-kaniko with its
# digest, and pins it. Run it with write access to that repo, then commit src/hf_container/_pin.py.
set -euo pipefail
tag="${1:-}"
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "usage: scripts/kaniko-image.sh vX.Y.Z" >&2; exit 1; }
cd "$(dirname "$0")/.."
target="cr.hf.co/huggingface/hf-containers-kaniko:$tag"
digest="$(uv run hf-containers copy --preserve-digests "ghcr.io/osscontainertools/kaniko:$tag" "$target")"
sed -i.bak "s|\"cr.hf.co/huggingface/hf-containers-kaniko:.*\"|\"$target@$digest\"|" src/hf_container/_pin.py
rm src/hf_container/_pin.py.bak
echo "pinned $target@$digest" >&2
