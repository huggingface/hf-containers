#!/usr/bin/env bash
# Copies the Kaniko image `build --job` runs to cr.hf.co/huggingface/kaniko, with its digest, and pins it.
#
#   scripts/kaniko-image.sh vX.Y.Z
#
# The source is osscontainertools/kaniko (the maintained fork that publishes images). Run it logged in
# with write access to cr.hf.co/huggingface/kaniko (public), then commit src/hf_container/_pin.py.
set -euo pipefail

tag="${1:-}"
if [[ ! "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "usage: scripts/kaniko-image.sh vX.Y.Z" >&2
  exit 1
fi
cd "$(dirname "$0")/.."
source="ghcr.io/osscontainertools/kaniko"
target="cr.hf.co/huggingface/kaniko"
pin=src/hf_container/_pin.py

token="$(curl -fsS "https://ghcr.io/token?scope=repository:osscontainertools/kaniko:pull" | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')"
digest="$(curl -fsSI -H "Authorization: Bearer $token" \
  -H "Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json" \
  "https://ghcr.io/v2/osscontainertools/kaniko/manifests/$tag" | tr -d '\r' | sed -n 's/^docker-content-digest: //Ip')"
if [[ ! "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  echo "no digest for $source:$tag" >&2
  exit 1
fi
echo "copying $source:$tag@$digest" >&2
pushed="$(uv run hf-containers copy --preserve-digests "$source@$digest" "$target:$tag")"
if [[ "$pushed" != "$digest" ]]; then
  echo "$target:$tag got $pushed, not $digest" >&2
  exit 1
fi
sed -i.bak "s|^KANIKO_IMAGE = .*|KANIKO_IMAGE = \"$target:$tag@$digest\"|" "$pin" && rm "$pin.bak"
echo "pinned $target:$tag@$digest" >&2
