# The helper image this version runs, pinned by digest by scripts/release.sh.
HELPER_IMAGE = "cr.hf.co/huggingface/hf-containers-helper:1.3.0@sha256:06b9b0851f7ddd101cc63eac99e5c8a032e0bd88a841b2ccbd37518b7b4624b3"

# The Kaniko image `build --job` runs: osscontainertools/kaniko, copied with its digest by scripts/kaniko-image.sh.
KANIKO_IMAGE = "cr.hf.co/huggingface/hf-containers-kaniko:v1.29.3@sha256:8270cd5da1d57d522285d3761bbd3d8dbfea6d9cbf90e8105cc2f5251015827e"
