# The helper image this version runs, pinned by digest by scripts/release.sh.
HELPER_IMAGE = "cr.hf.co/huggingface/hf-container-helper:1.2.0@sha256:fbc2fe2aa199526a93a8297b246f37c820bb58685abed80ab55836de96948789"

# The Kaniko image `build --job` runs: osscontainertools/kaniko, copied with its digest by scripts/kaniko-image.sh.
KANIKO_IMAGE = "cr.hf.co/huggingface/hf-containers-kaniko:v1.29.3@sha256:8270cd5da1d57d522285d3761bbd3d8dbfea6d9cbf90e8105cc2f5251015827e"
