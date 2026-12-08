"""The build context of `build --job`: a repo or bucket folder, mounted as it is, or a local directory, synced
first to a folder of its own in the user's `jobs-artifacts` bucket (as `hf jobs run -v` does)."""

from __future__ import annotations

import hashlib
import os
import platform
import posixpath
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import click

from .dockerignore import DockerIgnore

if TYPE_CHECKING:
    from huggingface_hub import HfApi, Volume

ARTIFACTS = "jobs-artifacts"
FOLDER = "containers-build"
"""The folder of `jobs-artifacts` that local contexts are synced under, one subfolder each."""
SYNC_WINDOW_MS = 1000
"""Modification times this close are the same: what `hf buckets sync` allows."""


def dockerfile_path(dockerfile: str) -> str:
    """`-f`, a path inside the context."""
    path = posixpath.normpath(dockerfile)
    if path.startswith(("/", "../")) or path == "..":
        raise click.ClickException(f"-f {dockerfile}: the Dockerfile must be a path inside the context")
    return path


def remote_context(uri: str, mount_path: str) -> Volume:
    """`hf://{buckets,models,datasets,spaces}/...`, mounted read-only."""
    from huggingface_hub import Volume
    from huggingface_hub.errors import HfUriError
    from huggingface_hub.utils import parse_hf_uri

    try:
        parsed = parse_hf_uri(uri)
    except HfUriError as e:
        raise click.ClickException(str(e)) from None
    if parsed.type not in ("bucket", "model", "dataset", "space"):
        raise click.ClickException(f"{uri}: the context is a bucket, model, dataset or Space folder")
    return Volume(
        type=parsed.type,
        source=parsed.id,
        mount_path=mount_path,
        revision=parsed.revision,
        path=parsed.path_in_repo or None,
        read_only=True,
    )


@dataclass
class LocalContext:
    """A local directory, and the bucket folder it is synced to."""

    root: Path
    dockerfile: str
    bucket: str
    """`<user>/jobs-artifacts`."""
    folder: str = field(init=False)
    """`containers-build/<dir>-<hash>`: the same for each sync of this directory from this machine."""

    def __post_init__(self) -> None:
        resolved = self.root.expanduser().resolve()
        digest = hashlib.sha256(f"{platform.node()}:{resolved}".encode()).hexdigest()[:8]
        self.root = resolved
        self.folder = f"{FOLDER}/{(resolved.name or 'root').replace(' ', '_')}-{digest}"

    def ignore(self) -> DockerIgnore:
        """`<Dockerfile>.dockerignore` when there is one, else `.dockerignore`, as `docker build` picks."""
        own = self.root / f"{self.dockerfile}.dockerignore"
        return DockerIgnore.read(own if own.is_file() else self.root / ".dockerignore")

    def files(self) -> dict[str, tuple[int, float]]:
        """What the context holds, relative path to (size, mtime in ms): what `.dockerignore` leaves, the
        Dockerfile and the ignore files always (Kaniko reads them)."""
        ignore = self.ignore()
        kept = {self.dockerfile, ".dockerignore", f"{self.dockerfile}.dockerignore"}
        out = {}
        for dirpath, dirs, names in os.walk(self.root):
            rel_dir = Path(dirpath).relative_to(self.root).as_posix()
            prefix = "" if rel_dir == "." else f"{rel_dir}/"
            if not ignore.has_exclusions:
                # Nothing below an ignored directory can come back: skip it.
                dirs[:] = [d for d in dirs if not ignore.ignores(f"{prefix}{d}")]
            for name in names:
                rel = f"{prefix}{name}"
                if ignore.ignores(rel) and rel not in kept:
                    continue
                try:
                    st = os.stat(os.path.join(dirpath, name))
                except OSError:
                    continue
                out[rel] = (st.st_size, st.st_mtime * 1000)
        return out

    def remote(self, api: HfApi) -> dict[str, tuple[int, float]]:
        """What the bucket folder holds, path relative to it to (size, mtime in ms)."""
        from huggingface_hub import BucketFile
        from huggingface_hub.errors import BucketNotFoundError

        out = {}
        try:
            for item in api.list_bucket_tree(self.bucket, prefix=self.folder, recursive=True):
                if isinstance(item, BucketFile) and item.path.startswith(f"{self.folder}/"):
                    mtime = item.mtime.timestamp() * 1000 if item.mtime else 0
                    out[item.path.removeprefix(f"{self.folder}/")] = (item.size, mtime)
        except BucketNotFoundError:
            pass
        return out

    def plan(self, api: HfApi) -> tuple[list[str], list[str]]:
        """The files to upload and the ones to delete, relative to the folder."""
        local, remote = self.files(), self.remote(api)
        if self.dockerfile not in local:
            raise click.ClickException(f"{self.root / self.dockerfile} does not exist")
        upload = [
            path
            for path, (size, mtime) in sorted(local.items())
            if path not in remote or remote[path][0] != size or mtime - remote[path][1] > SYNC_WINDOW_MS
        ]
        return upload, sorted(set(remote) - set(local))

    def sync(self, api: HfApi, mount_path: str) -> Volume:
        """Uploads what changed and deletes what the directory no longer holds, in this folder only."""
        from huggingface_hub import Volume

        api.create_bucket(self.bucket, exist_ok=True, private=True)
        if not api.bucket_info(self.bucket).private:
            warnings.warn(
                f"Bucket {self.bucket} is public: the build context synced to it is publicly accessible. "
                f"Make it private from {api.endpoint}/buckets/{self.bucket}.",
                UserWarning,
                stacklevel=2,
            )
        upload, delete = self.plan(api)
        if upload or delete:
            click.echo(f"Syncing {self.root} to hf://buckets/{self.bucket}/{self.folder}", err=True)
            api.batch_bucket_files(
                self.bucket,
                add=[(self.root / p, f"{self.folder}/{p}") for p in upload] or None,
                delete=[f"{self.folder}/{p}" for p in delete] or None,
            )
        return Volume(type="bucket", source=self.bucket, mount_path=mount_path, path=self.folder, read_only=True)


def context_volume(api: HfApi, context: str, dockerfile: str, mount_path: str) -> Volume:
    """The context as a Job volume at `mount_path`: `hf://...` as it is, a local directory synced first."""
    if context.startswith("hf://"):
        return remote_context(context, mount_path)
    if not Path(context).expanduser().is_dir():
        raise click.ClickException(f"{context}: the context is a local directory or hf://... (a repo or bucket)")
    user = api.whoami()["name"]
    return LocalContext(Path(context), dockerfile, f"{user}/{ARTIFACTS}").sync(api, mount_path)
