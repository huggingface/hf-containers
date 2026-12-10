import os
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
from huggingface_hub import BucketFile

from hf_container.context import FOLDER, LocalContext, context_volume, dockerfile_path, remote_context


class FakeBucket:
    """A bucket API holding `files` (path to (size, mtime in s)); records what is uploaded and deleted."""

    def __init__(self, files: dict[str, tuple[int, float]] | None = None, private: bool = True):
        self.files = dict(files or {})
        self.private = private
        self.added: list[tuple[Path, str]] = []
        self.deleted: list[str] = []
        self.endpoint = "https://huggingface.co"

    def whoami(self):
        return {"name": "alice"}

    def create_bucket(self, bucket_id, exist_ok, private):
        assert (bucket_id, exist_ok, private) == ("alice/jobs-artifacts", True, True)

    def bucket_info(self, bucket_id):
        return SimpleNamespace(private=self.private)

    def list_bucket_tree(self, bucket_id, prefix, recursive):
        assert recursive
        for path, (size, mtime) in self.files.items():
            if path.startswith(prefix):
                when = datetime.fromtimestamp(mtime, tz=timezone.utc)
                yield BucketFile(
                    type="file", path=path, size=size, xetHash="x", mtime=when.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                )

    def batch_bucket_files(self, bucket_id, add=None, delete=None):
        self.added += add or []
        self.deleted += delete or []


def context(tmp_path: Path, files: dict[str, str], dockerfile: str = "Dockerfile") -> LocalContext:
    root = tmp_path / "app"
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return LocalContext(root, dockerfile, "alice/jobs-artifacts")


def test_a_local_context_is_synced_to_a_folder_of_its_own(tmp_path):
    ctx = context(tmp_path, {"Dockerfile": "FROM scratch", "app.py": "x"})
    assert ctx.folder.startswith(f"{FOLDER}/app-") and ctx.folder == context(tmp_path, {}).folder
    other = LocalContext(tmp_path / "elsewhere" / "app", "Dockerfile", "alice/jobs-artifacts")
    assert other.folder != ctx.folder
    api = FakeBucket()
    volume = ctx.sync(api, "/workspace")
    assert sorted(dest for _, dest in api.added) == [f"{ctx.folder}/Dockerfile", f"{ctx.folder}/app.py"]
    assert volume.to_dict() == {
        "type": "bucket",
        "source": "alice/jobs-artifacts",
        "mountPath": "/workspace",
        "readOnly": True,
        "path": ctx.folder,
    }


def test_dockerignored_files_stay_home(tmp_path):
    files = {
        "Dockerfile": "FROM scratch",
        ".dockerignore": ".env\nnode_modules\n*.md\n!README.md\nDockerfile\n",
        ".env": "SECRET=1",
        "node_modules/x/index.js": "x",
        "NOTES.md": "x",
        "README.md": "x",
        "src/app.py": "x",
    }
    ctx = context(tmp_path, files)
    assert sorted(ctx.files()) == [".dockerignore", "Dockerfile", "README.md", "src/app.py"]


def test_the_dockerfiles_own_ignore_file_wins(tmp_path):
    files = {"build/api.Dockerfile": "FROM scratch", "build/api.Dockerfile.dockerignore": "*.log", ".dockerignore": "*"}
    files |= {"a.log": "x", "a.py": "x"}
    ctx = context(tmp_path, files, dockerfile="build/api.Dockerfile")
    assert sorted(ctx.files()) == [".dockerignore", "a.py", "build/api.Dockerfile", "build/api.Dockerfile.dockerignore"]


def test_a_resync_uploads_what_changed_and_deletes_what_is_gone(tmp_path):
    ctx = context(tmp_path, {"Dockerfile": "FROM scratch", "same.py": "x", "changed.py": "xx"})
    now = time.time()
    os.utime(ctx.root / "same.py", (now - 100, now - 100))
    api = FakeBucket(
        {
            f"{ctx.folder}/same.py": (1, now - 100),
            f"{ctx.folder}/changed.py": (1, now - 100),
            f"{ctx.folder}/gone.py": (1, now - 100),
            f"{ctx.folder}/Dockerfile": (12, now + 100),
        }
    )
    ctx.sync(api, "/workspace")
    assert [dest for _, dest in api.added] == [f"{ctx.folder}/changed.py"]
    assert api.deleted == [f"{ctx.folder}/gone.py"]


def test_the_delete_never_leaves_the_contexts_folder(tmp_path):
    ctx = context(tmp_path, {"Dockerfile": "FROM scratch"})
    outside = [
        "script.py",
        "20261208T101010-abc123/train.py",
        f"{FOLDER}/other-12345678/Dockerfile",
        f"{ctx.folder}-suffix/Dockerfile",
        f"{ctx.folder}.bak",
    ]
    api = FakeBucket({path: (1, 0) for path in outside} | {f"{ctx.folder}/old.py": (1, 0)})
    ctx.sync(api, "/workspace")
    assert api.deleted == [f"{ctx.folder}/old.py"]


def test_a_local_context_needs_its_dockerfile(tmp_path):
    ctx = context(tmp_path, {"app.py": "x"})
    with pytest.raises(click.ClickException, match="Dockerfile does not exist"):
        ctx.sync(FakeBucket(), "/workspace")


def test_a_public_artifacts_bucket_is_warned_about(tmp_path, capsys):
    ctx = context(tmp_path, {"Dockerfile": "FROM scratch"})
    ctx.sync(FakeBucket(private=False), "/workspace")
    assert "Warning: bucket alice/jobs-artifacts is public" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("uri", "volume"),
    [
        ("hf://buckets/a/b/app", {"type": "bucket", "source": "a/b", "path": "app"}),
        (
            "hf://datasets/a/ds@v1/docker/api",
            {"type": "dataset", "source": "a/ds", "revision": "v1", "path": "docker/api"},
        ),
        ("hf://spaces/a/s", {"type": "space", "source": "a/s"}),
        ("hf://a/m", {"type": "model", "source": "a/m"}),
    ],
)
def test_a_remote_context_is_mounted_read_only(uri, volume):
    assert remote_context(uri, "/workspace").to_dict() == volume | {"mountPath": "/workspace", "readOnly": True}


@pytest.mark.parametrize("uri", ["hf://kernels/a/k", "hf://buckets/a", "hf://"])
def test_a_remote_context_is_a_repo_or_bucket(uri):
    with pytest.raises(click.ClickException):
        remote_context(uri, "/workspace")


def test_a_local_context_syncs_to_its_namespaces_artifacts(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "Dockerfile").write_text("FROM scratch")

    class OrgBucket(FakeBucket):
        def create_bucket(self, bucket_id, exist_ok, private):
            assert (bucket_id, exist_ok, private) == ("acme/jobs-artifacts", True, True)

    volume = context_volume(OrgBucket(), str(tmp_path / "app"), "Dockerfile", "/workspace", "acme")
    assert volume.source == "acme/jobs-artifacts"


def test_a_context_is_a_directory_or_an_hf_uri(tmp_path):
    with pytest.raises(click.ClickException, match="a local directory or hf://"):
        context_volume(FakeBucket(), str(tmp_path / "missing"), "Dockerfile", "/workspace")


@pytest.mark.parametrize("bad", ["/etc/Dockerfile", "../Dockerfile", "a/../../Dockerfile"])
def test_the_dockerfile_is_inside_the_context(bad):
    with pytest.raises(click.ClickException, match="inside the context"):
        dockerfile_path(bad)
    assert dockerfile_path("./docker/../Dockerfile") == "Dockerfile"


def test_a_typical_dockerignore(tmp_path):
    files = {
        "Dockerfile": "FROM scratch",
        ".dockerignore": ".git\n**/*.pyc\nnode_modules/\ndocs/\n*.md\n!README.md\n",
        ".git/HEAD": "x",
        ".git/objects/ab/cd": "x",
        "app.pyc": "x",
        "src/pkg/mod.pyc": "x",
        "src/pkg/mod.py": "x",
        "node_modules/x/index.js": "x",
        "docs/index.html": "x",
        "web/node_modules/y.js": "x",
        "CHANGES.md": "x",
        "README.md": "x",
        "src/README.md": "x",
    }
    ctx = context(tmp_path, files)
    # `node_modules/` and `*.md` anchor at the root, as in Docker: nested ones stay in the context.
    assert sorted(ctx.files()) == [
        ".dockerignore",
        "Dockerfile",
        "README.md",
        "src/README.md",
        "src/pkg/mod.py",
        "web/node_modules/y.js",
    ]
