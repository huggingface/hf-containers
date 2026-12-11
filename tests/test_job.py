import json
import os
from types import SimpleNamespace

import click
import pytest
from huggingface_hub import JobStage, Volume

from hf_container._pin import KANIKO_IMAGE
from hf_container.job import build_in_job, context_volume, copy_in_job, kaniko_args, kaniko_spec
from hf_container.reference import ImageRef

DIGEST = "sha256:" + "a" * 64
OP = ["copy", "--", "busybox:1.37", "cr.hf.co/a/b"]


class FakeApi:
    """Records `run_job` and plays back the Job's logs, then its final stage."""

    def __init__(self, logs: list[str], stage: str = "COMPLETED", message: str | None = None):
        self.logs, self.stage, self.message = logs, stage, message
        self.run = {}

    def __call__(self, token):
        self.token = token
        return self

    def run_job(self, **kwargs):
        self.run = kwargs
        return SimpleNamespace(id="j1", owner=SimpleNamespace(name="alice"), url="https://huggingface.co/jobs/alice/j1")

    def wait_for_job(self, job_id, namespace, stages=None):
        return SimpleNamespace(status=SimpleNamespace(stage=self.stage, message=self.message))

    def fetch_job_logs(self, job_id, namespace, follow):
        assert follow
        return iter(self.logs)


@pytest.fixture
def api(monkeypatch):
    def install(*args, **kwargs) -> FakeApi:
        fake = FakeApi(*args, **kwargs)
        monkeypatch.setattr("huggingface_hub.HfApi", fake)
        return fake

    for name in os.environ:
        if name.startswith(("HF_CONTAINER_", "HF_XET_")):
            monkeypatch.delenv(name)
    return install


def test_copy_in_job(api, monkeypatch, capsys):
    monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "1")
    fake = api(
        [
            json.dumps({"image": {"name": "cr.hf.co/a/b", "direction": "up"}}),
            "a warning",
            json.dumps({"digest": DIGEST}),
        ]
    )
    login = {"username": "octo", "password": "s3cr3t"}
    assert copy_in_job("helper:test", OP, "hf_x", login) == DIGEST
    assert fake.token == "hf_x"
    assert fake.run["image"] == "helper:test"
    assert fake.run["command"] == ["/hf-container-helper", "--hostless", *OP]
    assert fake.run["env"] == {"HF_XET_HIGH_PERFORMANCE": "1", "HF_XET_CACHE": "/tmp/hf-xet"}
    assert fake.run["secrets"] == {"HF_TOKEN": "hf_x", "HF_CONTAINER_SOURCE_LOGIN": json.dumps(login)}
    err = capsys.readouterr().err
    assert "https://huggingface.co/jobs/alice/j1" in err and "a warning" in err and DIGEST not in err


def test_copy_in_job_detached(api, capsys):
    fake = api([])
    assert copy_in_job("helper:test", OP, "hf_x", {}, detach=True) == "alice/j1"
    assert fake.run["command"] == ["/hf-container-helper", "--hostless", *OP]
    assert "Follow it with hf jobs logs -f alice/j1" in capsys.readouterr().err


def test_copy_in_job_sends_no_empty_login(api):
    fake = api([json.dumps({"digest": DIGEST})])
    copy_in_job("helper:test", OP, "hf_x", {})
    assert fake.run["secrets"] == {"HF_TOKEN": "hf_x"}


def test_a_failed_job(api):
    api(["error: cr.hf.co/a/b does not exist"], stage=JobStage.ERROR, message="exit code 1")
    with pytest.raises(
        click.ClickException, match=r"the copy Job https://huggingface.co/jobs/alice/j1 ended ERROR: exit code 1$"
    ):
        copy_in_job("helper:test", OP, "hf_x", {})


def test_a_completed_job_without_a_digest(api):
    api(["Pushing cr.hf.co/a/b:1.37"], stage=JobStage.COMPLETED)
    with pytest.raises(
        click.ClickException, match=r"completed, but its logs gave no digest: see hf jobs logs alice/j1$"
    ):
        copy_in_job("helper:test", OP, "hf_x", {})


def test_a_job_needs_a_token(api):
    with pytest.raises(click.ClickException, match="needs a Hugging Face token"):
        copy_in_job("helper:test", OP, None, {})


def kaniko_logs(digest: str = DIGEST) -> list[str]:
    return [
        "INFO[0000] Retrieving image manifest alpine:3.21",
        f"Pushed cr.hf.co/a/b@sha256:{'f' * 64}",
        "INFO[0004] Pushing image to cr.hf.co/a/b:v1",
        f"INFO[0006] Pushed cr.hf.co/a/b@{digest}",
        "INFO[0006] Pushing image to cr.hf.co/a/b:latest",
        f"INFO[0007] Pushed cr.hf.co/a/b@{digest}",
    ]


CONTEXT = Volume(type="bucket", source="a/b", mount_path="/workspace", path="app", read_only=True)
IMAGES = [ImageRef.parse("cr.hf.co/a/b:v1"), ImageRef.parse("cr.hf.co/a/b")]


def test_the_kaniko_job_spec(monkeypatch):
    monkeypatch.delenv("HF_CONTAINER_KANIKO_IMAGE", raising=False)
    flags = ["--dockerfile=docker/Dockerfile", "--build-arg=A=1"]
    spec = kaniko_spec(IMAGES, CONTEXT, flags, flavor="cpu-upgrade", timeout="3h", namespace="acme")
    assert spec == {
        "image": KANIKO_IMAGE,
        "command": [
            "/kaniko/executor",
            "--context=dir:///workspace",
            *flags,
            "--registry-mirror=mirror.gcr.io",
            "--push-retry=3",
            "--destination=cr.hf.co/a/b:v1",
            "--destination=cr.hf.co/a/b:latest",
        ],
        "volumes": [
            CONTEXT,
            Volume(type="dockerconfigjson", source="a/b", mount_path="/kaniko/.docker", read_only=False),
        ],
        "timeout": "3h",
        "name": "build-a-b",
        "flavor": "cpu-upgrade",
        "namespace": "acme",
    }
    assert "@sha256:" in KANIKO_IMAGE


def test_the_kaniko_job_defaults(monkeypatch):
    monkeypatch.setenv("HF_CONTAINER_KANIKO_IMAGE", "kaniko:test")
    spec = kaniko_spec(IMAGES[:1], CONTEXT, [])
    assert spec["image"] == "kaniko:test" and spec["timeout"] == "2h"
    assert not {"flavor", "namespace", "secrets", "env"} & spec.keys()


@pytest.mark.parametrize(
    ("args", "parsed"),
    [
        (("hf://buckets/a/b/app",), ("hf://buckets/a/b/app", [])),
        (
            ("-f", "docker/api", "hf://a/m", "--build-arg", "A=1", "--build-arg=B=x y", "--file=api2", "-fapi3"),
            (
                "hf://a/m",
                [
                    "--dockerfile=docker/api",
                    "--build-arg=A=1",
                    "--build-arg=B=x y",
                    "--dockerfile=api2",
                    "--dockerfile=api3",
                ],
            ),
        ),
    ],
)
def test_kaniko_args(args, parsed):
    assert kaniko_args(args) == parsed


@pytest.mark.parametrize(
    ("args", "refusal"),
    [
        (("app", "--platform", "linux/arm64"), "--platform: build --job takes CONTEXT, -f and --build-arg"),
        (("a", "b"), "takes one CONTEXT"),
        ((), "takes one CONTEXT"),
        (("a", "-f"), "-f takes a value"),
        (("a", "--build-arg", "HOME"), "--build-arg HOME: build --job takes NAME=VALUE"),
    ],
)
def test_kaniko_args_refusals(args, refusal):
    with pytest.raises(click.ClickException, match=refusal):
        kaniko_args(args)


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
def test_the_context_is_mounted_read_only(uri, volume):
    assert context_volume(uri).to_dict() == volume | {"mountPath": "/workspace", "readOnly": True}


@pytest.mark.parametrize(
    ("uri", "refusal"),
    [
        ("./app", "for a local folder, hf buckets sync it first"),
        ("hf://kernels/a/k", "bucket, model, dataset or Space folder"),
        ("hf://buckets/a", "hf://buckets/a"),
    ],
)
def test_the_context_is_a_bucket_or_repo_folder(uri, refusal):
    with pytest.raises(click.ClickException, match=refusal):
        context_volume(uri)


def test_build_in_job(api, capsys):
    fake = api(kaniko_logs())
    spec = kaniko_spec(IMAGES, CONTEXT, [])
    assert build_in_job(fake, spec, detach=False) == DIGEST
    assert fake.run == spec
    err = capsys.readouterr().err
    assert "Building in Job https://huggingface.co/jobs/alice/j1" in err and "Pushing image to cr.hf.co/a/b:v1" in err


def test_build_in_job_detached(api, capsys):
    fake = api([])
    assert build_in_job(fake, kaniko_spec(IMAGES, CONTEXT, []), detach=True) == "alice/j1"
    assert "hf jobs logs -f alice/j1" in capsys.readouterr().err


def test_a_failed_build(api):
    fake = api(["error building image: parsing dockerfile"], stage=JobStage.ERROR, message="exit code 1")
    with pytest.raises(click.ClickException, match=r"the build Job .* ended ERROR: exit code 1$"):
        build_in_job(fake, kaniko_spec(IMAGES, CONTEXT, []), detach=False)


def test_a_build_needs_a_digest(api):
    fake = api(["INFO[0003] Skipping push to container registry due to --no-push flag"])
    with pytest.raises(click.ClickException, match="gave no digest"):
        build_in_job(fake, kaniko_spec(IMAGES, CONTEXT, []), detach=False)
