"""Hugging Face Jobs the CLI starts and follows: `copy --job` on the helper image, `build --job` on Kaniko.

`copy --job` gets the token and the source's login as secrets. `build --job` gets no token: RUN steps
could read it. The platform mounts a docker config scoped to the target repository instead."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import click

from ._pin import KANIKO_IMAGE
from .helper import Running, forwarded
from .progress import Progress
from .reference import ImageRef

if TYPE_CHECKING:
    from huggingface_hub import HfApi, JobInfo, Volume

TIMEOUT = "2h"
"""The Job's limit: Jobs stop after 30 minutes by default, short for a 10 GB image."""
CONTEXT = "/workspace"
"""Where `build --job` mounts the build context."""
DOCKER_CONFIG = "/kaniko/.docker"
"""Kaniko's DOCKER_CONFIG, where the platform mounts the push credential."""
REGISTRY_MIRROR = "mirror.gcr.io"
"""Pulls of Docker Hub images: Jobs share their egress, and Docker Hub limits anonymous pulls by address."""
PUSHED = re.compile(r"Pushed \S+@(sha256:[0-9a-f]{64})")
"""Kaniko's log line for each destination it pushed, with the digest."""


@dataclass
class Job:
    """A Job this CLI started."""

    api: HfApi
    info: JobInfo
    what: str
    """What it does, for messages: `copy`, `build`."""

    @property
    def ref(self) -> str:
        return f"{self.info.owner.name}/{self.info.id}"

    def detached(self) -> str:
        """Leaves it running: says how to follow it; returns its ref."""
        click.echo(f"Follow it with hf jobs logs -f {self.ref}", err=True)
        return self.ref

    def follow(self, read: Callable[[Iterable[str]], None]) -> None:
        """Hands its logs to `read` once it runs; raises unless it completes. Ctrl-C leaves it running."""
        from huggingface_hub import JobStage

        job, namespace = self.info.id, self.info.owner.name
        try:
            self.api.wait_for_job(job, namespace=namespace, stages=[JobStage.RUNNING])
            read(self.api.fetch_job_logs(job_id=job, namespace=namespace, follow=True))
            final = self.api.wait_for_job(job, namespace=namespace)
        except KeyboardInterrupt:
            click.echo(
                f"\nThe Job goes on: hf jobs logs -f {self.ref} to follow it, hf jobs cancel {self.ref} to stop it",
                err=True,
            )
            raise
        stage = getattr(final.status.stage, "value", final.status.stage)
        if stage != JobStage.COMPLETED.value:
            message = f": {final.status.message}" if final.status.message else ""
            raise click.ClickException(f"the {self.what} Job {self.info.url} ended {stage}{message}")

    def no_digest(self) -> click.ClickException:
        return click.ClickException(
            f"the {self.what} Job {self.info.url} completed, but its logs gave no digest: see hf jobs logs {self.ref}"
        )


def copy_in_job(image: str, op: list[str], token: str | None, login: dict[str, str], detach: bool = False) -> str:
    """Runs the helper's `op` in a Job on `image`; returns the digest it pushed, or the Job's ref with `detach`."""
    from huggingface_hub import HfApi

    if not token:
        raise click.ClickException("copy --job needs a Hugging Face token: hf auth login, HF_TOKEN or --token")
    api = HfApi(token=token)
    env = {name: value for name, value in os.environ.items() if forwarded(name)}
    # Distroless has a writable /tmp.
    env["HF_XET_CACHE"] = "/tmp/hf-xet"
    secrets = {"HF_TOKEN": token}
    if login:
        secrets["HF_CONTAINER_SOURCE_LOGIN"] = json.dumps(login)
    command = ["/hf-container-helper", "--hostless", *op]
    job = Job(api, api.run_job(image=image, command=command, env=env, secrets=secrets, timeout=TIMEOUT), "copy")
    click.echo(f"Copying in Job {job.info.url}", err=True)
    if detach:
        return job.detached()
    progress, digest = Progress(), None

    def read(logs: Iterable[str]) -> None:
        nonlocal digest
        for line in Running.draw(logs, progress):
            if found := Running.parse(line).get("digest"):
                digest = found
            else:
                progress.log(line)

    job.follow(read)
    if digest is None:
        raise job.no_digest()
    return digest


def kaniko_args(args: tuple[str, ...]) -> tuple[str, list[str]]:
    """CONTEXT, and the Kaniko flags of -f and --build-arg NAME=VALUE, from the ARGS of `build --job`."""
    contexts, flags = [], []
    it = iter(args)
    for a in it:
        name, eq, value = a.partition("=") if a.startswith("--") else (a[:2], "", a[2:])
        name = {"-f": "--dockerfile", "--file": "--dockerfile"}.get(name, name)
        if name not in ("--dockerfile", "--build-arg"):
            if a.startswith("-"):
                raise click.ClickException(f"{a}: build --job takes CONTEXT, -f and --build-arg")
            contexts.append(a)
            continue
        if not (eq or value) and (value := next(it, None)) is None:
            raise click.ClickException(f"{a} takes a value")
        if name == "--build-arg" and "=" not in value:
            raise click.ClickException(f"--build-arg {value}: build --job takes NAME=VALUE")
        flags.append(f"{name}={value}")
    if len(contexts) != 1:
        raise click.ClickException("build --job takes one CONTEXT: hf://...")
    return contexts[0], flags


def context_volume(uri: str) -> Volume:
    """The context, `hf://{buckets,models,datasets,spaces}/...`, mounted read-only."""
    from huggingface_hub import Volume
    from huggingface_hub.errors import HfUriError
    from huggingface_hub.utils import parse_hf_uri

    if not uri.startswith("hf://"):
        raise click.ClickException(f"{uri}: the context is hf://...; for a local folder, hf buckets sync it first")
    try:
        parsed = parse_hf_uri(uri)
    except HfUriError as e:
        raise click.ClickException(str(e)) from None
    if parsed.type not in ("bucket", "model", "dataset", "space"):
        raise click.ClickException(f"{uri}: the context is a bucket, model, dataset or Space folder")
    path = parsed.path_in_repo or None
    return Volume(
        type=parsed.type, source=parsed.id, mount_path=CONTEXT, revision=parsed.revision, path=path, read_only=True
    )


def kaniko_spec(
    images: list[ImageRef],
    context: Volume,
    flags: list[str],
    flavor: str | None = None,
    timeout: str | None = None,
    namespace: str | None = None,
) -> dict:
    """The `run_job` arguments of a Kaniko build of `images` (one repository). The Job declares that repository
    as a read-write `dockerconfigjson` volume: the platform mounts its push credential there."""
    from huggingface_hub import Volume

    command = ["/kaniko/executor", f"--context=dir://{CONTEXT}", *flags]
    command += [f"--registry-mirror={REGISTRY_MIRROR}", "--push-retry=3"]
    command += [f"--destination={image.tagged()}" for image in images]
    repo = Volume(type="dockerconfigjson", source=images[0].repo, mount_path=DOCKER_CONFIG, read_only=False)
    name = re.sub(r"[^a-zA-Z0-9_-]", "-", f"build-{images[0].repo}")
    kaniko = os.environ.get("HF_CONTAINER_KANIKO_IMAGE") or KANIKO_IMAGE
    spec = {"image": kaniko, "command": command, "volumes": [context, repo], "timeout": timeout or TIMEOUT}
    spec |= {"name": name, **({"flavor": flavor} if flavor else {})}
    return spec | ({"namespace": namespace} if namespace else {})


def build_in_job(api: HfApi, spec: dict, detach: bool) -> str:
    """Runs the Kaniko build of `spec`; returns the digest it pushed, or the Job's ref with `detach`."""
    job = Job(api, api.run_job(**spec), "build")
    click.echo(f"Building in Job {job.info.url}", err=True)
    if detach:
        return job.detached()
    digest = None

    def read(logs: Iterable[str]) -> None:
        nonlocal digest
        for line in logs:
            line = line.rstrip("\n")
            # The last match: a RUN step could print a fake one, but Kaniko pushes after every RUN step.
            if found := PUSHED.search(line):
                digest = found.group(1)
            click.echo(line, err=True)

    job.follow(read)
    if digest is None:
        raise job.no_digest()
    return digest
