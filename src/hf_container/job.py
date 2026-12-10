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
from .context import JobArgs, context_volume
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


def copy_in_job(image: str, op: list[str], token: str | None, login: dict[str, str]) -> str:
    """Runs the helper's `op` in a Job on `image`; returns the digest it pushed."""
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


def kaniko_image() -> str:
    return os.environ.get("HF_CONTAINER_KANIKO_IMAGE") or KANIKO_IMAGE


def kaniko_spec(
    images: list[ImageRef],
    context: Volume,
    dockerfile: str,
    build_args: list[str],
    flavor: str | None = None,
    timeout: str | None = None,
    push: bool = True,
    namespace: str | None = None,
) -> dict:
    """The `run_job` arguments of a Kaniko build of `images` (one repository). With `push`, the Job declares
    that repository as a read-write container volume: the platform mounts its push credential there."""
    from huggingface_hub import Volume

    command = ["/kaniko/executor", f"--context=dir://{CONTEXT}", f"--dockerfile={dockerfile}"]
    command += [f"--build-arg={arg}" for arg in build_args]
    command += [f"--registry-mirror={REGISTRY_MIRROR}", "--push-retry=3"]
    command += [f"--destination={image.tagged()}" for image in images]
    volumes = [context]
    if push:
        repo = Volume(type="container", source=images[0].repo, mount_path=DOCKER_CONFIG, read_only=False)
        volumes.append(repo)
    else:
        command.append("--no-push")
    name = re.sub(r"[^a-zA-Z0-9_-]", "-", f"build-{images[0].repo}")
    spec = {"image": kaniko_image(), "command": command, "volumes": volumes, "timeout": timeout or TIMEOUT}
    spec |= {"name": name, **({"flavor": flavor} if flavor else {})}
    return spec | ({"namespace": namespace} if namespace else {})


def build_in_job(api: HfApi, spec: dict, detach: bool, push: bool = True) -> str | None:
    """Runs the Kaniko build of `spec`; returns the digest it pushed, None without `push`, or the Job's ref
    with `detach`."""
    job = Job(api, api.run_job(**spec), "build")
    click.echo(f"Building in Job {job.info.url}", err=True)
    if detach:
        click.echo(f"Follow it with hf jobs logs -f {job.ref}", err=True)
        return job.ref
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
    if not push:
        click.echo("Built, not pushed (--no-push)", err=True)
        return None
    if digest is None:
        raise job.no_digest()
    return digest


def build_job(
    api: HfApi,
    images: list[ImageRef],
    args: JobArgs,
    flavor: str | None,
    timeout: str | None,
    push: bool,
    detach: bool,
    namespace: str | None = None,
) -> str | None:
    """Syncs or mounts the context and runs the Kaniko build in `namespace` (default: the user's): `build_in_job`."""
    volume = context_volume(api, args.context, args.dockerfile, CONTEXT, namespace)
    spec = kaniko_spec(images, volume, args.dockerfile, args.build_args, flavor, timeout, push, namespace)
    return build_in_job(api, spec, detach, push)
