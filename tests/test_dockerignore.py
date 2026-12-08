import pytest

from hf_container.dockerignore import DockerIgnore, Pattern


def ignore(*lines: str) -> DockerIgnore:
    return DockerIgnore([p for p in map(Pattern.parse, lines) if p])


@pytest.mark.parametrize(
    ("lines", "path", "ignored"),
    [
        (["*.pyc"], "a.pyc", True),
        (["*.pyc"], "src/a.pyc", False),
        (["**/*.pyc"], "src/deep/a.pyc", True),
        (["**/*.pyc"], "a.pyc", True),
        ([".git"], ".git/HEAD", True),
        (["/node_modules"], "node_modules/x/index.js", True),
        (["./build/"], "build/out.o", True),
        (["src/*/tmp"], "src/a/tmp/x", True),
        (["src/*/tmp"], "src/a/b/tmp", False),
        (["file?.txt"], "file1.txt", True),
        (["file?.txt"], "file10.txt", False),
        (["[ab].txt"], "b.txt", True),
        (["[^ab].txt"], "b.txt", False),
        (["[^ab].txt"], "c.txt", True),
        (["\\*.txt"], "*.txt", True),
        (["\\*.txt"], "a.txt", False),
        (["*.md", "!README.md"], "README.md", False),
        (["*.md", "!README.md"], "CHANGES.md", True),
        (["*.md", "!README.md", "README*"], "README.md", True),
        (["# a comment", "", "  .env  "], ".env", True),
        (["!"], "x", False),
        (["a.b"], "aXb", False),
    ],
)
def test_matches_as_docker_does(lines, path, ignored):
    assert ignore(*lines).ignores(path) is ignored


def test_reads_a_file(tmp_path):
    (tmp_path / ".dockerignore").write_text("﻿.env\n!keep.env\n")
    d = DockerIgnore.read(tmp_path / ".dockerignore")
    assert d.ignores(".env") and not d.ignores("keep.env") and d.has_exclusions
    assert not DockerIgnore.read(tmp_path / "missing").patterns
