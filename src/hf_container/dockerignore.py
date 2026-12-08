"""`.dockerignore` patterns, matched as Docker matches them (moby's patternmatcher)."""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Pattern:
    regex: re.Pattern[str]
    exclusion: bool
    """A `!` pattern: it brings back what earlier patterns ignored."""

    @classmethod
    def parse(cls, line: str) -> Pattern | None:
        line = line.strip()
        if not line or line.startswith("#"):
            return None
        exclusion = line.startswith("!")
        line = line.removeprefix("!").strip()
        if not line:
            return None
        line = posixpath.normpath(line)
        if len(line) > 1:
            line = line.lstrip("/")
        return cls(re.compile(cls.translate(line)), exclusion)

    @staticmethod
    def translate(pattern: str) -> str:
        """`*` and `?` stay within a path segment, `**` spans segments, `\\` escapes, `[...]` is a class."""
        out, i = "^", 0
        while i < len(pattern):
            ch = pattern[i]
            if pattern.startswith("**", i):
                i += 2
                if pattern.startswith("/", i):
                    i += 1
                    out += "(.*/)?"
                else:
                    out += ".*"
                continue
            if ch == "*":
                out += "[^/]*"
            elif ch == "?":
                out += "[^/]"
            elif ch == "\\" and i + 1 < len(pattern):
                i += 1
                out += re.escape(pattern[i])
            elif ch == "[" and (end := pattern.find("]", i + 2)) != -1:
                body = pattern[i + 1 : end]
                negated = body.startswith("^")
                body = re.sub(r"\\(.)|([\\\[\]])", lambda m: re.escape(m[1] or m[2]), body.removeprefix("^"))
                out += f"[{'^' if negated else ''}{body}]"
                i = end
            else:
                out += re.escape(ch)
            i += 1
        return out + "$"


class DockerIgnore:
    """A `.dockerignore`: the last pattern that matches a path, or one of its parents, decides."""

    def __init__(self, patterns: list[Pattern]):
        self.patterns = patterns

    @classmethod
    def read(cls, path: Path) -> DockerIgnore:
        text = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
        return cls([p for p in map(Pattern.parse, text.splitlines()) if p])

    @property
    def has_exclusions(self) -> bool:
        return any(p.exclusion for p in self.patterns)

    def ignores(self, path: str) -> bool:
        """Whether `path` (relative, `/`-separated) stays out of the context."""
        parents = path.split("/")[:-1]
        ignored = False
        for p in self.patterns:
            if p.exclusion != ignored:
                continue
            if p.regex.match(path) or any(p.regex.match("/".join(parents[: i + 1])) for i in range(len(parents))):
                ignored = not p.exclusion
        return ignored
