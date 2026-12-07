"""Stage the pinned third-party code baseline outside the LongMech package."""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

LEAN_COMMIT = "3cb319e34c3618e51f9c9e0e3d2e59dfc289c1e7"
LEAN_TREE_SHA256 = "bdce582a27215b09effd343cb3629ca079baaa1a37584288b73a8dc563b0574f"
LEAN_DIRNAME = "lean-source"


def _verify_tree(sources: dict[str, bytes]) -> None:
    digest = hashlib.sha256()
    for name, content in sorted(sources.items()):
        digest.update(name.encode() + b"\0")
        digest.update(hashlib.sha256(content).digest())
    if digest.hexdigest() != LEAN_TREE_SHA256:
        raise ValueError(f"PyRUA-Lean source differs from pinned commit {LEAN_COMMIT}")


def read_lean_archive(path: Path) -> dict[str, bytes]:
    sources = {}
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if member.isdir():
                continue
            name = Path(member.name)
            if (not member.isfile() or name.is_absolute() or ".." in name.parts
                    or member.name in sources
                    or not (name in (Path("LICENSE"), Path("NOTICE"))
                            or name.parts[:2] == ("src", "pyrualean"))):
                raise ValueError(f"invalid PyRUA-Lean archive member: {member.name}")
            with archive.extractfile(member) as stream:
                sources[member.name] = stream.read()
    _verify_tree(sources)
    return sources


def stage_lean_source(directory: Path, sources: dict[str, bytes]) -> None:
    _verify_tree(sources)
    directory.mkdir()
    for name, content in sources.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def verify_lean_directory(directory: Path) -> None:
    sources = {}
    if directory.is_symlink():
        raise ValueError(f"unexpected link in staged PyRUA-Lean source: {directory}")
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"unexpected link in staged PyRUA-Lean source: {path}")
        if path.is_file():
            sources[path.relative_to(directory).as_posix()] = path.read_bytes()
    _verify_tree(sources)
