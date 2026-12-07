#!/usr/bin/env python3
"""Build an Assets view: the official assets plus the generated ``curobo.yml``.

RoboDojo's planner loads ``Assets/Robots/<robot>/curobo.yml``, which the assets do
not ship: ``utils/update_embodiment_config_path.py`` generates it from
``curobo_tmp.yml`` by expanding ``${ASSETS_PATH}`` to an absolute path.  Two
constraints make that awkward:

* generating it inside the shared official tree would mutate assets that other
  campaigns read;
* the generated path is absolute, so it must name a path the container really has.

The previous approach (`$B/Assets` and a second tree both overlaid on the official
one) also hid most of the layouts, because the overlay had been built from a
partial copy — a task with 50 layout files ran 10 episodes while the launcher's
plan said 50.

So this builds a **symlinked** view and the container mounts two things:

    the official tree  at  <alias>          (read-only, all 475 layout files)
    this view          at  <official>       (what ``$B/Assets`` resolves to)

Everything in the view is a symlink into ``<alias>`` and only the generated
``curobo.yml`` files are real, so no asset is copied and every layout, object and
mesh is the official one.  Links and the generated paths all name ``<alias>``,
never ``<official>`` — naming ``<official>`` would make each link resolve to
itself, because that is where the view is mounted.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

GENERATED = "curobo.yml"


def _remove(target: Path) -> None:
    """Delete ``target``, following no symlink and never a shared asset."""
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)


def _link(source: Path, link_root: Path, relative: str, target: Path) -> None:
    """Point ``target`` at ``<link_root>/<relative>``, replacing what was there."""
    _remove(target)
    target.symlink_to(Path(link_root, relative), target_is_directory=source.is_dir())


def _robot(source: Path, link_root: Path, target: Path, assets_path: str) -> None:
    """Mirror one robot directory, adding the generated ``curobo.yml``."""
    target.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        if entry.name == GENERATED:
            continue
        _link(entry, link_root, f"Robots/{source.name}/{entry.name}", target / entry.name)

    template = source / "curobo_tmp.yml"
    if not template.is_file():
        return
    # Same substitution as utils/update_embodiment_config_path.py.  The template
    # says ${ASSETS_PATH}/Assets/Robots/<robot>, so ASSETS_PATH is the parent of
    # the Assets directory named here.
    body = template.read_text(encoding="utf-8")
    body = body.replace("${ASSETS_PATH}", assets_path).replace("$ASSETS_PATH", assets_path)
    generated = target / GENERATED
    if generated.is_symlink():
        generated.unlink()
    generated.write_text(body, encoding="utf-8")


def build_view(official: Path, view: Path, link_root: Path) -> list[str]:
    """(Re)build ``view`` as a symlinked mirror of ``official``.

    ``link_root`` is the path the official tree is mounted at *inside the
    container*, and is what every symlink and generated path names.  It must differ
    from ``view``'s own mount path, which is ``official``.

    Returns the generated files, relative to the view.
    """
    if not (official / "Robots").is_dir():
        raise ValueError(f"{official} has no Robots/ directory; is it an Assets tree?")
    if Path(link_root).resolve() == Path(official).resolve():
        raise ValueError(
            f"link_root and the view's mount path are both {link_root}: every symlink"
            " would resolve to itself (ELOOP).  Mount the official tree elsewhere."
        )
    view.mkdir(parents=True, exist_ok=True)
    assets_path = str(Path(link_root).parent)
    generated: list[str] = []

    expected = {entry.name for entry in official.iterdir()}
    for stale in sorted(view.iterdir()):
        if stale.name not in expected and stale.name != ".assets-view":
            _remove(stale)

    for entry in sorted(official.iterdir()):
        target = view / entry.name
        if entry.name != "Robots":
            _link(entry, link_root, entry.name, target)
            continue
        target.mkdir(parents=True, exist_ok=True)
        robots = {robot.name for robot in entry.iterdir()}
        for stale in sorted(target.iterdir()):
            if stale.name not in robots:
                _remove(stale)
        for robot in sorted(entry.iterdir()):
            robot_target = target / robot.name
            if robot.is_dir() and (robot / "curobo_tmp.yml").is_file():
                _robot(robot, link_root, robot_target, assets_path)
                generated.append(f"Robots/{robot.name}/{GENERATED}")
            else:
                _link(robot, link_root, f"Robots/{robot.name}", robot_target)
    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official", required=True, type=Path, help="the real Assets tree")
    parser.add_argument("--view", required=True, type=Path, help="where to build the view")
    parser.add_argument(
        "--link-root",
        type=Path,
        required=True,
        help="path the official tree is mounted at in the container; symlinks name this",
    )
    parser.add_argument("--force", action="store_true", help="rebuild even if the view exists")
    args = parser.parse_args(argv)

    marker = args.view / ".assets-view"
    if marker.is_file() and not args.force:
        print(f"assets view already built: {args.view} (use --force to rebuild)")
        return 0
    try:
        generated = build_view(args.official, args.view, args.link_root)
    except ValueError as error:
        print(f"build_assets_view: {error}", file=sys.stderr)
        return 2
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"{args.official}\n{args.link_root}\n", encoding="utf-8")
    print(f"assets view: {args.view}")
    print(f"  symlinks -> {args.link_root}")
    print(f"  mounted at {args.official} in the container")
    for name in generated:
        print(f"  generated {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
