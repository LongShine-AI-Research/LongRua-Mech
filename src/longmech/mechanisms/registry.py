"""Host registry and planner catalogue for reusable mechanisms."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from .spine import spine_bindings


class MechanismRegistry(Mapping[str, Callable[..., Any]]):
    """A host-owned registry with stable names and a snapshot for runtime binding."""

    def __init__(self, bindings: Mapping[str, Callable[..., Any]] | None = None) -> None:
        self._bindings: dict[str, Callable[..., Any]] = {}
        for name, mechanism in (spine_bindings() if bindings is None else bindings).items():
            self.register(name, mechanism)

    def register(self, name: str, mechanism: Callable[..., Any]) -> None:
        """Add a callable under a distinct name suitable for runtime binding."""

        if not name.isidentifier() or name.startswith("_") or not callable(mechanism):
            raise ValueError("a mechanism needs a public identifier and a callable")
        if name in self._bindings:
            raise ValueError(f"mechanism {name!r} is already registered")
        self._bindings[name] = mechanism

    def __getitem__(self, name: str) -> Callable[..., Any]:
        return self._bindings[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._bindings)

    def __len__(self) -> int:
        return len(self._bindings)

    def bindings(self) -> dict[str, Callable[..., Any]]:
        """Return an independent mapping of native runtime bindings."""

        return dict(self)


def render_catalogue(registry: Mapping[str, Callable[..., Any]] | None = None) -> str:
    """List each mechanism and the first line of its docstring for the planner."""

    bindings = spine_bindings() if registry is None else registry
    lines = []
    for name, mechanism in bindings.items():
        doc = inspect.getdoc(mechanism)
        description = f" — {doc.splitlines()[0]}" if doc else ""
        lines.append(f"- `{name}`{description}")
    return "\n".join(lines)


__all__ = ["MechanismRegistry", "render_catalogue"]
