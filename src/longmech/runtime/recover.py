"""Format recoverable failures for a new observation or bounded retry."""

from __future__ import annotations

from ..protocol import ToolError
from .sandbox import CellLimit, SandboxError


def recovery_feedback(exc: BaseException) -> str:
    """Forward safe diagnostics while retaining infrastructure exceptions host-side."""
    if isinstance(exc, (ToolError, SandboxError, CellLimit, ValueError, TypeError,
                        NameError, SyntaxError, IndexError, KeyError, ArithmeticError)):
        return f"{type(exc).__name__}: {str(exc)[:1800]}"
    return f"{type(exc).__name__}: cell stopped. Observe current state before continuing."
