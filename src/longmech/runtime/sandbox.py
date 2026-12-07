"""Episode-local Python cells with AST filtering and explicit capabilities."""

from __future__ import annotations

import ast
import builtins
import inspect
import math
import operator
import re
import reprlib
import sys
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from time import monotonic
from types import MappingProxyType
from typing import Any


class SandboxError(ValueError):
    """A cell requested behavior outside the policy language."""


class CellLimit(BaseException):
    """The cell exhausted its computation budget."""


@dataclass(frozen=True, slots=True)
class Capabilities:
    members: Mapping[str, Any]


_SAFE_BUILTINS = {
    name: getattr(builtins, name) for name in (
        "abs", "all", "any", "bool", "callable", "dict", "enumerate", "float", "getattr",
        "hasattr", "int", "isinstance", "len", "list", "max", "min", "repr", "reversed", "round",
        "set", "sorted", "str", "sum", "tuple", "zip",
        "ArithmeticError", "AssertionError", "AttributeError", "Exception", "IndexError",
        "KeyError", "LookupError", "NameError", "RuntimeError", "TypeError", "ValueError",
        "ZeroDivisionError",
    )
}
_BUILTIN_ATTRIBUTES = {
    str: frozenset({"capitalize", "count", "endswith", "find", "join", "lower", "replace",
                    "split", "startswith", "strip", "upper"}),
    dict: frozenset({"copy", "get", "items", "keys", "pop", "setdefault", "update", "values"}),
    list: frozenset({"append", "copy", "count", "extend", "index", "pop", "reverse", "sort"}),
    tuple: frozenset({"count", "index"}),
    set: frozenset({"add", "discard", "intersection", "union"}),
}
_RESERVED = frozenset({"host_guards", "release_guard", "guard_policy", "action_guard"})
_ALLOWED = frozenset({
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Constant, ast.Attribute,
    ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Load, ast.Store,
    ast.Call, ast.keyword, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.If, ast.IfExp,
    ast.For, ast.While, ast.Break, ast.Continue, ast.Pass, ast.ListComp, ast.SetComp, ast.DictComp,
    ast.GeneratorExp, ast.comprehension, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
    ast.Import, ast.ImportFrom, ast.alias, ast.JoinedStr, ast.FormattedValue, ast.Starred,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.MatMult, ast.And,
    ast.Or, ast.Not, ast.UAdd, ast.USub, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Try, ast.ExceptHandler, ast.Raise, ast.Assert,
    ast.Lambda, ast.Delete, ast.Del, ast.BitAnd, ast.BitOr, ast.BitXor, ast.Invert,
})


def _range(*args: int) -> range:
    result = range(*args)
    if len(result) > 10_000:
        raise SandboxError("range exceeds the cell limit")
    return result


def _multiply(left: Any, right: Any) -> Any:
    for seq, count in ((left, right), (right, left)):
        if isinstance(seq, (tuple, list, str, bytes)) and type(count) is int:
            if len(seq) * count > 100_000:
                raise SandboxError("sequence exceeds the cell limit")
    return operator.mul(left, right)


def _power(base: Any, exponent: Any) -> Any:
    if type(exponent) not in (int, float) or abs(exponent) > 256:
        raise SandboxError("exponent exceeds the cell limit")
    if type(base) is int and base.bit_length() * abs(exponent) > 20_000:
        raise SandboxError("integer exceeds the cell limit")
    return operator.pow(base, exponent)


class _Cell(ast.NodeTransformer):
    def __init__(self, libraries: Mapping[str, Capabilities], protected: set[str]) -> None:
        self.libraries = libraries
        self.protected = protected

    def generic_visit(self, node: ast.AST) -> ast.AST:
        if type(node) not in _ALLOWED:
            raise SandboxError(f"{type(node).__name__} is outside the policy language")
        return super().generic_visit(node)

    def _name(self, name: str, *, write: bool = False) -> None:
        if name.startswith("_") or name in _RESERVED or (write and name in self.protected):
            raise SandboxError(f"unavailable name {name!r}")

    def visit_Name(self, node: ast.Name) -> ast.AST:
        self._name(node.id, write=isinstance(node.ctx, (ast.Store, ast.Del)))
        return node

    def visit_Try(self, node: ast.Try) -> ast.AST:
        self.generic_visit(node)
        if node.finalbody:
            node.finalbody.insert(0, ast.Expr(self._call("_check_cell", [], node.finalbody[0])))
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.name is not None:
            self._name(node.name, write=True)
        self.generic_visit(node)
        node.body.insert(0, ast.Expr(self._call("_check_cell", [], node.body[0])))
        return node

    def visit_keyword(self, node: ast.keyword) -> ast.AST:
        if node.arg is not None:
            self._name(node.arg)
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        self._name(node.arg, write=True)
        if node.annotation is not None:
            raise SandboxError("function annotations are unavailable")
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self._name(node.name, write=True)
        if node.decorator_list or node.returns is not None:
            raise SandboxError("function decorators and annotations are unavailable")
        return self.generic_visit(node)

    @staticmethod
    def _call(name: str, args: list[ast.expr], source: ast.AST) -> ast.AST:
        return ast.copy_location(ast.Call(ast.Name(name, ast.Load()), args, []), source)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self._name(node.attr)
        if not isinstance(node.ctx, ast.Load):
            raise SandboxError("attribute writes are unavailable")
        return self._call("_attribute", [self.visit(node.value), ast.Constant(node.attr)], node)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        op = {ast.Mult: "_multiply", ast.Pow: "_power"}.get(type(node.op))
        if op is not None:
            return self._call(op, [self.visit(node.left), self.visit(node.right)], node)
        return self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        if isinstance(node.op, (ast.Mult, ast.Pow)):
            if not isinstance(node.target, ast.Name):
                raise SandboxError("use a name for augmented multiplication or exponentiation")
            value = ast.BinOp(ast.Name(node.target.id, ast.Load()), node.op, node.value)
            return ast.copy_location(ast.Assign([self.visit(node.target)], self.visit(value)), node)
        return self.generic_visit(node)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> ast.AST:
        # Restrict formatting widths and keep dynamic format strings out of the language.
        if node.format_spec is not None:
            literals = node.format_spec.values
            if any(not isinstance(part, ast.Constant) for part in literals):
                raise SandboxError("dynamic formatting is unavailable")
            if any(len(part.value) > 12 or any(
                len(piece) > 3 for piece in re.findall(r"\d+", part.value)
            ) for part in literals):
                raise SandboxError("format specifier exceeds the cell limit")
        return self.generic_visit(node)

    def _import(self, source: ast.AST, module: str, name: str, member: str | None = None):
        self._name(name, write=True)
        library = self.libraries.get(module)
        if library is None or (member is not None and member not in library.members):
            raise SandboxError(f"module or member unavailable for {module!r}")
        call = self._call("_library", [ast.Constant(module), ast.Constant(member)], source)
        return ast.copy_location(ast.Assign([ast.Name(name, ast.Store())], call), source)

    def visit_Import(self, node: ast.Import) -> list[ast.AST]:
        return [self._import(node, alias.name, alias.asname or alias.name) for alias in node.names]

    def visit_ImportFrom(self, node: ast.ImportFrom) -> list[ast.AST]:
        if node.level or node.module is None:
            raise SandboxError("relative imports are unavailable")
        return [self._import(node, node.module, a.asname or a.name, a.name) for a in node.names]


def _libraries() -> dict[str, Capabilities]:
    math_names = ("acos asin atan atan2 ceil cos degrees e exp floor hypot isfinite log pi radians "
                  "sin sqrt tan tau").split()
    libraries = {"math": Capabilities({name: getattr(math, name) for name in math_names})}
    try:
        import numpy as np
    except ImportError:
        return libraries
    safe = ("abs all any arctan2 clip concatenate cos cross dot isfinite max mean median min "
            "percentile pi sin sqrt stack std sum unravel_index where").split()
    members = {name: getattr(np, name) for name in safe}
    members["linalg"] = Capabilities({"norm": np.linalg.norm})
    members.update({"array": np.array, "asarray": np.asarray, "uint8": np.uint8})
    libraries["numpy"] = Capabilities(members)
    return libraries


_MISSING = object()


class Sandbox:
    """Only one instance per episode. Tool capabilities are supplied by the host."""

    def __init__(self, bindings: Mapping[str, Any], display: Any) -> None:
        self._output: list[str] = []
        self._libraries = _libraries()
        self._bindings = set(bindings) | {"print", "display"}
        self._public_types = frozenset(
            value for value in bindings.values() if isinstance(value, type)
        )
        self._scope = {
            "__builtins__": MappingProxyType({
                **_SAFE_BUILTINS, "range": _range,
                "getattr": self._getattr, "hasattr": self._hasattr,
            }),
            "print": self._print,
            "display": display,
            "_attribute": self._attribute,
            "_library": self._library,
            "_multiply": _multiply,
            "_power": _power,
            **bindings,
        }

    def _library(self, name: str, member: str | None) -> Any:
        library = self._libraries[name]
        return library if member is None else library.members[member]

    def _attribute(self, target: Any, member: str) -> Any:
        if not isinstance(member, str):
            raise TypeError("attribute name must be a string")
        if member.startswith("_") or member in _RESERVED:
            raise SandboxError(f"attribute {member!r} is unavailable")
        if isinstance(target, Capabilities):
            if member in target.members:
                return target.members[member]
            raise SandboxError(f"capability {member!r} is unavailable")
        if member in _BUILTIN_ATTRIBUTES.get(type(target), ()):
            return getattr(target, member)
        cls = target if isinstance(target, type) else type(target)
        if is_dataclass(cls) or cls in self._public_types:
            descriptor = inspect.getattr_static(cls, member, None)
            is_field = is_dataclass(cls) and member in {field.name for field in fields(cls)}
            is_method = callable(descriptor) or isinstance(descriptor, (classmethod, staticmethod))
            if is_field or is_method or isinstance(descriptor, property):
                return getattr(target, member)
        if type(target).__module__ == "numpy" and type(target).__name__ == "ndarray":
            if member in {"shape", "ndim", "size", "T", "tolist", "mean", "min", "max", "sum"}:
                return getattr(target, member)
        raise SandboxError(f"attribute {member!r} is unavailable")

    def _getattr(self, target: Any, member: str, default: Any = _MISSING) -> Any:
        try:
            return self._attribute(target, member)
        except (AttributeError, SandboxError):
            if default is _MISSING:
                raise
            return default

    def _hasattr(self, target: Any, member: str) -> bool:
        try:
            self._attribute(target, member)
        except (AttributeError, SandboxError):
            return False
        return True

    def _print(self, *values: Any, sep: str = " ", end: str = "\n") -> None:
        if len(self._output) < 64:
            text = sep.join(value if isinstance(value, str) else reprlib.repr(value)
                            for value in values)
            self._output.append((text + end)[:4096])

    def take_output(self) -> str:
        text = "".join(self._output)[:16_000].strip()
        self._output.clear()
        return text

    def execute(self, source: str, *, deadline: float) -> None:
        if len(source) > 16_000:
            raise SandboxError("cell source exceeds the size limit")
        tree = ast.parse(source, filename="<policy-cell>")
        if sum(1 for _ in ast.walk(tree)) > 2400:
            raise SandboxError("cell exceeds the syntax limit")
        tree = _Cell(self._libraries, self._bindings).visit(tree)
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            expr = tree.body[-1]
            call = ast.Call(ast.Name("_echo", ast.Load()), [expr.value], [])
            tree.body[-1] = ast.copy_location(ast.Expr(call), expr)
        self._scope["_echo"] = lambda value: self._print(value) if value is not None else None
        code = compile(ast.fix_missing_locations(tree), "<policy-cell>", "exec")
        ticks = 80_000

        def check_cell():
            if ticks < 0 or monotonic() >= deadline:
                raise CellLimit("cell time or instruction limit reached")

        def trace(frame, event, arg):
            nonlocal ticks
            if frame.f_code.co_filename != "<policy-cell>":
                return None
            ticks -= 1
            check_cell()
            return trace

        # Python drops the trace hook if it raises. Recheck on entry to handlers
        # and finally blocks so that they cannot resume execution after a limit.
        self._scope["_check_cell"] = check_cell
        previous = sys.gettrace()
        sys.settrace(trace)
        try:
            exec(code, self._scope)
        finally:
            sys.settrace(previous)
