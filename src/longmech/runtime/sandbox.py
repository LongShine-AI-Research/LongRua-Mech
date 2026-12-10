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
        "abs", "all", "any", "bool", "callable", "dict", "enumerate", "filter", "float",
        "getattr", "hasattr", "int", "isinstance", "len", "list", "map", "max", "min", "repr",
        "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
        "ArithmeticError", "AssertionError", "AttributeError", "Exception", "IndexError",
        "KeyError", "LookupError", "NameError", "RuntimeError", "TypeError", "ValueError",
        "ZeroDivisionError",
    )
}
_BUILTIN_ATTRIBUTES = {
    str: frozenset({
        "capitalize", "count", "endswith", "find", "isalnum", "isalpha", "isdigit",
        "islower", "isspace", "isupper", "join", "lower", "lstrip", "partition",
        "replace", "rfind", "rpartition", "rstrip", "split", "splitlines",
        "startswith", "strip", "title", "upper", "zfill",
    }),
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
    ast.Global, ast.Nonlocal,
})


def _range(*args: int) -> range:
    result = range(*args)
    if len(result) > 10_000:
        raise SandboxError("range exceeds the cell limit")
    return result


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


def _as_real(value: Any) -> float | None:
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if (iv := _as_int(value)) is not None:
        return float(iv)
    if type(value).__module__.startswith("numpy") and getattr(value, "ndim", None) == 0:
        try:
            item = value.item()
        except Exception:
            return None
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            return float(item)
    return None


def _multiply(left: Any, right: Any) -> Any:
    for seq, count in ((left, right), (right, left)):
        if isinstance(seq, (tuple, list, str, bytes)) and (c := _as_int(count)) is not None:
            if len(seq) * c > 100_000:
                raise SandboxError("sequence exceeds the cell limit")
    return operator.mul(left, right)


def _power(base: Any, exponent: Any) -> Any:
    _check_broadcast(base, exponent)
    exp_real = _as_real(exponent)
    if exp_real is not None:
        if abs(exp_real) > 256:
            raise SandboxError("exponent exceeds the cell limit")
        exp_int = _as_int(exponent)
        if type(base) is int and exp_int is not None and base.bit_length() * abs(exp_int) > 20_000:
            raise SandboxError("integer exceeds the cell limit")
        return operator.pow(base, exponent)
    if type(exponent).__module__.startswith("numpy") and hasattr(exponent, "dtype"):
        import numpy as np

        if np.issubdtype(exponent.dtype, np.number) and not np.issubdtype(
            exponent.dtype, np.complexfloating
        ):
            if exponent.size > 0 and bool(np.any(np.abs(exponent) > 256)):
                raise SandboxError("exponent exceeds the cell limit")
            return operator.pow(base, exponent)
    raise SandboxError("exponent exceeds the cell limit")


_BINOP_FUNCS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: _multiply,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _power,
    ast.MatMult: operator.matmul,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}
_BINOP_BY_NAME = {op.__name__: fn for op, fn in _BINOP_FUNCS.items()}
_BROADCAST_CMP: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_BROADCAST_CMP_BY_NAME = {op.__name__: fn for op, fn in _BROADCAST_CMP.items()}


def _binop(op_name: str, left: Any, right: Any) -> Any:
    if type(left) in (int, float) and type(right) in (int, float) and op_name != "Pow":
        return _BINOP_BY_NAME[op_name](left, right)
    if op_name == "MatMult":
        _check_matmul_size(left, right)
    else:
        _check_broadcast(left, right)
    return _BINOP_BY_NAME[op_name](left, right)


def _compare(op_name: str, left: Any, right: Any) -> Any:
    _check_broadcast(left, right)
    return _BROADCAST_CMP_BY_NAME[op_name](left, right)


class _Cell(ast.NodeTransformer):
    def __init__(self, libraries: Mapping[str, Capabilities], protected: set[str]) -> None:
        self.libraries = libraries
        self.protected = protected

    def generic_visit(self, node: ast.AST) -> ast.AST:
        if type(node) not in _ALLOWED:
            raise SandboxError(f"{type(node).__name__} is outside the policy language")
        return super().generic_visit(node)

    def _name(self, name: str, *, write: bool = False, allow_throwaway: bool = False) -> None:
        is_private = name.startswith("_") and not (allow_throwaway and name == "_")
        if is_private or name in _RESERVED or (write and name in self.protected):
            raise SandboxError(f"unavailable name {name!r}")

    def visit_Name(self, node: ast.Name) -> ast.AST:
        self._name(
            node.id, write=isinstance(node.ctx, (ast.Store, ast.Del)), allow_throwaway=True,
        )
        return node

    def visit_Try(self, node: ast.Try) -> ast.AST:
        self.generic_visit(node)
        if node.finalbody:
            node.finalbody.insert(0, ast.Expr(self._call("_check_cell", [], node.finalbody[0])))
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.name is not None:
            self._name(node.name, write=True, allow_throwaway=True)
        self.generic_visit(node)
        node.body.insert(0, ast.Expr(self._call("_check_cell", [], node.body[0])))
        return node

    def visit_keyword(self, node: ast.keyword) -> ast.AST:
        if node.arg is not None:
            self._name(node.arg)
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        self._name(node.arg, write=True, allow_throwaway=True)
        if node.annotation is not None:
            raise SandboxError("function annotations are unavailable")
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self._name(node.name, write=True)
        if node.decorator_list or node.returns is not None:
            raise SandboxError("function decorators and annotations are unavailable")
        return self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> ast.AST:
        for name in node.names:
            self._name(name, write=True)
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.AST:
        for name in node.names:
            self._name(name, write=True)
        return node

    @staticmethod
    def _call(name: str, args: list[ast.expr], source: ast.AST) -> ast.AST:
        return ast.copy_location(ast.Call(ast.Name(name, ast.Load()), args, []), source)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self._name(node.attr)
        if not isinstance(node.ctx, ast.Load):
            raise SandboxError("attribute writes are unavailable")
        return self._call("_attribute", [self.visit(node.value), ast.Constant(node.attr)], node)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        if type(node.op) in _BINOP_FUNCS:
            args = [
                ast.Constant(type(node.op).__name__),
                self.visit(node.left),
                self.visit(node.right),
            ]
            return self._call("_binop", args, node)
        return self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        if len(node.ops) == 1 and type(node.ops[0]) in _BROADCAST_CMP:
            return self._call(
                "_compare",
                [
                    ast.Constant(type(node.ops[0]).__name__),
                    self.visit(node.left),
                    self.visit(node.comparators[0]),
                ],
                node,
            )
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


_MAX_ARRAY_ELEMENTS = 2_000_000
_MAX_STACK_ELEMENTS = 8_000_000
_MAX_SPLIT_SECTIONS = 4096
_STACK_FNS = frozenset({"column_stack", "concatenate", "dstack", "hstack", "stack", "vstack"})


def _operand_shape(value: Any) -> tuple[int, ...] | None:
    if hasattr(value, "shape") and type(value).__module__.startswith("numpy"):
        return tuple(int(d) for d in value.shape)
    if isinstance(value, (list, tuple)):
        import numpy as np

        try:
            return tuple(int(d) for d in np.shape(value))
        except ValueError:
            return ()
    return ()


def _check_broadcast(*operands: Any, max_elems: int = _MAX_ARRAY_ELEMENTS) -> None:
    if not any(type(op).__module__.startswith("numpy") for op in operands):
        return
    import numpy as np

    shapes = [s for op in operands if (s := _operand_shape(op))]
    if len(shapes) < 2:
        return
    try:
        bshape = np.broadcast_shapes(*shapes)
    except ValueError:
        return
    limit = min(_MAX_STACK_ELEMENTS, max(max_elems, max(math.prod(s) for s in shapes)))
    if math.prod(bshape) > limit:
        raise SandboxError("array exceeds the cell limit")


def _check_matmul_size(left: Any, right: Any, *, max_elems: int = _MAX_ARRAY_ELEMENTS) -> None:
    if not (
        type(left).__module__.startswith("numpy") or type(right).__module__.startswith("numpy")
    ):
        return
    sa = _operand_shape(left)
    sb = _operand_shape(right)
    if not sa or not sb:
        return
    import numpy as np

    prepend_a = len(sa) == 1
    append_b = len(sb) == 1
    ma = (1, sa[0]) if prepend_a else sa
    mb = (sb[0], 1) if append_b else sb
    if ma[-1] != mb[-2]:
        return
    try:
        batch = np.broadcast_shapes(ma[:-2], mb[:-2])
    except ValueError:
        return
    core = (() if prepend_a else (ma[-2],)) + (() if append_b else (mb[-1],))
    if math.prod((*batch, *core)) > max_elems:
        raise SandboxError("array exceeds the cell limit")


def _shape_elements(shape: Any) -> int | None:
    if (iv := _as_int(shape)) is not None:
        return max(0, iv)
    if type(shape).__module__.startswith("numpy") and getattr(shape, "ndim", None) == 1:
        shape = shape.tolist()
    if isinstance(shape, (tuple, list)):
        total = 1
        for dim in shape:
            di = _as_int(dim)
            if di is None or di < 0:
                return None
            total *= di
            if total > _MAX_ARRAY_ELEMENTS:
                return total
        return total
    return None


def _bounded_array_fn(name: str, fn: Any, max_elems: int = _MAX_ARRAY_ELEMENTS) -> Any:
    """Wrap array constructors/expanders so policy cells cannot allocate unbounded arrays."""
    import numpy as np

    def _check_count(count: int | None) -> None:
        if count is not None and count > max_elems:
            raise SandboxError("array exceeds the cell limit")

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if name in {"zeros", "ones", "full"}:
            shape = kwargs.get("shape", args[0] if args else 0)
            _check_count(_shape_elements(shape))
        elif name in {"eye", "identity"}:
            n_rows = _as_int(kwargs.get("N", kwargs.get("n", args[0] if args else 0)))
            n_cols = _as_int(
                kwargs.get("M", args[1] if name == "eye" and len(args) > 1 else n_rows)
            )
            if n_rows is not None and n_cols is not None:
                _check_count(max(0, n_rows) * max(0, n_cols))
        elif name == "arange":
            pos = list(args)
            if "stop" in kwargs:
                start = kwargs.get("start", pos[0] if pos else 0)
                stop = kwargs["stop"]
                step = kwargs.get("step", pos[1] if len(pos) > 1 else 1)
            elif len(pos) == 1 and "start" not in kwargs:
                start, stop, step = 0, pos[0], kwargs.get("step", 1)
            else:
                start = kwargs.get("start", pos[0] if pos else 0)
                stop = pos[1] if len(pos) > 1 else 0
                step = kwargs.get("step", pos[2] if len(pos) > 2 else 1)
            sr = _as_real(start)
            er = _as_real(stop)
            dr = _as_real(step)
            if sr is not None and er is not None and dr is not None and dr != 0:
                _check_count(max(0, math.ceil((er - sr) / dr)))
        elif name == "linspace":
            num = _as_int(kwargs.get("num", args[2] if len(args) > 2 else 50))
            if num is not None:
                _check_count(max(0, num))
        elif name in {"zeros_like", "ones_like", "empty_like", "full_like"}:
            shape = kwargs.get("shape")
            if shape is not None:
                _check_count(_shape_elements(shape))
            elif args:
                _check_count(int(np.asarray(args[0]).size))
        elif name == "meshgrid":
            total = 1
            for seq in args:
                total *= int(np.asarray(seq).size)
                _check_count(total)
        elif name == "repeat" and len(args) >= 2:
            arr_size = int(np.asarray(args[0]).size)
            reps = args[1]
            if (ri := _as_int(reps)) is not None:
                _check_count(arr_size * max(0, ri))
            else:
                rep_arr = np.asarray(reps)
                if rep_arr.ndim == 0:
                    _check_count(arr_size * int(rep_arr))
                else:
                    _check_count(int(rep_arr.sum()) * max(1, arr_size))
        elif name == "tile" and len(args) >= 2:
            arr_size = int(np.asarray(args[0]).size)
            reps = np.asarray(args[1]).ravel()
            factor = 1
            for val in reps.tolist():
                factor *= max(0, int(val))
                _check_count(arr_size * factor)
        elif name == "pad" and len(args) >= 2:
            arr = np.asarray(args[0])
            pw = np.asarray(args[1])
            if pw.ndim == 0:
                extra = int(pw) * 2
                est = 1
                for dim in arr.shape:
                    est *= max(0, dim + extra)
                    _check_count(est)
        elif name == "broadcast_to":
            shape = kwargs.get("shape", args[1] if len(args) > 1 else None)
            _check_count(_shape_elements(shape))
        elif name == "indices":
            dims = kwargs.get("dimensions", args[0] if args else None)
            base_count = _shape_elements(dims)
            if base_count is not None and isinstance(dims, (tuple, list)):
                _check_count(base_count * max(1, len(dims)))
            else:
                _check_count(base_count)
        elif name == "outer":
            a = kwargs.get("a", args[0] if args else None)
            b = kwargs.get("b", args[1] if len(args) > 1 else None)
            if a is not None and b is not None:
                _check_count(int(np.asarray(a).size) * int(np.asarray(b).size))
        elif name == "diag" and args:
            arr = np.asarray(args[0])
            if arr.ndim == 1:
                k = _as_int(kwargs.get("k", args[1] if len(args) > 1 else 0)) or 0
                side = arr.size + abs(k)
                _check_count(side * side)
        elif name in {"matmul", "dot"} and len(args) >= 2:
            _check_matmul_size(args[0], args[1], max_elems=max_elems)
        elif name == "cov" and args:
            rowvar = kwargs.get("rowvar", args[2] if len(args) > 2 else True)
            axis = 0 if bool(rowvar) else -1
            arr = np.asarray(args[0])
            n_vars = arr.shape[axis] if arr.ndim >= 2 else 1
            if len(args) > 1 and args[1] is not None:
                y_arr = np.asarray(args[1])
                n_vars += y_arr.shape[axis] if y_arr.ndim >= 2 else 1
            _check_count(n_vars * n_vars)
        elif name in _STACK_FNS and (args or kwargs):
            seq = kwargs.get("arrays", kwargs.get("tup", args[0] if args else None))
            if isinstance(seq, (tuple, list)):
                total = 0
                for item in seq:
                    total += int(np.asarray(item).size)
                    _check_count(total)
        elif name in {
            "arctan2", "clip", "fmod", "hypot", "isclose", "logical_and", "logical_or",
            "logical_xor", "maximum", "minimum", "mod", "remainder", "where",
        }:
            _check_broadcast(*args[:3], max_elems=max_elems)
        elif name in {"array_split", "dsplit", "hsplit", "split", "vsplit"}:
            sections = kwargs.get("indices_or_sections", args[1] if len(args) > 1 else 1)
            if (si := _as_int(sections)) is not None:
                if si > _MAX_SPLIT_SECTIONS:
                    raise SandboxError("split sections exceed the cell limit")
            elif isinstance(sections, float) and sections > _MAX_SPLIT_SECTIONS:
                raise SandboxError("split sections exceed the cell limit")
            elif hasattr(sections, "__len__") and len(sections) > _MAX_SPLIT_SECTIONS:
                raise SandboxError("split sections exceed the cell limit")
        out = fn(*args, **kwargs)
        if isinstance(out, (tuple, list)):
            for item in out:
                if hasattr(item, "size") and int(item.size) > max_elems:
                    raise SandboxError("array exceeds the cell limit")
        elif hasattr(out, "size") and int(out.size) > max_elems:
            raise SandboxError("array exceeds the cell limit")
        return out

    return wrapped


def _slice_count(part: slice) -> int | None:
    start = 0.0 if part.start is None else _as_real(part.start)
    stop = _as_real(part.stop)
    if start is not None and stop is not None:
        step = part.step
        if isinstance(step, complex):
            return max(0, int(abs(step.imag)))
        if step is None:
            return max(0, math.ceil(stop - start))
        step_r = _as_real(step)
        if step_r is not None and step_r != 0:
            return max(0, math.ceil((stop - start) / step_r))
    return None


class _BoundedIndexHelper:
    """Wrap subscriptable NumPy helpers (r_, c_, mgrid, ogrid, s_) with allocation caps."""

    def __init__(
        self, helper: Any, *, mode: str = "sum", max_elems: int = _MAX_ARRAY_ELEMENTS,
    ) -> None:
        self._helper = helper
        self._mode = mode
        self._max_elems = max_elems

    def _estimate_part(self, part: Any) -> tuple[int, int] | None:
        if isinstance(part, slice):
            count = _slice_count(part)
            return (count, 1) if count is not None else None
        if hasattr(part, "shape") and type(part).__module__.startswith("numpy"):
            shape = part.shape
            if not shape:
                return (1, 1)
            if len(shape) == 1:
                return (int(shape[0]), 1)
            return (int(math.prod(shape[:-1])), int(shape[-1]))
        if isinstance(part, (list, tuple)):
            import numpy as np

            try:
                shape = np.shape(part)
            except ValueError:
                return None
            if not shape:
                return (1, 1)
            if len(shape) == 1:
                return (int(shape[0]), 1)
            return (int(math.prod(shape[:-1])), int(shape[-1]))
        return None

    def __getitem__(self, key: Any) -> Any:
        parts = key if isinstance(key, tuple) else (key,)
        if self._mode == "grid":
            grid_prod = 1
            for part in parts:
                if isinstance(part, slice) and (count := _slice_count(part)) is not None:
                    if count > self._max_elems:
                        raise SandboxError("array exceeds the cell limit")
                    grid_prod *= max(1, count)
                    if grid_prod > self._max_elems:
                        raise SandboxError("array exceeds the cell limit")
            if len(parts) > 1 and grid_prod * len(parts) > self._max_elems:
                raise SandboxError("array exceeds the cell limit")
        elif self._mode == "col":
            max_rows = 0
            total_cols = 0
            for part in parts:
                est = self._estimate_part(part)
                if est is not None:
                    rows, cols = est
                    if rows > self._max_elems or rows * cols > self._max_elems:
                        raise SandboxError("array exceeds the cell limit")
                    max_rows = max(max_rows, rows)
                    total_cols += max(1, cols)
                    if max_rows * total_cols > self._max_elems:
                        raise SandboxError("array exceeds the cell limit")
        else:
            sum_elems = 0
            for part in parts:
                est = self._estimate_part(part)
                if est is not None:
                    elems = est[0] * est[1]
                    sum_elems += elems
                    if sum_elems > self._max_elems:
                        raise SandboxError("array exceeds the cell limit")
        out = self._helper[key]
        if isinstance(out, (tuple, list)):
            for item in out:
                if hasattr(item, "size") and int(item.size) > self._max_elems:
                    raise SandboxError("array exceeds the cell limit")
        elif hasattr(out, "size") and int(out.size) > self._max_elems:
            raise SandboxError("array exceeds the cell limit")
        return out


def _libraries() -> dict[str, Capabilities]:
    math_names = (
        "acos asin atan atan2 ceil copysign cos cosh degrees dist e erf exp fabs floor fmod "
        "gcd hypot inf isclose isfinite isinf isnan log log10 log1p log2 modf nan pi prod "
        "radians remainder sin sinh sqrt tan tanh tau trunc"
    ).split()
    libraries = {"math": Capabilities({name: getattr(math, name) for name in math_names})}
    try:
        import numpy as np
    except ImportError:
        return libraries
    _warm = np.array([1.0])
    for _method in ("all", "any", "max", "mean", "min", "std", "sum"):
        getattr(_warm, _method)()
    _warm.clip(0.0, 1.0)
    _warm.round(1)
    safe = (
        "abs all amax amin angle any arccos arcsin arctan argmax argmin argsort argwhere "
        "around atleast_1d atleast_2d bool_ cbrt ceil copy cos cosh count_nonzero cross "
        "cumprod cumsum deg2rad degrees diff exp expand_dims expm1 flatnonzero flip fliplr "
        "flipud float32 float64 floor gradient int32 int64 interp isfinite isinf isnan log "
        "log10 log1p log2 logical_not max mean median min moveaxis nan_to_num nanargmax "
        "nanargmin nanmax nanmean nanmedian nanmin nanstd nansum nonzero percentile pi "
        "polyfit polyval ptp quantile rad2deg radians ravel reshape rint roll round "
        "searchsorted sign sin sinc sinh sort sqrt squeeze std sum swapaxes take tan tanh "
        "trace transpose tril triu trunc unique unravel_index unwrap"
    ).split()
    bounded = (
        "arange arctan2 array_split broadcast_to clip column_stack concatenate cov diag dot "
        "dsplit dstack empty_like eye fmod full full_like hsplit hstack hypot identity indices "
        "isclose linspace logical_and logical_or logical_xor matmul maximum meshgrid minimum "
        "mod ones ones_like outer pad remainder repeat split stack tile vsplit vstack where "
        "zeros zeros_like"
    ).split()
    members = {name: getattr(np, name) for name in safe if hasattr(np, name)}
    for name in bounded:
        if hasattr(np, name):
            cap = _MAX_STACK_ELEMENTS if name in _STACK_FNS else _MAX_ARRAY_ELEMENTS
            members[name] = _bounded_array_fn(name, getattr(np, name), max_elems=cap)
    for name, idx_mode in (
        ("r_", "sum"), ("c_", "col"), ("mgrid", "grid"), ("ogrid", "sum"), ("s_", "sum"),
    ):
        if hasattr(np, name):
            members[name] = _BoundedIndexHelper(getattr(np, name), mode=idx_mode)
    linalg_names = (
        "norm inv pinv solve lstsq svd eigh eigvalsh det qr matrix_rank"
    ).split()
    members["linalg"] = Capabilities({
        name: getattr(np.linalg, name) for name in linalg_names if hasattr(np.linalg, name)
    })
    members.update({
        "array": np.array, "asarray": np.asarray, "uint8": np.uint8,
        "ndarray": np.ndarray, "newaxis": np.newaxis, "inf": np.inf, "nan": np.nan,
    })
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
        preloaded = {"math": self._libraries["math"]}
        if "numpy" in self._libraries:
            preloaded["np"] = self._libraries["numpy"]
            preloaded["numpy"] = self._libraries["numpy"]
        self._scope = {
            "__builtins__": MappingProxyType({
                **_SAFE_BUILTINS, "range": _range,
                "getattr": self._getattr, "hasattr": self._hasattr,
            }),
            **preloaded,
            "print": self._print,
            "display": display,
            "_attribute": self._attribute,
            "_library": self._library,
            "_binop": _binop,
            "_compare": _compare,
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
            if member == "repeat":
                bounded_repeat = _bounded_array_fn(
                    "repeat", lambda _arr, *args, **kwargs: target.repeat(*args, **kwargs),
                )
                return lambda *args, **kwargs: bounded_repeat(target, *args, **kwargs)
            if member == "clip":
                bounded_clip = _bounded_array_fn(
                    "clip", lambda _arr, *args, **kwargs: target.clip(*args, **kwargs),
                )
                return lambda *args, **kwargs: bounded_clip(target, *args, **kwargs)
            if member in {
                "shape", "ndim", "size", "dtype", "T", "tolist", "astype", "copy", "reshape",
                "ravel", "flatten", "transpose", "swapaxes", "squeeze", "round", "mean",
                "min", "max", "sum", "std", "any", "all", "argmax", "argmin", "argsort", "item",
            }:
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

    def user_bindings_summary(self, *, limit: int = 40) -> str:
        """Summarize persistent episode variables without exposing host bindings."""
        skip = self._bindings | {"math", "np", "numpy"}
        entries: list[str] = []
        for name in sorted(self._scope):
            if name.startswith("_") or name in skip:
                continue
            value = self._scope[name]
            if callable(value):
                desc = "function"
            elif type(value).__module__ == "numpy" and type(value).__name__ == "ndarray":
                desc = f"ndarray shape={value.shape}, dtype={value.dtype}"
            elif isinstance(value, (list, tuple, set, dict)):
                desc = f"{type(value).__name__}, len={len(value)}"
            else:
                desc = type(value).__name__
            entries.append(f"{name} ({desc})")
            if len(entries) >= limit:
                break
        return ", ".join(entries) if entries else "none"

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
