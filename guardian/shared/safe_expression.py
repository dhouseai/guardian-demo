# component: search_tools
# role: restricted_expression_evaluator
# consumes: none
# produces: UnsafeExpressionError, python_interpreter
# db_role: none

"""The ReAct tool suite's python_interpreter tool: a restricted AST-walking
evaluator for arithmetic and string processing only, with size limits
against unbounded computation. Moved unchanged out of search_tools (which
re-exports both names) to keep that module under 300 lines (Phase 3 S5).
"""

import ast
import math
import operator


class UnsafeExpressionError(ValueError):
    """Raised when python_interpreter is given an expression outside its
    restricted arithmetic/string-processing grammar."""


_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}
_ALLOWED_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_ALLOWED_FUNCS = {
    "len": len,
    "str": str,
    "int": int,
    "float": float,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
}

# Guards against a DoS via unbounded computation (e.g. python_interpreter
# ("9**9**9")): the restricted node whitelist alone only blocks arbitrary
# *code*, not arbitrarily expensive *arithmetic* on the operations it does
# allow. Pow and Mult are checked before the operation runs (an
# already-huge exponentiation is expensive to even compute once), while
# every other BinOp/UnaryOp/Call result is checked after, since those
# operations are cheap regardless of operand size.
_MAX_NUMERIC_MAGNITUDE = 10**6
_MAX_SEQUENCE_LENGTH = 10_000
_MAX_POW_EXPONENT = 1000
_MAX_POW_RESULT_BITS = 10_000  # ~3000 decimal digits


def _check_result_size(value):
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and abs(value) > _MAX_NUMERIC_MAGNITUDE
    ):
        raise UnsafeExpressionError(f"result magnitude exceeds {_MAX_NUMERIC_MAGNITUDE}")
    if isinstance(value, (str, list, tuple)) and len(value) > _MAX_SEQUENCE_LENGTH:
        raise UnsafeExpressionError(f"result length exceeds {_MAX_SEQUENCE_LENGTH}")
    return value


def _check_pow_operands(base, exponent):
    if isinstance(exponent, (int, float)) and abs(exponent) > _MAX_POW_EXPONENT:
        raise UnsafeExpressionError(f"exponent magnitude exceeds {_MAX_POW_EXPONENT}")
    if (
        isinstance(base, (int, float))
        and isinstance(exponent, (int, float))
        and abs(base) > 1
        and exponent
    ):
        estimated_bits = abs(exponent) * math.log2(abs(base))
        if estimated_bits > _MAX_POW_RESULT_BITS:
            raise UnsafeExpressionError("exponentiation result would be too large")


def _check_mult_operands(left, right):
    if isinstance(left, (str, list, tuple)) and isinstance(right, int):
        if len(left) * max(right, 0) > _MAX_SEQUENCE_LENGTH:
            raise UnsafeExpressionError(
                f"multiplication result length exceeds {_MAX_SEQUENCE_LENGTH}"
            )
    if isinstance(right, (str, list, tuple)) and isinstance(left, int):
        if len(right) * max(left, 0) > _MAX_SEQUENCE_LENGTH:
            raise UnsafeExpressionError(
                f"multiplication result length exceeds {_MAX_SEQUENCE_LENGTH}"
            )


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool)) or node.value is None:
            return node.value
        raise UnsafeExpressionError(f"disallowed constant type {type(node.value)}")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            _check_pow_operands(left, right)
        elif isinstance(node.op, ast.Mult):
            _check_mult_operands(left, right)
        return _check_result_size(_ALLOWED_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _check_result_size(_ALLOWED_UNARYOPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.BoolOp):
        values = [_eval_node(v) for v in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left)
        result = True
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            if type(op) not in _ALLOWED_COMPARE:
                raise UnsafeExpressionError(f"disallowed comparator {type(op)}")
            right = _eval_node(comparator)
            if not _ALLOWED_COMPARE[type(op)](left, right):
                result = False
            left = right
        return result
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise UnsafeExpressionError("only whitelisted functions may be called")
        args = [_eval_node(a) for a in node.args]
        return _check_result_size(_ALLOWED_FUNCS[node.func.id](*args))
    if isinstance(node, ast.List):
        return _check_result_size([_eval_node(e) for e in node.elts])
    if isinstance(node, ast.Tuple):
        return _check_result_size(tuple(_eval_node(e) for e in node.elts))
    if isinstance(node, ast.Subscript):
        value = _eval_node(node.value)
        sl = node.slice
        if isinstance(sl, ast.Slice):
            lower = _eval_node(sl.lower) if sl.lower is not None else None
            upper = _eval_node(sl.upper) if sl.upper is not None else None
            step = _eval_node(sl.step) if sl.step is not None else None
            return value[lower:upper:step]
        index = _eval_node(sl)
        return value[index]
    raise UnsafeExpressionError(f"disallowed expression node {type(node).__name__}")


def python_interpreter(expression: str):
    """Restricted AST-walking evaluator for arithmetic and string
    processing only — no Name lookups, no attribute access, no imports.
    This is deliberately narrower than a real sandboxed interpreter (no
    variables, no loops, no comprehensions) in exchange for not needing a
    subprocess/container sandbox to be safe against arbitrary code
    execution."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"invalid syntax: {exc}") from exc
    return _eval_node(tree)
