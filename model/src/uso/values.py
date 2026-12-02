"""Schema validation, bounded arithmetic and typed conversions."""

import ast
import math
import operator
from datetime import UTC, date, datetime, time, timedelta

import regex

MATH = tuple("0123456789.-+*/()%,") + ("DAYS(", "MIN(", "MAX(", "ROUND(")
REFERENCE_UNITS = {
    "DAYS(": "days",
    "HOURS(": "hours",
    "MINUTES(": "minutes",
    "SECONDS(": "seconds",
}
MATH += ("HOURS(", "MINUTES(", "SECONDS(")
TEMP = tuple("0123456789-:TZ+PMDHS.")
DIGITS = "0123456789"
ALPHABETS = {
    "number": tuple(DIGITS + "+-"),
    "float": tuple(DIGITS + "+-."),
    "compute": MATH,
    "date": tuple(DIGITS + "-"),
    "time": tuple(DIGITS + ":.Z+-"),
    "datetime": tuple(DIGITS + "-T:.Z+"),
    "duration": tuple(DIGITS + "PTDHMS."),
}
END = "<END>"
DATE = r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"
TIME = r"(?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9](?:\.[0-9]{1,6})?)?"
ZONE = r"(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?"
PATTERNS = {
    "number": r"[+-]?[0-9]+",
    "float": r"[+-]?[0-9]+(?:\.[0-9]+)?",
    "date": DATE,
    "time": TIME + ZONE,
    "datetime": DATE + "T" + TIME + ZONE,
    "duration": r"P(?:[0-9]+D)?(?:T(?:[0-9]+H)?(?:[0-9]+M)?(?:[0-9]+(?:\.[0-9]+)?S)?)?",
}
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
}


def arithmetic(expression, reference=None):
    if len(expression) > 256:
        raise ValueError("Expression exceeds 256 characters")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 96:
        raise ValueError("Expression exceeds node limit")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            value = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            value = OPS[type(node.op)](visit(node.left), visit(node.right))
        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.USub, ast.UAdd)
        ):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            args = [visit(arg) for arg in node.args]
            name = node.func.id
            if (
                name + "(" in REFERENCE_UNITS
                and reference
                and len(args) == 1
                and node is tree.body
            ):
                unit = REFERENCE_UNITS[name + "("]
                offset = timedelta(**{unit: integer(args[0])})
                if unit == "days" and len(reference) == 10:
                    return (date.fromisoformat(reference) + offset).isoformat()
                return (datetime.fromisoformat(reference) + offset).isoformat()
            if name == "ROUND" and len(args) in (1, 2):
                value = round(args[0], integer(args[1]) if len(args) == 2 else 0)
            elif name in ("MIN", "MAX") and args:
                value = (min if name == "MIN" else max)(args)
            else:
                raise ValueError("Invalid arithmetic function")
        else:
            raise ValueError("Unsupported arithmetic syntax")
        if not math.isfinite(value) or abs(value) > 1e18:
            raise ValueError("Arithmetic result outside supported range")
        return value

    return visit(tree.body)


def integer(value):
    if int(value) != value:
        raise ValueError("Expected an integer")
    return int(value)


def scalar(spec, text, reference=None):
    kind = spec["type"]
    if kind in PATTERNS and not regex.fullmatch(PATTERNS[kind], text):
        raise ValueError(f"Invalid {kind}")
    if kind == "compute":
        return arithmetic(text, reference)
    if kind == "number":
        return int(text)
    if kind == "float":
        value = float(text) * spec.get("multiplier", 1)
        if not math.isfinite(value):
            raise ValueError("Nonfinite float")
        return round(value, spec.get("precision", 6))
    if kind == "duration":
        parts = regex.fullmatch(
            r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?", text
        )
        if not any(parts.groups()) or text.endswith("T"):
            raise ValueError("Empty duration")
        seconds = sum(
            float(v or 0) * k for v, k in zip(parts.groups(), (86400, 3600, 60, 1))
        )
        return (
            seconds
            / {"days": 86400, "hours": 3600, "minutes": 60, "seconds": 1}[spec["unit"]]
        )
    if kind in ("date", "datetime", "time"):
        {"date": date, "time": time, "datetime": datetime}[kind].fromisoformat(text)
    return text


def reference_value(spec, reference, offset):
    if reference is None:
        raise ValueError("Relative temporal field requires reference_date")
    instant = datetime.fromisoformat(reference) + timedelta(
        **{spec["reference_unit"]: offset}
    )
    kind = spec["type"]
    if kind == "date":
        return instant.date().isoformat()
    if kind == "time":
        return instant.timetz().isoformat()
    return instant.isoformat()


def reference_offset(spec, reference, target):
    if reference is None:
        raise ValueError("Relative temporal field requires reference_date")
    anchor = datetime.fromisoformat(reference)
    kind = spec["type"]
    if kind == "date":
        delta = date.fromisoformat(target) - anchor.date()
    elif kind == "time":
        clock = time.fromisoformat(target)
        end = datetime.combine(anchor.date(), clock)
        delta = end - anchor
    else:
        delta = datetime.fromisoformat(target) - anchor
    unit = spec["reference_unit"]
    count, remainder = divmod(delta, timedelta(**{unit: 1}))
    if remainder:
        raise ValueError("Temporal target is not aligned to reference_unit")
    return count


def coordinate(spec, value):
    kind = spec.get("return_type") if spec["type"] == "estimate_temporal" else None
    if kind == "date":
        return (date.fromisoformat(value) - date(1970, 1, 1)).days * 86400
    if kind == "datetime":
        instant = datetime.fromisoformat(value)
        return (instant if instant.tzinfo else instant.replace(tzinfo=UTC)).timestamp()
    if kind == "time":
        clock = time.fromisoformat(value)
        if clock.tzinfo:
            raise ValueError("Time bounds use local wall-clock time")
        return (
            clock.hour * 3600
            + clock.minute * 60
            + clock.second
            + clock.microsecond / 1e6
        )
    return float(value)


def interval(spec):
    lo, hi = (coordinate(spec, spec[k]) for k in ("min", "max"))
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError("Invalid distribution bounds")
    if spec.get("scale", "linear") == "log":
        lo, hi = math.log(lo), math.log(hi)
    return lo, hi


def normalize(spec, value):
    lo, hi = interval(spec)
    x = coordinate(spec, value)
    if spec.get("scale") == "log":
        x = math.log(x)
    if not lo <= x <= hi:
        raise ValueError("Target outside declared bounds")
    return (x - lo) / (hi - lo)


def restore(spec, fraction):
    lo, hi = interval(spec)
    x = lo + fraction * (hi - lo)
    if spec.get("scale") == "log":
        x = math.exp(x)
    if spec["type"] != "estimate_temporal":
        return x
    if spec["return_type"] == "date":
        days = math.floor(x / 86400 + 0.5)
        return (date(1970, 1, 1) + timedelta(days=days)).isoformat()
    instant = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=x)
    if spec["return_type"] == "time":
        return instant.time().isoformat()
    return instant.isoformat()


def validate(spec, depth=0):
    if depth > 16:
        raise ValueError("Schema nesting exceeds 16")
    kind = spec["type"]
    if "reference_unit" in spec:
        units = {"days"} if kind == "date" else {"hours", "minutes", "seconds"}
        if kind == "datetime":
            units.add("days")
        if (
            kind not in ("date", "datetime", "time")
            or spec["reference_unit"] not in units
        ):
            raise ValueError("Invalid reference_unit for temporal field")
    if kind == "object":
        for child in spec["fields"].values():
            validate(child, depth + 1)
    elif kind == "list":
        validate(spec["items"], depth + 1)
    elif kind == "enum":
        opts = spec["options"]
        if (
            not opts
            or not all(isinstance(x, str) and x for x in opts)
            or len(set(opts)) != len(opts)
        ):
            raise ValueError("Expected unique nonempty enum labels")
    elif kind in ("estimate", "estimate_temporal", "forecast"):
        if kind == "estimate_temporal" and spec.get("return_type") not in (
            "date",
            "time",
            "datetime",
        ):
            raise ValueError("Invalid temporal return type")
        if kind == "forecast" and not 1 <= integer(spec["horizon"]) <= 512:
            raise ValueError("Forecast horizon outside 1..512")
        if spec.get("scale", "linear") not in ("linear", "log"):
            raise ValueError("Invalid distribution scale")
        interval(spec)
    elif kind == "duration":
        if spec.get("unit") not in ("seconds", "minutes", "hours", "days"):
            raise ValueError("Invalid duration unit")
    elif kind not in {*PATTERNS, "string", "text", "compute", "boolean"}:
        raise ValueError(f"Unknown type {kind}")
